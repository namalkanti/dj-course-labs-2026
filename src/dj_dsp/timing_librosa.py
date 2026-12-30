"""Production timing analysis using canonical MIR libraries (librosa).

Implements the TimingBackend protocol using librosa.onset, librosa.feature.tempo,
and librosa.beat.beat_track.
"""

import librosa
import numpy as np

from dj_dsp.timing_data import (
    MeterResult,
    OnsetEnvelope,
    TempoCurve,
    TempogramResult,
    TemporalBeatAlignment,
    TempoResult,
    TimingBackend,
)
from dj_dsp.utils import (
    bpm_to_lag_frames,
    classify_meter_from_autocorr,
)

DEFAULT_HOP_LENGTH = 512
DEFAULT_MIN_BPM = 60.0
DEFAULT_MAX_BPM = 200.0
DEFAULT_TEMPOGRAM_WINDOW_SEC = 4.0
DEFAULT_TEMPOGRAM_RANGE = (80.0, 180.0)
MIN_INTERPOLATION_BINS = 3

# Meter Discrimination Constants
MIN_BEAT_INTERVALS_FOR_TEMPO = 2
BAR_BEATS_THREE_FOUR = 3
BAR_BEATS_FOUR_FOUR = 4
MAX_EVALUATION_BEATS = 5
LAG_SEARCH_TOLERANCE_FRACTION = 0.125  # +/- 1/8th beat window around nominal lag
AUTOCORR_SMOOTHING_SIGMA_FRAMES = 1.2  # Blurs ~1 frame to bridge fractional lags
NUMERICAL_EPSILON = 1e-9


def compute_onset_envelope(
    audio: np.ndarray,
    fs: int,
    hop_length: int = DEFAULT_HOP_LENGTH,
) -> OnsetEnvelope:
    """Compute onset strength envelope using librosa.

    Note: Maps internal audio -> librosa 'y' and fs -> librosa 'sr'.
    """
    onset_vals = librosa.onset.onset_strength(y=audio, sr=fs, hop_length=hop_length)
    times = librosa.times_like(onset_vals, sr=fs, hop_length=hop_length)

    return OnsetEnvelope(
        values=onset_vals.astype(np.float64),
        times=times.astype(np.float64),
        fs=fs,
        hop_length=hop_length,
    )


def estimate_tempo(
    onset_env: OnsetEnvelope,
    min_bpm: float = DEFAULT_MIN_BPM,
    max_bpm: float = DEFAULT_MAX_BPM,
) -> TempoResult:
    """Estimate global BPM and nominal beat interval using librosa."""
    mid_bpm = (min_bpm + max_bpm) / 2.0
    bpm_arr = librosa.feature.tempo(
        onset_envelope=onset_env.values,
        sr=onset_env.fs,
        hop_length=onset_env.hop_length,
        start_bpm=mid_bpm,
        max_tempo=max_bpm,
    )
    bpm = float(np.atleast_1d(bpm_arr)[0])
    while bpm < min_bpm and bpm * 2.0 <= max_bpm:
        bpm *= 2.0

    beat_interval_frames = bpm_to_lag_frames(bpm, onset_env.fs, onset_env.hop_length)

    return TempoResult(bpm=bpm, beat_interval_frames=beat_interval_frames)


def compute_tempogram(
    audio: np.ndarray,
    fs: int,
    hop_length: int = DEFAULT_HOP_LENGTH,
    window_sec: float = DEFAULT_TEMPOGRAM_WINDOW_SEC,
    tempo_range: tuple[float, float] = DEFAULT_TEMPOGRAM_RANGE,
) -> TempogramResult:
    """Compute local onset periodicity and a sub-bin interpolated tempo ridge."""
    onset_env = compute_onset_envelope(audio, fs, hop_length)
    window_length = round(window_sec * onset_env.frame_rate)
    if window_length < MIN_INTERPOLATION_BINS:
        raise ValueError("tempogram window must span at least three onset frames")

    tempogram = librosa.feature.tempogram(
        onset_envelope=onset_env.values,
        sr=fs,
        hop_length=hop_length,
        win_length=window_length,
    )
    times = librosa.times_like(tempogram, sr=fs, hop_length=hop_length)
    tempo_bins = librosa.tempo_frequencies(
        tempogram.shape[0],
        sr=fs,
        hop_length=hop_length,
    )
    min_bpm, max_bpm = tempo_range
    tempo_mask = (tempo_bins >= min_bpm) & (tempo_bins <= max_bpm)
    visible_bins = tempo_bins[tempo_mask]
    visible_strength = tempogram[tempo_mask, :]
    ridge_bpm = _interpolate_tempo_ridge(
        visible_bins,
        visible_strength,
        fs=fs,
        hop_length=hop_length,
    )

    return TempogramResult(
        times=times,
        tempo_bins=visible_bins,
        strength=visible_strength,
        ridge=TempoCurve(times=times, bpm=ridge_bpm, label="Local tempo ridge"),
    )


def align_beats(
    onset_env: OnsetEnvelope,
    bpm: float | None = None,
) -> TemporalBeatAlignment:
    """Align dynamic beat locations across time using librosa.beat.beat_track."""
    target_bpm = bpm if bpm is not None else estimate_tempo(onset_env).bpm

    detected_bpm, beat_frames = librosa.beat.beat_track(
        onset_envelope=onset_env.values,
        sr=onset_env.fs,
        hop_length=onset_env.hop_length,
        bpm=target_bpm,
        units="frames",
    )
    beat_frames = np.asarray(beat_frames, dtype=int)
    beat_times = librosa.frames_to_time(
        beat_frames, sr=onset_env.fs, hop_length=onset_env.hop_length
    )
    effective_bpm = _derive_effective_bpm(
        beat_times, fallback_bpm=float(np.atleast_1d(detected_bpm)[0])
    )

    return TemporalBeatAlignment(
        beat_frames=beat_frames,
        beat_times=beat_times,
        bpm=effective_bpm,
    )


def detect_meter(
    onset_env: OnsetEnvelope,
    beat_interval_frames: int | None = None,
) -> MeterResult:
    """Classify 3/4 vs 4/4 meter by sampling autocorrelation harmonics."""
    if beat_interval_frames is None:
        beat_interval_frames = estimate_tempo(onset_env).beat_interval_frames

    max_lag = _bound_max_autocorr_lag(len(onset_env.values), beat_interval_frames)
    autocorr = librosa.autocorrelate(onset_env.values, max_size=max_lag)

    return classify_meter_from_autocorr(
        autocorr=autocorr,
        signal_len=len(onset_env.values),
        beat_interval_frames=beat_interval_frames,
    )


LIBROSA_BACKEND = TimingBackend(
    name="librosa",
    compute_onset_envelope=compute_onset_envelope,
    estimate_tempo=estimate_tempo,
    align_beats=align_beats,
    detect_meter=detect_meter,
)


# ---------------------------------------------------------------------------
# Helper Functions
# ---------------------------------------------------------------------------


def _interpolate_tempo_ridge(
    tempo_bins: np.ndarray,
    tempogram: np.ndarray,
    fs: int,
    hop_length: int,
) -> np.ndarray:
    """Parabolically interpolate the strongest autocorrelation lag per frame."""
    lag_values = 60.0 * fs / (hop_length * tempo_bins)
    ridge = []
    for local_strength in tempogram.T:
        peak_index = int(np.argmax(local_strength))
        refined_lag = lag_values[peak_index]
        if 0 < peak_index < len(local_strength) - 1:
            left, center, right = local_strength[peak_index - 1 : peak_index + 2]
            denominator = left - 2.0 * center + right
            if not np.isclose(denominator, 0.0):
                refined_lag += 0.5 * (left - right) / denominator
        ridge.append(60.0 * fs / (hop_length * refined_lag))

    return np.asarray(ridge)


def _derive_effective_bpm(beat_times: np.ndarray, fallback_bpm: float) -> float:
    """Derive effective global BPM from median inter-beat interval."""
    if len(beat_times) < MIN_BEAT_INTERVALS_FOR_TEMPO:
        return fallback_bpm
    diffs = np.diff(beat_times)
    positive_diffs = diffs[diffs > 0]
    if len(positive_diffs) == 0:
        return fallback_bpm
    median_ibi = float(np.median(positive_diffs))
    return 60.0 / median_ibi if median_ibi > 0 else fallback_bpm


def _bound_max_autocorr_lag(
    total_frames: int,
    beat_interval_frames: int,
    max_beats: int = MAX_EVALUATION_BEATS,
) -> int:
    """Bound evaluation lag to max_beats, preventing out-of-bounds on short audio."""
    target_lag_frames = round(max_beats * beat_interval_frames)
    return min(total_frames, target_lag_frames)
