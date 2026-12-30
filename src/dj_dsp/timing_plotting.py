"""Matplotlib figures and data preparation for the timing lab."""

from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from dj_dsp.timing_data import OnsetEnvelope, TempoCurve, TempogramResult, TempoResult

SPECTROGRAM_DIMENSIONS = 2
SPECTROGRAM_MAX_FREQUENCY_HZ = 12000.0
AUTOCORRELATION_DEMO_DURATION_SEC = 2.0
AUTOCORRELATION_DEMO_MAX_LAG_SEC = 1.6
AUTOCORRELATION_DEMO_MIN_PEAK_LAG = 10
MISALIGNED_BEAT_LAG_FRACTION = 0.4
DASHBOARD_DURATION_SEC = 4.0
DASHBOARD_MAX_LAG_BEATS = 5.2
DEMO_BEAT_INTERVAL_SEC = 0.5
DEMO_OFFBEAT_SEC = 0.26
DEMO_NEXT_BEAT_SEC = 0.53
DEMO_PENALTY_WEIGHT = 2.0
DEMO_INTERVAL_COUNT = 250
MIN_DEMO_TIME_SAMPLES = 2


@dataclass(frozen=True)
class BeatGridComparison:
    """Compare an audio beat position with a reference grid position."""

    beat_number: int
    audio_time: float
    grid_time: float


@dataclass(frozen=True)
class AudioTempoView:
    """Generic audio/tempo figure data; arrays are treated as read-only."""

    audio_times: np.ndarray
    audio: np.ndarray
    tempo: TempoCurve
    reference_tempo: TempoCurve | None = None
    beat_comparisons: tuple[BeatGridComparison, ...] = ()


@dataclass(frozen=True)
class LogMagnitudeSpectrogram:
    """Display coordinates and log-scaled magnitude, with frequency-by-time values.

    Arrays are shared and should be treated as read-only.
    """

    times: np.ndarray
    frequencies_hz: np.ndarray
    values: np.ndarray


def prepare_audio_tempo_view(
    audio: np.ndarray,
    fs: int,
    tempo: TempoCurve,
    reference_tempo: TempoCurve | None = None,
    beat_comparisons: tuple[BeatGridComparison, ...] = (),
) -> AudioTempoView:
    """Convert audio sample indices to display times and bundle optional overlays."""
    if fs <= 0:
        raise ValueError("sample rate must be positive")
    return AudioTempoView(
        audio_times=np.arange(len(audio)) / fs,
        audio=audio,
        tempo=tempo,
        reference_tempo=reference_tempo,
        beat_comparisons=beat_comparisons,
    )


def plot_audio_tempo(
    view: AudioTempoView,
    title: str = "Audio and tempo over time",
) -> Figure:
    """Render audio, tempo curves, and optional grid comparisons.

    The caller owns the returned figure and must close it after use.
    """
    fig, (waveform_ax, tempo_ax) = plt.subplots(
        2,
        1,
        figsize=(11, 6.5),
        sharex=True,
        gridspec_kw={"height_ratios": [1, 1.4]},
        layout="constrained",
    )
    fig.suptitle(title, fontsize=16, fontweight="bold", ha="center")

    _draw_audio_tempo_waveform(waveform_ax, view)
    _draw_audio_tempo_curve(tempo_ax, view)
    if len(view.audio_times) > 1:
        waveform_ax.set_xlim(view.audio_times[0], view.audio_times[-1])

    return fig


def plot_audio_grid(
    audio: np.ndarray,
    fs: int,
    grid_times: np.ndarray,
    beat_comparisons: tuple[BeatGridComparison, ...] = (),
    title: str = "Beat grid alignment",
) -> Figure:
    """Render audio against every target beat of an arbitrary timing grid."""
    if fs <= 0:
        raise ValueError("sample rate must be positive")

    duration_sec = len(audio) / fs
    audio_times = np.arange(len(audio)) / fs
    visible_grid_times = np.asarray(grid_times)
    visible_grid_times = visible_grid_times[
        (visible_grid_times >= 0.0) & (visible_grid_times <= duration_sec)
    ]

    fig, waveform_ax = plt.subplots(figsize=(13, 4.8), layout="constrained")
    waveform_ax.plot(audio_times, audio, color="#64748B", linewidth=0.6)
    for index, grid_time in enumerate(visible_grid_times):
        waveform_ax.axvline(
            grid_time,
            color="#2F855A",
            linewidth=1.2,
            linestyle="--",
            alpha=0.55,
            label="Static grid" if index == 0 else None,
        )

    for index, comparison in enumerate(beat_comparisons):
        _draw_beat_grid_comparison(waveform_ax, comparison, label_above=index % 2 == 1)

    waveform_ax.set(
        xlabel="Time (seconds)",
        ylabel="Amplitude",
        title=title,
    )
    if len(audio_times) > 1:
        waveform_ax.set_xlim(audio_times[0], duration_sec)
    waveform_ax.grid(axis="y", linestyle="--", alpha=0.25)
    if len(visible_grid_times):
        waveform_ax.legend(loc="lower right")

    return fig


def plot_tempogram(
    result: TempogramResult,
    reference_tempo: TempoCurve | None = None,
    title: str = "Local tempogram",
    tempo_limits: tuple[float, float] | None = None,
) -> Figure:
    """Render local periodicity strength, its ridge, and optional ground truth."""
    fig, tempogram_ax = plt.subplots(figsize=(13, 6), layout="constrained")
    heatmap = tempogram_ax.pcolormesh(
        result.times,
        result.tempo_bins,
        result.strength,
        shading="auto",
        cmap="magma",
        vmin=0.0,
    )
    tempogram_ax.plot(
        result.ridge.times,
        result.ridge.bpm,
        color="white",
        linewidth=1.8,
        linestyle="--",
        label=result.ridge.label,
    )
    if reference_tempo is not None:
        tempogram_ax.plot(
            reference_tempo.times,
            reference_tempo.bpm,
            color="#67E8F9",
            linewidth=2.5,
            label=reference_tempo.label,
        )

    if tempo_limits is None:
        tempo_limits = (float(np.min(result.tempo_bins)), float(np.max(result.tempo_bins)))
    tempogram_ax.set(
        ylim=tempo_limits,
        xlabel="Time (seconds)",
        ylabel="Candidate tempo (BPM)",
        title=title,
    )
    if len(result.times) > 1:
        tempogram_ax.set_xlim(result.times[0], result.times[-1])
    tempogram_ax.legend(loc="upper left")
    fig.colorbar(heatmap, ax=tempogram_ax, label="Local periodicity strength")
    return fig


def prepare_spectrogram_plot(
    log_magnitude: np.ndarray,
    fs: int,
    n_fft: int,
    hop_length: int,
    max_frequency_hz: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return frame times, frequency bins in kHz, and a frequency-by-time image."""
    if fs <= 0 or n_fft <= 0 or hop_length <= 0 or max_frequency_hz < 0:
        raise ValueError("sample rate, FFT and hop length must be positive; frequency limit must be nonnegative")
    if log_magnitude.ndim != SPECTROGRAM_DIMENSIONS or log_magnitude.shape[1] != n_fft // 2 + 1:
        raise ValueError("expected a frame-by-frequency matrix with n_fft // 2 + 1 bins")

    frequencies = np.fft.rfftfreq(n_fft, d=1.0 / fs)
    num_bins = np.searchsorted(frequencies, max_frequency_hz, side="right")
    times = np.arange(log_magnitude.shape[0]) * hop_length / fs
    return times, frequencies[:num_bins] / 1000.0, log_magnitude[:, :num_bins].T


def prepare_log_magnitude_spectrogram(
    log_magnitude: np.ndarray,
    fs: int,
    n_fft: int,
    hop_length: int,
    max_frequency_hz: float,
) -> LogMagnitudeSpectrogram:
    """Prepare frequency-by-time log magnitude and its coordinates for display."""
    times, frequencies_khz, values = prepare_spectrogram_plot(
        log_magnitude, fs, n_fft, hop_length, max_frequency_hz
    )
    return LogMagnitudeSpectrogram(times, frequencies_khz * 1000.0, values)


def prepare_signed_spectral_difference(log_magnitude: np.ndarray) -> np.ndarray:
    """Sum signed frame differences across all frequency bins."""
    if log_magnitude.ndim != SPECTROGRAM_DIMENSIONS or len(log_magnitude) == 0:
        raise ValueError("expected a nonempty frame-by-frequency matrix")
    return np.concatenate([[0.0], np.diff(log_magnitude, axis=0).sum(axis=1)])


def prepare_autocorrelation_plot(
    autocorrelation: np.ndarray,
    num_frames: int,
    max_lag: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Return inclusive lags and overlap-corrected autocorrelation normalized at zero lag."""
    if num_frames <= 0 or max_lag < 0:
        raise ValueError("num_frames must be positive and max_lag must be nonnegative")
    if autocorrelation.ndim != 1 or not 0 < len(autocorrelation) <= num_frames:
        raise ValueError("autocorrelation must contain between 1 and num_frames lags")

    count = min(max_lag + 1, len(autocorrelation))
    lags = np.arange(count)
    values = autocorrelation[:count] / (num_frames - lags)
    if values[0] != 0:
        values = values / values[0]
    return lags, values


def plot_spectral_flux_overview(
    spectrogram: LogMagnitudeSpectrogram, raw_delta: np.ndarray, onset: OnsetEnvelope
) -> Figure:
    """Render the annotated spectrogram and spectral flux illustration.

    The caller owns the returned figure and must close it after use.
    """
    fig, (spectrogram_ax, flux_ax) = plt.subplots(2, 1, figsize=(10, 5.0), sharex=True, gridspec_kw={"height_ratios": [1.4, 1]})

    _draw_spectrogram(spectrogram_ax, spectrogram)
    _annotate_transient_spectrogram(spectrogram_ax)

    _draw_spectral_flux_comparison(flux_ax, onset.times, raw_delta, onset.values)

    fig.tight_layout()

    return fig


def plot_stft_tradeoff(
    spectrogram: LogMagnitudeSpectrogram, onset: OnsetEnvelope, n_fft: int
) -> Figure:
    """Render the interactive window and hop length comparison."""
    fig, (spectrogram_ax, flux_ax) = plt.subplots(1, 2, figsize=(11, 3.6))
    _draw_spectrogram(spectrogram_ax, spectrogram)
    times, flux = onset.times, onset.values
    spectrogram_ax.set_title(f"Spectrogram (N={n_fft})", fontsize=10, fontweight="bold")
    spectrogram_ax.set_ylabel("Frequency (kHz)", fontsize=9)
    spectrogram_ax.set_xlabel("Time (s)", fontsize=9)

    flux_ax.plot(times, flux, color="#00dd88", lw=2)
    flux_ax.fill_between(times, 0, flux, color="#00dd88", alpha=0.35)
    flux_ax.set_title(f"1D Onset Envelope (H={onset.hop_length})", fontsize=10, fontweight="bold")
    flux_ax.set_xlabel("Time (s)", fontsize=9)
    flux_ax.set_ylabel("Flux Strength", fontsize=9)
    flux_ax.grid(True, linestyle=":", alpha=0.5)

    fig.tight_layout()

    return fig


@dataclass(frozen=True)
class AutocorrelationOverview:
    """Prepared illustrative curves; arrays should be treated as read-only."""

    times: np.ndarray
    original: np.ndarray
    misaligned: np.ndarray
    aligned: np.ndarray
    lag_times: np.ndarray
    autocorrelation: np.ndarray
    bpm: float


def prepare_autocorrelation_overview(
    onset: OnsetEnvelope, autocorr: np.ndarray, bpm: float
) -> AutocorrelationOverview:
    """Prepare the known-tempo demonstration, including silent and short inputs."""
    if bpm <= 0 or onset.fs <= 0 or onset.hop_length <= 0:
        raise ValueError("bpm, sample rate, and hop length must be positive")
    if onset.values.ndim != 1 or not len(onset.values) or autocorr.ndim != 1 or not len(autocorr):
        raise ValueError("onset and autocorrelation must be nonempty 1D arrays")
    count = min(len(onset.values), max(1, int(AUTOCORRELATION_DEMO_DURATION_SEC * onset.frame_rate)))
    crop = onset.values[:count]
    scale = np.max(np.abs(crop))
    normalized = crop / scale if scale else np.zeros_like(crop)
    beat_lag = round(60.0 / bpm * onset.frame_rate)
    max_count = max(1, int(AUTOCORRELATION_DEMO_MAX_LAG_SEC * onset.frame_rate))
    lag_values = autocorr[:max_count]
    peak = np.max(np.abs(lag_values[AUTOCORRELATION_DEMO_MIN_PEAK_LAG:]), initial=0.0)
    normalized_autocorr = lag_values / peak if peak else np.zeros_like(lag_values)
    return AutocorrelationOverview(
        np.arange(count) / onset.frame_rate, normalized,
        _delay(normalized, int(beat_lag * MISALIGNED_BEAT_LAG_FRACTION)),
        _delay(normalized, beat_lag), np.arange(len(lag_values)) / onset.frame_rate,
        normalized_autocorr, bpm,
    )


def plot_autocorrelation_overview(view: AutocorrelationOverview) -> Figure:
    """Render prepared shifted onset envelopes and their autocorrelation."""
    bpm = view.bpm
    beat_seconds = 60.0 / bpm
    crop_times, crop_flux = view.times, view.original
    misaligned_flux, aligned_flux = view.misaligned, view.aligned
    normalization = 1.0

    fig, (alignment_ax, autocorrelation_ax) = plt.subplots(2, 1, figsize=(10, 4.8), gridspec_kw={"height_ratios": [1.1, 1]})

    alignment_ax.plot(crop_times, crop_flux / normalization + 2.2, color="#00dd88", lw=1.8, label="Original Onset Flux $e(t)$")
    alignment_ax.plot(crop_times, misaligned_flux / normalization + 1.1, color="#ff4444", linestyle="--", lw=1.5, label="Delayed $e(t - \\tau)$ arbitrary (misaligned)")
    alignment_ax.plot(crop_times, aligned_flux / normalization, color="#0088ff", lw=1.8, label="Delayed $e(t - \\tau_0)$ Beat Period (aligned)")
    alignment_ax.set(
        title="1. Physical Intuition: Sliding Spikes Against Themselves",
        xlabel=r"Time $t$ (in multiples of beat period $\tau_0$)",
        xlim=(0, 2.0),
        yticks=[0.5, 1.6, 2.7],
        xticks=[0, 0.5 * beat_seconds, beat_seconds, 1.5 * beat_seconds, 2 * beat_seconds, 2.5 * beat_seconds, 3 * beat_seconds, 3.5 * beat_seconds, 4 * beat_seconds],
    )
    alignment_ax.set_xticklabels(["0", r"$0.5\tau_0$", r"$\tau_0$", r"$1.5\tau_0$", r"$2\tau_0$", r"$2.5\tau_0$", r"$3\tau_0$", r"$3.5\tau_0$", r"$4\tau_0$"], fontsize=9)
    alignment_ax.set_yticklabels([r"$\tau = \tau_0$", r"$\tau \neq \tau_0$", r"$\tau = 0$"], fontsize=9)
    alignment_ax.legend(loc="upper right", fontsize=8, framealpha=0.8)
    alignment_ax.grid(True, linestyle=":", alpha=0.4)

    lag_times = view.lag_times
    normalized_autocorr = view.autocorrelation

    autocorrelation_ax.plot(lag_times, normalized_autocorr, color="#222222", lw=2, label="Autocorrelation $R(\\tau)$")
    autocorrelation_ax.fill_between(lag_times, 0, np.maximum(0, normalized_autocorr), color="#6c5ce7", alpha=0.25)
    autocorrelation_ax.axvline(beat_seconds, color="#0088ff", linestyle="--", lw=2.0, label=f"Beat Lag $\\tau_0$ ({bpm:.0f} BPM)")
    autocorrelation_ax.axvline(beat_seconds * 2, color="#e17055", linestyle=":", lw=1.6, label=f"2-Beat Harmonic $2\\tau_0$ ({bpm / 2:.0f} BPM)")
    autocorrelation_ax.axvline(beat_seconds * 3, color="#a29bfe", linestyle=":", lw=1.4, label=f"3-Beat Harmonic $3\\tau_0$ ({bpm / 3:.0f} BPM)")
    autocorrelation_ax.axhline(0.0, color="#888888", lw=0.8, linestyle="-")
    autocorrelation_ax.set(
        title=r"2. Autocorrelation $R(\tau)$: Global Peak Identifies Fundamental Tempo",
        xlabel=r"Lag Offset ($\tau$ normalized to beat period $\tau_0$)",
        ylabel="Correlation Strength",
        xlim=(0.1, lag_times[-1]),
        ylim=(-0.2, 1.25),
        xticks=[0.5 * beat_seconds, beat_seconds, 1.5 * beat_seconds, 2 * beat_seconds, 2.5 * beat_seconds, 3 * beat_seconds],
    )
    autocorrelation_ax.set_xticklabels([r"$0.5\tau_0$", r"$\tau_0$", r"$1.5\tau_0$", r"$2\tau_0$", r"$2.5\tau_0$", r"$3\tau_0$"], fontsize=9)
    autocorrelation_ax.legend(loc="upper right", fontsize=8, framealpha=0.8)
    autocorrelation_ax.grid(True, linestyle=":", alpha=0.4)

    fig.tight_layout()

    return fig


@dataclass(frozen=True)
class BeatAlignmentDemo:
    """Illustrative beat and penalty data, not a computed DP result."""

    times: np.ndarray
    flux: np.ndarray
    beats: np.ndarray
    beat_values: np.ndarray
    intervals: np.ndarray
    penalties: np.ndarray
    candidate_penalties: np.ndarray


@dataclass(frozen=True)
class TimingDashboardView:
    """Prepared dashboard data. Arrays are treated as read-only."""

    audio: np.ndarray
    audio_times: np.ndarray
    onset: OnsetEnvelope
    grid_times: np.ndarray
    lags: np.ndarray
    autocorrelation: np.ndarray
    beat_lag: int


def prepare_beat_alignment_demo(
    times: np.ndarray, flux: np.ndarray, beats: list[float]
) -> BeatAlignmentDemo:
    """Prepare hand-authored beat positions and the illustrative penalty curve."""
    if times.ndim != 1 or flux.ndim != 1 or len(times) != len(flux) or len(times) < MIN_DEMO_TIME_SAMPLES:
        raise ValueError("times and flux must be aligned 1D arrays with at least two samples")
    if np.any(np.diff(times) <= 0):
        raise ValueError("times must be strictly increasing")
    beat_times = np.asarray(beats, dtype=float)
    if beat_times.ndim != 1 or np.any(~np.isfinite(beat_times)) or np.any(np.diff(beat_times) <= 0):
        raise ValueError("beat times must be finite and strictly increasing")
    if np.any((beat_times < times[0]) | (beat_times > times[-1])):
        raise ValueError("beat times must lie within the time axis")
    intervals = np.linspace(0.20, 1.05, DEMO_INTERVAL_COUNT)
    candidates = np.array([DEMO_OFFBEAT_SEC, DEMO_NEXT_BEAT_SEC])
    return BeatAlignmentDemo(times, flux, beat_times, np.interp(beat_times, times, flux),
                             intervals, _demo_penalty(intervals), _demo_penalty(candidates))


def prepare_timing_dashboard(
    audio: np.ndarray, audio_fs: int, onset: OnsetEnvelope, tempo: TempoResult, raw_autocorr: np.ndarray
) -> TimingDashboardView:
    """Prepare sample times, a nominal grid, and overlap-corrected lag data."""
    if audio.ndim != 1 or len(audio) == 0 or audio_fs <= 0:
        raise ValueError("audio must be nonempty and 1D, with a positive sample rate")
    if tempo.bpm <= 0 or tempo.beat_interval_frames <= 0:
        raise ValueError("tempo and beat interval must be positive")
    max_lag = min(len(raw_autocorr) - 1, int(tempo.beat_interval_frames * DASHBOARD_MAX_LAG_BEATS))
    lags, values = prepare_autocorrelation_plot(raw_autocorr, len(onset.values), max_lag)
    times = np.arange(len(audio)) / audio_fs
    grid = np.arange(0.0, min(DASHBOARD_DURATION_SEC, len(audio) / audio_fs), 60.0 / tempo.bpm)
    return TimingDashboardView(audio, times, onset, grid, lags, values, tempo.beat_interval_frames)


def plot_beat_alignment_overview(view: BeatAlignmentDemo) -> Figure:
    """Render the beat-alignment and timing-penalty illustration."""
    fig, (failure_ax, beats_ax, penalty_ax) = plt.subplots(3, 1, figsize=(10, 6.8), gridspec_kw={"height_ratios": [1, 1, 1]})

    _draw_beat_tracking_failure_modes(failure_ax, view.times, view.flux)

    _draw_aligned_beats(beats_ax, view)

    _draw_beat_interval_penalty(penalty_ax, view)

    fig.tight_layout()

    return fig


def plot_timing_dashboard(view: TimingDashboardView) -> Figure:
    """Render the interactive waveform, onset and autocorrelation diagnostics."""
    fig, (waveform_ax, autocorrelation_ax) = plt.subplots(
        2, 1, figsize=(10, 6.2), gridspec_kw={"height_ratios": [1, 1]}
    )
    _draw_waveform_and_beat_grid(waveform_ax, view)

    _draw_dashboard_autocorrelation(autocorrelation_ax, view)

    fig.tight_layout()
    return fig



# --- Helper Functions ---


def _draw_audio_tempo_waveform(waveform_ax: Axes, view: AudioTempoView) -> None:
    """Draw the waveform and optional audio-versus-grid beat comparisons."""
    waveform_ax.plot(view.audio_times, view.audio, color="#64748B", linewidth=0.6)
    waveform_ax.set(ylabel="Amplitude", title="Audio")
    waveform_ax.margins(x=0)
    waveform_ax.set_axisbelow(True)
    waveform_ax.grid(axis="both", linestyle="--", alpha=0.35)

    for index, comparison in enumerate(view.beat_comparisons):
        _draw_beat_grid_comparison(waveform_ax, comparison, label_above=index % 2 == 1)


def _draw_beat_grid_comparison(
    waveform_ax: Axes,
    comparison: BeatGridComparison,
    label_above: bool,
) -> None:
    """Mark one audio beat, its grid position, and their timing gap."""
    waveform_ax.axvline(
        comparison.audio_time,
        color="#C2410C",
        linewidth=2.0,
        linestyle="--",
        alpha=0.9,
    )
    waveform_ax.axvline(
        comparison.grid_time,
        color="#6B7280",
        linewidth=2.0,
        linestyle="--",
        alpha=0.9,
    )

    # Axis-fraction Y coordinates keep annotations stable for any audio amplitude.
    transform = waveform_ax.get_xaxis_transform()
    waveform_ax.annotate(
        "",
        xy=(comparison.audio_time, 0.65),
        xytext=(comparison.grid_time, 0.65),
        xycoords=transform,
        textcoords=transform,
        arrowprops={"arrowstyle": "<->", "color": "#252A31", "linewidth": 1.5},
    )

    gap_sec = comparison.grid_time - comparison.audio_time
    if np.isclose(gap_sec, 0.0):
        label = f"Beat {comparison.beat_number}: on grid"
    else:
        direction = "ahead of" if gap_sec > 0 else "behind"
        label = (
            f"Beat {comparison.beat_number}: {abs(gap_sec):.2f} s {direction}\n"
            "the reference grid"
        )
    waveform_ax.text(
        (comparison.audio_time + comparison.grid_time) / 2.0,
        0.82 if label_above else 0.18,
        label,
        transform=transform,
        ha="center",
        va="center",
        fontsize=10,
        fontweight="bold",
        bbox={
            "boxstyle": "round,pad=0.35",
            "facecolor": "white",
            "edgecolor": "#DDE1E6",
            "alpha": 0.92,
        },
        zorder=5,
    )


def _draw_audio_tempo_curve(tempo_ax: Axes, view: AudioTempoView) -> None:
    """Draw the primary tempo curve and its optional reference trajectory."""
    tempo_ax.plot(
        view.tempo.times,
        view.tempo.bpm,
        color="#C2410C",
        linewidth=2.5,
        label=view.tempo.label,
    )
    if view.reference_tempo is not None:
        tempo_ax.plot(
            view.reference_tempo.times,
            view.reference_tempo.bpm,
            color="#2F855A",
            linewidth=2.0,
            linestyle="--",
            label=view.reference_tempo.label,
        )

    tempo_ax.set(xlabel="Time (seconds)", ylabel="Tempo (BPM)", title="Tempo trajectory")
    tempo_ax.set_axisbelow(True)
    tempo_ax.grid(axis="both", linestyle="--", alpha=0.35)
    tempo_ax.legend(fontsize=9)



def _demo_penalty(intervals: np.ndarray) -> np.ndarray:
    return DEMO_PENALTY_WEIGHT * np.log2(intervals / DEMO_BEAT_INTERVAL_SEC) ** 2


def _delay(values: np.ndarray, lag: int) -> np.ndarray:
    """Delay an array by whole frames without changing its length."""
    if lag <= 0:
        return values.copy()
    if lag >= len(values):
        return np.zeros_like(values)
    return np.pad(values[:-lag], (lag, 0))


def _draw_spectrogram(ax: Axes, view: LogMagnitudeSpectrogram) -> None:
    """Draw a prepared log-magnitude spectrogram."""
    frequencies = view.frequencies_hz / 1000.0
    ax.imshow(
        view.values, origin="lower", aspect="auto",
        extent=(view.times[0], view.times[-1], frequencies[0], frequencies[-1]), cmap="magma",
    )


def _annotate_transient_spectrogram(spectrogram_ax: Axes) -> None:
    """Mark the synthetic kick, hi-hat attack, and decay on the spectrogram."""
    spectrogram_ax.set_ylabel("Frequency (kHz)", fontsize=9)
    spectrogram_ax.set_title("Log-Magnitude Spectrogram: Frequency Appearance & Decay", fontsize=10, fontweight="bold")
    spectrogram_ax.axvline(0.0, color="cyan", linestyle="--", alpha=0.7, label="Kick attack (t=0.0s)")
    spectrogram_ax.axvline(0.25, color="yellow", linestyle="--", alpha=0.7, label="Hi-hat attack (t=0.25s)")
    spectrogram_ax.annotate(
        "1 & 2: Hi-hat excites\nnew high frequencies",
        xy=(0.25, 6.0),
        xytext=(0.38, 8.5),
        arrowprops={"facecolor": "white", "shrink": 0.05, "width": 1.5, "headwidth": 6},
        color="white",
        fontsize=8.5,
        fontweight="bold",
        bbox={"boxstyle": "round,pad=0.3", "fc": "#222222", "ec": "white", "alpha": 0.9},
    )
    spectrogram_ax.annotate(
        "4: Decaying tail\n(energy dropping)",
        xy=(0.30, 4.5),
        xytext=(0.46, 3.5),
        arrowprops={"facecolor": "#ff7777", "shrink": 0.05, "width": 1.5, "headwidth": 6},
        color="#ffcccc",
        fontsize=8.5,
        bbox={"boxstyle": "round,pad=0.3", "fc": "#331111", "ec": "#ff7777", "alpha": 0.9},
    )
    spectrogram_ax.legend(loc="upper right", fontsize=8, framealpha=0.7)


def _draw_spectral_flux_comparison(flux_ax: Axes, times: np.ndarray, raw_delta: np.ndarray, rectified_flux: np.ndarray) -> None:
    """Contrast signed spectral differences with half-wave rectified flux."""
    flux_ax.plot(times, raw_delta, color="#888888", linestyle=":", label=r"Raw difference $\sum_k \Delta$ (includes negative decay)")
    flux_ax.fill_between(times, 0, rectified_flux, color="#00dd88", alpha=0.45, label=r"3 & 4: Rectified Flux $\sum_k \max(0, \Delta)$ (clamped to 0)")
    flux_ax.plot(times, rectified_flux, color="#00dd88", lw=2)
    flux_ax.axhline(0.0, color="#555555", lw=0.8, linestyle="-")
    flux_ax.set_ylabel("Spectral Flux", fontsize=9)
    flux_ax.set_xlabel("Time (seconds)", fontsize=9)
    flux_ax.set_xlim(times[0], times[-1])
    flux_ax.set_title("3 & 4: Sum Across Bins + Clamping Negative Decay to Zero", fontsize=10, fontweight="bold")
    flux_ax.legend(loc="upper right", fontsize=8, framealpha=0.8)


def _draw_beat_tracking_failure_modes(failure_ax: Axes, times: np.ndarray, flux: np.ndarray) -> None:
    """Illustrate rigid-grid drift and a misleading syncopated onset."""
    failure_ax.plot(times, flux, color="#2d3436", lw=1.5, label="Onset Envelope $O[t]$")
    for index, grid_time in enumerate([0.20 + beat_index * 0.50 for beat_index in range(5)]):
        failure_ax.axvline(grid_time, color="#d63031", linestyle="--", lw=1.6, label="Rigid Grid ($t_0 + m\\tau_0$)" if index == 0 else "")

    failure_ax.annotate("Rigid grid drifts\ninto silence", xy=(1.70, 0.1), xytext=(1.50, 0.65), arrowprops={"arrowstyle": "->", "color": "#d63031", "lw": 1.4}, fontsize=8, color="#d63031", fontweight="bold")
    failure_ax.annotate("Greedy picker lured by\nloud offbeat fill", xy=(0.96, 0.92), xytext=(0.80, 1.25), arrowprops={"arrowstyle": "->", "color": "#e17055", "lw": 1.4}, fontsize=8, color="#d63031", fontweight="bold")
    failure_ax.set(title="1. Failure Modes: Rigid Grid Drifts; Greedy Picking Gets Trapped by Offbeat", ylabel="Onset Strength", ylim=(-0.05, 1.55), xlim=(0, 2.5))
    failure_ax.legend(loc="upper right", fontsize=8, framealpha=0.8)
    failure_ax.grid(True, linestyle=":", alpha=0.4)


def _draw_aligned_beats(beats_ax: Axes, view: BeatAlignmentDemo) -> None:
    """Overlay illustrative aligned beats and their inter-beat intervals."""
    beats = view.beats
    beats_ax.plot(view.times, view.flux, color="#2d3436", lw=1.5, label="Onset Envelope $O[t]$")
    for index, (beat, value) in enumerate(zip(beats, view.beat_values, strict=True)):
        beats_ax.plot([beat, beat], [0, value], color="#0984e3", lw=2.2)
        beats_ax.plot(beat, value, "o", color="#0984e3", markersize=7, label="Illustrative beat track" if index == 0 else "")

    for index in range(len(beats) - 1):
        first_beat, second_beat = beats[index], beats[index + 1]
        beats_ax.annotate("", xy=(second_beat, 1.15), xytext=(first_beat, 1.15), arrowprops={"arrowstyle": "<->", "color": "#6c5ce7", "lw": 1.5})
        beats_ax.text((first_beat + second_beat) / 2, 1.22, f"$\\tau={second_beat - first_beat:.2f}s$", ha="center", fontsize=7.5, color="#6c5ce7", fontweight="bold")

    beats_ax.set(title=r"2. Illustrative Alignment: Local Reward $O[t]$ vs. Elastic Penalty", xlabel="Time (seconds)", ylabel="Onset Strength", ylim=(-0.05, 1.55), xlim=(0, 2.5))
    beats_ax.legend(loc="upper right", fontsize=8, framealpha=0.8)
    beats_ax.grid(True, linestyle=":", alpha=0.4)


def _draw_beat_interval_penalty(penalty_ax: Axes, view: BeatAlignmentDemo) -> None:
    """Show the prepared log-quadratic timing penalty."""
    beat_interval = DEMO_BEAT_INTERVAL_SEC
    intervals, penalty = view.intervals, view.penalties
    offbeat_penalty, beat_penalty = view.candidate_penalties

    penalty_ax.plot(intervals, penalty, color="#d63031", lw=2.0, label=r"Spring Penalty $\alpha (\log_2 \tau / \tau_0)^2$")
    penalty_ax.fill_between(intervals, 0, penalty, color="#d63031", alpha=0.08)
    penalty_ax.plot(0.26, offbeat_penalty, "s", color="#e17055", markersize=8, label=f"Offbeat Candidate ($\\tau=0.26s$): Penalty = {offbeat_penalty:.2f} (Rejected)")
    penalty_ax.plot(0.53, beat_penalty, "o", color="#00b894", markersize=8, label=f"True Next Beat ($\\tau=0.53s$): Penalty = {beat_penalty:.3f} (Accepted)")
    penalty_ax.axvline(beat_interval, color="#0984e3", linestyle="--", lw=1.2, label=r"Prior Beat Interval $\tau_0 = 0.50s$")
    penalty_ax.set(title=r"3. The Penalty Wall: Why DP Rejects the Syncopated Offbeat", xlabel=r"Candidate Lag Offset $\tau$ from Previous Beat (seconds)", ylabel="Spring Penalty Cost", xlim=(0.20, 1.05), ylim=(-0.1, 2.5))
    penalty_ax.legend(loc="upper right", fontsize=8, framealpha=0.8)
    penalty_ax.grid(True, linestyle=":", alpha=0.4)


def _draw_waveform_and_beat_grid(waveform_ax: Axes, view: TimingDashboardView) -> None:
    """Overlay the onset envelope and a tempo-spaced grid on the waveform."""
    waveform_ax.plot(view.audio_times, view.audio, color="#b2bec3", alpha=0.6, lw=0.8, label="Waveform $x(t)$")
    flux_ax = waveform_ax.twinx()
    flux_ax.plot(view.onset.times, view.onset.values, color="#e17055", lw=1.6, label="Spectral Flux $SF[n]$")
    flux_ax.set_ylabel("Onset Flux", color="#d63031")
    flux_ax.tick_params(axis="y", labelcolor="#d63031")

    for index, grid_time in enumerate(view.grid_times):
        waveform_ax.axvline(
            grid_time, color="#0984e3", linestyle="--", alpha=0.5, lw=1.2,
            label="Grid (BPM Interval)" if index == 0 else "",
        )
    waveform_ax.set(
        title="1. Waveform, Half-Wave Rectified Spectral Flux Transients & Estimated Beat Grid",
        xlabel="Time (seconds)", ylabel="Audio Amplitude", xlim=(0, 4.0), ylim=(-1.05, 1.05),
    )
    waveform_ax.legend(loc="upper right", fontsize=8, framealpha=0.8)
    waveform_ax.grid(True, linestyle=":", alpha=0.3)


def _draw_dashboard_autocorrelation(autocorrelation_ax: Axes, view: TimingDashboardView) -> None:
    """Draw normalized autocorrelation and mark beat and bar harmonics."""
    beat_lag_frames = view.beat_lag
    lags, unbiased_autocorr = view.lags, view.autocorrelation
    max_display_lag = lags[-1]
    autocorrelation_ax.plot(lags[1:], unbiased_autocorr[1:], color="#2d3436", lw=1.5, label="Unbiased Autocorr $R_{norm}(\\tau)$")

    harmonics = [
        (beat_lag_frames, r"$1\times \tau_0$ (Beat)", "#00b894", "-"),
        (2 * beat_lag_frames, r"$2\times \tau_0$", "#74b9ff", ":"),
        (3 * beat_lag_frames, r"$3\times \tau_0$ (3/4 Bar)", "#e17055", "--"),
        (4 * beat_lag_frames, r"$4\times \tau_0$ (4/4 Bar)", "#6c5ce7", "-."),
    ]
    for harmonic_lag, label, color, line_style in harmonics:
        if harmonic_lag < len(unbiased_autocorr):
            autocorrelation_ax.axvline(harmonic_lag, color=color, linestyle=line_style, lw=1.5, label=label)
            autocorrelation_ax.plot(harmonic_lag, unbiased_autocorr[harmonic_lag], "o", color=color, markersize=6)

    autocorrelation_ax.set(
        title=r"2. Autocorrelation Lag Spectrum: Metric Harmonics ($\tau_0, 2\tau_0, 3\tau_0, 4\tau_0$)",
        xlabel="Lag (analysis frames)", ylabel="Normalized Correlation", xlim=(0, max_display_lag),
    )
    autocorrelation_ax.legend(loc="upper right", fontsize=8, framealpha=0.8)
    autocorrelation_ax.grid(True, linestyle=":", alpha=0.3)
