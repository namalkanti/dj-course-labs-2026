"""Matplotlib figures and data preparation for the timing lab."""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from dj_dsp.timing_data import OnsetEnvelope, TempoResult

SPECTROGRAM_DIMENSIONS = 2
SPECTROGRAM_MAX_FREQUENCY_HZ = 12000.0
AUTOCORRELATION_DEMO_DURATION_SEC = 2.0
AUTOCORRELATION_DEMO_MAX_LAG_SEC = 1.6
AUTOCORRELATION_DEMO_MIN_PEAK_LAG = 10
MISALIGNED_BEAT_LAG_FRACTION = 0.4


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
    log_magnitude: np.ndarray, fs: int, n_fft: int, hop_length: int, rectified_flux: np.ndarray
) -> Figure:
    """Render the annotated spectrogram and spectral flux illustration.

    The caller owns the returned figure and must close it after use.
    """
    raw_delta = np.concatenate([[0.0], np.diff(log_magnitude, axis=0).sum(axis=1)])
    fig, (spectrogram_ax, flux_ax) = plt.subplots(2, 1, figsize=(10, 5.0), sharex=True, gridspec_kw={"height_ratios": [1.4, 1]})

    times = _draw_spectrogram(spectrogram_ax, log_magnitude, fs, n_fft, hop_length)
    _annotate_transient_spectrogram(spectrogram_ax)

    _draw_spectral_flux_comparison(flux_ax, times, raw_delta, rectified_flux)

    fig.tight_layout()

    return fig


def plot_stft_tradeoff(
    log_magnitude: np.ndarray, fs: int, n_fft: int, hop_length: int, flux: np.ndarray
) -> Figure:
    """Render the interactive window and hop length comparison."""
    fig, (spectrogram_ax, flux_ax) = plt.subplots(1, 2, figsize=(11, 3.6))
    times = _draw_spectrogram(spectrogram_ax, log_magnitude, fs, n_fft, hop_length)
    spectrogram_ax.set_title(f"Spectrogram (N={n_fft})", fontsize=10, fontweight="bold")
    spectrogram_ax.set_ylabel("Frequency (kHz)", fontsize=9)
    spectrogram_ax.set_xlabel("Time (s)", fontsize=9)

    flux_ax.plot(times, flux, color="#00dd88", lw=2)
    flux_ax.fill_between(times, 0, flux, color="#00dd88", alpha=0.35)
    flux_ax.set_title(f"1D Onset Envelope (H={hop_length})", fontsize=10, fontweight="bold")
    flux_ax.set_xlabel("Time (s)", fontsize=9)
    flux_ax.set_ylabel("Flux Strength", fontsize=9)
    flux_ax.grid(True, linestyle=":", alpha=0.5)

    fig.tight_layout()

    return fig


def plot_autocorrelation_overview(
    flux: np.ndarray, autocorr: np.ndarray, fs: int, hop_length: int, bpm: float
) -> Figure:
    """Render shifted onset envelopes and their autocorrelation."""
    beat_seconds = 60.0 / bpm
    num_crop_frames = int(AUTOCORRELATION_DEMO_DURATION_SEC * fs / hop_length)
    crop_times, crop_flux = (np.arange(num_crop_frames) * hop_length) / fs, flux[:num_crop_frames]
    normalization = np.max(crop_flux) if np.max(crop_flux) > 0 else 1.0
    beat_lag = int(np.round(beat_seconds * fs / hop_length))
    misaligned_lag = int(beat_lag * MISALIGNED_BEAT_LAG_FRACTION)
    misaligned_flux = np.pad(crop_flux[:-misaligned_lag], (misaligned_lag, 0)) if misaligned_lag < len(crop_flux) else np.zeros_like(crop_flux)
    aligned_flux = np.pad(crop_flux[:-beat_lag], (beat_lag, 0)) if beat_lag < len(crop_flux) else np.zeros_like(crop_flux)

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

    max_lag = int(AUTOCORRELATION_DEMO_MAX_LAG_SEC * fs / hop_length)
    lag_times = (np.arange(max_lag) * hop_length) / fs
    normalized_autocorr = autocorr[:max_lag] / np.max(autocorr[AUTOCORRELATION_DEMO_MIN_PEAK_LAG:max_lag])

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


def plot_beat_alignment_overview(
    times: np.ndarray, flux: np.ndarray, beats: list[float], fs: int
) -> Figure:
    """Render the beat-alignment and timing-penalty illustration."""
    fig, (failure_ax, beats_ax, penalty_ax) = plt.subplots(3, 1, figsize=(10, 6.8), gridspec_kw={"height_ratios": [1, 1, 1]})

    _draw_beat_tracking_failure_modes(failure_ax, times, flux)

    _draw_aligned_beats(beats_ax, times, flux, beats, fs)

    _draw_beat_interval_penalty(penalty_ax)

    fig.tight_layout()

    return fig


def plot_timing_dashboard(
    audio: np.ndarray, audio_fs: int, onset: OnsetEnvelope, tempo: TempoResult, raw_autocorr: np.ndarray
) -> Figure:
    """Render the interactive waveform, onset and autocorrelation diagnostics."""
    fig, (waveform_ax, autocorrelation_ax) = plt.subplots(
        2, 1, figsize=(10, 6.2), gridspec_kw={"height_ratios": [1, 1]}
    )
    _draw_waveform_and_beat_grid(waveform_ax, audio, audio_fs, onset, tempo)

    _draw_dashboard_autocorrelation(autocorrelation_ax, onset, tempo, raw_autocorr)

    fig.tight_layout()
    return fig



# --- Helper Functions ---


def _draw_spectrogram(
    ax: Axes, log_magnitude: np.ndarray, fs: int, n_fft: int, hop_length: int
) -> np.ndarray:
    """Draw the cropped log spectrogram and return its frame times in seconds."""
    times, frequencies, image = prepare_spectrogram_plot(
        log_magnitude, fs, n_fft, hop_length, max_frequency_hz=SPECTROGRAM_MAX_FREQUENCY_HZ
    )
    all_frequencies = np.fft.rfftfreq(n_fft, d=1.0 / fs)
    upper_bin = int(np.searchsorted(all_frequencies, SPECTROGRAM_MAX_FREQUENCY_HZ))
    if upper_bin < len(all_frequencies):
        image = image[:upper_bin]
        upper_frequency = all_frequencies[upper_bin] / 1000.0
    else:
        upper_frequency = frequencies[-1]
    ax.imshow(image, origin="lower", aspect="auto",
              extent=(times[0], times[-1], frequencies[0], upper_frequency), cmap="magma")
    return times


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


def _draw_aligned_beats(beats_ax: Axes, times: np.ndarray, flux: np.ndarray, beats: list[float], fs: int) -> None:
    """Overlay illustrative aligned beats and their inter-beat intervals."""
    beats_ax.plot(times, flux, color="#2d3436", lw=1.5, label="Onset Envelope $O[t]$")
    for index, beat in enumerate(beats):
        value = flux[int(beat * fs)]
        beats_ax.plot([beat, beat], [0, value], color="#0984e3", lw=2.2)
        beats_ax.plot(beat, value, "o", color="#0984e3", markersize=7, label="DP Beat Track" if index == 0 else "")

    for index in range(len(beats) - 1):
        first_beat, second_beat = beats[index], beats[index + 1]
        beats_ax.annotate("", xy=(second_beat, 1.15), xytext=(first_beat, 1.15), arrowprops={"arrowstyle": "<->", "color": "#6c5ce7", "lw": 1.5})
        beats_ax.text((first_beat + second_beat) / 2, 1.22, f"$\\tau={second_beat - first_beat:.2f}s$", ha="center", fontsize=7.5, color="#6c5ce7", fontweight="bold")

    beats_ax.set(title=r"2. Ellis DP Solution: Balances Local Reward $O[t]$ vs. Elastic Penalty", xlabel="Time (seconds)", ylabel="Onset Strength", ylim=(-0.05, 1.55), xlim=(0, 2.5))
    beats_ax.legend(loc="upper right", fontsize=8, framealpha=0.8)
    beats_ax.grid(True, linestyle=":", alpha=0.4)


def _draw_beat_interval_penalty(penalty_ax: Axes) -> None:
    """Show the log-quadratic timing penalty for beat and offbeat candidates."""
    beat_interval = 0.50
    intervals = np.linspace(0.20, 1.05, 250)
    penalty = 2.0 * (np.log2(intervals / beat_interval)) ** 2
    offbeat_penalty = 2.0 * (np.log2(0.26 / beat_interval)) ** 2
    beat_penalty = 2.0 * (np.log2(0.53 / beat_interval)) ** 2

    penalty_ax.plot(intervals, penalty, color="#d63031", lw=2.0, label=r"Spring Penalty $\alpha (\log_2 \tau / \tau_0)^2$")
    penalty_ax.fill_between(intervals, 0, penalty, color="#d63031", alpha=0.08)
    penalty_ax.plot(0.26, offbeat_penalty, "s", color="#e17055", markersize=8, label=f"Offbeat Candidate ($\\tau=0.26s$): Penalty = {offbeat_penalty:.2f} (Rejected)")
    penalty_ax.plot(0.53, beat_penalty, "o", color="#00b894", markersize=8, label=f"True Next Beat ($\\tau=0.53s$): Penalty = {beat_penalty:.3f} (Accepted)")
    penalty_ax.axvline(beat_interval, color="#0984e3", linestyle="--", lw=1.2, label=r"Prior Beat Interval $\tau_0 = 0.50s$")
    penalty_ax.set(title=r"3. The Penalty Wall: Why DP Rejects the Syncopated Offbeat", xlabel=r"Candidate Lag Offset $\tau$ from Previous Beat (seconds)", ylabel="Spring Penalty Cost", xlim=(0.20, 1.05), ylim=(-0.1, 2.5))
    penalty_ax.legend(loc="upper right", fontsize=8, framealpha=0.8)
    penalty_ax.grid(True, linestyle=":", alpha=0.4)


def _draw_waveform_and_beat_grid(waveform_ax: Axes, audio: np.ndarray, audio_fs: int, onset: OnsetEnvelope, tempo: TempoResult) -> None:
    """Overlay the onset envelope and a tempo-spaced grid on the waveform."""
    audio_times = np.linspace(0, len(audio) / audio_fs, len(audio))
    waveform_ax.plot(audio_times, audio, color="#b2bec3", alpha=0.6, lw=0.8, label="Waveform $x(t)$")
    flux_ax = waveform_ax.twinx()
    flux_ax.plot(onset.times, onset.values, color="#e17055", lw=1.6, label="Spectral Flux $SF[n]$")
    flux_ax.set_ylabel("Onset Flux", color="#d63031")
    flux_ax.tick_params(axis="y", labelcolor="#d63031")

    beat_interval_sec = 60.0 / max(1.0, tempo.bpm)
    for index, grid_time in enumerate(np.arange(0.0, min(4.0, audio_times[-1]), beat_interval_sec)):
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


def _draw_dashboard_autocorrelation(autocorrelation_ax: Axes, onset: OnsetEnvelope, tempo: TempoResult, raw_autocorr: np.ndarray) -> None:
    """Draw normalized autocorrelation and mark beat and bar harmonics."""
    beat_lag_frames = tempo.beat_interval_frames
    max_display_lag = min(len(raw_autocorr) - 1, int(beat_lag_frames * 5.2))
    lags, unbiased_autocorr = prepare_autocorrelation_plot(
        raw_autocorr, len(onset.values), max_display_lag
    )
    autocorrelation_ax.plot(lags[1:max_display_lag], unbiased_autocorr[1:max_display_lag], color="#2d3436", lw=1.5, label="Unbiased Autocorr $R_{norm}(\\tau)$")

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
