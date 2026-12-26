# pyright: reportInvalidTypeForm=false

import marimo

__generated_with = "0.25.1"
app = marimo.App(width="medium")


@app.cell(hide_code=True)
def init_marimo():
    from pathlib import Path

    import marimo as mo
    import numpy as np

    from dj_dsp.timing_data import (
        MeterResult,
        OnsetEnvelope,
        TemporalBeatAlignment,
        TempoResult,
    )
    from dj_dsp.utils import (
        BAR_BEATS_FOUR_FOUR,
        BAR_BEATS_THREE_FOUR,
        DEFAULT_LAG_TOLERANCE_FRACTION,
        DEFAULT_SMOOTHING_SIGMA_FRAMES,
        NUMERICAL_EPSILON,
        bpm_range_to_lag_bounds,
        classify_meter_from_autocorr,
        frames_to_times,
        lag_frames_to_bpm,
        log_compression,
    )

    theory_dir = Path(__file__).resolve().parent / "theory"
    DEFAULT_N_FFT = 2048
    DEFAULT_HOP_LENGTH = 512
    DEFAULT_MIN_BPM = 60.0
    DEFAULT_MAX_BPM = 200.0
    DEFAULT_PRIOR_BPM = 120.0
    DEFAULT_PRIOR_STD_OCTAVES = 1.0
    LOG_COMPRESSION_FACTOR = 100.0
    return (
        BAR_BEATS_FOUR_FOUR,
        BAR_BEATS_THREE_FOUR,
        DEFAULT_HOP_LENGTH,
        DEFAULT_LAG_TOLERANCE_FRACTION,
        DEFAULT_MAX_BPM,
        DEFAULT_MIN_BPM,
        DEFAULT_N_FFT,
        DEFAULT_PRIOR_BPM,
        DEFAULT_PRIOR_STD_OCTAVES,
        DEFAULT_SMOOTHING_SIGMA_FRAMES,
        LOG_COMPRESSION_FACTOR,
        MeterResult,
        NUMERICAL_EPSILON,
        OnsetEnvelope,
        TempoResult,
        TemporalBeatAlignment,
        bpm_range_to_lag_bounds,
        classify_meter_from_autocorr,
        frames_to_times,
        lag_frames_to_bpm,
        log_compression,
        mo,
        np,
        theory_dir,
    )


@app.cell(hide_code=True)
def render_header(mo, theory_dir):
    mo.md((theory_dir / "header.md").read_text(encoding="utf-8"))
    return


@app.cell(hide_code=True)
def render_constants_reference(
    BAR_BEATS_FOUR_FOUR,
    BAR_BEATS_THREE_FOUR,
    DEFAULT_HOP_LENGTH,
    DEFAULT_LAG_TOLERANCE_FRACTION,
    DEFAULT_MAX_BPM,
    DEFAULT_MIN_BPM,
    DEFAULT_N_FFT,
    DEFAULT_PRIOR_BPM,
    DEFAULT_PRIOR_STD_OCTAVES,
    DEFAULT_SMOOTHING_SIGMA_FRAMES,
    LOG_COMPRESSION_FACTOR,
    NUMERICAL_EPSILON,
    mo,
):
    mo.md(rf"""
    ### Named Constants & Physical Parameters

    In digital audio signal processing, algorithms are highly sensitive to windowing and temporal resolution trade-offs. The parameters hoisted at the top of this module reflect specific physical and perceptual choices:

    | Constant | Value | Physical & DSP Significance |
    | :--- | :--- | :--- |
    | `DEFAULT_N_FFT` | `{DEFAULT_N_FFT}` | Window length in audio samples ($\approx 46.4\text{{ ms}}$ at $44.1\text{{ kHz}}$). Yields a frequency bin resolution of $\Delta f = \frac{{f_s}}{{N}} \approx 21.5\text{{ Hz}}$, resolving bass harmonics. |
    | `DEFAULT_HOP_LENGTH` | `{DEFAULT_HOP_LENGTH}` | Frame step ($\approx 11.6\text{{ ms}}$ at $44.1\text{{ kHz}}$), yielding an envelope frame rate of $f_{{\text{{env}}}} = \frac{{f_s}}{{H}} \approx 86.13\text{{ fps}}$. Sufficiently fast to resolve $1/16\text{{th}}$-note transients. |
    | `LOG_COMPRESSION_FACTOR` | `{LOG_COMPRESSION_FACTOR}` | Multiplier $\gamma$ in $\log(1 + \gamma \cdot \|X\|)$. Compresses linear acoustic power so high-energy bass kicks do not drown out midrange snares and high-frequency cymbal attacks. |
    | `DEFAULT_MIN_BPM` | `{DEFAULT_MIN_BPM}` | Minimum plausible musical tempo ($1.0\text{{ Hz}}$ or $86.13\text{{ frames}}$ period). Bounds the autocorrelation search to prevent low-frequency drift artifacts. |
    | `DEFAULT_MAX_BPM` | `{DEFAULT_MAX_BPM}` | Maximum plausible musical tempo ($3.33\text{{ Hz}}$ or $25.84\text{{ frames}}$ period). Avoids capturing fast instrument vibratos or sub-beat rolls. |
    | `DEFAULT_PRIOR_BPM` | `{DEFAULT_PRIOR_BPM}` | Perceptual resonance center $B_0$ (human motor preference for foot tapping). Breaks octave ambiguities (halftime vs doubletime). |
    | `DEFAULT_PRIOR_STD_OCTAVES` | `{DEFAULT_PRIOR_STD_OCTAVES}` | Standard deviation $\sigma$ of the log-normal tempo prior. One octave width smoothly penalizes $<60\text{{ BPM}}$ and $>240\text{{ BPM}}$. |
    | `BAR_BEATS_THREE_FOUR` | `{BAR_BEATS_THREE_FOUR}` | Number of quarter notes per measure in triple meter ($3/4$ waltz downbeat lag at $3\tau_0$). |
    | `BAR_BEATS_FOUR_FOUR` | `{BAR_BEATS_FOUR_FOUR}` | Number of quarter notes per measure in standard dance music ($4/4$ downbeat lag at $4\tau_0$). |
    | `DEFAULT_LAG_TOLERANCE_FRACTION`| `{DEFAULT_LAG_TOLERANCE_FRACTION}`| Search window fraction ($\pm {DEFAULT_LAG_TOLERANCE_FRACTION} \cdot \tau_0$) around nominal bar lags to account for fractional frame rounding and swing. |
    | `DEFAULT_SMOOTHING_SIGMA_FRAMES` | `{DEFAULT_SMOOTHING_SIGMA_FRAMES}` | Standard deviation of 1D Gaussian kernel applied across autocorrelation lags, smoothing discrete frame quantization across peaks. |
    | `NUMERICAL_EPSILON` | `{NUMERICAL_EPSILON}` | Guard constant preventing division-by-zero errors in energy ratios and normalization denominators. |
    """)
    return


@app.cell(hide_code=True)
def render_part1_heading(mo, theory_dir):
    mo.md((theory_dir / "part1_heading.md").read_text(encoding="utf-8"))
    return


@app.cell(hide_code=True)
def render_part1_overview(mo, theory_dir):
    mo.md((theory_dir / "part1_overview.md").read_text(encoding="utf-8"))
    return


@app.cell(hide_code=True)
def render_part1_overview_figure(
    compute_halfwave_rectified_flux,
    compute_magnitude_spectrogram,
    mo,
    np,
    pad_signal_centered,
    segment_stft_windows,
):
    import io as _io
    import matplotlib.pyplot as _plt

    from dj_dsp.synth import _synth_hihat, _synth_kick_drum

    _fs = 44100
    _n_fft = 2048
    _hop = 512
    _dur = 0.8
    _tot = int(_dur * _fs)
    _sig = np.zeros(_tot, dtype=np.float32)

    _k = _synth_kick_drum(_fs)
    _h = _synth_hihat(_fs)
    _sig[: min(len(_k), _tot)] += _k[: min(len(_k), _tot)] * 0.9

    _h_start = int(0.25 * _fs)
    _h_end = min(_h_start + len(_h), _tot)
    _sig[_h_start:_h_end] += _h[: _h_end - _h_start] * 0.7

    _padded = pad_signal_centered(_sig, n_fft=_n_fft)
    _windows = segment_stft_windows(_padded, frame_length=_n_fft, hop_length=_hop)
    _mag = compute_magnitude_spectrogram(_windows, n_fft=_n_fft)
    _log = np.log1p(100.0 * _mag)

    _n_frames = _mag.shape[0]
    _times = (np.arange(_n_frames) * _hop) / _fs
    _bins = np.fft.rfftfreq(_n_fft, 1.0 / _fs)
    _max_k = int(np.searchsorted(_bins, 12000.0))

    _diff = np.diff(_log, axis=0)
    _raw_delta = np.concatenate([[0.0], np.sum(_diff, axis=1)])
    _rect_flux = compute_halfwave_rectified_flux(_mag)

    _fig, (_ax_s, _ax_f) = _plt.subplots(2, 1, figsize=(10, 5.0), sharex=True, gridspec_kw={"height_ratios": [1.4, 1]})

    _ax_s.imshow(
        _log[:, :_max_k].T,
        origin="lower",
        aspect="auto",
        extent=[_times[0], _times[-1], _bins[0] / 1000.0, _bins[_max_k] / 1000.0],
        cmap="magma",
    )
    _ax_s.set_ylabel("Frequency (kHz)", fontsize=9)
    _ax_s.set_title("Log-Magnitude Spectrogram: Frequency Appearance & Decay", fontsize=10, fontweight="bold")
    _ax_s.axvline(0.0, color="cyan", linestyle="--", alpha=0.7, label="Kick attack (t=0.0s)")
    _ax_s.axvline(0.25, color="yellow", linestyle="--", alpha=0.7, label="Hi-hat attack (t=0.25s)")
    _ax_s.annotate(
        "1 & 2: Hi-hat excites\nnew high frequencies",
        xy=(0.25, 6.0),
        xytext=(0.38, 8.5),
        arrowprops={"facecolor": "white", "shrink": 0.05, "width": 1.5, "headwidth": 6},
        color="white",
        fontsize=8.5,
        fontweight="bold",
        bbox={"boxstyle": "round,pad=0.3", "fc": "#222222", "ec": "white", "alpha": 0.9},
    )
    _ax_s.annotate(
        "4: Decaying tail\n(energy dropping)",
        xy=(0.30, 4.5),
        xytext=(0.46, 3.5),
        arrowprops={"facecolor": "#ff7777", "shrink": 0.05, "width": 1.5, "headwidth": 6},
        color="#ffcccc",
        fontsize=8.5,
        bbox={"boxstyle": "round,pad=0.3", "fc": "#331111", "ec": "#ff7777", "alpha": 0.9},
    )
    _ax_s.legend(loc="upper right", fontsize=8, framealpha=0.7)

    _ax_f.plot(_times, _raw_delta, color="#888888", linestyle=":", label=r"Raw difference $\sum_k \Delta$ (includes negative decay)")
    _ax_f.fill_between(_times, 0, _rect_flux, color="#00dd88", alpha=0.45, label=r"3 & 4: Rectified Flux $\sum_k \max(0, \Delta)$ (clamped to 0)")
    _ax_f.plot(_times, _rect_flux, color="#00dd88", lw=2)
    _ax_f.axhline(0.0, color="#555555", lw=0.8, linestyle="-")
    _ax_f.set_ylabel("Spectral Flux", fontsize=9)
    _ax_f.set_xlabel("Time (seconds)", fontsize=9)
    _ax_f.set_xlim(_times[0], _times[-1])
    _ax_f.set_title("3 & 4: Sum Across Bins + Clamping Negative Decay to Zero", fontsize=10, fontweight="bold")
    _ax_f.legend(loc="upper right", fontsize=8, framealpha=0.8)

    _fig.tight_layout()
    _buf = _io.BytesIO()
    _fig.savefig(_buf, format="png", dpi=160, bbox_inches="tight")
    _plt.close(_fig)
    _buf.seek(0)

    mo.image(_buf.read(), rounded=True)
    return


@app.cell(hide_code=True)
def render_part1_theory(mo, theory_dir):
    mo.md((theory_dir / "part1_theory.md").read_text(encoding="utf-8"))
    return


@app.cell
def _(
    DEFAULT_HOP_LENGTH,
    DEFAULT_N_FFT,
    OnsetEnvelope,
    compute_halfwave_rectified_flux,
    compute_magnitude_spectrogram,
    frames_to_times,
    np,
    pad_signal_centered,
    segment_stft_windows,
):
    def compute_onset_envelope(
        audio: np.ndarray,
        fs: int,
        hop_length: int = DEFAULT_HOP_LENGTH,
    ) -> OnsetEnvelope:
        """Compute 1D onset strength envelope from scratch via STFT spectral flux."""
        padded = pad_signal_centered(audio, n_fft=DEFAULT_N_FFT)
        frames = segment_stft_windows(
            padded, frame_length=DEFAULT_N_FFT, hop_length=hop_length
        )
        mag_spec = compute_magnitude_spectrogram(frames, n_fft=DEFAULT_N_FFT)
        flux = compute_halfwave_rectified_flux(mag_spec)
        times = frames_to_times(len(flux), hop_length=hop_length, fs=fs)

        return OnsetEnvelope(
            values=flux.astype(np.float64),
            times=times.astype(np.float64),
            fs=fs,
            hop_length=hop_length,
        )

    return (compute_onset_envelope,)


@app.cell(hide_code=True)
def render_part1_lessons(mo, theory_dir):
    mo.md((theory_dir / "part1_lessons.md").read_text(encoding="utf-8"))
    return


@app.cell(hide_code=True)
def render_part1_trade_offs(mo, theory_dir):
    mo.md((theory_dir / "part1_trade_offs.md").read_text(encoding="utf-8"))
    return


@app.cell
def part1_tradeoff_controls(mo):
    n_fft_selector = mo.ui.dropdown(
        options={
            "512 (11.6 ms - High time res)": 512,
            "1024 (23.2 ms)": 1024,
            "2048 (46.4 ms - Default)": 2048,
            "4096 (92.8 ms - High freq res)": 4096,
        },
        value="2048 (46.4 ms - Default)",
        label="STFT Window Length N:",
    )
    hop_length_slider = mo.ui.slider(
        start=128,
        stop=1024,
        step=128,
        value=512,
        label="Hop Length H (samples):",
        show_value=True,
    )
    mo.hstack([n_fft_selector, hop_length_slider], justify="start", gap=2)
    return hop_length_slider, n_fft_selector


@app.cell(hide_code=True)
def render_part1_tradeoff_interactive(
    compute_halfwave_rectified_flux,
    compute_magnitude_spectrogram,
    hop_length_slider,
    mo,
    n_fft_selector,
    np,
    pad_signal_centered,
    segment_stft_windows,
):
    import io as _io
    import matplotlib.pyplot as _plt

    from dj_dsp.synth import _synth_hihat, _synth_kick_drum

    _fs = 44100
    _N = int(n_fft_selector.value)
    _H = int(hop_length_slider.value)

    _dt_ms = (_N / _fs) * 1000.0
    _df_hz = _fs / _N
    _step_ms = (_H / _fs) * 1000.0
    _fps = _fs / _H

    _tot = int(0.8 * _fs)
    _sig = np.zeros(_tot, dtype=np.float32)
    _k = _synth_kick_drum(_fs)
    _h = _synth_hihat(_fs)
    _sig[: min(len(_k), _tot)] += _k[: min(len(_k), _tot)] * 0.9
    _hs = int(0.25 * _fs)
    _he = min(_hs + len(_h), _tot)
    _sig[_hs:_he] += _h[: _he - _hs] * 0.7

    _padded = pad_signal_centered(_sig, n_fft=_N)
    _win = segment_stft_windows(_padded, frame_length=_N, hop_length=_H)
    _mag = compute_magnitude_spectrogram(_win, n_fft=_N)
    _log = np.log1p(100.0 * _mag)
    _flux = compute_halfwave_rectified_flux(_mag)

    _times = (np.arange(_mag.shape[0]) * _H) / _fs
    _bins = np.fft.rfftfreq(_N, 1.0 / _fs)
    _max_k = int(np.searchsorted(_bins, 12000.0))

    _card = mo.md(f"""
    **Current Physical Resolution:**
    - Window Duration $\\Delta t$: `{_dt_ms:.1f} ms` | Bin Width $\\Delta f$: `{_df_hz:.1f} Hz`
    - Frame Step: `{_step_ms:.1f} ms` | Envelope Frame Rate: `{_fps:.1f} fps`
    """)

    _fig, (_ax_s, _ax_f) = _plt.subplots(1, 2, figsize=(11, 3.6))
    _ax_s.imshow(
        _log[:, :_max_k].T,
        origin="lower",
        aspect="auto",
        extent=[_times[0], _times[-1], _bins[0] / 1000.0, _bins[_max_k] / 1000.0],
        cmap="magma",
    )
    _ax_s.set_title(f"Spectrogram (N={_N})", fontsize=10, fontweight="bold")
    _ax_s.set_ylabel("Frequency (kHz)", fontsize=9)
    _ax_s.set_xlabel("Time (s)", fontsize=9)

    _ax_f.plot(_times, _flux, color="#00dd88", lw=2)
    _ax_f.fill_between(_times, 0, _flux, color="#00dd88", alpha=0.35)
    _ax_f.set_title(f"1D Onset Envelope (H={_H})", fontsize=10, fontweight="bold")
    _ax_f.set_xlabel("Time (s)", fontsize=9)
    _ax_f.set_ylabel("Flux Strength", fontsize=9)
    _ax_f.grid(True, linestyle=":", alpha=0.5)

    _fig.tight_layout()
    _buf = _io.BytesIO()
    _fig.savefig(_buf, format="png", dpi=160, bbox_inches="tight")
    _plt.close(_fig)
    _buf.seek(0)

    mo.vstack([_card, mo.image(_buf.read(), rounded=True)])
    return


@app.cell(hide_code=True)
def render_part2_heading(mo, theory_dir):
    mo.md((theory_dir / "part2_heading.md").read_text(encoding="utf-8"))
    return


@app.cell(hide_code=True)
def render_part2_overview(mo, theory_dir):
    mo.md((theory_dir / "part2_overview.md").read_text(encoding="utf-8"))
    return


@app.cell(hide_code=True)
def render_part2_overview_figure(
    DEFAULT_HOP_LENGTH,
    DEFAULT_N_FFT,
    autocorrelate_wiener_khinchin,
    compute_halfwave_rectified_flux,
    compute_magnitude_spectrogram,
    mo,
    np,
    pad_signal_centered,
    segment_stft_windows,
):
    import io as _io
    import matplotlib.pyplot as _plt

    from dj_dsp.synth import _normalize_peak, _overlay_drum_hit, _synth_kick_drum

    _fs, _bpm = 44100, 120.0
    _b_sec = 60.0 / _bpm
    _tot = int(4.0 * _fs)
    _buf = np.zeros(_tot, dtype=np.float32)
    _k = _synth_kick_drum(_fs)

    for _b in range(int(4.0 / _b_sec)):
        _overlay_drum_hit(_buf, _k, int(_b * _b_sec * _fs), amplitude=1.0)
        if _b % 4 == 1:
            _overlay_drum_hit(_buf, _k, int((_b + 0.5) * _b_sec * _fs), amplitude=0.45)

    _win = segment_stft_windows(pad_signal_centered(_normalize_peak(_buf), n_fft=DEFAULT_N_FFT), frame_length=DEFAULT_N_FFT, hop_length=DEFAULT_HOP_LENGTH)
    _flux = compute_halfwave_rectified_flux(compute_magnitude_spectrogram(_win, n_fft=DEFAULT_N_FFT))
    _autocorr = autocorrelate_wiener_khinchin(_flux)

    _n_crop = int(2.0 * _fs / DEFAULT_HOP_LENGTH)
    _tc, _fc = (np.arange(_n_crop) * DEFAULT_HOP_LENGTH) / _fs, _flux[:_n_crop]
    _norm = np.max(_fc) if np.max(_fc) > 0 else 1.0
    _b_lag = int(np.round(_b_sec * _fs / DEFAULT_HOP_LENGTH))
    _w_lag = int(_b_lag * 0.40)

    _fw = np.pad(_fc[:-_w_lag], (_w_lag, 0)) if _w_lag < len(_fc) else np.zeros_like(_fc)
    _fc_aligned = np.pad(_fc[:-_b_lag], (_b_lag, 0)) if _b_lag < len(_fc) else np.zeros_like(_fc)

    _fig, (_ax_a, _ax_c) = _plt.subplots(2, 1, figsize=(10, 4.8), gridspec_kw={"height_ratios": [1.1, 1]})

    _ax_a.plot(_tc, _fc / _norm + 2.2, color="#00dd88", lw=1.8, label="Original Onset Flux $e(t)$")
    _ax_a.plot(_tc, _fw / _norm + 1.1, color="#ff4444", linestyle="--", lw=1.5, label="Delayed $e(t - \\tau)$ arbitrary (misaligned)")
    _ax_a.plot(_tc, _fc_aligned / _norm, color="#0088ff", lw=1.8, label="Delayed $e(t - \\tau_0)$ Beat Period (aligned)")
    _ax_a.set(
        title="1. Physical Intuition: Sliding Spikes Against Themselves",
        xlabel=r"Time $t$ (in multiples of beat period $\tau_0$)",
        xlim=(0, 2.0),
        yticks=[0.5, 1.6, 2.7],
        xticks=[0, 0.5 * _b_sec, _b_sec, 1.5 * _b_sec, 2 * _b_sec, 2.5 * _b_sec, 3 * _b_sec, 3.5 * _b_sec, 4 * _b_sec],
    )
    _ax_a.set_xticklabels(["0", r"$0.5\tau_0$", r"$\tau_0$", r"$1.5\tau_0$", r"$2\tau_0$", r"$2.5\tau_0$", r"$3\tau_0$", r"$3.5\tau_0$", r"$4\tau_0$"], fontsize=9)
    _ax_a.set_yticklabels([r"$\tau = \tau_0$", r"$\tau \neq \tau_0$", r"$\tau = 0$"], fontsize=9)
    _ax_a.legend(loc="upper right", fontsize=8, framealpha=0.8)
    _ax_a.grid(True, linestyle=":", alpha=0.4)

    _max_lag = int(1.6 * _fs / DEFAULT_HOP_LENGTH)
    _lt = (np.arange(_max_lag) * DEFAULT_HOP_LENGTH) / _fs
    _d_norm = _autocorr[:_max_lag] / np.max(_autocorr[10:_max_lag])

    _ax_c.plot(_lt, _d_norm, color="#222222", lw=2, label="Autocorrelation $R(\\tau)$")
    _ax_c.fill_between(_lt, 0, np.maximum(0, _d_norm), color="#6c5ce7", alpha=0.25)
    _ax_c.axvline(_b_sec, color="#0088ff", linestyle="--", lw=2.0, label=f"Beat Lag $\\tau_0$ ({_bpm:.0f} BPM)")
    _ax_c.axvline(_b_sec * 2, color="#e17055", linestyle=":", lw=1.6, label=f"2-Beat Harmonic $2\\tau_0$ ({_bpm / 2:.0f} BPM)")
    _ax_c.axvline(_b_sec * 3, color="#a29bfe", linestyle=":", lw=1.4, label=f"3-Beat Harmonic $3\\tau_0$ ({_bpm / 3:.0f} BPM)")
    _ax_c.axhline(0.0, color="#888888", lw=0.8, linestyle="-")
    _ax_c.set(
        title=r"2. Autocorrelation $R(\tau)$: Global Peak Identifies Fundamental Tempo",
        xlabel=r"Lag Offset ($\tau$ normalized to beat period $\tau_0$)",
        ylabel="Correlation Strength",
        xlim=(0.1, _lt[-1]),
        ylim=(-0.2, 1.25),
        xticks=[0.5 * _b_sec, _b_sec, 1.5 * _b_sec, 2 * _b_sec, 2.5 * _b_sec, 3 * _b_sec],
    )
    _ax_c.set_xticklabels([r"$0.5\tau_0$", r"$\tau_0$", r"$1.5\tau_0$", r"$2\tau_0$", r"$2.5\tau_0$", r"$3\tau_0$"], fontsize=9)
    _ax_c.legend(loc="upper right", fontsize=8, framealpha=0.8)
    _ax_c.grid(True, linestyle=":", alpha=0.4)

    _fig.tight_layout()
    _buf = _io.BytesIO()
    _fig.savefig(_buf, format="png", dpi=160, bbox_inches="tight")
    _plt.close(_fig)
    _buf.seek(0)
    mo.image(_buf.read(), rounded=True)
    return


@app.cell(hide_code=True)
def render_part2_theory(mo, theory_dir):
    mo.md((theory_dir / "part2_theory.md").read_text(encoding="utf-8"))
    return


@app.cell
def _(
    DEFAULT_MAX_BPM,
    DEFAULT_MIN_BPM,
    DEFAULT_PRIOR_BPM,
    DEFAULT_PRIOR_STD_OCTAVES,
    OnsetEnvelope,
    TempoResult,
    autocorrelate_wiener_khinchin,
    bpm_range_to_lag_bounds,
    find_dominant_lag_with_prior,
    lag_frames_to_bpm,
):
    def estimate_tempo(
        onset_env: OnsetEnvelope,
        min_bpm: float = DEFAULT_MIN_BPM,
        max_bpm: float = DEFAULT_MAX_BPM,
        prior_bpm: float = DEFAULT_PRIOR_BPM,
        prior_std_octaves: float = DEFAULT_PRIOR_STD_OCTAVES,
    ) -> TempoResult:
        """Estimate global BPM and nominal beat interval via Wiener-Khinchin autocorrelation."""
        autocorr = autocorrelate_wiener_khinchin(onset_env.values)
        lag_bounds = bpm_range_to_lag_bounds(min_bpm, max_bpm, onset_env.frame_rate)
        peak_lag = find_dominant_lag_with_prior(
            autocorr,
            lag_bounds,
            onset_env.frame_rate,
            prior_bpm=prior_bpm,
            prior_std_octaves=prior_std_octaves,
        )
        bpm = lag_frames_to_bpm(peak_lag, onset_env.frame_rate)

        return TempoResult(bpm=bpm, beat_interval_frames=peak_lag)

    return (estimate_tempo,)


@app.cell(hide_code=True)
def render_part2_lessons(mo, theory_dir):
    mo.md((theory_dir / "part2_lessons.md").read_text(encoding="utf-8"))
    return


@app.cell(hide_code=True)
def render_part2_trade_offs(mo, theory_dir):
    mo.md((theory_dir / "part2_trade_offs.md").read_text(encoding="utf-8"))
    return


@app.cell(hide_code=True)
def render_part3_heading(mo, theory_dir):
    mo.md((theory_dir / "part3_heading.md").read_text(encoding="utf-8"))
    return


@app.cell(hide_code=True)
def render_part3_overview(mo, theory_dir):
    mo.md((theory_dir / "part3_overview.md").read_text(encoding="utf-8"))
    return


@app.cell(hide_code=True)
def render_part3_theory(mo, theory_dir):
    mo.md((theory_dir / "part3_theory.md").read_text(encoding="utf-8"))
    return


@app.cell
def _(
    MeterResult,
    OnsetEnvelope,
    autocorrelate_wiener_khinchin,
    classify_meter_from_autocorr,
    estimate_tempo,
):
    def detect_meter(
        onset_env: OnsetEnvelope,
        beat_interval_frames: int | None = None,
    ) -> MeterResult:
        """Classify 3/4 vs 4/4 meter by sampling autocorrelation at 3*tau_0 and 4*tau_0."""
        tau_0 = (
            beat_interval_frames
            if beat_interval_frames is not None
            else estimate_tempo(onset_env).beat_interval_frames
        )
        autocorr = autocorrelate_wiener_khinchin(onset_env.values)
        return classify_meter_from_autocorr(
            autocorr=autocorr,
            signal_len=len(onset_env.values),
            beat_interval_frames=tau_0,
        )

    return (detect_meter,)


@app.cell(hide_code=True)
def render_part3_lessons(mo, theory_dir):
    mo.md((theory_dir / "part3_lessons.md").read_text(encoding="utf-8"))
    return


@app.cell(hide_code=True)
def render_part3_trade_offs(mo, theory_dir):
    mo.md((theory_dir / "part3_trade_offs.md").read_text(encoding="utf-8"))
    return


@app.cell(hide_code=True)
def render_part4_heading(mo, theory_dir):
    mo.md((theory_dir / "part4_heading.md").read_text(encoding="utf-8"))
    return


@app.cell(hide_code=True)
def render_part4_overview(mo, theory_dir):
    mo.md((theory_dir / "part4_overview.md").read_text(encoding="utf-8"))
    return


@app.cell(hide_code=True)
def render_part4_overview_figure(mo, np):
    import io as _io
    import matplotlib.pyplot as _plt

    _fs = 100
    _t = np.linspace(0, 2.5, 250)
    _flux = np.zeros_like(_t)

    # 5 slightly drifting beats: tau = 0.50, 0.53, 0.52, 0.49s
    _beats = [0.20, 0.70, 1.23, 1.75, 2.24]
    for _b in _beats:
        _idx = int(_b * _fs)
        _flux[_idx - 1 : _idx + 2] += [0.4, 1.0, 0.3]

    # Strong syncopated offbeat snare between beat 2 and 3 at 0.96s (tau = 0.26s from beat 2)
    _sync_idx = int(0.96 * _fs)
    _flux[_sync_idx - 1 : _sync_idx + 2] += [0.35, 0.90, 0.25]

    _fig, (_ax1, _ax2, _ax3) = _plt.subplots(3, 1, figsize=(10, 6.8), gridspec_kw={"height_ratios": [1, 1, 1]})

    # 1. Failure Modes
    _ax1.plot(_t, _flux, color="#2d3436", lw=1.5, label="Onset Envelope $O[t]$")
    for _i, _rg in enumerate([0.20 + _m * 0.50 for _m in range(5)]):
        _ax1.axvline(_rg, color="#d63031", linestyle="--", lw=1.6, label="Rigid Grid ($t_0 + m\\tau_0$)" if _i == 0 else "")

    _ax1.annotate("Rigid grid drifts\ninto silence", xy=(1.70, 0.1), xytext=(1.50, 0.65), arrowprops={"arrowstyle": "->", "color": "#d63031", "lw": 1.4}, fontsize=8, color="#d63031", fontweight="bold")
    _ax1.annotate("Greedy picker lured by\nloud offbeat fill", xy=(0.96, 0.92), xytext=(0.80, 1.25), arrowprops={"arrowstyle": "->", "color": "#e17055", "lw": 1.4}, fontsize=8, color="#d63031", fontweight="bold")
    _ax1.set(title="1. Failure Modes: Rigid Grid Drifts; Greedy Picking Gets Trapped by Offbeat", ylabel="Onset Strength", ylim=(-0.05, 1.55), xlim=(0, 2.5))
    _ax1.legend(loc="upper right", fontsize=8, framealpha=0.8)
    _ax1.grid(True, linestyle=":", alpha=0.4)

    # 2. Ellis DP Solution
    _ax2.plot(_t, _flux, color="#2d3436", lw=1.5, label="Onset Envelope $O[t]$")
    for _i, _b in enumerate(_beats):
        _val = _flux[int(_b * _fs)]
        _ax2.plot([_b, _b], [0, _val], color="#0984e3", lw=2.2)
        _ax2.plot(_b, _val, "o", color="#0984e3", markersize=7, label="DP Beat Track" if _i == 0 else "")

    for _i in range(len(_beats) - 1):
        _b1, _b2 = _beats[_i], _beats[_i + 1]
        _ax2.annotate("", xy=(_b2, 1.15), xytext=(_b1, 1.15), arrowprops={"arrowstyle": "<->", "color": "#6c5ce7", "lw": 1.5})
        _ax2.text((_b1 + _b2) / 2, 1.22, f"$\\tau={_b2 - _b1:.2f}s$", ha="center", fontsize=7.5, color="#6c5ce7", fontweight="bold")

    _ax2.set(title=r"2. Ellis DP Solution: Balances Local Reward $O[t]$ vs. Elastic Penalty", xlabel="Time (seconds)", ylabel="Onset Strength", ylim=(-0.05, 1.55), xlim=(0, 2.5))
    _ax2.legend(loc="upper right", fontsize=8, framealpha=0.8)
    _ax2.grid(True, linestyle=":", alpha=0.4)

    # 3. Log-Quadratic Penalty Curve (Explaining Offbeat Rejection)
    _tau_0 = 0.50
    _tau_sweep = np.linspace(0.20, 1.05, 250)
    _penalty = 2.0 * (np.log2(_tau_sweep / _tau_0)) ** 2
    _pen_off = 2.0 * (np.log2(0.26 / _tau_0)) ** 2
    _pen_true = 2.0 * (np.log2(0.53 / _tau_0)) ** 2

    _ax3.plot(_tau_sweep, _penalty, color="#d63031", lw=2.0, label=r"Spring Penalty $\alpha (\log_2 \tau / \tau_0)^2$")
    _ax3.fill_between(_tau_sweep, 0, _penalty, color="#d63031", alpha=0.08)
    _ax3.plot(0.26, _pen_off, "s", color="#e17055", markersize=8, label=f"Offbeat Candidate ($\\tau=0.26s$): Penalty = {_pen_off:.2f} (Rejected)")
    _ax3.plot(0.53, _pen_true, "o", color="#00b894", markersize=8, label=f"True Next Beat ($\\tau=0.53s$): Penalty = {_pen_true:.3f} (Accepted)")
    _ax3.axvline(_tau_0, color="#0984e3", linestyle="--", lw=1.2, label=r"Prior Beat Interval $\tau_0 = 0.50s$")
    _ax3.set(title=r"3. The Penalty Wall: Why DP Rejects the Syncopated Offbeat", xlabel=r"Candidate Lag Offset $\tau$ from Previous Beat (seconds)", ylabel="Spring Penalty Cost", xlim=(0.20, 1.05), ylim=(-0.1, 2.5))
    _ax3.legend(loc="upper right", fontsize=8, framealpha=0.8)
    _ax3.grid(True, linestyle=":", alpha=0.4)

    _fig.tight_layout()
    _buf = _io.BytesIO()
    _fig.savefig(_buf, format="png", dpi=160, bbox_inches="tight")
    _plt.close(_fig)
    _buf.seek(0)
    mo.image(_buf.read(), rounded=True)
    return


@app.cell(hide_code=True)
def render_part4_theory(mo, theory_dir):
    mo.md((theory_dir / "part4_theory.md").read_text(encoding="utf-8"))
    return


@app.cell
def _(OnsetEnvelope, TemporalBeatAlignment):
    def align_beats(
        onset_env: OnsetEnvelope,
        bpm: float | None = None,
    ) -> TemporalBeatAlignment:
        """Track dynamic beat locations via 1D Ellis DP trellis recursion and backtracking."""
        raise NotImplementedError("Stub: naive align_beats")

    return


@app.cell(hide_code=True)
def render_part4_lessons(mo, theory_dir):
    mo.md((theory_dir / "part4_lessons.md").read_text(encoding="utf-8"))
    return


@app.cell(hide_code=True)
def render_part4_trade_offs(mo, theory_dir):
    mo.md((theory_dir / "part4_trade_offs.md").read_text(encoding="utf-8"))
    return


@app.cell(hide_code=True)
def render_part5_visualizer(mo):
    mo.md(r"""
    ## Part 5: Interactive Step-Through & Visualizer

    Test the naive first-principles MIR pipeline against deterministic synthetic fixtures.
    Inspect the half-wave rectified spectral flux transients, Wiener–Khinchin autocorrelation harmonics, and $3\tau_0$ vs $4\tau_0$ meter prominence ratios.
    """)
    return


@app.cell
def part5_ui_controls(mo):
    fixture_select = mo.ui.dropdown(
        options={
            "house_128": "Synthetic 4/4 House (128 BPM)",
            "waltz_120": "Synthetic 3/4 Waltz (120 BPM)",
            "breakbeat_140": "Synthetic Syncopated Breakbeat (140 BPM)",
            "drift_110_130": "Synthetic Tempo Drift (110 -> 130 BPM)",
        },
        value="house_128",
        label="Test Signal",
    )

    prior_bpm_slider = mo.ui.slider(
        start=70.0,
        stop=170.0,
        step=5.0,
        value=120.0,
        label="Prior Center BPM",
    )

    prior_sigma_slider = mo.ui.slider(
        start=0.5,
        stop=2.0,
        step=0.1,
        value=1.0,
        label="Prior Width (Octaves)",
    )

    mo.hstack(
        [fixture_select, prior_bpm_slider, prior_sigma_slider],
        justify="start",
        gap=2,
    )
    return fixture_select, prior_bpm_slider, prior_sigma_slider


@app.cell(hide_code=True)
def part5_generate_and_analyze(
    compute_onset_envelope,
    detect_meter,
    estimate_tempo,
    fixture_select,
    prior_bpm_slider,
    prior_sigma_slider,
):
    from dj_dsp.synth import (
        DEFAULT_FS,
        generate_syncopated_breakbeat,
        generate_synthetic_beat,
        generate_tempo_drift_beat,
        generate_waltz_beat,
    )

    key = fixture_select.value
    duration = 6.0
    audio_fs = DEFAULT_FS

    if key == "house_128":
        audio = generate_synthetic_beat(bpm=128.0, duration_sec=duration, fs=audio_fs)
    elif key == "waltz_120":
        audio = generate_waltz_beat(bpm=120.0, duration_sec=duration, fs=audio_fs)
    elif key == "breakbeat_140":
        audio = generate_syncopated_breakbeat(bpm=140.0, duration_sec=duration, fs=audio_fs)
    elif key == "drift_110_130":
        audio = generate_tempo_drift_beat(start_bpm=110.0, end_bpm=130.0, duration_sec=duration, fs=audio_fs)
    else:
        audio = generate_synthetic_beat(bpm=128.0, duration_sec=duration, fs=audio_fs)

    onset = compute_onset_envelope(audio, fs=audio_fs)
    tempo = estimate_tempo(
        onset,
        prior_bpm=float(prior_bpm_slider.value),
        prior_std_octaves=float(prior_sigma_slider.value),
    )
    meter = detect_meter(onset, beat_interval_frames=tempo.beat_interval_frames)
    return audio, audio_fs, meter, onset, tempo


@app.cell(hide_code=True)
def part5_interactive_dashboard(
    audio,
    audio_fs,
    autocorrelate_wiener_khinchin,
    meter,
    mo,
    np,
    onset,
    tempo,
):
    import io as _io
    import matplotlib.pyplot as _plt
    import soundfile as _sf

    def _render_plots() -> mo.Html:
        fig, (ax_time, ax_lag) = _plt.subplots(
            2, 1, figsize=(10, 6.2), gridspec_kw={"height_ratios": [1, 1]}
        )
        t_audio = np.linspace(0, len(audio) / audio_fs, len(audio))
        ax_time.plot(t_audio, audio, color="#b2bec3", alpha=0.6, lw=0.8, label="Waveform $x(t)$")
        ax_flux = ax_time.twinx()
        ax_flux.plot(onset.times, onset.values, color="#e17055", lw=1.6, label="Spectral Flux $SF[n]$")
        ax_flux.set_ylabel("Onset Flux", color="#d63031")
        ax_flux.tick_params(axis="y", labelcolor="#d63031")

        beat_sec = 60.0 / max(1.0, tempo.bpm)
        for idx, t_grid in enumerate(np.arange(0.0, min(4.0, t_audio[-1]), beat_sec)):
            ax_time.axvline(
                t_grid, color="#0984e3", linestyle="--", alpha=0.5, lw=1.2,
                label="Grid (BPM Interval)" if idx == 0 else "",
            )
        ax_time.set(
            title="1. Waveform, Half-Wave Rectified Spectral Flux Transients & Estimated Beat Grid",
            xlabel="Time (seconds)", ylabel="Audio Amplitude", xlim=(0, 4.0), ylim=(-1.05, 1.05),
        )
        ax_time.legend(loc="upper right", fontsize=8, framealpha=0.8)
        ax_time.grid(True, linestyle=":", alpha=0.3)

        raw_autocorr = autocorrelate_wiener_khinchin(onset.values)
        lags = np.arange(len(raw_autocorr))
        unbiased_autocorr = raw_autocorr / np.maximum(1, len(onset.values) - lags)
        if unbiased_autocorr[0] > 0:
            unbiased_autocorr = unbiased_autocorr / unbiased_autocorr[0]

        tau_0 = tempo.beat_interval_frames
        max_lag_disp = min(len(lags) - 1, int(tau_0 * 5.2))
        ax_lag.plot(lags[1:max_lag_disp], unbiased_autocorr[1:max_lag_disp], color="#2d3436", lw=1.5, label="Unbiased Autocorr $R_{norm}(\\tau)$")

        harmonics = [
            (tau_0, r"$1\times \tau_0$ (Beat)", "#00b894", "-"),
            (2 * tau_0, r"$2\times \tau_0$", "#74b9ff", ":"),
            (3 * tau_0, r"$3\times \tau_0$ (3/4 Bar)", "#e17055", "--"),
            (4 * tau_0, r"$4\times \tau_0$ (4/4 Bar)", "#6c5ce7", "-."),
        ]
        for lag_val, lbl, col, ls in harmonics:
            if lag_val < len(unbiased_autocorr):
                ax_lag.axvline(lag_val, color=col, linestyle=ls, lw=1.5, label=lbl)
                ax_lag.plot(lag_val, unbiased_autocorr[lag_val], "o", color=col, markersize=6)

        ax_lag.set(
            title=r"2. Autocorrelation Lag Spectrum: Metric Harmonics ($\tau_0, 2\tau_0, 3\tau_0, 4\tau_0$)",
            xlabel="Lag (analysis frames)", ylabel="Normalized Correlation", xlim=(0, max_lag_disp),
        )
        ax_lag.legend(loc="upper right", fontsize=8, framealpha=0.8)
        ax_lag.grid(True, linestyle=":", alpha=0.3)

        fig.tight_layout()
        img_buf = _io.BytesIO()
        fig.savefig(img_buf, format="png", dpi=160, bbox_inches="tight")
        _plt.close(fig)
        img_buf.seek(0)
        return mo.image(img_buf.read(), rounded=True)

    def _make_metric_cards() -> mo.Html:
        high_conf = 0.7
        mod_conf = 0.4
        conf = "High" if meter.confidence >= high_conf else "Moderate" if meter.confidence >= mod_conf else "Ambiguous"
        return mo.hstack(
            [
                mo.stat(value=f"{tempo.bpm:.1f} BPM", label="Detected Tempo"),
                mo.stat(value=meter.meter.value, label="Detected Meter"),
                mo.stat(value=f"{meter.ratio:.2f} ({conf})", label=r"Prominence 4/4 : 3/4"),
                mo.stat(value=f"{tempo.beat_interval_frames} frames", label=r"Beat Interval $\tau_0$"),
            ],
            justify="space-between",
            gap=2,
        )

    wav_buf = _io.BytesIO()
    _sf.write(wav_buf, audio, audio_fs, format="WAV")
    wav_buf.seek(0)
    player = mo.audio(src=wav_buf.read())

    dashboard = mo.vstack([player, _make_metric_cards(), _render_plots()], gap=1.5)
    dashboard
    return


@app.cell(hide_code=True)
def render_appendix_heading(mo):
    mo.md(r"""
    ## Appendix: Helper Functions

    Mathematical and DSP helper primitives powering the STFT spectral flux, Wiener–Khinchin autocorrelation, and log-normal tempo prior weighting.
    """)
    return


@app.cell
def appendix_helpers(
    DEFAULT_HOP_LENGTH,
    DEFAULT_N_FFT,
    DEFAULT_PRIOR_BPM,
    DEFAULT_PRIOR_STD_OCTAVES,
    LOG_COMPRESSION_FACTOR,
    log_compression,
    np,
):
    def pad_signal_centered(
        signal: np.ndarray, n_fft: int = DEFAULT_N_FFT
    ) -> np.ndarray:
        """Center-pad signal with reflection to match standard STFT window centering."""
        signal_f64 = np.asarray(signal, dtype=np.float64)
        pad_width = n_fft // 2
        return np.pad(signal_f64, pad_width, mode="reflect")

    def segment_stft_windows(
        signal: np.ndarray,
        frame_length: int = DEFAULT_N_FFT,
        hop_length: int = DEFAULT_HOP_LENGTH,
    ) -> np.ndarray:
        """Segment 1D signal into overlapping STFT analysis windows using stride tricks."""
        n_frames = 1 + (len(signal) - frame_length) // hop_length
        shape = (n_frames, frame_length)
        strides = (signal.strides[0] * hop_length, signal.strides[0])
        return np.lib.stride_tricks.as_strided(
            signal, shape=shape, strides=strides
        )

    def compute_magnitude_spectrogram(
        frames: np.ndarray,
        n_fft: int = DEFAULT_N_FFT,
    ) -> np.ndarray:
        """Apply Hann window and compute one-sided real FFT magnitude."""
        window = np.hanning(n_fft)
        spec = np.fft.rfft(frames * window, axis=-1)
        return np.abs(spec)

    def compute_halfwave_rectified_flux(
        mag_spec: np.ndarray,
        compression_factor: float = LOG_COMPRESSION_FACTOR,
    ) -> np.ndarray:
        """Compute half-wave rectified difference of log-compressed magnitude frames."""
        log_spec = log_compression(mag_spec, factor=compression_factor)
        diff = np.diff(log_spec, axis=0)
        rectified = np.maximum(0.0, diff)
        flux = np.sum(rectified, axis=-1)
        return np.pad(flux, (1, 0), mode="constant", constant_values=0.0)

    def autocorrelate_wiener_khinchin(signal: np.ndarray) -> np.ndarray:
        """Compute 1D autocorrelation for non-negative lags via Wiener-Khinchin FFT/IFFT."""
        signal_f64 = np.asarray(signal, dtype=np.float64)
        zero_mean_signal = signal_f64 - np.mean(signal_f64)

        n = len(zero_mean_signal)
        n_fft = 1 << (2 * n - 1).bit_length()

        freq_spectrum = np.fft.rfft(zero_mean_signal, n=n_fft)
        power_spectrum = np.abs(freq_spectrum) ** 2
        raw_autocorr = np.fft.irfft(power_spectrum, n=n_fft)

        return raw_autocorr[:n]

    def find_dominant_lag_with_prior(
        autocorr: np.ndarray,
        lag_bounds: tuple[int, int],
        frame_rate: float,
        prior_bpm: float = DEFAULT_PRIOR_BPM,
        prior_std_octaves: float = DEFAULT_PRIOR_STD_OCTAVES,
    ) -> int:
        """Find dominant lag weighted by log-normal human tapping tempo prior."""
        min_lag, max_lag = lag_bounds
        bounded_min_lag = max(1, min_lag)
        bounded_max_lag = min(len(autocorr) - 1, max_lag)
        if bounded_min_lag >= bounded_max_lag:
            return bounded_min_lag

        candidate_lags = np.arange(bounded_min_lag, bounded_max_lag + 1)
        candidate_bpms = (60.0 * frame_rate) / candidate_lags
        octave_deviations = (
            np.log2(candidate_bpms / prior_bpm) / prior_std_octaves
        )
        prior_weights = np.exp(-0.5 * (octave_deviations**2))

        weighted_autocorr = autocorr[candidate_lags] * prior_weights
        return int(candidate_lags[np.argmax(weighted_autocorr)])

    return (
        autocorrelate_wiener_khinchin,
        compute_halfwave_rectified_flux,
        compute_magnitude_spectrogram,
        find_dominant_lag_with_prior,
        pad_signal_centered,
        segment_stft_windows,
    )


if __name__ == "__main__":
    app.run()
