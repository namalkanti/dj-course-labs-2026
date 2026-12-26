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
def transient_demo_audio(np):
    from dj_dsp.synth import _synth_hihat, _synth_kick_drum

    demo_fs = 44100
    demo_audio = np.zeros(int(0.8 * demo_fs), dtype=np.float32)
    _kick = _synth_kick_drum(demo_fs)
    _hihat = _synth_hihat(demo_fs)
    demo_audio[:len(_kick)] += _kick * 0.9
    _start = int(0.25 * demo_fs)
    demo_audio[_start:_start + len(_hihat)] += _hihat * 0.7
    return demo_audio, demo_fs


@app.cell(hide_code=True)
def render_part1_overview_figure(
    compute_halfwave_rectified_flux,
    compute_magnitude_spectrogram,
    demo_audio,
    demo_fs,
    mo,
    np,
    pad_signal_centered,
    segment_stft_windows,
):
    from dj_dsp.timing_data import OnsetEnvelope as _OnsetEnvelope
    from dj_dsp.timing_plotting import (
        SPECTROGRAM_MAX_FREQUENCY_HZ as _MAX_HZ,
        plot_spectral_flux_overview,
        prepare_log_magnitude_spectrogram as _prepare_spectrogram,
        prepare_signed_spectral_difference as _prepare_delta,
    )
    from dj_dsp.utils.lab import fig_to_image as _fig_to_image

    _fs = demo_fs
    _n_fft = 2048
    _hop = 512

    _padded = pad_signal_centered(demo_audio, n_fft=_n_fft)
    _windows = segment_stft_windows(_padded, frame_length=_n_fft, hop_length=_hop)
    _mag = compute_magnitude_spectrogram(_windows, n_fft=_n_fft)
    _log = np.log1p(100.0 * _mag)

    _rect_flux = compute_halfwave_rectified_flux(_mag)

    _spectrogram = _prepare_spectrogram(_log, _fs, _n_fft, _hop, _MAX_HZ)
    _onset = _OnsetEnvelope(_rect_flux, _spectrogram.times, _fs, _hop)
    mo.image(_fig_to_image(plot_spectral_flux_overview(_spectrogram, _prepare_delta(_log), _onset), dpi=160), rounded=True)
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
    demo_audio,
    demo_fs,
    hop_length_slider,
    mo,
    n_fft_selector,
    np,
    pad_signal_centered,
    segment_stft_windows,
):
    from dj_dsp.timing_data import OnsetEnvelope as _OnsetEnvelope
    from dj_dsp.timing_plotting import (
        SPECTROGRAM_MAX_FREQUENCY_HZ as _MAX_HZ,
        plot_stft_tradeoff,
        prepare_log_magnitude_spectrogram as _prepare_spectrogram,
    )
    from dj_dsp.utils.lab import fig_to_image as _fig_to_image

    _fs = demo_fs
    _N = int(n_fft_selector.value)
    _H = int(hop_length_slider.value)

    _dt_ms = (_N / _fs) * 1000.0
    _df_hz = _fs / _N
    _step_ms = (_H / _fs) * 1000.0
    _fps = _fs / _H

    _padded = pad_signal_centered(demo_audio, n_fft=_N)
    _win = segment_stft_windows(_padded, frame_length=_N, hop_length=_H)
    _mag = compute_magnitude_spectrogram(_win, n_fft=_N)
    _log = np.log1p(100.0 * _mag)
    _flux = compute_halfwave_rectified_flux(_mag)

    _card = mo.md(f"""
    **Current Physical Resolution:**
    - Window Duration $\\Delta t$: `{_dt_ms:.1f} ms` | Bin Width $\\Delta f$: `{_df_hz:.1f} Hz`
    - Frame Step: `{_step_ms:.1f} ms` | Envelope Frame Rate: `{_fps:.1f} fps`
    """)

    _spectrogram = _prepare_spectrogram(_log, _fs, _N, _H, _MAX_HZ)
    _onset = _OnsetEnvelope(_flux, _spectrogram.times, _fs, _H)
    mo.vstack([_card, mo.image(_fig_to_image(plot_stft_tradeoff(_spectrogram, _onset, _N), dpi=160), rounded=True)])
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
    from dj_dsp.timing_data import OnsetEnvelope as _OnsetEnvelope
    from dj_dsp.timing_plotting import plot_autocorrelation_overview, prepare_autocorrelation_overview
    from dj_dsp.utils.lab import fig_to_image as _fig_to_image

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

    _times = np.arange(len(_flux)) * DEFAULT_HOP_LENGTH / _fs
    _onset = _OnsetEnvelope(_flux, _times, _fs, DEFAULT_HOP_LENGTH)
    _view = prepare_autocorrelation_overview(_onset, _autocorr, _bpm)
    _fig = plot_autocorrelation_overview(_view)
    mo.image(_fig_to_image(_fig, dpi=160), rounded=True)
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
    from dj_dsp.timing_plotting import plot_beat_alignment_overview, prepare_beat_alignment_demo
    from dj_dsp.utils.lab import fig_to_image as _fig_to_image

    _fs = 100
    _t = np.arange(250) / _fs
    _flux = np.zeros_like(_t)

    # 5 slightly drifting beats: tau = 0.50, 0.53, 0.52, 0.49s
    _beats = [0.20, 0.70, 1.23, 1.75, 2.24]
    for _b in _beats:
        _idx = int(_b * _fs)
        _flux[_idx - 1 : _idx + 2] += [0.4, 1.0, 0.3]

    # Strong syncopated offbeat snare between beat 2 and 3 at 0.96s (tau = 0.26s from beat 2)
    _sync_idx = int(0.96 * _fs)
    _flux[_sync_idx - 1 : _sync_idx + 2] += [0.35, 0.90, 0.25]

    _view = prepare_beat_alignment_demo(_t, _flux, _beats)
    mo.image(_fig_to_image(plot_beat_alignment_overview(_view), dpi=160), rounded=True)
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
    from dj_dsp.timing_plotting import plot_timing_dashboard, prepare_timing_dashboard
    from dj_dsp.utils.lab import fig_to_image as _fig_to_image
    import soundfile as _sf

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

    _raw_autocorr = autocorrelate_wiener_khinchin(onset.values)
    _view = prepare_timing_dashboard(audio, audio_fs, onset, tempo, _raw_autocorr)
    _fig = plot_timing_dashboard(_view)
    dashboard = mo.vstack([player, _make_metric_cards(), mo.image(_fig_to_image(_fig, dpi=160), rounded=True)], gap=1.5)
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
