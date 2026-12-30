# pyright: reportInvalidTypeForm=false

import marimo

__generated_with = "0.25.1"
app = marimo.App(width="medium")


@app.cell(hide_code=True)
def init_marimo():
    from io import BytesIO
    from pathlib import Path

    import librosa
    import marimo as mo
    import numpy as np

    from dj_dsp.synth import generate_tempo_drift_beat, generate_transient_clicks
    from dj_dsp.timing_data import TempoCurve
    from dj_dsp.timing_librosa import compute_tempogram
    from dj_dsp.timing_plotting import (
        BeatGridComparison,
        plot_audio_grid,
        plot_audio_tempo,
        plot_tempogram,
        prepare_audio_tempo_view,
    )
    from dj_dsp.utils.lab import audio_to_bytes, fig_to_image

    # Define constants inside the initialization cell so Marimo exports them into the DAG.
    DEFAULT_FS = 44100
    DEFAULT_HOP_LENGTH = 512
    DEFAULT_START_BPM = 120.0
    DEFAULT_END_BPM = 140.0
    DEFAULT_DRIFT_DURATION_SEC = 16.0
    GROUND_TRUTH_SAMPLE_COUNT = 500
    REFERENCE_BEAT_NUMBER = 5
    COMPARISON_BEAT_NUMBER = 13
    STATIC_COMPARISON_BEAT_NUMBER = 29
    STATIC_BPM = 133.0
    TEMPOGRAM_WINDOW_SEC = 4.0
    STATIC_PLOT_MIN_BPM = 126.0
    STATIC_PLOT_MAX_BPM = 140.0
    DRIFT_TRAINWRECK_PHASE_THRESHOLD = 0.25
    DRIFT_BPM_SPREAD_THRESHOLD = 0.8

    theory_dir = Path(__file__).resolve().parent / "theory" / "dj"
    return (
        BeatGridComparison,
        BytesIO,
        COMPARISON_BEAT_NUMBER,
        DEFAULT_DRIFT_DURATION_SEC,
        DEFAULT_END_BPM,
        DEFAULT_FS,
        DEFAULT_HOP_LENGTH,
        DEFAULT_START_BPM,
        DRIFT_BPM_SPREAD_THRESHOLD,
        DRIFT_TRAINWRECK_PHASE_THRESHOLD,
        GROUND_TRUTH_SAMPLE_COUNT,
        REFERENCE_BEAT_NUMBER,
        STATIC_BPM,
        STATIC_COMPARISON_BEAT_NUMBER,
        STATIC_PLOT_MAX_BPM,
        STATIC_PLOT_MIN_BPM,
        TEMPOGRAM_WINDOW_SEC,
        TempoCurve,
        audio_to_bytes,
        compute_tempogram,
        fig_to_image,
        generate_tempo_drift_beat,
        generate_transient_clicks,
        librosa,
        mo,
        np,
        plot_audio_grid,
        plot_audio_tempo,
        plot_tempogram,
        prepare_audio_tempo_view,
        theory_dir,
    )


@app.cell(hide_code=True)
def render_header(mo, theory_dir):
    mo.md((theory_dir / "header.md").read_text(encoding="utf-8"))
    return


@app.cell(hide_code=True)
def render_constants_reference(
    DEFAULT_DRIFT_DURATION_SEC,
    DEFAULT_END_BPM,
    DEFAULT_FS,
    DEFAULT_HOP_LENGTH,
    DEFAULT_START_BPM,
    DRIFT_BPM_SPREAD_THRESHOLD,
    DRIFT_TRAINWRECK_PHASE_THRESHOLD,
    mo,
):
    mo.md(rf"""
    ### Named Constants & Analysis Parameters

    | Constant | Value | Description & DJ Performance Significance |
    | :--- | :--- | :--- |
    | `DEFAULT_FS` | `{DEFAULT_FS}` | Standard sample rate (Hz) for audio synthesis and analysis. |
    | `DEFAULT_HOP_LENGTH` | `{DEFAULT_HOP_LENGTH}` | STFT hop length ($\approx 11.6\text{{ ms}}$), providing sub-16th note temporal resolution for onset detection. |
    | `DEFAULT_START_BPM` | `{DEFAULT_START_BPM}` BPM | Initial tempo of the synthetic drummer. |
    | `DEFAULT_END_BPM` | `{DEFAULT_END_BPM}` BPM | Final tempo of the synthetic drummer. |
    | `DEFAULT_DRIFT_DURATION_SEC` | `{DEFAULT_DRIFT_DURATION_SEC}` seconds | Duration over which the tempo changes. |
    | `DRIFT_BPM_SPREAD_THRESHOLD` | `{DRIFT_BPM_SPREAD_THRESHOLD}` BPM | $P_{{95}} - P_5$ tempo variance threshold above which a track is flagged for dynamic analysis. |
    | `DRIFT_TRAINWRECK_PHASE_THRESHOLD` | `{DRIFT_TRAINWRECK_PHASE_THRESHOLD}` beats | Maximum cumulative phase error allowed before a static grid audibly flams ($1/4$ beat phase shift). |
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
def render_part2_heading(mo, theory_dir):
    mo.md((theory_dir / "part2_heading.md").read_text(encoding="utf-8"))
    return


@app.cell(hide_code=True)
def render_part2_overview(mo, theory_dir):
    mo.md((theory_dir / "part2_overview.md").read_text(encoding="utf-8"))
    return


@app.cell(hide_code=True)
def part2_controls(
    DEFAULT_DRIFT_DURATION_SEC,
    DEFAULT_END_BPM,
    DEFAULT_START_BPM,
    mo,
):
    start_bpm_control = mo.ui.slider(
        start=60,
        stop=180,
        step=1,
        value=DEFAULT_START_BPM,
        show_value=True,
        label="Start BPM",
    )
    end_bpm_control = mo.ui.slider(
        start=60,
        stop=180,
        step=1,
        value=DEFAULT_END_BPM,
        show_value=True,
        label="End BPM",
    )
    duration_control = mo.ui.slider(
        start=4,
        stop=32,
        step=1,
        value=DEFAULT_DRIFT_DURATION_SEC,
        show_value=True,
        label="Duration (seconds)",
    )
    mo.hstack([start_bpm_control, end_bpm_control, duration_control])
    return duration_control, end_bpm_control, start_bpm_control


@app.cell(hide_code=True)
def part2_audio_fixture(
    BeatGridComparison,
    COMPARISON_BEAT_NUMBER,
    DEFAULT_FS,
    GROUND_TRUTH_SAMPLE_COUNT,
    REFERENCE_BEAT_NUMBER,
    TempoCurve,
    duration_control,
    end_bpm_control,
    generate_tempo_drift_beat,
    np,
    start_bpm_control,
):
    start_bpm = float(start_bpm_control.value)
    end_bpm = float(end_bpm_control.value)
    duration_sec = float(duration_control.value)
    audio_fs = DEFAULT_FS

    audio = generate_tempo_drift_beat(
        start_bpm=start_bpm,
        end_bpm=end_bpm,
        duration_sec=duration_sec,
        fs=audio_fs,
    )

    # This known trajectory comes from the synthesis parameters, not audio analysis.
    ground_truth_times = np.linspace(
        0.0,
        duration_sec,
        GROUND_TRUTH_SAMPLE_COUNT,
    )
    bpm_slope = (end_bpm - start_bpm) / duration_sec
    ground_truth = TempoCurve(
        times=ground_truth_times,
        bpm=start_bpm + bpm_slope * ground_truth_times,
        label="Ground truth from synthesis",
    )

    # Integrating linearly changing beat frequency gives a quadratic beat-time equation.
    initial_beat_frequency = start_bpm / 60.0
    beat_acceleration = bpm_slope / 60.0
    total_beat_position = (
        initial_beat_frequency * duration_sec
        + 0.5 * beat_acceleration * duration_sec**2
    )
    beat_indices = np.arange(int(np.floor(total_beat_position)) + 1)

    if np.isclose(bpm_slope, 0.0):
        actual_beat_times = beat_indices / initial_beat_frequency
    else:
        actual_beat_times = (
            -initial_beat_frequency
            + np.sqrt(
                initial_beat_frequency**2
                + 2.0 * beat_acceleration * beat_indices
            )
        ) / beat_acceleration

    reference_grid_time = (REFERENCE_BEAT_NUMBER - 1) / initial_beat_frequency
    comparison_beat_number = min(COMPARISON_BEAT_NUMBER, len(actual_beat_times))
    comparison_beat_index = comparison_beat_number - 1
    comparison_grid_time = comparison_beat_index / initial_beat_frequency
    comparison_audio_time = actual_beat_times[comparison_beat_index]

    beat_comparisons = (
        BeatGridComparison(
            beat_number=REFERENCE_BEAT_NUMBER,
            audio_time=reference_grid_time,
            grid_time=reference_grid_time,
        ),
        BeatGridComparison(
            beat_number=comparison_beat_number,
            audio_time=comparison_audio_time,
            grid_time=comparison_grid_time,
        ),
    )
    return actual_beat_times, audio, audio_fs, beat_comparisons, ground_truth


@app.cell(hide_code=True)
def part2_display(
    BytesIO,
    audio,
    audio_fs,
    audio_to_bytes,
    beat_comparisons,
    fig_to_image,
    ground_truth,
    mo,
    plot_audio_tempo,
    prepare_audio_tempo_view,
):
    view = prepare_audio_tempo_view(
        audio,
        fs=audio_fs,
        tempo=ground_truth,
        beat_comparisons=beat_comparisons,
    )
    figure = plot_audio_tempo(view, title="A drummer who gradually speeds up")
    player = mo.audio(BytesIO(audio_to_bytes(audio, audio_fs)))

    mo.vstack([player, mo.image(fig_to_image(figure))])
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
def part3_static_grid(
    BeatGridComparison,
    REFERENCE_BEAT_NUMBER,
    STATIC_COMPARISON_BEAT_NUMBER,
    actual_beat_times,
    audio,
    audio_fs,
    librosa,
    np,
):
    estimated_bpm_values, _ = librosa.beat.beat_track(y=audio, sr=audio_fs)
    estimated_bpm = float(np.atleast_1d(estimated_bpm_values)[0])

    # Reindex the fixed grid against the same known onsets used in Part 2.
    static_beat_indices = np.arange(len(actual_beat_times))
    static_grid_times = static_beat_indices * 60.0 / estimated_bpm
    late_beat_number = min(STATIC_COMPARISON_BEAT_NUMBER, len(actual_beat_times))
    static_beat_comparisons = tuple(
        BeatGridComparison(
            beat_number=beat_number,
            audio_time=float(actual_beat_times[beat_number - 1]),
            grid_time=float(static_grid_times[beat_number - 1]),
        )
        for beat_number in (REFERENCE_BEAT_NUMBER, late_beat_number)
    )
    return estimated_bpm, static_beat_comparisons, static_grid_times


@app.cell(hide_code=True)
def part3_display(
    audio,
    audio_fs,
    estimated_bpm,
    fig_to_image,
    mo,
    plot_audio_grid,
    static_beat_comparisons,
    static_grid_times,
):
    grid_figure = plot_audio_grid(
        audio,
        fs=audio_fs,
        grid_times=static_grid_times,
        beat_comparisons=static_beat_comparisons,
        title=f"A static {estimated_bpm:.1f} BPM grid drifts away from the audio",
    )

    mo.vstack(
        [
            mo.md(f"**Naive whole-track estimate:** {estimated_bpm:.2f} BPM"),
            mo.image(fig_to_image(grid_figure)),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Note how some parts of the beatgrid look accurate. Because music is periodic, even static analysis can look accurate if you only look at small parts(broken clock is right twice a day) which is why it's important to review the entire song. Beat 29 looks close to a marker but it the wrong one; we identify the correct one.
    """)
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
def render_part4_drift_overview(mo, theory_dir):
    mo.md((theory_dir / "part4_drift_overview.md").read_text(encoding="utf-8"))
    return


@app.cell(hide_code=True)
def part4_drift_analysis(
    DEFAULT_HOP_LENGTH,
    TEMPOGRAM_WINDOW_SEC,
    audio,
    audio_fs,
    compute_tempogram,
):
    drift_tempogram = compute_tempogram(
        audio,
        fs=audio_fs,
        hop_length=DEFAULT_HOP_LENGTH,
        window_sec=TEMPOGRAM_WINDOW_SEC,
    )
    return (drift_tempogram,)


@app.cell(hide_code=True)
def part4_drift_display(
    drift_tempogram,
    fig_to_image,
    ground_truth,
    mo,
    np,
    plot_tempogram,
):
    drift_ground_truth_on_frames = np.interp(
        drift_tempogram.times,
        ground_truth.times,
        ground_truth.bpm,
    )
    drift_mae = np.mean(np.abs(drift_tempogram.ridge.bpm - drift_ground_truth_on_frames))
    drift_tempogram_figure = plot_tempogram(
        drift_tempogram,
        reference_tempo=ground_truth,
        title="Systematic drift: the ridge follows the acceleration",
    )

    mo.vstack(
        [
            mo.md(f"**Ridge mean absolute error:** {drift_mae:.2f} BPM"),
            mo.image(fig_to_image(drift_tempogram_figure)),
        ]
    )
    return


@app.cell(hide_code=True)
def render_part4_static_overview(mo, theory_dir):
    mo.md((theory_dir / "part4_static_overview.md").read_text(encoding="utf-8"))
    return


@app.cell(hide_code=True)
def part4_static_analysis(
    DEFAULT_HOP_LENGTH,
    STATIC_BPM,
    TEMPOGRAM_WINDOW_SEC,
    TempoCurve,
    audio_fs,
    compute_tempogram,
    duration_control,
    generate_transient_clicks,
    np,
):
    static_duration_sec = float(duration_control.value)
    static_beat_times = np.arange(0.0, static_duration_sec, 60.0 / STATIC_BPM)
    static_audio = generate_transient_clicks(
        duration_sec=static_duration_sec,
        click_times_sec=tuple(static_beat_times),
        fs=audio_fs,
    )
    static_tempogram = compute_tempogram(
        static_audio,
        fs=audio_fs,
        hop_length=DEFAULT_HOP_LENGTH,
        window_sec=TEMPOGRAM_WINDOW_SEC,
    )
    static_reference = TempoCurve(
        times=static_tempogram.times,
        bpm=np.full_like(static_tempogram.times, STATIC_BPM),
        label="Static 133 BPM reference",
    )
    return static_audio, static_reference, static_tempogram


@app.cell(hide_code=True)
def part4_static_display(
    BytesIO,
    STATIC_PLOT_MAX_BPM,
    STATIC_PLOT_MIN_BPM,
    audio_fs,
    audio_to_bytes,
    fig_to_image,
    mo,
    np,
    plot_tempogram,
    static_audio,
    static_reference,
    static_tempogram,
):
    static_tempogram_figure = plot_tempogram(
        static_tempogram,
        reference_tempo=static_reference,
        title="Perfect static 133 BPM onsets, imperfect analysis ridge",
        tempo_limits=(STATIC_PLOT_MIN_BPM, STATIC_PLOT_MAX_BPM),
    )
    static_player = mo.audio(BytesIO(audio_to_bytes(static_audio, audio_fs)))
    static_ridge_std = np.std(static_tempogram.ridge.bpm)

    mo.vstack(
        [
            static_player,
            mo.md(
                f"**Analysis-ridge standard deviation:** {static_ridge_std:.3f} BPM "
                "(the onsets themselves are exactly static)"
            ),
            mo.image(fig_to_image(static_tempogram_figure)),
        ]
    )
    return


@app.cell(hide_code=True)
def render_part5_summary(mo, theory_dir):
    mo.md((theory_dir / "part5_summary.md").read_text(encoding="utf-8"))
    return


if __name__ == "__main__":
    app.run()
