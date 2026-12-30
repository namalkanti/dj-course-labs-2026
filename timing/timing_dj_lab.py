# pyright: reportInvalidTypeForm=false

import marimo

__generated_with = "0.25.1"
app = marimo.App(width="medium")


@app.cell(hide_code=True)
def init_marimo():
    from io import BytesIO
    from pathlib import Path

    import marimo as mo
    import numpy as np

    from dj_dsp.synth import generate_tempo_drift_beat
    from dj_dsp.timing_data import TempoCurve
    from dj_dsp.timing_plotting import (
        BeatGridComparison,
        plot_audio_tempo,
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
        TempoCurve,
        audio_to_bytes,
        fig_to_image,
        generate_tempo_drift_beat,
        mo,
        np,
        plot_audio_tempo,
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
    comparison_beat_index = COMPARISON_BEAT_NUMBER - 1
    reference_grid_time = (REFERENCE_BEAT_NUMBER - 1) / initial_beat_frequency
    comparison_grid_time = comparison_beat_index / initial_beat_frequency

    if np.isclose(bpm_slope, 0.0):
        comparison_audio_time = comparison_grid_time
    else:
        comparison_audio_time = (
            -initial_beat_frequency
            + np.sqrt(
                initial_beat_frequency**2
                + 2.0 * beat_acceleration * comparison_beat_index
            )
        ) / beat_acceleration

    beat_comparisons = (
        BeatGridComparison(
            beat_number=REFERENCE_BEAT_NUMBER,
            audio_time=reference_grid_time,
            grid_time=reference_grid_time,
        ),
        BeatGridComparison(
            beat_number=COMPARISON_BEAT_NUMBER,
            audio_time=comparison_audio_time,
            grid_time=comparison_grid_time,
        ),
    )
    return audio, audio_fs, beat_comparisons, ground_truth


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


if __name__ == "__main__":
    app.run()
