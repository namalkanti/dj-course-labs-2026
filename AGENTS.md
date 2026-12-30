# Project Guidelines — DJ Audio DSP Labs (`dj_dsp`)

## Environment & Tooling (CRITICAL)
- **Always use `uv run` for executing Python scripts, tests, tools, and linters.** Never invoke system or ambient `python`, `pytest`, `marimo`, or `ruff` directly.
- The project environment is managed strictly with `uv` (`uv run ...`, `uv pip ...`, `uv add ...`).

## Repository Scope & Architecture
- Standalone Python project for digital signal processing (DSP) and music information retrieval (MIR) applied to DJ techniques.
- Modeled after UC Berkeley EE123 lab format: mathematical formulations, from-scratch NumPy/SciPy algorithms, standard MIR comparisons (`librosa`), and reactive interactive inspection via [Marimo](https://marimo.io/).
- Package: `dj_dsp` under `src/dj_dsp/`.
- Lab directories (starting from `timing/`, modules split into a bottom-up DSP engineering notebook `*_dsp_lab.py` and an applied visual/auditory DJ intuition notebook `*_dj_lab.py`, with static Markdown/LaTeX theory externalized under `theory/{dsp,dj}/*.md`):
  - `quality/` — Audio quality, codec analysis & transcode detection (`quality_lab.py`).
  - `timing/` — Tempo, meter & phrase architecture (`timing_dsp_lab.py`, `timing_dj_lab.py`).
  - `eq/` — Classical IIR prototypes, 3-band RBJ EQ vs. LR4 crossover isolators, and bipolar TPT SVF sweep filters (`eq_dsp_lab.py`, `eq_dj_lab.py`).
  - `harmonics_transitions/` — CQT chromagrams, Viterbi HMM key tracking, critical-band timbre masking, and crossfader summing curves (`harmonics_dsp_lab.py`, `harmonics_dj_lab.py`).
  - `fx/` — Circular delay-line buffers, Slip Roll, subdivision pitch risers, tempo-synced damped echo, and Schroeder reverb washout rescues (`fx_dsp_lab.py`, `fx_dj_lab.py`).

## Coding & DSP Principles
- **Pure functional DSP core**: Core analysis and processing functions in `src/dj_dsp/` must remain pure functions taking arrays/parameters (and returning frozen dataclasses where structured multi-field bundles add clarity).
- **Lab-First, Extract-Later Workflow (`Scratch -> Theory -> Notebook -> Library`)**:
  - Do *not* over-design frozen dataclasses, protocols, or `src/dj_dsp/` library layers upfront before building a lab.
  - Prototype math, edge cases, and plot layouts interactively in a throwaway `scratch.py` script first, author the standalone `theory/{dsp,dj}/*.md` narrative second, and wire reactive Marimo cells third.
  - Extract proven, reusable pure functions into `src/dj_dsp/` + `tests/` *after* the DSP notebook works cleanly so the companion `*_dj_lab.py` can consume them without premature abstraction.
- **Right-Sized Manual Math vs. `scipy`/`librosa`**:
  - Avoid artificial "naive Python sample-loop vs. library" backends for commodity operations (e.g., use `scipy.signal.sosfilt`/`sosfreqz` for static IIR filtering and `librosa.cqt` for fast CQT transforms). Reserve from-scratch implementation strictly for high-insight domain math (e.g., RBJ biquad design, 3-way LR4 all-pass alignment, time-varying TPT SVF, Viterbi key trellises, and vectorized chunked delay/reverb networks).
- **Top-Down Reading Order & Two-Phase Refactoring**:
  - Focus first on getting algorithms/actions working and verified with tests without premature abstraction.
  - Before declaring complete, refactor each module to the newspaper layout:
    - Hoist named constants (thresholds, frequencies, tolerances) to the top.
    - Public functions and orchestrators (< 35–40 lines) sit directly below constants.
    - Colocate private/decomposed helper functions at the bottom under an explicit `# --- Helper Functions ---` block.
    - Colocate test assertions at the bottom of test files under `# --- Domain-Specific Assertion Helpers ---`.
- **Synthetic vs. Real Audio**:
  - Never commit proprietary copyrighted tracks to Git (e.g. Amazon MP3 downloads or personal library rips).
  - Use pure mathematical synthesizers (`synth.py`) or CC0 / public-domain fixtures in `audio_catalog/`.
  - For tests modeling natural rolloff or codec behavior, use shaped noise (e.g. pink noise / 1st-order Butterworth lowpass + brickwall cutoff) to keep tests fast, fully reproducible, and free of copyright entanglements.
- **Binary Forensic Thresholding**:
  - Cutoff detection is binary: full-bandwidth high-quality audio ($\ge 19.5\text{ kHz}$) vs. low-bitrate transcode ($< 19.5\text{ kHz}$).
  - A threshold drop of $22\text{ dB}$ below the $11\text{–}14\text{ kHz}$ passband reference cleanly separates natural acoustic rolloff ($10\text{–}15\text{ dB}$ across $14\text{–}20\text{ kHz}$) from digital brickwall codec filters ($>20\text{ dB}$ into the noise floor).

## Marimo Notebook Patterns & Rules (CANONICAL)
- **Cell Output vs DAG Return Values**:
  - In Marimo files (`@app.cell`), visual elements (Markdown, HTML, plots, UI widgets, vstacks) MUST be evaluated as expression statements on the final line(s) before a bare `return` (e.g. `view; return` or `mo.md(...); return`).
  - NEVER write `return mo.vstack(...)`, `return mo.image(...)`, or `return mo.md(...)`. In Marimo's compiler, `return val` defines exported DAG variables (`return (val,)`), NOT visual cell output. Writing `return mo.image(...)` returns an unassigned object or integer index into the DAG and renders as `0` or nothing in the browser.
- **Interactive UI Reactive Cell Pattern**:
  - Create and display interactive controls (`mo.ui.dropdown`, `mo.ui.slider`) together in the control cell:
    ```python
    @app.cell
    def controls_cell(mo):
        selector = mo.ui.dropdown(...)
        slider = mo.ui.slider(...)
        mo.hstack([selector, slider])
        return selector, slider
    ```
  - Downstream reactive cells consume the UI objects directly as arguments (`def view_cell(selector, slider, ...):`). When the user moves a control in the browser, Marimo re-executes all downstream cells reading `selector.value`.
  - In the downstream cell, compute results, assemble the composite visual (`mo.vstack([player, stats, plot_img])`), evaluate it as the cell expression, and end with a bare `return`.
- **DAG Variable Scope**:
  - Variables local to a single cell should be prefixed with an underscore `_var` or kept within cell scope to prevent global namespace pollution.
  - Exported definitions (functions, UI widgets, shared datasets) must have clean names without leading underscores and must be returned in `return (var1, var2)`.

## Verification Commands
Always run verification using `uv`:
```bash
# Full unit test suite, linter, and type checker
uv run pytest
uv run ruff check src/ tests/
uv run pyright

# Check marimo syntax and DAG parsing
uv run python -m py_compile quality/quality_lab.py timing/timing_dsp_lab.py timing/timing_dj_lab.py
uv run marimo check quality/quality_lab.py timing/timing_dsp_lab.py timing/timing_dj_lab.py

# Launch interactive labs
uv run marimo edit quality/quality_lab.py
uv run marimo edit timing/timing_dsp_lab.py
uv run marimo edit timing/timing_dj_lab.py
```
