# DJ DSP Labs

Hands-on digital signal processing (DSP) and music information retrieval (MIR) lab modules applied to DJ techniques.

Modeled after UC Berkeley EE123 lab formats: combining foundational mathematical formulations, targeted from-scratch NumPy/SciPy algorithms, production library comparisons (`librosa`, `scipy`), and reactive visual/auditory inspection via [marimo](https://marimo.io/).

Starting from the Timing module, each topic is split into two focused interactive notebooks:
- **`*_dsp_lab.py` (Engineering & First-Principles DSP)**: Bottom-up mathematical derivations, complex-plane / transfer-function / dynamic-programming diagnostics, and algorithm design.
- **`*_dj_lab.py` (Applied DJ Intuition)**: Zero-jargon visual and auditory exploration connecting hardware mixer/CDJ controls directly to Rekordbox 3-band waveforms, spectra, and real transition scenarios.

## Structure

```
labs/
├── README.md
├── AGENTS.md
├── primer/                   # Marimo DAG & reactive UI primer
├── quality/                  # Week 1: Audio quality, codec analysis & transcode detection
│   ├── quality_lab.py
│   ├── theory/
│   └── README.md
├── timing/                   # Week 2: Tempo, meter & phrase architecture
│   ├── timing_dsp_lab.py     # First-principles spectral flux & autocorrelation DSP lab
│   ├── timing_dj_lab.py      # Applied DJ beatgrid failure modes & phrasing lab
│   ├── theory/               # Externalized Markdown/LaTeX theory ({dsp,dj}/)
│   └── README.md
├── eq/                       # Week 3: Classical IIR filters, 3-band EQ vs. LR4 isolators & SVF sweeps
│   └── README.md
├── harmonics_transitions/    # CQT chromagrams, Viterbi HMM key tracking, timbre masking & fader curves
│   └── README.md
├── fx/                       # Circular delay-line buffers, Slip Roll, dub echo & Schroeder reverb rescues
│   └── README.md
├── src/dj_dsp/               # Reusable pure-functional DSP, plotting, synthesis & CLI package
│   ├── audio_catalog.py      # Reference CC0/public-domain fixture management and validation
│   ├── cli.py                # Click CLI (`dj-dsp`) for audio quality forensics & Rekordbox utilities
│   ├── plotting.py           # Matplotlib figures for spectra, spectrograms & Rekordbox 3-band waveforms
│   ├── rekordbox/            # Rekordbox ANLZ / XML database inspection helpers
│   ├── spectral.py           # Pure Welch PSD, STFT, cutoff detection & 3-band separation
│   ├── spectral_data.py      # Immutable dataclass views for spectral analysis
│   ├── synth.py              # Deterministic synthetic drum, chord, noise & drift generators
│   ├── timing_data.py        # Immutable timing & autocorrelation result views
│   ├── timing_librosa.py     # Production librosa onset/beat-tracking reference pipeline
│   ├── timing_plotting.py    # Diagnostic figures for onset envelopes, ACF & beatgrid drift
│   └── utils/                # Shared DSP (`dsp.py`) and Marimo rendering (`lab.py`) helpers
├── audio_catalog/            # Public-domain and CC0 audio test fixtures
│   └── README.md
└── tests/                    # Pytest unit test suite for core library modules
```

## Setup & Environment

All dependencies and Python runtimes are managed reproducibly via [`uv`](https://docs.astral.sh/uv/):

```bash
uv sync
```

Run the test suite, linter, and static type checker:

```bash
uv run pytest
uv run ruff check src/ tests/
uv run pyright
```

## Running Labs

Launch any interactive Marimo lab in edit mode using `uv run marimo edit`:

```bash
# Primer: Marimo DAG & UI Pattern Guide
uv run marimo edit primer/marimo_primer.py

# Audio Quality & Transcode Detection
uv run marimo edit quality/quality_lab.py

# Timing, Tempo & Meter Estimation (DSP Engineering vs. Applied DJ)
uv run marimo edit timing/timing_dsp_lab.py
uv run marimo edit timing/timing_dj_lab.py
```

Or launch as a read-only interactive web app:

```bash
uv run marimo run quality/quality_lab.py
uv run marimo run timing/timing_dsp_lab.py
uv run marimo run timing/timing_dj_lab.py
```

## CLI Tools

A Click-powered CLI (`dj-dsp`) is installed for terminal audio quality audits and spectral plotting:

```bash
# Check track audio quality & transcode detection
uv run dj-dsp check-quality path/to/track.flac

# JSON output for pipelines
uv run dj-dsp check-quality -j path/to/track.mp3

# Plot high-frequency shelf (10–22 kHz) with 16–20 kHz hearing limit highlight
uv run dj-dsp plot-shelf path/to/track.mp3
uv run dj-dsp plot-shelf -o shelf.png path/to/track.mp3
```
