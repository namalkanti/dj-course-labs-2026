# Timing Labs: Tempo, Meter & Phrase Architecture

Two decoupled interactive Marimo labs exploring the DJ metric hierarchy—beats, bars, phrases, and meters—from both first-principles DSP/MIR engineering and practical DJ booth perspectives:

- **`timing/timing_dsp_lab.py` (First-Principles DSP Lab)**:
  1. **Transient Extraction via Spectral Flux**: Converting raw audio into half-wave rectified STFT onset strength envelopes.
  2. **Beat & Tempo Extraction via Autocorrelation**: Applying the Wiener–Khinchin theorem via FFT-based autocorrelation to isolate primary beat intervals ($T_{\text{beat}}$) and octave/subharmonic BPM ambiguities.
  3. **Bar & Meter Discrimination ($4/4$ vs. $3/4$ / $6/8$)**: Evaluating autocorrelation lag ratios ($3\times$ vs. $4\times$ beat interval) to separate duple/quadruple from triple/compound meters.
  4. **Phrase Architecture & `librosa` Comparison**: Long-lag structural periodicities (16 and 32 beats) and benchmarking against `librosa` dynamic-programming beat tracking.
- **`timing/timing_dj_lab.py` (Applied DJ Beatgrid & Phrasing Lab)**:
  - Practical inspection of why commercial DJ software (e.g., Rekordbox static beatgrids) drifts or misidentifies tempo on live drummer tempo drift, half-time/double-time octave traps, beatless ambient intros, and $3/4$ waltz meters.

## Launch

Run using `uv` from the workspace root:

```bash
# First-principles DSP & MIR lab
uv run marimo edit timing/timing_dsp_lab.py

# Applied DJ beatgrid & phrasing lab
uv run marimo edit timing/timing_dj_lab.py
```

Or view as standalone read-only apps:

```bash
uv run marimo run timing/timing_dsp_lab.py
uv run marimo run timing/timing_dj_lab.py
```
