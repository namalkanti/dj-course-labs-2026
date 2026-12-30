# EQ, Crossover Isolators & Resonant Sweep Filters

This module develops the digital filter topologies powering DJ mixer channel strips (3-band EQ mode vs. 3-band Isolator mode) and single-knob bipolar performance sweep filters ("Sound Color FX" LPF/HPF), split into two focused interactive labs:

- **`eq/eq_dsp_lab.py` (First-Principles Filter Engineering Lab — Planned)**:
  - **Part A — Classical Analog-to-Digital IIR Prototypes**: Butterworth, Chebyshev Type I/II, and Elliptic $s$-plane pole/zero geometries, transition steepness vs. group-delay ringing, and Bilinear Transform frequency pre-warping.
  - **Part B — Split-and-Sum Crossovers & 3-Band EQ vs. LR4 Isolator**: Why classical single-band filters fail when split bands are recombined ($+3\text{ dB}$ Butterworth crossover bump, Chebyshev ripple notches), 3-way all-pass phase-aligned **4th-order Linkwitz-Riley (LR4)** isolators ($-\infty\text{ dB}$ full kill, $0\text{ dB}$ flat sum, permanent all-pass phase rotation), and cascaded **RBJ Audio EQ Cookbook** biquad shelves/bell ($-26\text{ dB}$ cut floor, zero phase shift at 12 o'clock unity).
  - **Part C — Bipolar Resonant Sweep Filters & Time-Varying Topologies**: Why $Q = 0.707$ Butterworth sweeps sound hollow and why time-varying Direct-Form I/II biquads produce zipper clicks under rapid knob modulation, solved via a 2nd-order **Zavalishin Topology-Preserving Transform State-Variable Filter (TPT SVF)** with sub-bass $Q$-damping.
- **`eq/eq_dj_lab.py` (Applied DJ Signal Carving & Bass-Swap Lab — Planned)**:
  - Visual and auditory exploration using Rekordbox 3-band Cyan/Orange/Blue waveforms and Welch spectra: track frequency anatomy, hearing EQ `-26 dB` bass bleed vs. Isolator full-kill, bipolar Color FX LPF/HPF build-ups, and two-deck double-bass clash (headroom clipping & phase cancellation) vs. clean phrase-aligned bass swaps.
