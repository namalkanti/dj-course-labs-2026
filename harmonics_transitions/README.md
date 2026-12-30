# Harmonics, Timbre Masking & Crossfader Transitions

This module connects Music Information Retrieval (MIR) pitch/key estimation, psychoacoustic timbral masking, and mixer fader gain laws to practical harmonic mixing, split into two focused interactive labs:

- **`harmonics_transitions/harmonics_dsp_lab.py` (First-Principles MIR & Transition Physics Lab — Planned)**:
  - **Part A — Log-Frequency Pitch, CQT & Octave-Folded Chroma**: Why linear STFT bin spacing fails to resolve bass semitones, Constant-Q ($\Delta f / f = Q^{-1}$) log-frequency pooling, helical pitch-class octave folding into 12-D chromagrams, and unlinked vinyl/CDJ tempo-ratio pitch transposition.
  - **Part B — Key Profile Correlation & 24-State Viterbi HMM Key Tracking**: Krumhansl-Schmuckler and Temperley 24-key correlation mapped onto the Circle-of-Fifths Camelot graph (`1A–12B`), and log-space **Viterbi dynamic programming** over a 24-state Hidden Markov Model to suppress passing-chord/distortion jitter while tracking true key modulations.
  - **Part C — Timbral Descriptors, Critical-Band Masking & Crossfader Summing Laws**: Spectral Centroid, 85% Rolloff, Wiener Spectral Flatness, and a Bark Critical-Band Masking Collision Index (proving why tracks in the exact same key still collide in the $300\text{ Hz}–3\text{ kHz}$ midrange), paired with **Crossfader Gain Curves** (Linear $-3\text{ dB}$ incoherent center dip vs. Constant-Power $\cos/\sin$ flat incoherent blend and $+3\text{ dB}$ coherent mono-bass surge).
- **`harmonics_transitions/harmonics_dj_lab.py` (Applied DJ Camelot, Timbre & Fader Curve Lab — Planned)**:
  - Ear-first interactive workbench covering Camelot T-rule navigation, Master Tempo OFF quarter-tone pitch drift, diagnosing and fixing "same key, still muddy" midrange lead/vocal collisions, and auditioning Linear vs. Constant-Power vs. Sharp Cut crossfader transitions.
