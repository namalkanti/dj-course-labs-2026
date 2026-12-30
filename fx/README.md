# Beat FX: Circular Buffers, Slip Roll, Feedback Echo & Reverb Washouts

This module develops the discrete-time circular delay-line structures behind real-time DJ Beat FX and transition rescue exits, split into two focused interactive labs:

- **`fx/fx_dsp_lab.py` (First-Principles Delay-Line & Reverberator DSP Lab — Planned)**:
  - **Part A — Circular Ring Buffers, Slip Pointers & Rhythm-to-Pitch Transition**: Modulo buffer indexing, dual-pointer **Slip Mode** timeline invariance, Gibbs spectral splatter at unwindowed loop boundaries vs. $C^1$ raised-cosine crossfading, and the $50\text{ ms}$ ($20\text{ Hz}$) perceptual transition where $1/16 \to 1/32$ beat rolls fuse into pitched harmonic notes ($f_0 = 1 / T_{\text{loop}}$).
  - **Part B — Feedback Delay Networks (Tempo-Synced Dub Echo)**: Recursive circular comb filters ($y[n] = x[n] + g_{\text{fb}} H_{\text{LP}}(y[n - D])$), $z$-plane pole ring stability ($|g_{\text{fb}}| < 1$), and 1st-order internal low-pass loop damping.
  - **Part C — Schroeder Reverberator & Freeze Washout**: Combining 4 mutually coprime parallel damped feedback comb filters with 2 series lossless Schroeder all-pass diffusers ($|H_{\text{AP}}(e^{j\omega})| \equiv 1$) to multiply echo density without pitch coloration, plus unity-feedback **Freeze** tank physics.
  - **Part D — Pre-Filtered Washout Chains**: Why sweeping a High-Pass Filter upstream of high-feedback Echo/Reverb tanks prevents low-frequency modal mud buildup.
- **`fx/fx_dj_lab.py` (Applied DJ Beat FX Performance & Transition Rescue Lab — Planned)**:
  - Hands-on visual and auditory exploration using dual-playhead phrase diagrams and Rekordbox 3-band waveforms: **Slip Roll vs. Regular Loop** phrase preservation, `1/1 -> 1/32` drop buildup risers, **Post-Fader `3/4` Dotted-Eighth Echo Outs**, and rescuing incompatible key or large BPM jumps via **HPF + Echo Out** and **HPF + Reverb Washout Slam** exits.
