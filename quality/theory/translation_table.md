## Part 3: DJ vs. DSP Vocabulary & Visual Translation Guide

In this lab, we computed three distinct mathematical projections of audio signals. A DJ looking at a CDJ screen or prep software sees familiar musical tools, while a DSP engineer sees filterbanks and Fourier transforms.

Use this table to connect the physical math to DJ booth practice, and discuss the open terminology with your instructor during a feedback session.

| DJ Concept / Terminology | Domain | Physical DSP Implementation |
|---|---|---|
| **"3-Band RGB Waveform"** *(The Lows, Mids, & Highs)* | Time Domain (Colored Envelope) | **Illustrative 3-Band Butterworth IIR Filterbank + RMS Envelope Pooling**: Audio is split into Low (<250 Hz, Cyan), Mid (250–2500 Hz, Amber), and High (>=2500 Hz, Blue), followed by 256-sample RMS envelope pooling. *(Note: Because the blue band spans 2.5–22.05 kHz, a 16 kHz cutoff barely changes the blue height, making this broad-band view a poor tool for investigating high-frequency cutoffs).*|
| EQ | Frequency Domain (1D Curve) | **Welch Averaged Power Spectral Density (PSD)**: DJs often refer to frequency response and filtering as "EQs". |
|Spek View / Transcode Heatmap| Joint Time-Frequency Domain (2D Heatmap) | **2D Short-Time Fourier Transform (STFT)**: Sliding window FFT mapping time (x-axis) vs. frequency bins up to 22.05 kHz (y-axis), with color intensity indicating decibel power (dBFS). Clearly reveals horizontal cutoff voids. |
