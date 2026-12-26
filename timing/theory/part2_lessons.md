### C: Personal Analysis & Lessons
**Priors vs. Pure Physics on Real Audio (DragonForce vs. CloZee)**:
- On *CloZee – Secret Place* (92.3 BPM downtempo), raw unweighted autocorrelation and prior-weighted autocorrelation agree identically at 92.29 BPM in 4/4 meter.
- On *DragonForce – Through The Fire And Flames* (200 BPM power metal), unweighted raw autocorrelation correctly captures the true 200 BPM double-kick fundamental as peak #1 ($1.88 \times 10^7$). However, librosa's built-in 120 BPM log-normal prior penalizes 200 BPM and forces the estimate down to 132.5 BPM (triplet sweep-picking harmonic).
- **Takeaway**: Perceptual priors optimize the common case (115–130 BPM dance music) but introduce systematic blind spots at the genre margins unless the user tunes `start_bpm`.
