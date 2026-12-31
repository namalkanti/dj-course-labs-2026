### A: High-Level Overview
Once we have the spectral flux showing when new sounds are introduced, we want to find the tempo (BPM).

A naive approach would be to measure the time distance between adjacent spikes. But in real music, that fails immediately:
- **Syncopation**: Snares or hi-hats land on 8th-note or 16th-note offbeats.
- **Missed hits & variations**: Kicks drop out during breakdowns or leave beats empty.

Because of this irregularity, individual interval measurements are noisy and inconsistent. Instead, we compute the **autocorrelation** of the spectral flux—sliding the spike train against a delayed copy of itself.

At arbitrary offsets, spikes mostly hit silence or misalign. But when the offset equals the true underlying beat period, repeated hits across bars line up and reinforce each other simultaneously. Even with syncopation and missed hits, the true beat interval produces the strongest overall correlation peak.
