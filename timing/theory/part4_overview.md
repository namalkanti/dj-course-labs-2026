### A: High-Level Overview
Section II gave us the **global average tempo** $\tau_0$. But applying a single rigid grid ($t_m = t_0 + m \cdot \tau_0$) fails on real music:

- **Tempo Drift**: Live drummers, analog vinyl, and tempo ramps speed up and slow down. A rigid grid drifts completely out of phase within a few bars.
- **Syncopation & Fills**: Greedily picking the loudest local spikes doesn't work either—it gets tricked by offbeat snares and 16th-note rolls.

**Dynamic Programming (DP)** solves this as a balancing act:
1. **Local Reward**: Place beats on strong physical transient spikes (from Section I).
2. **Global Spring Penalty**: Penalize the spacing between consecutive beats whenever it stretches or compresses away from $\tau_0$.
