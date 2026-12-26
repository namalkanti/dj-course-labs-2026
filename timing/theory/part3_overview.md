### A: High-Level Overview
Once we know the beat interval $\tau_0$, how do we know if it's a **4/4 dance track** or a **3/4 waltz**?

Musical bars start on a **downbeat** (beat 1), which carries the heaviest physical hit (kick accent, bass note change):
- **4/4 meter**: Downbeats repeat every **4 beats** ($4\tau_0$).
- **3/4 meter**: Downbeats repeat every **3 beats** ($3\tau_0$).

Since autocorrelation measures self-similarity at any offset, we check which offset has a stronger correlation peak: $4\tau_0$ or $3\tau_0$. Their ratio tells us the meter.
