A conventional beat tracker often summarizes an entire track with **one BPM estimate**. That is useful when the tempo is stable, but a single number cannot represent a drummer who gradually speeds up.

We now run a naive global beat tracker over the complete synthetic recording and construct a fixed grid from its estimated tempo $\hat{b}$. For beat index $k$, the grid time is

$$t_k^{\mathrm{grid}} = k\,\frac{60}{\hat{b}}.$$

We compare those grid times with $t_k^{\mathrm{audio}}$, the known onset times produced during synthesis. Using ground truth here isolates the failure of the static-grid **model** from errors in onset detection.

The cumulative phase error, measured in beats, is

$$e_k = \left(t_k^{\mathrm{grid}} - t_k^{\mathrm{audio}}\right)\frac{\hat{b}}{60}.$$

- $e_k < 0$: the static grid is **early**.
- $e_k > 0$: the static grid is **late**.
- $e_k = 0$: the grid and audio coincide at that beat.

We will inspect the estimated BPM, the phase-error trajectory, and the first point where $|e_k|$ exceeds **0.25 beats**. Beyond that threshold, two grids mixed together can produce audible flamming rather than a small timing correction.

A global estimate near the track's average tempo does not solve the problem. It only changes where the grid crosses the audio: it may be early at one end and late at the other. The time-varying estimation needed to repair this failure is introduced in Part 4.
