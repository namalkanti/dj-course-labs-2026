### B: Mathematics

The inter-beat period corresponds to the offset (lag $\tau$) that produces the strongest peak in the onset envelope's autocorrelation $R(\tau)$.

---

#### 1. Fast Autocorrelation via Wiener–Khinchin
Directly sliding an $N$-frame envelope against itself for every offset $\tau$ takes $\mathcal{O}(N^2)$ operations ($\sim 2 \times 10^8$ multiplies for a 3-minute track).

Instead, we use the property that **convolution in time equals multiplication in frequency**:

$$R(\tau) = \mathcal{F}^{-1}\left( |\mathcal{F}(e - \bar{e})|^2 \right)$$

- **The signal $e$**: The 1D spectral flux envelope $SF(n)$ from Section I.
- **Subtracting the mean ($e - \bar{e}$)**: Removes the flat DC baseline so only rhythmic spikes produce correlation.
- **Square in frequency ($|\mathcal{F}|^2$)**: FFT $\to$ square magnitudes $\to$ IFFT. This computes correlation scores for **all offsets $\tau$ simultaneously** in $\mathcal{O}(N \log N)$ ($<2\text{ ms}$).
- **Zero-padding ($2N-1$)**: Padded with trailing zeros to prevent circular convolution (stops the end of the song from wrapping around into the start).

#### 2. Converting Frame Offset (Lag $\tau$) to BPM
Each STFT frame steps forward by $H$ audio samples, so each frame represents $\Delta t = \frac{H}{f_s}$ seconds.

If the correlation peaks at offset $\tau$ frames, the beat interval in seconds is $T_{\text{beat}} = \tau \cdot \frac{H}{f_s}$. Converting period in seconds to beats per minute:

$$\text{BPM}(\tau) = \frac{60}{T_{\text{beat}}} = \frac{60 \cdot f_s}{\tau \cdot H}$$

#### 3. Log-Normal Tempo Prior (Octave Ambiguity vs. Heuristic Bias)
Autocorrelation naturally exhibits harmonic peaks: if a track has beats at $\tau_0$ (120 BPM), it *also* peaks at $2\tau_0$ (60 BPM, halftime) and $\tau_0/2$ (240 BPM, doubletime). If a kick drum only plays on beats 1 and 3, the 60 BPM peak can actually be taller than 120 BPM.

To resolve this, we weight candidate lags by a Gaussian centered at a human foot-tapping prior ($B_0 = 120\text{ BPM}$) in log-tempo space:

$$w(\tau) = \exp\left( -\frac{1}{2} \left( \frac{\log_2(\text{BPM}(\tau) / B_0)}{\sigma_{\text{oct}}} \right)^2 \right)$$

```text
Weight w(BPM)
 1.0 |                .---. (120 BPM: peak weight = 1.0)
     |               /     \
 0.6 |     .--------'       '--------. (60 & 240 BPM: 1 octave away ≈ 0.6)
     |    /                           \
 0.1 |---'                             '--- (30 & 480 BPM: suppressed)
     +---------------------------------------> Log-BPM
         30       60       120      240      480
```

- **Why $\log_2$?** Musical tempo perception is octave-based. Halving to 60 BPM and doubling to 240 BPM are both 1 octave away and penalized equally.
- **The Trade-Off / Failure Mode**: While this stabilizes typical 115–130 BPM dance music, it is a heuristic, not physics. For extreme tempos (e.g. 200 BPM power metal or 174 BPM drum & bass), the 120 BPM prior penalizes the true fundamental and forces the detector into spurious subharmonics.
