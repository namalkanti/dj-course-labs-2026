### B: Mathematics

To locate rhythmic events in raw continuous audio, we extract a 1D **onset strength envelope** $SF(n)$ using the Short-Time Fourier Transform (STFT).

---

#### 1. Centered Zero-Padding & Framing
For window size $N$ and hop size $H$, the continuous signal $x[t]$ is centered and framed:

$$x_n[m] = x[n \cdot H + m] \cdot w[m], \quad m = 0, \dots, N-1$$

- $n$ is the time frame index (advancing in time by hop size $H$ audio samples).
- $m$ is the local sample index within the window.
- $w[m]$ is a symmetric Hann window tapering the edges smoothly to zero, preventing boundary discontinuities from creating high-frequency spectral leakage.

#### 2. Magnitude Spectrogram & Log Compression
We compute the discrete Fourier transform for each frame:

$$X(n, k) = \sum_{m=0}^{N-1} x_n[m] e^{-j 2\pi k m / N}$$

where $k$ is the frequency bin index. We then apply logarithmic dynamic range compression:

$$\Lambda(n, k) = \log\left(1 + \gamma \cdot |X(n, k)|\right), \quad \gamma = 100$$

**Hearing perceives proportional ratios, not absolute magnitude differences.** A sub-bass kick carries massive physical amplitude compared to a hi-hat:

```text
Linear Magnitude |X|:   Kick:   1000 → 1200  (Δ = +200)  ← 10x larger, drowns out everything!
                        Hi-hat:   10 →   30  (Δ = +20)   ← ignored

After Log:              Kick:   log(1200) - log(1000) = log(1.2) ≈ +0.08
                        Hi-hat: log(30)   - log(10)   = log(3.0) ≈ +0.48  ← attack preserved!
```

- **Turns ratios into differences**: $\log A - \log B = \log(A/B)$. Proportional surges in quiet, high-frequency transients now produce spikes just as prominent as low-end kicks.
- **The $+1$**: Ensures silence remains zero ($\log(1) = 0$) rather than dropping to $-\infty$.

#### 3. Half-Wave Rectification & Bin Summation

$$SF(n) = \sum_{k=0}^{K-1} \max\left(0, \Lambda(n, k) - \Lambda(n-1, k)\right)$$

- **Only keep positives ($\max(0, \Delta)$)**: We only care about newly introduced sounds ($\Delta > 0$). When a drum hit or note rings out and decays, $\Delta \le 0$; these negative drops are irrelevant to transient detection and are clamped to 0.
- **Sum across all bins $k$**: Since we only care *when* an event occurs rather than *which* specific note was played, individual frequencies do not matter. We sum across all bins to collapse the 2D time-frequency slice into a single 1D onset strength scalar $SF(n)$ at frame $n$.
