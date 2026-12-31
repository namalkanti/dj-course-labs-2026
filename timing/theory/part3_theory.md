### B: Mathematics

---

#### 1. Normalizing for Overlap Shrinkage
When you slide a track by lag $\tau$, the two copies only overlap by $N - \tau$ frames:

```text
Lag 0:    [=========== N frames ===========]
          [=========== N frames ===========]
          Overlap = N frames (sum of N terms)

Lag τ:    [=========== N frames ===========]
                  [=========== N frames ===========]
                  |←-- Overlap = N - τ frames ---→| (fewer terms summed!)
```

As lag $\tau$ increases, the overlap window shrinks, meaning **fewer numbers are being added together in the sum**. This causes the raw correlation to naturally decay toward zero at larger lags.

Since $4\tau_0$ is a longer lag than $3\tau_0$, its raw sum is unfairly penalized simply because fewer frames overlap. We divide by the overlap count $(N - \tau)$ so we are comparing the **average correlation per overlapping frame**:

$$R_{\text{norm}}(\tau) = \frac{R(\tau)}{N - \tau}$$

#### 2. Handling Non-Integer Lags (Smoothing & Search Window)
A track's tempo rarely divides into an exact integer number of frames (e.g. 128 BPM is $\tau_0 \approx 40.37$ frames, so $3\tau_0 \approx 121.1$ and $4\tau_0 \approx 161.5$). The true peak sits between discrete array bins.

Instead of checking a single index, we:
- Apply a light 1D Gaussian blur ($\sigma = 1.2$ frames) to smooth discrete sampling jumps.
- Search a small window of radius $r = 0.125 \cdot \tau_0$ ($\pm 1/8\text{th}$ of a beat) around $3\tau_0$ and $4\tau_0$ to grab the true local peak.

#### 3. Meter Prominence Ratio
We find the highest correlation peak in a small window around 4 beats vs 3 beats:

$$\text{peak}_4 = \max \Big\{ R_{\text{norm}}(\tau) \;\Big|\; \tau \in [4\tau_0 - r, \; 4\tau_0 + r] \Big\}$$

$$\text{peak}_3 = \max \Big\{ R_{\text{norm}}(\tau) \;\Big|\; \tau \in [3\tau_0 - r, \; 3\tau_0 + r] \Big\}$$

Then compute their prominence ratio:

$$\rho = \frac{\text{peak}_4}{\text{peak}_3}$$

- **$\rho > 1 + \epsilon$**: Strong 4-beat pulse $\implies$ **4/4** (house, techno, hip-hop)
- **$\rho < 1 - \epsilon$**: Strong 3-beat pulse $\implies$ **3/4** (waltz)
- **In between**: Ambiguous / polyrhythmic (no confident call)
