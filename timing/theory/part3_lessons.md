### C: Personal Analysis & Lessons
1. **Unbiased Normalization is Mandatory**: Without dividing by $(N - \tau)$, the linear window decay penalizes $4\tau_0$ more than $3\tau_0$, biasing the ratio downward and occasionally causing syncopated 4/4 tracks to be misclassified as 3/4.
2. **Discrete Frame Quantization**: At high frame rates or non-integer BPMs, discrete frame rounding can split energy between two adjacent bins. Gaussian smoothing ($\sigma=1.2$) bridges this discrete sampling gap without flattening distinct harmonic peaks.
3. **Unreliable**: This is extremely difficult to be precise about, we can try to approximate here but it should be understood that his implementation is not always reliable.
