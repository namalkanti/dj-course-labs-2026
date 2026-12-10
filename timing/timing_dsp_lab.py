import marimo

__generated_with = "0.25.1"
app = marimo.App(width="medium")


@app.cell(hide_code=True)
def init_marimo():
    import inspect
    import marimo as mo

    # NOTE: These dependencies will be uncommented when building the Part 5 visualizer.
    # import io
    # import matplotlib.pyplot as plt
    # import numpy as np
    # from dj_dsp.timing_data import (
    #     Meter,
    #     MeterResult,
    #     OnsetEnvelope,
    #     TemporalBeatAlignment,
    #     TempoResult,
    # )

    from dj_dsp.timing_naive import (
        align_beats,
        compute_onset_envelope,
        detect_meter,
        estimate_tempo,
    )

    # def fig_to_image(fig, dpi=100):
    #     buf = io.BytesIO()
    #     fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight")
    #     plt.close(fig)
    #     buf.seek(0)
    #     return mo.image(buf.read(), rounded=True)
    return (
        align_beats,
        compute_onset_envelope,
        detect_meter,
        estimate_tempo,
        inspect,
        mo,
    )


@app.cell(hide_code=True)
def render_header(mo):
    mo.md(r"""
    # DSP Lab: First-Principles MIR Timing Engines

    *From-scratch NumPy implementation of transient extraction (spectral flux), autocorrelation tempo estimation (Wiener–Khinchin), metric discrimination ($4/4$ vs $3/4$), and dynamic programming beat alignment (Ellis trellis).*
    """)
    return


@app.cell(hide_code=True)
def render_constants_reference(mo):
    mo.md(r"""
    ### Named Constants & Physical Parameters

    In digital audio signal processing, algorithms are highly sensitive to windowing and temporal resolution trade-offs. The parameters hoisted at the top of this module reflect specific physical and perceptual choices:

    | Constant | Value | Physical & DSP Significance |
    | :--- | :--- | :--- |
    | `DEFAULT_N_FFT` | `2048` | Window length in audio samples ($\approx 46.4\text{ ms}$ at $44.1\text{ kHz}$). Yields a frequency bin resolution of $\Delta f = \frac{f_s}{N} \approx 21.5\text{ Hz}$, resolving bass harmonics. |
    | `DEFAULT_HOP_LENGTH` | `512` | Frame step ($\approx 11.6\text{ ms}$ at $44.1\text{ kHz}$), yielding an envelope frame rate of $f_{\text{env}} = \frac{f_s}{H} \approx 86.13\text{ fps}$. Sufficiently fast to resolve $1/16\text{th}$-note transients. |
    | `LOG_COMPRESSION_FACTOR` | `100.0` | Multiplier $\gamma$ in $\log(1 + \gamma \cdot \|X\|)$. Compresses linear acoustic power so high-energy bass kicks do not drown out midrange snares and high-frequency cymbal attacks. |
    | `DEFAULT_MIN_BPM` | `60.0` | Minimum plausible musical tempo ($1.0\text{ Hz}$ or $86.13\text{ frames}$ period). Bounds the autocorrelation search to prevent low-frequency drift artifacts. |
    | `DEFAULT_MAX_BPM` | `200.0` | Maximum plausible musical tempo ($3.33\text{ Hz}$ or $25.84\text{ frames}$ period). Avoids capturing fast instrument vibratos or sub-beat rolls. |
    | `DEFAULT_PRIOR_BPM` | `120.0` | Perceptual resonance center $B_0$ (human motor preference for foot tapping). Breaks octave ambiguities (halftime vs doubletime). |
    | `DEFAULT_PRIOR_STD_OCTAVES` | `1.0` | Standard deviation $\sigma$ of the log-normal tempo prior. One octave width smoothly penalizes $<60\text{ BPM}$ and $>240\text{ BPM}$. |
    | `BAR_BEATS_THREE_FOUR` | `3` | Number of quarter notes per measure in triple meter ($3/4$ waltz downbeat lag at $3\tau_0$). |
    | `BAR_BEATS_FOUR_FOUR` | `4` | Number of quarter notes per measure in standard dance music ($4/4$ downbeat lag at $4\tau_0$). |
    | `LAG_SEARCH_TOLERANCE_FRACTION`| `0.125`| $\pm 1/8\text{th}$ beat search window ($\pm 0.125 \cdot \tau_0$) around nominal bar lags to account for fractional frame rounding and swing. |
    | `AUTOCORR_SMOOTHING_SIGMA_FRAMES` | `1.2` | Standard deviation of 1D Gaussian kernel applied across autocorrelation lags, smoothing discrete frame quantization across peaks. |
    | `NUMERICAL_EPSILON` | `1e-9` | Guard constant preventing division-by-zero errors in energy ratios and normalization denominators. |
    """)
    return


@app.cell(hide_code=True)
def render_part1_heading(mo):
    mo.md(r"""
    ## I: Transient Extraction via Half-Wave Rectified Spectral Flux
    """)
    return


@app.cell(hide_code=True)
def render_explanation(mo):
    mo.md(r"""
    ### I-A: High-Level Overview
    To detect musical tempo and rhythm, we first isolate percussive transients (kick onsets, snare hits, hi-hat taps) from continuous audio. A pure waveform amplitude envelope is insufficient because low-frequency bass notes sustain high energy even when no new transient occurs. Instead, we measure spectral flux: the rate of change of magnitude across frequency bins over short time windows.
    """)
    return


@app.cell(hide_code=True)
def render_part1_theory(mo):
    mo.md(r"""
    ### I-B: Mathematics

    To locate rhythmic events in raw continuous audio, we extract a 1D **onset strength envelope** $SF(n)$ using the Short-Time Fourier Transform (STFT).

    ### Mathematical Formulation
    1. **Centered Zero-Padding & Framing**: For window size $N$ and hop size $H$, the continuous signal $x[t]$ is centered and framed:
       $$x_n[m] = x[n \cdot H + m] \cdot w[m], \quad m = 0, \dots, N-1$$
       where $w[m]$ is a symmetric Hann window.

    2. **Magnitude Spectrogram & Log Compression**:
       $$X(n, k) = \sum_{m=0}^{N-1} x_n[m] e^{-j 2\pi k m / N}$$
       To match human auditory perception of loudness and prevent high-energy low frequencies (kicks) from totally masking high-frequency transients (hi-hats, snare snaps), we apply logarithmic dynamic range compression:
       $$\Lambda(n, k) = \log\left(1 + \gamma \cdot |X(n, k)|\right), \quad \gamma = 100$$

    3. **Half-Wave Rectification**: We take the first-order difference across consecutive time frames and keep only positive energy increases (surges):
       $$SF(n) = \sum_{k=0}^{K-1} \max\left(0, \Lambda(n, k) - \Lambda(n-1, k)\right)$$
       where decaying sounds (reverberation, cymbal sustain) yield $\Delta \le 0$ and are discarded.
    """)
    return


@app.cell(hide_code=True)
def render_part1_code(compute_onset_envelope, inspect, mo):
    mo.accordion({
        "View Implementation: compute_onset_envelope (from-scratch NumPy)": mo.md(
            f"```python\n{inspect.getsource(compute_onset_envelope)}\n```"
        )
    })
    return


@app.cell(hide_code=True)
def render_discoveries(mo):
    mo.md(r"""
    ### I-C: Personal Analysis & Learnings
    1. **Log Dynamic Range Compression is Essential**: Without logarithmic compression ($\log(1 + 100 \cdot |X|)$), kick drum energy dwarfs snares and cymbals 100:1. The autocorrelation would lock onto 2-beat kick intervals instead of human-perceived pulse.
    2. **Centered Framing**: Centering the first STFT window at $t=0$ with reflection padding ensures that sharp attack transients occurring at the exact start of a track are not truncated.
    """)
    return


@app.cell(hide_code=True)
def render_trade_offs(mo):
    mo.md(r"""
    ### I-D: Parameter Trade-Offs
    - **Window Length ($N=2048 \approx 46.4\text{ ms}$)**: Balances frequency resolution ($\approx 21.5\text{ Hz}$) needed to resolve sub-bass vs time smearing.
    - **Hop Length ($H=512 \approx 11.6\text{ ms}$)**: Frame rate of $\approx 86.13\text{ fps}$ provides sub-12ms temporal accuracy, well within the $\sim 20\text{–}30\text{ ms}$ perceptual human threshold for rhythmic synchronization.
    """)
    return


@app.cell(hide_code=True)
def render_part2_heading(mo):
    mo.md(r"""
    ## II: Global Tempo Estimation via Wiener–Khinchin Autocorrelation
    """)
    return


@app.cell(hide_code=True)
def render_part2_overview(mo):
    mo.md(r"""
    ### II-A: High-Level Overview
    Once percussive onsets are extracted into a 1D envelope, the fundamental musical pulse emerges as periodic spikes. Rather than measuring peak-to-peak distance frame-by-frame (which is susceptible to missed hits and syncopations), we compute the global autocorrelation function. Periodic repetition across beats reinforces a strong peak at the primary inter-beat lag $\tau_0$, which maps inversely to beats per minute (BPM).
    """)
    return


@app.cell(hide_code=True)
def render_part2_theory(mo):
    mo.md(r"""
    ### II-B: Mathematics

    The inter-beat interval corresponds to the dominant lag $\tau_0$ of the onset envelope's autocorrelation sequence $R_{ee}(\tau)$.

    ### Mathematical Formulation
    1. **Autocorrelation via Wiener–Khinchin Theorem**:
       Direct time-domain convolution is $\mathcal{O}(N^2)$. By the Wiener–Khinchin theorem, the autocorrelation of a wide-sense stationary process equals the inverse Fourier transform of its power spectral density:
       $$R_{ee}(\tau) = \mathcal{F}^{-1}\left( |\mathcal{F}(e - \bar{e})|^2 \right)$$
       where $e - \bar{e}$ is the zero-mean onset envelope padded to the next power of 2 ($N_{\text{padded}} \ge 2N - 1$) to prevent circular convolution (time-domain aliasing).

    2. **BPM to Frame Lag Conversion**:
       For audio sampled at $f_s$ with hop length $H$, the envelope frame rate is $f_{\text{env}} = \frac{f_s}{H}$. An inter-beat lag $\tau$ frames maps to BPM:
       $$\text{BPM}(\tau) = \frac{60 \cdot f_{\text{env}}}{\tau} = \frac{60 \cdot f_s}{\tau \cdot H}$$

    3. **Log-Normal Perceptual Tempo Prior**:
       Human listeners exhibit a natural motor preference for foot-tapping near 120 BPM. Without guidance, an autocorrelation peak picker can easily suffer octave confusion, choosing 60 BPM (half-time) or 240 BPM (double-time). To mimic human perception, candidate lags are weighted by a Gaussian prior in log-BPM space:
       $$w(\tau) = \exp\left( -\frac{1}{2} \left( \frac{\log_2(\text{BPM}(\tau) / B_0)}{\sigma_{\text{oct}}} \right)^2 \right)$$
       where $B_0 = 120\text{ BPM}$ and $\sigma_{\text{oct}} = 1.0\text{ octave}$.
    """)
    return


@app.cell(hide_code=True)
def render_part2_code(estimate_tempo, inspect, mo):
    mo.accordion({
        "View Implementation: estimate_tempo (Wiener–Khinchin + Prior)": mo.md(
            f"```python\n{inspect.getsource(estimate_tempo)}\n```"
        )
    })
    return


@app.cell(hide_code=True)
def render_part2_learnings(mo):
    mo.md(r"""
    ### II-C: Personal Analysis & Learnings
    1. **Wiener–Khinchin Algorithmic Efficiency**: Direct lag summation over a 3-minute envelope ($N \approx 15{,}500$ frames) requires $\sim 2.4 \times 10^8$ operations. Using the FFT and IFFT via Wiener–Khinchin computes all lags simultaneously in under $2\text{ ms}$. Power-of-2 zero-padding ($N_{\text{fft}} \ge 2N - 1$) is physically mandatory; omitting it causes circular wrap-around where large-lag events correlate with initial transients.
    2. **Priors vs. Pure Physics on Real Audio (DragonForce vs. CloZee)**:
       - On *CloZee – Secret Place* (92.3 BPM downtempo), raw unweighted autocorrelation and prior-weighted autocorrelation agree identically at 92.29 BPM in 4/4 meter.
       - On *DragonForce – Through The Fire And Flames* (200 BPM power metal), unweighted raw autocorrelation correctly captures the true 200 BPM double-kick fundamental as peak #1 ($1.88 \times 10^7$). However, librosa's built-in 120 BPM log-normal prior penalizes 200 BPM and forces the estimate down to 132.5 BPM (triplet sweep-picking harmonic).
       - **Takeaway**: Perceptual priors optimize the common case (115–130 BPM dance music) but introduce systematic blind spots at the genre margins unless the user tunes `start_bpm`.
    """)
    return


@app.cell(hide_code=True)
def render_part2_trade_offs(mo):
    mo.md(r"""
    ### II-D: Parameter Trade-Offs
    - **Search Bounds ($[\text{min\_bpm}, \text{max\_bpm}] = [60, 200]$)**: Restricts the lag search window. If `min_bpm` is set too low ($< 40$), the peak picker risks locking onto 2-bar or 4-bar phrase cycles. If `max_bpm` is set too high ($> 240$), 16th-note drum rolls can trigger octave-doubling errors.
    - **Prior Width ($\sigma_{\text{oct}} = 1.0$)**: Controls selectivity. A narrower prior ($\sigma=0.5$) aggressively forces dance tempos toward 120 BPM, while a wider prior ($\sigma \ge 1.5$) behaves almost like unweighted physical correlation.
    """)
    return


@app.cell(hide_code=True)
def render_part3_heading(mo):
    mo.md(r"""
    ## III: Bar & Meter Discrimination via Multi-Lag Prominence Ratio
    """)
    return


@app.cell(hide_code=True)
def render_part3_overview(mo):
    mo.md(r"""
    ### III-A: High-Level Overview
    Once the primary beat interval $\tau_0$ is known, we must determine the measure (bar) structure. In Western music, the downbeat (beat 1) typically carries physical and acoustic emphasis (kick drum accent, harmonic root transition). In $4/4$ quadruple meter, this downbeat accent repeats every 4 beats ($4\tau_0$). In $3/4$ triple meter (waltz), it repeats every 3 beats ($3\tau_0$). By comparing autocorrelation energy at $4\tau_0$ versus $3\tau_0$, we classify the track's meter.
    """)
    return


@app.cell(hide_code=True)
def render_part3_theory(mo):
    mo.md(r"""
    ### III-B: Mathematics

    ### Mathematical Formulation
    1. **Unbiased Autocorrelation Normalization**:
       Raw autocorrelation sums over overlapping frames. For lag $\tau$, only $N - \tau$ terms contribute, causing raw autocorrelation to decay linearly toward zero at larger lags. At bar-scale lags ($3\tau_0 \approx 130$ frames vs $4\tau_0 \approx 172$ frames), the raw energy at $4\tau_0$ is artificially depressed solely due to window shrinkage. We correct this by applying unbiased normalization:
       $$R_{\text{unbiased}}(\tau) = \frac{R(\tau)}{N - \tau}$$

    2. **Fractional Lag Sampling & Gaussian Smoothing**:
       Since continuous tempo does not divide evenly into discrete sample frames (e.g., 128 BPM yields $\tau_0 \approx 40.37$ frames), bar lags $3\tau_0 \approx 121.1$ and $4\tau_0 \approx 161.5$ fall between integer frame indices. We apply 1D Gaussian blurring ($\sigma = 1.2$ frames) and search a local window $[\lfloor k\tau_0 \rfloor - r, \lceil k\tau_0 \rceil + r]$ with search radius $r = \text{round}(0.125 \cdot \tau_0)$.

    3. **Meter Prominence Ratio**:
       $$\rho = \frac{\max_{\tau \in \text{win}(4\tau_0)} R_{\text{unbiased}}(\tau)}{\max_{\tau \in \text{win}(3\tau_0)} R_{\text{unbiased}}(\tau)}$$
       - If $\rho > 1 + \epsilon \implies \text{Meter.FOUR\_FOUR}$
       - If $\rho < 1 - \epsilon \implies \text{Meter.THREE\_FOUR}$
       - Otherwise $\implies \text{Confidence} \approx 0$ (ambiguous/polyrhythmic)
    """)
    return


@app.cell(hide_code=True)
def render_part3_code(detect_meter, inspect, mo):
    mo.accordion({
        "View Implementation: detect_meter (Harmonic Lag Prominence)": mo.md(
            f"```python\n{inspect.getsource(detect_meter)}\n```"
        )
    })
    return


@app.cell(hide_code=True)
def render_part3_learnings(mo):
    mo.md(r"""
    ### III-C: Personal Analysis & Learnings
    1. **Unbiased Normalization is Mandatory**: Without dividing by $(N - \tau)$, the linear window decay penalizes $4\tau_0$ more than $3\tau_0$, biasing the ratio downward and occasionally causing syncopated 4/4 tracks to be misclassified as 3/4.
    2. **Discrete Frame Quantization**: At high frame rates or non-integer BPMs, discrete frame rounding can split energy between two adjacent bins. Gaussian smoothing ($\sigma=1.2$) bridges this discrete sampling gap without flattening distinct harmonic peaks.
    """)
    return


@app.cell(hide_code=True)
def render_part3_trade_offs(mo):
    mo.md(r"""
    ### III-D: Parameter Trade-Offs
    - **Tolerance Margin ($\epsilon = 0.05$)**: Requires a $5\%$ energy difference between 4-beat and 3-beat peaks before making a confident call. A smaller $\epsilon$ risks flipping on polyrhythmic snares; a larger $\epsilon$ leaves legitimate subtle waltzes unclassified.
    - **Search Window Radius ($r = 0.125 \cdot \tau_0$)**: Allows $\pm 1/8\text{th}$ beat flexibility for swing and slight tempo variations while preventing overlap between the 3-beat and 4-beat search windows.
    """)
    return


@app.cell(hide_code=True)
def render_part4_heading(mo):
    mo.md(r"""
    ## IV: Dynamic Programming Beat Tracking (Ellis Trellis)
    """)
    return


@app.cell(hide_code=True)
def render_part4_overview(mo):
    mo.md(r"""
    ### IV-A: High-Level Overview
    Real human performances and vinyl records exhibit natural timing fluctuation (rubato, drummer swing, tape wow/flutter). A rigid static grid $t_m = t_0 + m \cdot \tau_0$ drifts out of phase within a few bars. Dynamic beat tracking treats beat detection as an optimization problem: place beats on strong physical transients while penalizing rapid changes in the inter-beat interval.
    """)
    return


@app.cell(hide_code=True)
def render_part4_theory(mo):
    mo.md(r"""
    ### IV-B: Mathematics

    ### Mathematical Formulation (Ellis 2007)
    Given target beat interval $\tau_0$ and onset strength $O[t]$, the cumulative score $D[t]$ of placing a beat at frame $t$ obeys the 1D Bellman recurrence:

    $$D[t] = O[t] + \max_{\tau} \left( D[t - \tau] - \alpha \cdot \left( \log_2 \frac{\tau}{\tau_0} \right)^2 \right)$$

    Where:
    - $O[t]$ rewards placing beats on sharp transient attacks.
    - $-\alpha \cdot (\log_2(\tau / \tau_0))^2$ acts as a log-quadratic spring penalizing deviations from nominal period $\tau_0$.
    - Backpointer array $P[t] = \arg\max_{\tau} (\dots)$ records the optimal predecessor frame, enabling backwards traceback from $\arg\max_t D[t]$.
    """)
    return


@app.cell(hide_code=True)
def render_part4_code(align_beats, inspect, mo):
    mo.accordion({
        "View Implementation: align_beats (DP Trellis Recursion)": mo.md(
            f"```python\n{inspect.getsource(align_beats)}\n```"
        )
    })
    return


@app.cell(hide_code=True)
def render_part4_learnings(mo):
    mo.md(r"""
    ### IV-C: Personal Analysis & Learnings
    1. **Transition Penalty as a Rubber Band**: The logarithmic penalty parameter $\alpha$ acts like mechanical spring stiffness. If $\alpha$ is too high ($\ge 500$), the tracker is virtually rigid and fails to adapt to human drift. If $\alpha$ is too low ($\le 10$), the tracker chases secondary off-beat snares and 16th-note fills.
    2. **Non-Causality vs. Live DJ Hardware**: DP trellis requires a forward pass $D[t]$ followed by backwards traceback $P[t]$, making it an offline, non-causal algorithm. Live DJ hardware (Pioneer CDJ / Rekordbox performance mode) cannot run backwards traceback on live audio; they use causal phase-locked loops (PLL) with inertia buffers instead.
    """)
    return


@app.cell(hide_code=True)
def render_part4_trade_offs(mo):
    mo.md(r"""
    ### IV-D: Parameter Trade-Offs
    - **Transition Weight ($\alpha \approx 50\text{–}100$)**: Balances local transient fidelity against global tempo stability.
    - **Search Window ($[\tau_0 / 2, 2\tau_0]$)**: Restricting predecessor search to half-beat and double-beat bounds prevents traceback cycles from skipping entire beats or latching onto sub-beat subdivisions.
    """)
    return


@app.cell(hide_code=True)
def render_part5_visualizer(mo):
    mo.md(r"""
    ## Part 5: Interactive Step-Through & Visualizer

    *(Interactive inspection cards and signal dropdowns will be wired here for exploratory playback).*
    """)
    return


if __name__ == "__main__":
    app.run()
