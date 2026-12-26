### B: Mathematics

---

#### 1. The Dynamic Programming State
At every audio frame $t$, we ask:
> *"If a beat lands at frame $t$, what is the highest possible score accumulated from the start of the track up to here?"*

We store this cumulative score in an array $D[t]$.

#### 2. The Recurrence (Bellman Equation)
For a beat to land at frame $t$, the *previous* beat must have occurred at some earlier frame $t - \tau$. We sweep candidate gaps $\tau$ across a search window roughly one beat ago:

$$D[t] = O[t] + \max \Big\{ D[t - \tau] - \text{Penalty}(\tau) \;\Big|\; \tau \in [\tau_0 / 2, \; 2\tau_0] \Big\}$$

- **Local Transient Reward $O[t]$**: The onset strength at frame $t$. High if a drum hits here; low if silent.
- **Search Window $\tau \in [\tau_0 / 2, \; 2\tau_0]$**: We sweep candidate predecessor frames between half a beat and two beats in the past.
- **Candidate Score**: For each past candidate $t - \tau$, take its accumulated score $D[t - \tau]$ and subtract the spring penalty for deviating from $\tau_0$.
- **The $\max \{ \dots \}$**: Selects the predecessor frame that gives the highest combined score.

#### 3. The Log-Quadratic "Spring" Penalty
$$\text{Penalty}(\tau) = \alpha \cdot \left( \log_2 \frac{\tau}{\tau_0} \right)^2$$

- If the gap matches the expected beat interval ($\tau = \tau_0$), $\log_2(1) = 0 \implies \textbf{zero penalty}$.
- **Why $\log_2$?** Double-spacing ($\tau = 2\tau_0$) and half-spacing ($\tau = \tau_0 / 2$) are penalized symmetrically.
- **Spring stiffness $\alpha$**: Higher $\alpha$ acts like a stiff steel rod (rigid grid); lower $\alpha$ acts like a loose rubber band (chases every local transient).

#### 4. Traceback (Extracting the Final Beat Grid)
During the forward pass, we record which predecessor frame gave the winning score:

$$P[t] = t - \tau^* \quad \text{(where } \tau^* \text{ is the winning lag)}$$

At the end of the song:
1. Pick the highest scoring frame near the end: $\text{beat}_{\text{last}} = \arg\max_t D[t]$.
2. Follow the pointers backwards: $P[\text{beat}_{\text{last}}] \to P[\dots]$ until reaching $t = 0$.
3. Reverse the sequence to obtain the final phase-locked beat times.
