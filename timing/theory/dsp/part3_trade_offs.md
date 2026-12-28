### D: Parameter Trade-Offs
- **Tolerance Margin ($\epsilon = 0.05$)**: Requires a $5\%$ energy difference between 4-beat and 3-beat peaks before making a confident call. A smaller $\epsilon$ risks flipping on polyrhythmic snares; a larger $\epsilon$ leaves legitimate subtle waltzes unclassified.
- **Search Window Radius ($r = 0.125 \cdot \tau_0$)**: Allows $\pm 1/8\text{th}$ beat flexibility for swing and slight tempo variations while preventing overlap between the 3-beat and 4-beat search windows.
