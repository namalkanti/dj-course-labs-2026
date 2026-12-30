Part 3 showed that one global BPM cannot stay aligned with a changing performance. We now replace that single estimate with a **time-varying tempogram**.

A tempogram is a heatmap with:

- **Time** on the horizontal axis.
- **Candidate tempo (BPM)** on the vertical axis.
- **Periodicity strength** represented by color.

At each analysis window, we examine which beat periods are strongly supported by the onset envelope. Following the strongest appropriate candidate produces a **tempo ridge**: an estimated BPM trajectory rather than one number for the whole recording. Parabolic interpolation between adjacent lag bins lets the ridge represent tempo changes smaller than the raw bin spacing.
