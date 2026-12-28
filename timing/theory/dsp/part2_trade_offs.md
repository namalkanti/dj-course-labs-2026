### D: Parameter Trade-Offs
- **Search Bounds ($[\text{min\_bpm}, \text{max\_bpm}] = [60, 200]$)**: Restricts the lag search window. If `min_bpm` is set too low ($< 40$), the peak picker risks locking onto 2-bar or 4-bar phrase cycles. If `max_bpm` is set too high ($> 240$), 16th-note drum rolls can trigger octave-doubling errors.
- **Prior Width ($\sigma_{\text{oct}} = 1.0$)**: Controls selectivity. A narrower prior ($\sigma=0.5$) aggressively forces dance tempos toward 120 BPM, while a wider prior ($\sigma \ge 1.5$) behaves almost like unweighted physical correlation.
