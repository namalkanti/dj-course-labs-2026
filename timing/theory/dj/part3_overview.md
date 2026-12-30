A conventional beat tracker often summarizes an entire track with **one BPM estimate**. That is useful when the tempo is stable, but a single number cannot represent a drummer who gradually speeds up.

We now run a naive global beat tracker over the complete synthetic recording and construct a fixed grid from its estimated tempo. Every dashed green line marks one target beat of that grid. The orange lines and offset boxes highlight actual drum onsets from the synthesis ground truth.

Using known onset times isolates the failure of the static-grid **model** from errors in onset detection. Watch the spacing between the dashed grid and the drum transients:

- At the beginning, the estimated grid pulls away from the original timing.
- As the drummer accelerates, each small timing error accumulates into a visibly larger offset.
- By the later beats, mixing another track against this grid could produce flamming or distinct double hits instead of aligned transients.

A whole-track estimate may land near some representative tempo, but it cannot remain aligned everywhere. The useful observation here is the **growing offset grid**, not another abstract error curve. Part 4 introduces time-varying tempo estimation to address that failure.
