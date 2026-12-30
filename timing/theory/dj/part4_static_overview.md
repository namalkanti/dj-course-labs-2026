### Experiment B: exact static onsets, imperfect estimates

This separate example contains mathematically exact clicks at **133 BPM**. The static grid does not jitter at all. Nevertheless, the estimated ridge moves slightly around 133 BPM.

That small movement is **estimator jitter**, caused by analysis errors. This distinction matters for beatmatching: even a perfectly static track can produce slightly unstable tempo readings, so chasing every small displayed fluctuation can be counterproductive. This is why we don't want to always apply dynamic as a default.
