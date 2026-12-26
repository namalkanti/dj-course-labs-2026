### A: High-Level Overview

To detect musical tempo and rhythm, we first isolate new sounds (kick onsets, snare hits, hi-hat taps) at the time they are introduced from continuous audio:

1. **New sounds introduce new frequencies**
   A sudden strike introduces energy into frequency bands that were quiet or absent in the preceding instant. We want to locate these exact time points.

2. **Spectrogram reveals frequency appearance over time**
   A spectrogram exposes when new frequencies appear (subject to parameter time-frequency trade-offs). Because we only need to pinpoint *when* events happen, we prioritize time resolution—frequency resolution does not matter here.

3. **Spectral flux measures the change**
   Spectral flux is the frame-to-frame change in energy across frequency bins at a given time step. Because we don't care *which* specific notes were struck, we sum the changes across all frequency bins together, collapsing the 2D time-frequency slice into a single time point.

4. **Half-wave rectification: discard decay**
   We only care about newly introduced sounds, so we keep only positive changes ($\Delta > 0$). When existing frequencies ring out and decay, the energy change is negative; decay does not signal a new rhythmic onset, so negative values are discarded.
