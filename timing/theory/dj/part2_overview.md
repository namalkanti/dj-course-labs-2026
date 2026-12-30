## Part 2: A Drummer Who Gradually Speeds Up

We construct a controlled experiment: a synthetic drummer whose tempo changes by a known amount over time. Listen to the generated beat and compare its waveform with the **ground-truth tempo trajectory** specified during synthesis.

This BPM curve is not a tempogram. It is the answer we gave the synthesizer, before any audio analysis. The beat annotations compare the drifting onsets with the original fixed-speed grid, making the accumulating phase error visible.

Part 3 will replace that known trajectory with a single BPM estimated from the audio and examine why a static grid fails.
