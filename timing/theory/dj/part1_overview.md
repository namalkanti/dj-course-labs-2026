When generating a beatgrid in modern DJ software like Pioneer Rekordbox, we face a critical choice: **Normal (Static)** analysis vs. **Dynamic** analysis. Understanding this distinction is fundamental to avoiding trainwrecks during performance:

1. **The Steady World (DAW & Drum Machines)**:
   Modern electronic dance music (house, techno, drum & bass) is composed on digital audio workstations locked to a master digital clock. The BPM is strictly constant across the entire arrangement down to the microsecond. For these tracks, a **static grid** fits like a glove.

2. **The Living World (Live Drummers, Funk & Transitions)**:
   Vintage funk, disco, soul, rock, and live recorded music are driven by human drummers whose tempo breathes naturally. A verse might sit at $118\text{ BPM}$, accelerate to $122\text{ BPM}$ into the chorus, and pull back. Transition tracks (e.g. tempo-ramping edits from $100\text{ to }128\text{ BPM}$) also deliberately change tempo over time.

3. **The Static Grid Trap (The Trainwreck)**:
   If you apply a single scalar BPM (the average tempo) to drifting audio, the grid appears aligned at beat 1. But by bar 4 or 8, the cumulative phase error ($\Delta\phi$) drifts by more than a quarter of a beat ($>0.25\text{ beats}$). At that point:
   - Quantized cue points trigger offbeat.
   - Beat-loops flam and stumble.
   - Master Sync attempts to force an accelerating track into a rigid box, causing an audible trainwreck.

4. **The Catch with "Dynamic" Analysis**:
   Why not run Dynamic analysis on every track? Dynamic mode tracks local periodicity frame-by-frame. In heavily syncopated tracks (polyrhythms, halftime drops, swing hats, or ambient breakdowns with no kicks), Dynamic analysis frequently mistakes syncopated offbeats for tempo fluctuations, warping an otherwise rock-solid grid into an unusable mess. Dynamic analysis on a static track can also cause tiny artificial drifts ($122.3 \to 122.7\text{ BPM}$) throughout the track. These are not meaningful but will break beatmatches.

**The Goal of this Lab**: Use Librosa's onset envelopes and autocorrelation tempograms to visualize time-varying periodicity, quantify cumulative phase drift, and build an objective metric to decide when a track demands a Dynamic grid versus when a Normal grid should remain untouched.
