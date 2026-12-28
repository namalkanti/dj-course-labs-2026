### C: Personal Analysis & Lessons
1. **Log Dynamic Range Compression is Essential**: Without logarithmic compression ($\log(1 + 100 \cdot |X|)$), kick drum energy dwarfs snares and cymbals 100:1. The autocorrelation would lock onto 2-beat kick intervals instead of human-perceived pulse.
2. **Centered Framing**: Centering the first STFT window at $t=0$ with reflection padding ensures that sharp attack transients occurring at the exact start of a track are not truncated.
