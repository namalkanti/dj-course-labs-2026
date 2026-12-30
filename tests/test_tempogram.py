"""Local tempogram analysis tests."""

import numpy as np

from dj_dsp.synth import generate_transient_clicks
from dj_dsp.timing_librosa import compute_tempogram

SAMPLE_RATE = 44100
STATIC_BPM = 133.0
DURATION_SEC = 8.0
TEMPO_TOLERANCE_BPM = 0.5


def test_static_click_tempogram_has_consistent_shape_and_accurate_ridge():
    beat_times = np.arange(0.0, DURATION_SEC, 60.0 / STATIC_BPM)
    audio = generate_transient_clicks(
        duration_sec=DURATION_SEC,
        click_times_sec=tuple(beat_times),
        fs=SAMPLE_RATE,
    )

    result = compute_tempogram(audio, fs=SAMPLE_RATE)

    assert result.strength.shape == (len(result.tempo_bins), len(result.times))
    assert len(result.ridge.bpm) == len(result.times)
    assert np.array_equal(result.ridge.times, result.times)
    assert np.all(np.isfinite(result.strength))
    assert np.all(np.isfinite(result.ridge.bpm))
    assert abs(float(np.median(result.ridge.bpm)) - STATIC_BPM) <= TEMPO_TOLERANCE_BPM
