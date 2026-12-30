"""Data contracts for the timing lab's plotting helpers; no figures required."""

import numpy as np
import pytest

from dj_dsp.timing_data import OnsetEnvelope, TempoCurve, TempoResult
from dj_dsp.timing_plotting import (
    prepare_audio_tempo_view,
    prepare_autocorrelation_overview,
    prepare_autocorrelation_plot,
    prepare_beat_alignment_demo,
    prepare_log_magnitude_spectrogram,
    prepare_signed_spectral_difference,
    prepare_spectrogram_plot,
    prepare_timing_dashboard,
)


def test_audio_tempo_view_prepares_sample_times_without_ground_truth():
    """Estimated tempo alone is sufficient; optional reference data stays empty."""
    audio = np.array([0.0, 0.5, -0.5, 0.25])
    tempo = TempoCurve(
        times=np.array([0.0, 0.5]),
        bpm=np.array([120.0, 122.0]),
        label="Estimated tempo",
    )

    view = prepare_audio_tempo_view(audio, fs=4, tempo=tempo)

    np.testing.assert_allclose(view.audio_times, [0.0, 0.25, 0.5, 0.75])
    np.testing.assert_array_equal(view.audio, audio)
    assert view.tempo is tempo
    assert view.reference_tempo is None
    assert view.beat_comparisons == ()


def test_spectrogram_plot_coordinates_and_frequency_crop():
    """Frame times, cropped frequency bins, and image orientation match the STFT."""
    log_magnitude = np.arange(15, dtype=float).reshape(3, 5)

    times, frequencies_khz, image = prepare_spectrogram_plot(
        log_magnitude, fs=8000, n_fft=8, hop_length=2, max_frequency_hz=2000
    )

    assert_spectrogram_geometry(times, frequencies_khz, image, max_frequency_khz=2.0)
    assert_frame_times_in_seconds(times, [0.0, 0.00025, 0.0005])
    assert_frequency_bins_in_khz(frequencies_khz, [0.0, 1.0, 2.0])
    assert_spectrogram_contains_transposed_bins(image, log_magnitude, num_bins=3)


def test_log_magnitude_view_preserves_units_and_values():
    """The shared view labels frequency in Hz and preserves log magnitude."""
    log_magnitude = np.arange(15, dtype=float).reshape(3, 5)

    view = prepare_log_magnitude_spectrogram(
        log_magnitude, fs=8000, n_fft=8, hop_length=2, max_frequency_hz=2000
    )

    np.testing.assert_array_equal(view.frequencies_hz, [0, 1000, 2000])
    assert_frame_times_in_seconds(view.times, [0.0, 0.00025, 0.0005])
    assert_spectrogram_contains_transposed_bins(view.values, log_magnitude, num_bins=3)


def test_spectrogram_frequency_limit_above_nyquist_keeps_all_bins():
    """A display limit above Nyquist retains every available frequency bin."""
    log_magnitude = np.arange(10, dtype=float).reshape(2, 5)

    times, frequencies_khz, image = prepare_spectrogram_plot(
        log_magnitude, fs=8000, n_fft=8, hop_length=4, max_frequency_hz=12000
    )

    assert_spectrogram_geometry(times, frequencies_khz, image, max_frequency_khz=4.0)
    assert_frequency_bins_in_khz(frequencies_khz, [0, 1, 2, 3, 4])
    assert_spectrogram_contains_transposed_bins(image, log_magnitude, num_bins=5)


def test_spectrogram_rejects_inconsistent_frequency_bins():
    """Reject a spectrogram whose bin count does not match the FFT size."""
    with pytest.raises(ValueError):
        prepare_spectrogram_plot(
            np.zeros((3, 4)), fs=8000, n_fft=8, hop_length=2, max_frequency_hz=2000
        )


def test_signed_spectral_difference_includes_decreases():
    """The signed comparison includes negative changes across every bin."""
    log_magnitude = np.array([[1.0, 2.0], [3.0, 1.0], [1.0, 0.0]])
    np.testing.assert_array_equal(prepare_signed_spectral_difference(log_magnitude), [0.0, 1.0, -3.0])


def test_autocorrelation_overview_handles_short_silent_input():
    """Short silent data yields aligned, finite curves without normalization errors."""
    onset = OnsetEnvelope(np.zeros(4), np.arange(4) / 10, fs=10, hop_length=1)
    view = prepare_autocorrelation_overview(onset, np.zeros(4), bpm=120)

    np.testing.assert_allclose(view.times, onset.times)
    for values in (view.original, view.aligned, view.misaligned, view.autocorrelation):
        np.testing.assert_array_equal(values, np.zeros(4))
    np.testing.assert_allclose(view.lag_times, onset.times)


def test_beat_alignment_demo_prepares_illustrative_values():
    """Beat strengths and penalty candidates follow the supplied illustration."""
    times = np.arange(5) * 0.25
    flux = np.array([0.0, 1.0, 0.0, 2.0, 0.0])
    view = prepare_beat_alignment_demo(times, flux, [0.25, 0.75])
    np.testing.assert_allclose(view.beat_values, [1.0, 2.0])
    assert view.candidate_penalties[0] > view.candidate_penalties[1]
    assert np.all(view.penalties >= 0)


def test_beat_alignment_rejects_out_of_range_beats():
    with pytest.raises(ValueError):
        prepare_beat_alignment_demo(np.array([0.0, 1.0]), np.zeros(2), [2.0])


def test_dashboard_prepares_sample_times_grid_and_lag_values():
    """Sample coordinates use the sample rate; grid and lag data match the tempo."""
    onset = OnsetEnvelope(np.ones(4), np.arange(4) / 4, fs=4, hop_length=1)
    view = prepare_timing_dashboard(np.ones(4), 4, onset, TempoResult(120, 2), np.array([4., 3., 2., 1.]))
    np.testing.assert_allclose(view.audio_times, [0.0, 0.25, 0.5, 0.75])
    np.testing.assert_allclose(view.grid_times, [0.0, 0.5])
    assert_autocorrelation_lags(view.lags, view.autocorrelation, expected_max_lag=3)
    assert_normalized_autocorrelation_values(view.autocorrelation, [1.0, 1.0, 1.0, 1.0])


def test_autocorrelation_plot_unbiases_and_normalizes_by_zero_lag():
    """Correct each lag for overlap and normalize using the zero-lag value."""
    # Dividing by the overlap counts gives [2, 1, 2, 1], then divide by 2.
    lags, values = prepare_autocorrelation_plot(
        np.array([8.0, 3.0, 4.0, 1.0]), num_frames=4, max_lag=3
    )

    assert_autocorrelation_lags(lags, values, expected_max_lag=3)
    assert_normalized_autocorrelation_values(values, [1.0, 0.5, 1.0, 0.5])


def test_autocorrelation_plot_clips_lag_bound_to_available_data():
    """A requested lag beyond the available data is clipped to the final lag."""
    lags, values = prepare_autocorrelation_plot(
        np.array([4.0, 3.0, 2.0, 1.0]), num_frames=4, max_lag=20
    )

    assert_autocorrelation_lags(lags, values, expected_max_lag=3)
    assert_normalized_autocorrelation_values(values, [1.0, 1.0, 1.0, 1.0])


def test_silent_autocorrelation_is_finite_and_zero():
    """Silent autocorrelation stays finite and zero instead of dividing by zero."""
    lags, values = prepare_autocorrelation_plot(np.zeros(4), num_frames=4, max_lag=3)

    assert_autocorrelation_lags(lags, values, expected_max_lag=3)
    assert_silent_autocorrelation(values)


def test_autocorrelation_rejects_more_lags_than_signal_frames():
    """Reject lag arrays extending beyond the input signal's frame count."""
    with pytest.raises(ValueError):
        prepare_autocorrelation_plot(np.ones(5), num_frames=4, max_lag=4)


# --- Domain-Specific Assertion Helpers ---


def assert_spectrogram_geometry(
    times: np.ndarray, frequencies_khz: np.ndarray, image: np.ndarray, max_frequency_khz: float
) -> None:
    """Check axis ordering, frequency bounds, and frequency-by-time geometry."""
    assert times.ndim == frequencies_khz.ndim == 1
    assert image.shape == (len(frequencies_khz), len(times))
    assert np.all(np.diff(times) > 0), "Frame times must increase"
    assert np.all(np.diff(frequencies_khz) > 0), "Frequency bins must increase"
    assert frequencies_khz[0] == pytest.approx(0.0)
    assert frequencies_khz[-1] <= max_frequency_khz


def assert_frame_times_in_seconds(times: np.ndarray, expected: list[float]) -> None:
    """Check the frame time coordinates in seconds."""
    np.testing.assert_allclose(times, expected)


def assert_frequency_bins_in_khz(frequencies_khz: np.ndarray, expected: list[float]) -> None:
    """Check the frequency coordinates in kilohertz."""
    np.testing.assert_allclose(frequencies_khz, expected)


def assert_spectrogram_contains_transposed_bins(
    image: np.ndarray, log_magnitude: np.ndarray, num_bins: int
) -> None:
    """Check that the displayed frequency bins preserve the input values and orientation."""
    np.testing.assert_array_equal(image, log_magnitude[:, :num_bins].T)


def assert_normalized_autocorrelation_values(values: np.ndarray, expected: list[float]) -> None:
    """Check the overlap-corrected and normalized lag values."""
    np.testing.assert_allclose(values, expected)


def assert_silent_autocorrelation(values: np.ndarray) -> None:
    """Check that a silent signal has zero autocorrelation at every displayed lag."""
    np.testing.assert_array_equal(values, np.zeros_like(values))


def assert_autocorrelation_lags(
    lags: np.ndarray, values: np.ndarray, expected_max_lag: int
) -> None:
    """Check aligned, finite autocorrelation values for consecutive inclusive lags."""
    assert lags.ndim == 1
    assert values.shape == lags.shape
    assert np.isfinite(values).all(), "Autocorrelation must be finite"
    np.testing.assert_array_equal(lags, np.arange(expected_max_lag + 1))
