from math import isclose

import hypothesis.strategies as st
import numpy as np
import pytest
import soundfile as sf
from hypothesis import given, settings

from lhotse import Recording, resampling_backend
from lhotse.testing.dummies import dummy_recording
from lhotse.testing.fixtures import RandomCutTestCase
from lhotse.tools.libsox import libsox_available


class TestResample(RandomCutTestCase):
    @settings(deadline=None, print_blob=True)
    @given(
        st.one_of(
            st.just(8000),
            st.just(16000),
            st.just(22050),
            st.just(44100),
            st.just(48000),
        ),
        st.one_of(
            st.just(8000),
            st.just(16000),
            st.just(22050),
            st.just(44100),
            st.just(48000),
        ),
        st.data(),
    )
    def test_resample(self, source_sampling_rate, target_sampling_rate, randgen):
        # Draw a number of samples between 0.9 - 1.1 times the sampling rate
        num_samples = randgen.draw(
            st.integers(
                round(source_sampling_rate * 0.9), round(source_sampling_rate * 1.1)
            ),
            label="Numbers of samples for Recordings",
        )
        # Generate random recording
        rec = self.with_recording(
            sampling_rate=source_sampling_rate, num_samples=num_samples
        )
        # Actual test
        rec_rs = rec.resample(target_sampling_rate)
        assert rec_rs.id == rec.id
        # Tolerance of one sample in the resampled domain
        assert isclose(rec_rs.duration, rec.duration, abs_tol=1 / target_sampling_rate)
        samples = rec_rs.load_audio()
        assert samples.shape[0] == rec_rs.num_channels
        assert samples.shape[1] == rec_rs.num_samples
        # Cleanup open file handles
        self.cleanup()


@pytest.mark.parametrize("rate", [44100, 48000])
@pytest.mark.parametrize("backend", ["default", "sox"])
def test_resampled_crop_matches_parent(tmp_path, rate, backend):
    if backend == "sox" and not libsox_available():
        pytest.skip("Requires libsox")
    raw = np.random.default_rng(91).integers(
        -30000, 30000, (3 * rate, 2), dtype=np.int16
    )
    path = tmp_path / "test.wav"
    sf.write(path, raw, rate)
    rec = Recording.from_file(path)
    with resampling_backend(backend):
        reference = rec.resample(16000).load_audio()
        crop = rec.to_cut().truncate(offset=1 + 1 / rate, duration=1).resample(16000)
        actual = crop.load_audio()
        assert actual.shape == (2, 16000)
        assert actual.dtype == np.float32
        # The convolution kernel may accumulate float32 values in a different order.
        np.testing.assert_allclose(actual, reference[:, 16000:32000], atol=1e-6, rtol=0)
        np.testing.assert_array_equal(crop.perturb_volume(1.0).load_audio(), actual)


def test_resampled_crop_ends_at_eof():
    rec = dummy_recording(0, duration=3, sampling_rate=16000, with_data=True)
    crop = rec.to_cut().truncate(offset=1 + 1 / 16000).resample(8000)
    assert crop.num_samples == 16000
    assert crop.load_audio().shape == (1, crop.num_samples)
