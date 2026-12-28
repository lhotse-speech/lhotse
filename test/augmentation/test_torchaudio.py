import math
from copy import deepcopy

import numpy as np
import pytest
import torch
from hypothesis import given, settings
from hypothesis import strategies as st
from numpy.testing import assert_array_almost_equal

torchaudio = pytest.importorskip("torchaudio", minversion="0.6")

from lhotse import CutSet, MonoCut, Recording, Seconds
from lhotse.augmentation import (
    AudioTransform,
    Narrowband,
    Resample,
    ReverbWithImpulseResponse,
    Speed,
    Tempo,
    Volume,
)
from lhotse.augmentation.utils import FastRandomRIRGenerator
from lhotse.testing.dummies import dummy_cut, dummy_recording
from lhotse.testing.random import deterministic_rng

SAMPLING_RATE = 16000


@pytest.fixture
def mono_audio():
    return torch.sin(2 * math.pi * torch.linspace(0, 1, 16000)).unsqueeze(0).numpy()


@pytest.fixture
def multi_channel_audio(deterministic_rng):
    x = (
        torch.sin(2 * math.pi * torch.linspace(0, 1, 16000))
        .unsqueeze(0)
        .repeat(4, 1)
        .numpy()
    )
    # Add some noise to make sure the channels are not identical.
    x += np.random.randn(*x.shape) * 1e-6
    return x


@pytest.fixture(scope="module")
def recording():
    return Recording.from_file("test/fixtures/libri/libri-1088-134315-0000.wav")


# to avoid clipping during volume perturbation test
@pytest.fixture
def audio_volume():
    return (
        torch.sin(2 * math.pi * torch.linspace(0, 1, 16000)).unsqueeze(0).numpy() / 3.0
    )


@pytest.fixture(scope="module")
def mono_rir():
    return Recording.from_file("test/fixtures/rir/sim_1ch.wav")


@pytest.fixture(scope="module")
def multi_channel_rir():
    return Recording.from_file("test/fixtures/rir/real_8ch.wav")


@pytest.mark.parametrize("early_only", [True, False])
def test_reverb_does_not_change_num_samples(mono_audio, mono_rir, early_only):
    augment_fn = ReverbWithImpulseResponse(rir=mono_rir, early_only=early_only)
    for _ in range(10):
        augmented_audio = augment_fn(mono_audio, sampling_rate=SAMPLING_RATE)
        assert augmented_audio.shape == (1, 16000)


def test_reverb_with_fast_rir_does_not_change_num_samples(mono_audio):
    from lhotse.augmentation.utils import FastRandomRIRGenerator

    augment_fn = ReverbWithImpulseResponse(
        rir=None, rir_generator=FastRandomRIRGenerator()
    )
    for _ in range(10):
        augmented_audio = augment_fn(mono_audio, sampling_rate=SAMPLING_RATE)
        assert augmented_audio.shape == (1, 16000)


@pytest.mark.parametrize(
    "audio, rir, rir_channels, expected_num_channels",
    [
        ("mono_audio", "mono_rir", [0], 1),
        ("mono_audio", "mono_rir", [9], None),
        ("multi_channel_audio", "mono_rir", [0], 4),
        ("multi_channel_audio", "mono_rir", [9], None),
        ("mono_audio", "multi_channel_rir", [0], 1),
        ("mono_audio", "multi_channel_rir", [9], None),
        ("mono_audio", "multi_channel_rir", [0, 4], 2),
        ("multi_channel_audio", "multi_channel_rir", [0], 4),
        ("multi_channel_audio", "multi_channel_rir", [0, 1], None),
        ("multi_channel_audio", "multi_channel_rir", [0, 1, 2, 3], 4),
    ],
)
def test_reverb_with_rir_expected_channels(
    audio, rir, rir_channels, expected_num_channels, request
):
    audio = request.getfixturevalue(audio)
    rir = request.getfixturevalue(rir)
    if expected_num_channels is not None:
        augment_fn = ReverbWithImpulseResponse(rir=rir, rir_channels=rir_channels)
        for _ in range(10):
            augmented_audio = augment_fn(audio, sampling_rate=SAMPLING_RATE)
            assert augmented_audio.shape == (expected_num_channels, 16000)
    else:
        with pytest.raises(AssertionError):
            augment_fn = ReverbWithImpulseResponse(rir=rir, rir_channels=rir_channels)
            augmented_audio = augment_fn(audio, sampling_rate=SAMPLING_RATE)


@pytest.mark.parametrize("normalize_output", [True, False])
@pytest.mark.parametrize("early_only", [True, False])
def test_reverb_normalize_output(mono_audio, mono_rir, normalize_output, early_only):
    augment_fn = ReverbWithImpulseResponse(
        rir=mono_rir, normalize_output=normalize_output, early_only=early_only
    )
    orig_energy = np.sum(np.abs(mono_audio) ** 2) / mono_audio.shape[1]
    for _ in range(10):
        augmented_audio = augment_fn(mono_audio, sampling_rate=SAMPLING_RATE)
        rvb_energy = np.sum(np.abs(augmented_audio) ** 2) / augmented_audio.shape[1]
        if normalize_output:
            assert_array_almost_equal(rvb_energy, orig_energy)


def test_speed(mono_audio):
    speed = Speed(factor=1.1)
    perturbed = speed(mono_audio, SAMPLING_RATE)
    assert perturbed.shape == (1, 14546)


@pytest.mark.parametrize("scale", [0.125, 1.0, 2.0])
def test_volume(audio_volume, scale):
    volume = Volume(factor=scale)
    audio_perturbed = volume(audio_volume, SAMPLING_RATE)

    assert audio_perturbed.shape == audio_volume.shape
    assert_array_almost_equal(audio_perturbed, scale * audio_volume)


def test_deserialize_transform_speed(mono_audio):
    speed = AudioTransform.from_dict({"name": "Speed", "kwargs": {"factor": 1.1}})
    perturbed_speed = speed(mono_audio, SAMPLING_RATE)

    assert perturbed_speed.shape == (1, 14546)


def test_deserialize_transform_volume(mono_audio):
    volume = AudioTransform.from_dict({"name": "Volume", "kwargs": {"factor": 0.5}})
    perturbed_volume = volume(mono_audio, SAMPLING_RATE)

    assert perturbed_volume.shape == mono_audio.shape
    assert_array_almost_equal(perturbed_volume, mono_audio * 0.5)


def test_serialize_deserialize_transform_speed(mono_audio):
    speed_orig = Speed(factor=1.1)
    data_speed = speed_orig.to_dict()
    speed = AudioTransform.from_dict(data_speed)
    perturbed_speed = speed(mono_audio, SAMPLING_RATE)

    assert perturbed_speed.shape == (1, 14546)


def test_serialize_deserialize_transform_volume(mono_audio):
    volume_orig = Volume(factor=0.5)
    data_volume = volume_orig.to_dict()
    volume = AudioTransform.from_dict(data_volume)
    perturbed_volume = volume(mono_audio, SAMPLING_RATE)

    assert perturbed_volume.shape == mono_audio.shape
    assert_array_almost_equal(perturbed_volume, mono_audio * 0.5)


@pytest.mark.parametrize("recording_to_dict", [True, False])
def test_serialize_deserialize_transform_reverb(mono_rir, recording_to_dict):
    mono_rir = mono_rir.to_dict() if recording_to_dict else mono_rir
    reverb_orig = ReverbWithImpulseResponse(rir=mono_rir)
    data_reverb = reverb_orig.to_dict()
    reverb = ReverbWithImpulseResponse.from_dict(data_reverb)
    assert reverb_orig == reverb


def test_serialize_deserialize_transform_reverb_without_rir():
    rir_generator = FastRandomRIRGenerator()
    reverb_orig = ReverbWithImpulseResponse(rir_generator=rir_generator)
    data_reverb = reverb_orig.to_dict()
    reverb = ReverbWithImpulseResponse.from_dict(data_reverb)
    assert reverb_orig == reverb


@pytest.mark.parametrize("sampling_rate", [8000, 16000, 22050, 32000, 44100, 48000])
def test_resample(mono_audio, sampling_rate):
    resample = Resample(source_sampling_rate=16000, target_sampling_rate=sampling_rate)
    resampled = resample(mono_audio, SAMPLING_RATE)
    assert resampled.shape == (1, sampling_rate)


@pytest.mark.xfail(
    reason="Torchaudio 2.2 dropped support for SoX, this effect may not be available."
)
def test_tempo(mono_audio):
    tempo = Tempo(factor=1.1)
    perturbed = tempo(mono_audio, SAMPLING_RATE)
    assert perturbed.shape == (1, 14545)


@settings(deadline=None, print_blob=True, max_examples=200)
@given(
    # Target sampling rates
    target_sampling_rate=st.one_of(
        [st.just(v) for v in [8000, 22050, 32000, 44100, 48000]]
    ),
    # Speed perturbation values
    sp_factor=st.one_of([st.just(v) for v in [0.9, 0.95, 1.05, 1.1]]),
    # Volume perturbation values
    vp_factor=st.one_of([st.just(v) for v in [0.125, 0.5, 1.5, 2.0]]),
    # Apply reverb with impulse response?
    reverb=st.booleans(),
    # Resampling first?
    resample_first=st.booleans(),
    # Cut duration (full recording has 16.04s)
    cut_duration=st.floats(min_value=1.1, max_value=12.037575757575),
)
def test_augmentation_chain_randomized(
    recording: Recording,
    mono_rir: Recording,
    target_sampling_rate: int,
    sp_factor: float,
    vp_factor: float,
    reverb: bool,
    resample_first: bool,
    cut_duration: Seconds,
):
    # Reverb should be first because it depends on sampling rate.
    recording_aug = recording
    if reverb:
        recording_aug = recording_aug.reverb_rir(mono_rir)
    if resample_first:
        recording_aug = (
            recording_aug.resample(target_sampling_rate)
            .perturb_speed(sp_factor)
            .perturb_volume(vp_factor)
        )
    else:
        recording_aug = (
            recording_aug.perturb_speed(sp_factor)
            .resample(target_sampling_rate)
            .perturb_volume(vp_factor)
        )

    audio_aug = recording_aug.load_audio()
    assert audio_aug.shape[1] == recording_aug.num_samples

    cut_aug = MonoCut(
        id="dummy",
        start=0.5125,
        duration=cut_duration,
        channel=0,
        recording=recording_aug,
    )
    assert cut_aug.load_audio().shape[1] == cut_aug.num_samples


def test_narrowband(mono_audio):
    narrowband = Narrowband(
        codec="mulaw", source_sampling_rate=SAMPLING_RATE, restore_orig_sr=True
    )
    nb = narrowband(mono_audio, SAMPLING_RATE)
    assert nb.shape == mono_audio.shape


@pytest.mark.parametrize("affix_id", [True, False])
@pytest.mark.parametrize(
    ["restore_orig_sr", "sampling_rate"], [(True, SAMPLING_RATE), (False, 8000)]
)
def test_cut_set_narrowband_mixed_cut(restore_orig_sr, sampling_rate, affix_id):
    speech = dummy_cut(0, recording=dummy_recording(0, with_data=True))
    noise = dummy_cut(
        1, duration=0.5, recording=dummy_recording(1, duration=0.5, with_data=True)
    )
    # Padding on the left makes PaddingCut the first track.
    mixed = speech.mix(noise, offset_other_by=0.25, snr=10).pad(
        duration=1.5, direction="left"
    )
    mixed.transforms = [Volume(factor=0.5)]
    original = deepcopy(mixed)

    (cut,) = CutSet.from_cuts([mixed]).narrowband(
        codec="mulaw", restore_orig_sr=restore_orig_sr, affix_id=affix_id
    )

    suffix = "_nb_mulaw" if affix_id else ""
    assert cut.id == mixed.id + suffix
    assert [t.cut.id for t in cut.tracks] == [t.cut.id + suffix for t in mixed.tracks]
    assert [t.cut.sampling_rate for t in cut.tracks] == [sampling_rate] * 3
    assert [(t.offset, t.snr) for t in cut.tracks] == [
        (t.offset, t.snr) for t in mixed.tracks
    ]
    assert cut.transforms == [Volume(factor=0.5)]
    assert not any(t.cut.has_features for t in cut.tracks)
    assert cut.duration == 1.5
    assert cut.num_samples == 1.5 * sampling_rate
    audio = cut.load_audio()
    assert audio.shape == (1, cut.num_samples)
    assert audio.dtype == np.float32
    # The input keeps its features and is otherwise unchanged.
    assert all(t.cut.has_features for t in mixed.tracks)
    assert mixed == original
