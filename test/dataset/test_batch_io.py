import multiprocessing
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from functools import partial

import numpy as np
import pytest
import torch
import torch.testing

from lhotse import CutSet, Fbank, MonoCut
from lhotse.dataset import AudioSamples, OnTheFlyFeatures, PrecomputedFeatures
from lhotse.testing.dummies import (
    dummy_cut,
    dummy_in_memory_features,
    dummy_multi_cut,
    dummy_supervision,
)


@pytest.fixture
def libri_cut_set():
    cuts = CutSet.from_json("test/fixtures/libri/cuts.json")
    return CutSet.from_cuts(
        [
            cuts[0],
            cuts[0].with_id("copy-1"),
            cuts[0].with_id("copy-2"),
            cuts[0].append(cuts[0]),
        ]
    )


@pytest.mark.parametrize(
    "batchio", [AudioSamples, PrecomputedFeatures, partial(OnTheFlyFeatures, Fbank())]
)
@pytest.mark.parametrize("num_workers", [0, 1, 2])
@pytest.mark.parametrize(
    "executor_type",
    [
        ThreadPoolExecutor,
        partial(ProcessPoolExecutor, mp_context=multiprocessing.get_context("spawn")),
    ],
)
def test_batch_io(libri_cut_set, batchio, num_workers, executor_type):
    # does not fail / hang / etc.
    read_fn = batchio(num_workers=num_workers, executor_type=executor_type)
    read_fn(libri_cut_set)


def test_audio_samples_with_custom_field(libri_cut_set):
    batchio = AudioSamples()

    def attach_custom_audio(cut):
        """Simulate adding an additional custom recording"""
        cut.my_favorite_song = cut.recording.perturb_volume(factor=1.1)
        return cut

    # Reject mixed cuts (we don't support mixing custom attributes for now) and add custom audio
    cuts = libri_cut_set.filter(lambda c: isinstance(c, MonoCut)).map(
        attach_custom_audio
    )
    # does not fail / hang / etc.
    audio, audio_lens = batchio(cuts, recording_field="my_favorite_song")
    assert audio.shape[0] == 3

    # check that the audio is not the same as in the default 'recording' field
    audio_default, _ = batchio(cuts)
    with pytest.raises(AssertionError):
        torch.testing.assert_allclose(audio, audio_default)


def test_audio_samples_with_missing_custom_field(libri_cut_set):
    batchio = AudioSamples()
    with pytest.raises(AssertionError):
        audio, audio_lens = batchio(libri_cut_set, recording_field="my_favorite_song")


def test_audio_samples_equivalent_to_cut_set_load_audio(libri_cut_set):
    batchio = AudioSamples()
    audio, audio_lens = batchio(libri_cut_set)
    audio2, audio_lens2 = libri_cut_set.load_audio(collate=True)
    np.testing.assert_equal(audio2, audio.numpy())
    np.testing.assert_equal(audio_lens2, audio_lens.numpy())


def test_cut_set_load_audio_collate_false(libri_cut_set):
    audio = libri_cut_set.load_audio()
    assert isinstance(audio, list)


def test_audio_samples_mono_downmix_none_mono_only():
    # None + all-mono -> True semantics -> (B, T)
    cuts = CutSet(
        [
            dummy_cut(0, duration=1.0, with_data=True),
            dummy_cut(1, duration=1.0, with_data=True),
        ]
    )
    audio, _ = AudioSamples(mono_downmix=None)(cuts)
    assert audio.shape == (2, 16000)


def test_audio_samples_mono_downmix_none_multi_only():
    # None + all-multi -> False semantics -> (B, C, T)
    cuts = CutSet(
        [
            dummy_multi_cut(0, channel=[0, 1], with_data=True),
            dummy_multi_cut(1, channel=[0, 1], with_data=True),
        ]
    )
    audio, _ = AudioSamples(mono_downmix=None)(cuts)
    assert audio.shape == (2, 2, 16000)


def test_audio_samples_mono_downmix_none_mixed():
    # None + mixed -> True semantics -> (B, T)
    cuts = CutSet(
        [
            dummy_cut(0, duration=1.0, with_data=True),
            dummy_multi_cut(1, channel=[0, 1], with_data=True),
        ]
    )
    audio, _ = AudioSamples(mono_downmix=None)(cuts)
    assert audio.shape == (2, 16000)


def test_audio_samples_mono_downmix_true_multichannel():
    # Multichannel batch downmixed to mono -> (B, T)
    cuts = CutSet(
        [
            dummy_multi_cut(0, channel=[0, 1], with_data=True),
            dummy_multi_cut(1, channel=[0, 1], with_data=True),
        ]
    )
    batchio = AudioSamples(mono_downmix=True)
    audio, audio_lens = batchio(cuts)
    assert audio.shape == (2, 16000)


def test_audio_samples_mono_downmix_false_mono_batch():
    # Mono batch with mono_downmix=False -> (B, 1, T)
    cuts = CutSet(
        [
            dummy_cut(0, duration=1.0, with_data=True),
            dummy_cut(1, duration=1.0, with_data=True),
        ]
    )
    batchio = AudioSamples(mono_downmix=False)
    audio, audio_lens = batchio(cuts)
    assert audio.shape == (2, 1, 16000)


def test_audio_samples_mono_downmix_false_mixed_batch():
    # Mixed batch: mono placed in ch0 with zeros in ch1 -> (B, 2, T)
    cut_mono = dummy_cut(0, duration=1.0, with_data=True)
    cut_multi = dummy_multi_cut(1, channel=[0, 1], with_data=True)
    cuts = CutSet([cut_mono, cut_multi])
    batchio = AudioSamples(mono_downmix=False)
    audio, audio_lens = batchio(cuts)
    assert audio.shape == (2, 2, 16000)
    # Mono cut's channel 1 must be all zeros
    assert audio[0, 1, :].eq(0).all()


class _ThreadedAudioDataset(torch.utils.data.Dataset):
    def __init__(self, cuts: CutSet) -> None:
        self.cuts = cuts
        self.read_fn = AudioSamples(num_workers=2)

    def __len__(self) -> int:
        return 1

    def __getitem__(self, idx: int):
        return self.read_fn(self.cuts)


@pytest.mark.skipif(
    "fork" not in multiprocessing.get_all_start_methods(),
    reason="Requires the fork start method.",
)
def test_audio_samples_with_threads_in_forked_dataloader_worker(libri_cut_set):
    dataset = _ThreadedAudioDataset(libri_cut_set)
    # Creates the thread pool in this process before the DataLoader worker is forked.
    audio, audio_lens = dataset[0]
    dloader = torch.utils.data.DataLoader(
        dataset,
        batch_size=None,
        num_workers=1,
        multiprocessing_context="fork",
        timeout=30,
    )
    ((worker_audio, worker_audio_lens),) = list(dloader)
    torch.testing.assert_close(worker_audio, audio)
    torch.testing.assert_close(worker_audio_lens, audio_lens)


def _fully_supervised_cut(unique_id: int, duration: float) -> MonoCut:
    cut = dummy_cut(unique_id, duration=duration)
    cut.features = dummy_in_memory_features(unique_id, duration=duration)
    cut.supervisions = [dummy_supervision(unique_id, duration=duration)]
    return cut


@pytest.mark.parametrize("pad_direction", ["right", "left"])
def test_precomputed_features_supervision_masks_pad_with_zeros(pad_direction):
    cuts = CutSet([_fully_supervised_cut(0, 0.1), _fully_supervised_cut(1, 0.05)])
    masks = PrecomputedFeatures().supervision_masks(cuts, pad_direction=pad_direction)
    short = [1.0] * 5 + [0.0] * 5
    if pad_direction == "left":
        short = short[::-1]
    torch.testing.assert_close(masks, torch.tensor([[1.0] * 10, short]))


@pytest.mark.parametrize(
    ["batchio", "expected_len"],
    [(AudioSamples(), 1600), (OnTheFlyFeatures(Fbank()), 10)],
)
def test_supervision_masks_pad_with_zeros(batchio, expected_len):
    cuts = CutSet([_fully_supervised_cut(0, 0.1), _fully_supervised_cut(1, 0.05)])
    masks = batchio.supervision_masks(cuts)
    half = expected_len // 2
    expected = torch.tensor(
        [[1.0] * expected_len, [1.0] * half + [0.0] * (expected_len - half)]
    )
    torch.testing.assert_close(masks, expected)
