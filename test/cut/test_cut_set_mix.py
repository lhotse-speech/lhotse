import numpy as np
import pytest

from lhotse.cut import CutSet, MixedCut
from lhotse.lazy import get_graph_origin
from lhotse.testing.dummies import DummyManifest, as_lazy
from lhotse.testing.fixtures import random_cut_set


@pytest.fixture
def speech_cuts():
    return random_cut_set(n_cuts=200)


@pytest.fixture
def noise_cuts():
    return random_cut_set(n_cuts=30)


def test_cut_set_mixing_default(speech_cuts, noise_cuts):
    mixed_cuts = speech_cuts.mix(noise_cuts)
    for orig_cut, mix_cut in zip(speech_cuts, mixed_cuts):
        assert orig_cut.duration == mix_cut.duration
        if isinstance(mix_cut, MixedCut):
            assert all(t.snr == 20 for t in mix_cut.tracks[1:])


@pytest.mark.parametrize("duration", [1.0, 5.1, 17.5, 30.0])
def test_cut_set_mixing_with_duration(speech_cuts, noise_cuts, duration):
    mixed_cuts = speech_cuts.mix(noise_cuts, duration=duration)
    for orig_cut, mix_cut in zip(speech_cuts, mixed_cuts):
        # approximately equals, because CutSet.mix has a tolerance of 50ms
        assert mix_cut.duration == pytest.approx(duration, 0.05)


@pytest.mark.parametrize("snr", [17.5, None])
def test_cut_set_mixing_with_snr_value(speech_cuts, noise_cuts, snr):
    mixed_cuts = speech_cuts.mix(noise_cuts, snr=snr)
    for orig_cut, mix_cut in zip(speech_cuts, mixed_cuts):
        if isinstance(mix_cut, MixedCut):
            assert all(t.snr == snr for t in mix_cut.tracks[1:])


def test_cut_set_mixing_with_snr_range(speech_cuts, noise_cuts):
    mixed_cuts = speech_cuts.mix(noise_cuts, snr=[-5, 25])
    for orig_cut, mix_cut in zip(speech_cuts, mixed_cuts):
        if isinstance(mix_cut, MixedCut):
            assert all(-5 <= t.snr <= 25 for t in mix_cut.tracks[1:])


def test_cut_set_mixing_with_prob(speech_cuts, noise_cuts):
    mixed_cuts = speech_cuts.mix(noise_cuts, mix_prob=0.5, duration=1000)
    was_mixed = [c.duration == 1000 for c in mixed_cuts]
    assert any(was_mixed) and not all(was_mixed)


def test_cut_set_mixing_with_random_mix_offset():
    speech_cuts = CutSet.from_json("test/fixtures/ljspeech/cuts.json").resample(16000)
    noise_cuts = CutSet.from_json("test/fixtures/libri/cuts.json")
    normal_mix = speech_cuts.mix(noise_cuts)
    offset_mix = speech_cuts.mix(noise_cuts, random_mix_offset=True)
    for a, b in zip(normal_mix, offset_mix):
        assert not np.array_equal(a.load_audio(), b.load_audio())


def test_cut_set_mixing_less_noise_cuts_than_speech_cuts_eager_noise_cutset():
    speech_cuts = DummyManifest(CutSet, begin_id=0, end_id=2)
    noise_cuts = DummyManifest(CutSet, begin_id=100, end_id=101)
    mixed_cuts = speech_cuts.mix(noise_cuts)
    for c in mixed_cuts:
        assert isinstance(c, MixedCut)


def test_cut_set_mixing_less_noise_cuts_than_speech_cuts_lazy_noise_cutset():
    speech_cuts = DummyManifest(CutSet, begin_id=0, end_id=10)
    noise_cuts = DummyManifest(CutSet, begin_id=100, end_id=101).repeat(2)
    mixed_cuts = speech_cuts.mix(noise_cuts)
    for c in mixed_cuts:
        assert isinstance(c, MixedCut)


def test_cut_set_mixing_with_tag():
    speech_cuts = DummyManifest(CutSet, begin_id=0, end_id=2)
    noise_cuts = DummyManifest(CutSet, begin_id=100, end_id=102)
    for cut in speech_cuts:
        cut.duration = 10.0
    for cut in noise_cuts:
        cut.duration = 1.5

    mixed_cuts = speech_cuts.mix(noise_cuts, tag="noise")
    for cut in mixed_cuts:
        assert isinstance(cut, MixedCut)
        assert len(cut.tracks) > 2
        assert cut.tracks[0].tag is None
        assert all(track.tag == "noise" for track in cut.tracks[1:])


@pytest.mark.parametrize("indexed", [False, True])
@pytest.mark.parametrize("random_mix_offset", [False, True])
@pytest.mark.parametrize("short_duration", [0.02775, 0.05])
def test_cut_set_mixing_cut_not_longer_than_50ms(
    tmp_path, short_duration, random_mix_offset, indexed
):
    speech = DummyManifest(CutSet, begin_id=0, end_id=4)
    speech[3].duration = short_duration
    noise = DummyManifest(CutSet, begin_id=100, end_id=103)
    for cut, duration in zip(noise, [5.0, 0.5, 2.0]):
        cut.duration = duration

    def mix(speech_cuts):
        if indexed:
            speech_path = tmp_path / f"speech-{len(speech_cuts)}.jsonl"
            noise_path = tmp_path / "noise.jsonl"
            speech_cuts.to_jsonl(speech_path)
            noise.to_jsonl(noise_path)
            speech_cuts = CutSet.from_file(speech_path, indexed=True)
            noise_cuts = CutSet.from_file(noise_path, indexed=True)
        else:
            noise_cuts = noise
        return speech_cuts.mix(
            noise_cuts,
            snr=(10, 20),
            seed=0,
            random_mix_offset=random_mix_offset,
            preserve_id="left",
        )

    def tracks(cut):
        # Truncated noise cuts get random IDs, so compare what was mixed and where.
        return [
            (t.cut.recording_id, t.cut.start, t.cut.duration, t.offset, t.snr)
            for t in cut.tracks
        ]

    mixed = mix(speech)
    mixed_cuts = list(mixed)

    short = mixed_cuts[-1]
    assert isinstance(short, MixedCut)
    assert short.id == speech[3].id
    assert short.duration == short_duration
    # The other cuts are mixed exactly as they are without the short cut.
    expected = [tracks(c) for c in mix(speech.subset(first=3))]
    assert [tracks(c) for c in mixed_cuts[:-1]] == expected
    if indexed:
        assert mixed.data.has_constant_time_access
        restored = [mixed.data[get_graph_origin(c)] for c in mixed_cuts]
        assert [tracks(c) for c in restored] == [tracks(c) for c in mixed_cuts]
