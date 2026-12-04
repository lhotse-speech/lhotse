import pickle
from contextlib import nullcontext
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory

import numpy as np
import pytest

from lhotse import (
    AudioSource,
    Fbank,
    FbankConfig,
    Features,
    FeatureSet,
    Recording,
    RecordingSet,
    SupervisionSegment,
    SupervisionSet,
    load_manifest,
    validate,
)
from lhotse.cut import CutSet, MixedCut, MixTrack, MonoCut, MultiCut
from lhotse.cut.describe import CutSetStatistics
from lhotse.features.io import NumpyFilesWriter
from lhotse.serialization import load_jsonl
from lhotse.testing.dummies import (
    DummyManifest,
    as_lazy,
    dummy_cut,
    dummy_recording,
    dummy_supervision,
    remove_spaces_from_segment_text,
)
from lhotse.utils import is_module_available


@pytest.fixture
def mini_librispeeh2_cut_set():
    recordings = RecordingSet.from_file(
        "test/fixtures/mini_librispeech2/lhotse/recordings.jsonl.gz"
    )
    supervisions = SupervisionSet.from_file(
        "test/fixtures/mini_librispeech2/lhotse/supervisions.jsonl.gz"
    )
    return CutSet.from_manifests(recordings=recordings, supervisions=supervisions)


@pytest.fixture
def cut_set_with_mixed_cut(cut1, cut2):
    mixed_cut = MixedCut(
        id="mixed-cut-id",
        tracks=[
            MixTrack(cut=cut1.copy()),
            MixTrack(cut=cut2.copy(), offset=1.0, snr=10),
        ],
    )
    return CutSet([cut1, cut2, mixed_cut])


@pytest.mark.parametrize(
    ["ascending", "expected"],
    [
        (False, [11.0, 10.0, 10.0]),
        (True, [10.0, 10.0, 11.0]),
    ],
)
def test_cut_set_sort_by_duration(cut_set_with_mixed_cut, ascending, expected):
    cs = cut_set_with_mixed_cut.sort_by_duration(ascending=ascending)
    assert [c.duration for c in cs] == expected


@pytest.mark.parametrize(
    ["ascending", "expected"],
    [
        (True, ["lbi-3536-23268-0000", "lbi-6241-61943-0000", "lbi-8842-304647-0000"]),
        (False, ["lbi-8842-304647-0000", "lbi-6241-61943-0000", "lbi-3536-23268-0000"]),
    ],
)
def test_cut_set_sort_by_recording_id(mini_librispeeh2_cut_set, ascending, expected):
    cs = mini_librispeeh2_cut_set.sort_by_recording_id(ascending)
    assert [c.recording.id for c in cs] == expected


def test_from_webdataset_explains_removal_and_shar_migration(tmp_path):
    shard = tmp_path / "legacy.tar"
    with pytest.raises(RuntimeError) as error:
        CutSet.from_webdataset(path=shard, shuffle_shards=True)

    message = str(error.value)
    assert "WebDataset support was removed in Lhotse 2.0" in message
    assert "unsafe pickle deserialization" in message
    assert "We suggest migrating to Lhotse Shar format" in message
    assert (
        "https://lhotse.readthedocs.io/en/latest/api.html#lhotse-shar-sequential-storage"
        in message
    )


def test_cut_set_iteration(cut_set_with_mixed_cut):
    cuts = list(cut_set_with_mixed_cut)
    assert len(cut_set_with_mixed_cut) == 3
    assert len(cuts) == 3


def test_cut_set_prefetch_iteration(cut_set_with_mixed_cut):
    cuts = list(cut_set_with_mixed_cut.prefetch())
    assert len(cut_set_with_mixed_cut) == 3
    assert len(cuts) == 3


def test_cut_set_holds_both_simple_and_mixed_cuts(cut_set_with_mixed_cut):
    simple_cuts = cut_set_with_mixed_cut.simple_cuts
    assert all(isinstance(c, MonoCut) for c in simple_cuts)
    assert len(simple_cuts) == 2
    mixed_cuts = cut_set_with_mixed_cut.mixed_cuts
    assert all(isinstance(c, MixedCut) for c in mixed_cuts)
    assert len(mixed_cuts) == 1


def test_filter_cut_set(cut_set, cut1):
    filtered = cut_set.filter(lambda cut: cut.id == "cut-1")
    assert len(filtered) == 1
    assert list(filtered)[0] == cut1


def test_trim_to_unsupervised_segments():
    cut_set = CutSet.from_cuts(
        [
            # Yields 3 unsupervised cuts - before first supervision,
            # between sup2 and sup3, and after sup3.
            MonoCut(
                "cut1",
                start=0,
                duration=30,
                channel=0,
                supervisions=[
                    SupervisionSegment("sup1", "rec1", start=1.5, duration=8.5),
                    SupervisionSegment("sup2", "rec1", start=10, duration=5),
                    SupervisionSegment("sup3", "rec1", start=20, duration=8),
                ],
                recording=dummy_recording(1, duration=30),
            ),
            # Does not yield any "unsupervised" cut.
            MonoCut(
                "cut2",
                start=0,
                duration=30,
                channel=0,
                supervisions=[
                    SupervisionSegment("sup4", "rec1", start=0, duration=30),
                ],
                recording=dummy_recording(2, duration=30),
            ),
        ]
    )
    unsupervised_cuts = cut_set.trim_to_unsupervised_segments()

    assert len(unsupervised_cuts) == 3

    assert unsupervised_cuts[0].start == 0
    assert unsupervised_cuts[0].duration == 1.5
    assert unsupervised_cuts[0].supervisions == []

    assert unsupervised_cuts[1].start == 15
    assert unsupervised_cuts[1].duration == 5
    assert unsupervised_cuts[1].supervisions == []

    assert unsupervised_cuts[2].start == 28
    assert unsupervised_cuts[2].duration == 2
    assert unsupervised_cuts[2].supervisions == []


@pytest.mark.parametrize("keep_overlapping", [True, False])
@pytest.mark.parametrize("num_jobs", [1, 2])
def test_trim_to_supervisions_simple_cuts(keep_overlapping, num_jobs):
    cut_set = CutSet.from_cuts(
        [
            MonoCut(
                "cut1",
                start=0,
                duration=30,
                channel=0,
                supervisions=[
                    SupervisionSegment("sup1", "rec1", start=1.5, duration=10.5),
                    SupervisionSegment("sup2", "rec1", start=10, duration=5),
                    SupervisionSegment("sup3", "rec1", start=20, duration=8),
                ],
                recording=dummy_recording(1, duration=30),
            ),
            MonoCut(
                "cut2",
                start=0,
                duration=30,
                channel=0,
                supervisions=[
                    SupervisionSegment("sup4", "rec1", start=0, duration=30),
                ],
                recording=dummy_recording(2, duration=30),
            ),
        ]
    )
    cuts = cut_set.trim_to_supervisions(
        keep_overlapping=keep_overlapping, num_jobs=num_jobs
    ).to_eager()
    assert len(cuts) == 4

    # Note: expected results diverge here depending on the value of keep_overlapping flag
    cut = cuts[0]
    assert cut.start == 1.5
    assert cut.duration == 10.5
    if keep_overlapping:
        assert len(cut.supervisions) == 2
        sup = cut.supervisions[0]
        assert sup.id == "sup1"
        assert sup.start == 0
        assert sup.duration == 10.5
        sup = cut.supervisions[1]
        assert sup.id == "sup2"
        assert sup.start == 8.5
        assert sup.duration == 5
    else:
        assert len(cut.supervisions) == 1
        sup = cut.supervisions[0]
        assert sup.id == "sup1"
        assert sup.start == 0
        assert sup.duration == 10.5

    # Note: expected results diverge here depending on the value of keep_overlapping flag
    cut = cuts[1]
    assert cut.start == 10
    assert cut.duration == 5
    if keep_overlapping:
        assert len(cut.supervisions) == 2
        sup = cut.supervisions[0]
        assert sup.id == "sup1"
        assert sup.start == -8.5
        assert sup.duration == 10.5
        sup = cut.supervisions[1]
        assert sup.id == "sup2"
        assert sup.start == 0
        assert sup.duration == 5
    else:
        assert len(cut.supervisions) == 1
        sup = cut.supervisions[0]
        assert sup.id == "sup2"
        assert sup.start == 0
        assert sup.duration == 5

    # Note: both test cases have same results
    cut = cuts[2]
    assert len(cut.supervisions) == 1
    assert cut.start == 20
    assert cut.duration == 8
    assert cut.supervisions[0].id == "sup3"

    # Note: both test cases have same results
    cut = cuts[3]
    assert len(cut.supervisions) == 1
    assert cut.start == 0
    assert cut.duration == 30
    assert cut.supervisions[0].id == "sup4"


@pytest.fixture()
def mixed_overlapping_cut_set():
    """
    Input mixed cut::
        |---------------mixedcut--------------------|
        |--------rec1 0-30s--------|
                     |-------rec2 15-45s--------|
         |---sup1--|         |-----sup3-----|
                 |sup2|
    """
    cut_set = CutSet.from_cuts(
        [
            MonoCut(
                "cut1",
                start=0,
                duration=30,
                channel=0,
                recording=Recording(
                    id="rec1",
                    sources=[],
                    sampling_rate=16000,
                    num_samples=160000,
                    duration=60.0,
                ),
                supervisions=[
                    SupervisionSegment("sup1", "rec1", start=1.5, duration=10.5),
                    SupervisionSegment("sup2", "rec1", start=10, duration=6),
                ],
            ).mix(
                MonoCut(
                    "cut2",
                    start=15,
                    duration=30,
                    channel=0,
                    recording=Recording(
                        id="rec2",
                        sources=[],
                        sampling_rate=16000,
                        num_samples=160000,
                        duration=60.0,
                    ),
                    supervisions=[
                        SupervisionSegment("sup3", "rec2", start=8, duration=18),
                    ],
                ),
                offset_other_by=15.0,
            )
        ]
    )
    assert isinstance(cut_set[0], MixedCut)
    return cut_set


def test_trim_to_supervisions_mixed_cuts_keep_overlapping_false(
    mixed_overlapping_cut_set,
):
    cuts = mixed_overlapping_cut_set.trim_to_supervisions(
        keep_overlapping=False
    ).to_eager()
    assert len(cuts) == 3
    # After "trimming", in some instances the MixedCut "decayed" into simple, unmixed cuts, as they did not overlap;
    # In other instances, it's still a MixedCut
    assert all(len(cut.supervisions) == 1 for cut in cuts)

    cut = cuts[0]
    assert isinstance(cut, MonoCut)
    assert cut.start == 1.5
    assert cut.duration == 10.5
    sup = cut.supervisions[0]
    assert sup.id == "sup1"
    assert sup.start == 0
    assert sup.duration == 10.5

    cut = cuts[1]
    assert isinstance(cut, MixedCut)
    assert cut.start == 0
    assert cut.duration == 6
    sup = cut.supervisions[0]
    assert sup.id == "sup2"
    assert sup.start == 0
    assert sup.duration == 6

    cut = cuts[2]
    assert isinstance(cut, MixedCut)
    assert cut.start == 0
    assert cut.duration == 18
    sup = cut.supervisions[0]
    assert sup.id == "sup3"
    assert sup.start == 0
    assert sup.duration == 18


def test_trim_to_supervisions_mixed_cuts_keep_overlapping_true(
    mixed_overlapping_cut_set,
):
    cuts = mixed_overlapping_cut_set.trim_to_supervisions(
        keep_overlapping=True
    ).to_eager()
    assert len(cuts) == 3
    # After "trimming", in some instances the MixedCut "decayed" into simple, unmixed cuts, as they did not overlap;
    # In other instances, it's still a MixedCut

    cut = cuts[0]
    assert isinstance(cut, MonoCut)
    assert cut.start == 1.5
    assert cut.duration == 10.5
    assert len(cut.supervisions) == 2
    sup = cut.supervisions[0]
    assert sup.id == "sup1"
    assert sup.start == 0
    assert sup.duration == 10.5
    sup = cut.supervisions[1]
    assert sup.id == "sup2"
    assert sup.start == 8.5
    assert sup.duration == 6

    cut = cuts[1]
    assert isinstance(cut, MixedCut)
    assert cut.start == 0
    assert cut.duration == 6
    assert len(cut.supervisions) == 2
    sup = cut.supervisions[0]
    assert sup.id == "sup1"
    assert sup.start == -8.5
    assert sup.duration == 10.5
    sup = cut.supervisions[1]
    assert sup.id == "sup2"
    assert sup.start == 0
    assert sup.duration == 6

    cut = cuts[2]
    assert isinstance(cut, MixedCut)
    assert cut.start == 0
    assert cut.duration == 18
    assert len(cut.supervisions) == 1
    sup = cut.supervisions[0]
    assert sup.id == "sup3"
    assert sup.start == 0
    assert sup.duration == 18


@pytest.mark.parametrize("full", [True, False])
def test_cut_set_describe_runs(cut_set, full, capfd):
    cut_set.describe(full=full)
    out, err = capfd.readouterr()
    assert out != ""
    assert err == ""


@pytest.mark.parametrize("full", [True, False])
def test_cut_set_stats_combine(cut_set, full, capfd):

    # Describe a "large" cut set containing two parts
    cs = cut_set.repeat(2)
    cs.describe(full=full)
    out, err = capfd.readouterr()

    # Describe a combination of stats from two parts of that cut set
    stats1 = CutSetStatistics(full=full).accumulate(cut_set)
    stats2 = CutSetStatistics(full=full).accumulate(cut_set)
    stats = stats1.combine(stats2)
    stats.describe()
    out2, err2 = capfd.readouterr()

    assert out == out2
    assert err == err2


def test_cut_map_supervisions(cut_set):
    for cut in cut_set.map_supervisions(remove_spaces_from_segment_text):
        for s in cut.supervisions:
            if s.text is not None:
                assert " " not in s.text


def test_supervision_transform_text(cut_set):
    for cut in cut_set.transform_text(lambda text: "dummy"):
        for s in cut.supervisions:
            if s.text is not None:
                assert s.text == "dummy"


@pytest.fixture
def cut_with_relative_paths():
    return MonoCut(
        "cut",
        0,
        10,
        0,
        features=Features(
            type="fbank",
            num_frames=1000,
            num_features=40,
            sampling_rate=8000,
            storage_type="lilcom_files",
            storage_path="storage_dir",
            storage_key="feats.llc",
            start=0,
            duration=10,
            frame_shift=0.01,
        ),
        recording=Recording(
            "rec", [AudioSource("file", [0], "audio.wav")], 8000, 80000, 10.0
        ),
    )


def test_cut_set_prefix(cut_with_relative_paths):
    cut_set = CutSet.from_cuts([cut_with_relative_paths])
    for c in cut_set.with_recording_path_prefix("/data"):
        assert c.recording.sources[0].source == "/data/audio.wav"
    for c in cut_set.with_features_path_prefix("/data"):
        assert c.features.storage_path == "/data/storage_dir"


def test_mixed_cut_set_prefix(cut_with_relative_paths):
    cut_set = CutSet.from_cuts([cut_with_relative_paths.mix(cut_with_relative_paths)])
    for c in cut_set.with_recording_path_prefix("/data"):
        for t in c.tracks:
            assert t.cut.recording.sources[0].source == "/data/audio.wav"
    for c in cut_set.with_features_path_prefix("/data"):
        for t in c.tracks:
            assert t.cut.features.storage_path == "/data/storage_dir"


def test_combine_same_recording_channels():
    recording = Recording(
        "rec",
        sampling_rate=8000,
        num_samples=30 * 8000,
        duration=30,
        sources=[
            AudioSource("file", channels=[0], source="irrelevant1.wav"),
            AudioSource("file", channels=[1], source="irrelevant2.wav"),
        ],
    )
    cut_set = CutSet.from_cuts(
        [
            MonoCut("cut1", start=0, duration=30, channel=0, recording=recording),
            MonoCut("cut2", start=0, duration=30, channel=1, recording=recording),
        ]
    )

    multi = cut_set.combine_same_recording_channels()
    assert len(multi) == 1

    cut = multi[0]
    assert isinstance(cut, MultiCut)
    assert cut.num_channels == 2


def test_cut_set_filter_supervisions(cut_set):
    def get_supervision_ids(cutset):
        ids = []
        for cut in cutset:
            ids.extend([supervision.id for supervision in cut.supervisions])
        return ids

    all_ids = get_supervision_ids(cut_set)
    train_ids = all_ids[:-1]
    test_ids = all_ids[-1:]

    # filter based on supervision ids
    train_set = cut_set.filter_supervisions(lambda s: s.id in train_ids)
    test_set = cut_set.filter_supervisions(lambda s: s.id in test_ids)

    assert get_supervision_ids(train_set) == train_ids
    assert get_supervision_ids(test_set) == test_ids


def test_compute_cmvn_stats():
    cut_set = CutSet.from_json("test/fixtures/libri/cuts.json")
    with NamedTemporaryFile() as f:
        stats = cut_set.compute_global_feature_stats(storage_path=f.name)
        f.flush()
        read_stats = pickle.load(f)
    assert stats["norm_means"].shape == (cut_set[0].num_features,)
    assert stats["norm_stds"].shape == (cut_set[0].num_features,)
    assert (stats["norm_means"] == read_stats["norm_means"]).all()
    assert (stats["norm_stds"] == read_stats["norm_stds"]).all()


@pytest.fixture
def stored_feature_cut(tmp_path):
    values = np.arange(60, dtype=np.float32).reshape(20, 3)
    with NumpyFilesWriter(tmp_path / "features") as writer:
        features = Features(
            type="fbank",
            num_frames=20,
            num_features=3,
            frame_shift=0.01,
            sampling_rate=16000,
            start=1.0,
            duration=0.2,
            storage_type=writer.name,
            storage_path=str(writer.storage_path),
            storage_key=writer.write("features", values),
            recording_id="recording",
            channels=0,
        )
    return (
        MonoCut(id="cut", start=1.0, duration=0.2, channel=0, features=features),
        values,
    )


@pytest.mark.parametrize("first_frame,num_frames", [(0, 20), (0, 6), (3, 6)])
@pytest.mark.parametrize("lazy", [False, True])
def test_compute_cmvn_stats_uses_cut_boundaries(
    stored_feature_cut, first_frame, num_frames, lazy
):
    full_cut, values = stored_feature_cut
    original = full_cut.to_dict()
    cut = full_cut.truncate(offset=first_frame * 0.01, duration=num_frames * 0.01)
    expected = values[first_frame : first_frame + num_frames].astype(np.float64)
    np.testing.assert_array_equal(cut.load_features(), expected)
    cuts = CutSet.from_cuts([cut])
    with as_lazy(cuts) if lazy else nullcontext(cuts) as cuts:
        stats = cuts.compute_global_feature_stats()
    for name, expected_stat in (
        ("norm_means", expected.mean(axis=0)),
        ("norm_stds", expected.std(axis=0)),
    ):
        assert stats[name].shape == (3,)
        assert stats[name].dtype == np.float64
        np.testing.assert_allclose(stats[name], expected_stat)
    assert full_cut.to_dict() == original
    assert cut.features == full_cut.features


@pytest.mark.parametrize("lazy", [False, True])
def test_compute_cmvn_stats_uses_corrected_frame_count(stored_feature_cut, lazy):
    full_cut, values = stored_feature_cut
    cut = full_cut.truncate(offset=0.005)
    # Rounding each boundary independently leaves one stored frame missing.
    assert cut.num_frames == 20
    assert cut.features.load(start=cut.start, duration=cut.duration).shape == (19, 3)
    expected = np.concatenate([values[1:], values[-1:]]).astype(np.float64)
    np.testing.assert_array_equal(cut.load_features(), expected)
    cuts = CutSet.from_cuts([cut])
    with as_lazy(cuts) if lazy else nullcontext(cuts) as cuts:
        stats = cuts.compute_global_feature_stats()
    np.testing.assert_allclose(stats["norm_means"], expected.mean(axis=0))
    np.testing.assert_allclose(stats["norm_stds"], expected.std(axis=0))


@pytest.mark.parametrize("padding_only", [False, True])
@pytest.mark.parametrize("after_data_cut", [False, True])
def test_compute_cmvn_stats_rejects_non_data_cuts(
    stored_feature_cut, padding_only, after_data_cut
):
    full_cut, _ = stored_feature_cut
    cut = full_cut.pad(duration=0.3)
    if padding_only:
        cut = cut.tracks[-1].cut
    cuts = CutSet.from_cuts([full_cut, cut] if after_data_cut else [cut])
    with pytest.raises((AttributeError, TypeError)):
        cuts.compute_global_feature_stats()


@pytest.mark.parametrize("max_cuts", [None, 1, 100])
@pytest.mark.parametrize("lazy", [False, True])
def test_compute_cmvn_stats_weights_truncated_cuts(
    stored_feature_cut, tmp_path, caplog, max_cuts, lazy
):
    full_cut, values = stored_feature_cut
    short_cut = full_cut.truncate(offset=0.02, duration=0.03)
    long_cut = full_cut.truncate(offset=0.11, duration=0.07)
    np.testing.assert_array_equal(short_cut.load_features(), values[2:5])
    np.testing.assert_array_equal(long_cut.load_features(), values[11:18])
    cuts = CutSet.from_cuts([dummy_cut(99).drop_features(), short_cut, long_cut])
    original = list(cuts.to_dicts())
    expected = (
        values[2:5] if max_cuts == 1 else np.concatenate([values[2:5], values[11:18]])
    )
    expected = expected.astype(np.float64)
    storage_path = tmp_path / "stats.pkl"
    with as_lazy(cuts) if lazy else nullcontext(cuts) as selected_cuts:
        stats = selected_cuts.compute_global_feature_stats(
            max_cuts=max_cuts, storage_path=storage_path
        )
    assert "only 2/3 cuts have features" in caplog.text
    with storage_path.open("rb") as f:
        persisted = pickle.load(f)
    for name, expected_stat in (
        ("norm_means", expected.mean(axis=0)),
        ("norm_stds", expected.std(axis=0)),
    ):
        np.testing.assert_allclose(stats[name], expected_stat)
        np.testing.assert_array_equal(stats[name], persisted[name])
    assert list(cuts.to_dicts()) == original


@pytest.mark.parametrize("empty", [False, True])
def test_compute_cmvn_stats_without_features(stored_feature_cut, empty):
    full_cut, _ = stored_feature_cut
    cuts = CutSet.from_cuts([] if empty else [dummy_cut(99).drop_features()])
    with pytest.raises(ValueError, match="Could not find any features"):
        cuts.compute_global_feature_stats()


@pytest.mark.parametrize("max_cuts,error", [(0, StopIteration), (-1, ValueError)])
def test_compute_cmvn_stats_rejects_invalid_limit(stored_feature_cut, max_cuts, error):
    full_cut, _ = stored_feature_cut
    with pytest.raises(error):
        CutSet.from_cuts([full_cut]).compute_global_feature_stats(max_cuts=max_cuts)


def test_global_mvn_from_truncated_cuts(stored_feature_cut):
    import torch

    from lhotse.dataset import GlobalMVN

    full_cut, values = stored_feature_cut
    cuts = CutSet.from_cuts(
        [
            full_cut.truncate(offset=0.02, duration=0.03),
            full_cut.truncate(offset=0.11, duration=0.07),
        ]
    )
    features = torch.from_numpy(np.concatenate([values[2:5], values[11:18]]))
    transform = GlobalMVN.from_cuts(cuts)
    normalized = transform(features)
    assert normalized.shape == features.shape
    assert normalized.dtype == features.dtype
    torch.testing.assert_close(
        normalized.mean(dim=0), torch.zeros(3), atol=1e-6, rtol=0
    )
    torch.testing.assert_close(normalized.std(dim=0, unbiased=False), torch.ones(3))
    torch.testing.assert_close(transform.inverse(normalized), features)


@pytest.mark.parametrize("max_cuts", [None, 1])
def test_compute_cmvn_stats_on_the_fly(max_cuts):
    cut_set = CutSet.from_json("test/fixtures/libri/cuts.json")
    fbank = Fbank()
    with TemporaryDirectory() as d:
        cut_set = cut_set.compute_and_store_features(fbank, d)
        # precomputed
        precomputed_stats = cut_set.compute_global_feature_stats(max_cuts=max_cuts)
        # on the fly
        on_the_fly_stats = cut_set.compute_global_feature_stats(
            max_cuts=max_cuts, extractor=fbank
        )
    for key in ("norm_means", "norm_stds"):
        np.testing.assert_almost_equal(
            precomputed_stats[key], on_the_fly_stats[key], decimal=3
        )


@pytest.mark.parametrize("nj", [1, 2])
def test_compute_and_store_features_lazy(nj):
    eager_cuts = CutSet.from_json("test/fixtures/libri/cuts.json").repeat(10)
    with as_lazy(eager_cuts) as cut_set:
        fbank = Fbank()
        with TemporaryDirectory() as d:
            with_feats = cut_set.compute_and_store_features(fbank, d, num_jobs=nj)
            assert len(with_feats) == len(cut_set)
            assert set(with_feats.ids) == set(cut_set.ids)
            assert all(c.has_features for c in with_feats)


def test_modify_ids(cut_set_with_mixed_cut):
    cut_set = cut_set_with_mixed_cut.modify_ids(lambda cut_id: f"{cut_id}_suffix")
    for ref_cut, mod_cut in zip(cut_set_with_mixed_cut, cut_set):
        assert mod_cut.id == f"{ref_cut.id}_suffix"


def test_map_cut_set(cut_set_with_mixed_cut):
    cut_set = cut_set_with_mixed_cut.map(lambda cut: cut.pad(duration=1000.0))
    for cut in cut_set:
        assert cut.duration == 1000.0


@pytest.mark.skip(reason="For now, we are avoiding checking this explicitly.")
def test_map_cut_set_rejects_noncut(cut_set_with_mixed_cut):
    with pytest.raises(AssertionError):
        cut_set = cut_set_with_mixed_cut.map(lambda cut: "not-a-cut")


@pytest.mark.parametrize("num_jobs", [1, 2])
def test_store_audio(num_jobs):
    cut_set = CutSet.from_json("test/fixtures/ljspeech/cuts.json")
    cut_set = cut_set.sort_by_duration()
    with TemporaryDirectory() as tmpdir:
        for bits in (16, 24, None):
            stored_cut_set = cut_set.save_audios(
                tmpdir, format="flac", bits_per_sample=bits, num_jobs=num_jobs
            )
            stored_cut_set = stored_cut_set.sort_by_duration()
            for cut1, cut2 in zip(cut_set, stored_cut_set):
                samples1 = cut1.load_audio()
                samples2 = cut2.load_audio()
                assert np.array_equal(samples1, samples2)
            assert len(stored_cut_set) == len(cut_set)


def test_cut_set_subset_cut_ids_preserves_order():
    cuts = DummyManifest(CutSet, begin_id=0, end_id=1000)
    cut_ids = ["dummy-mono-cut-0010", "dummy-mono-cut-0171", "dummy-mono-cut-0009"]
    subcuts = cuts.subset(cut_ids=cut_ids)
    cut1, cut2, cut3 = subcuts
    assert cut1.id == "dummy-mono-cut-0010"
    assert cut2.id == "dummy-mono-cut-0171"
    assert cut3.id == "dummy-mono-cut-0009"


def test_cut_set_subset_cut_ids_preserves_order_with_lazy_manifest():
    cuts = DummyManifest(CutSet, begin_id=0, end_id=1000)
    cut_ids = ["dummy-mono-cut-0010", "dummy-mono-cut-0171", "dummy-mono-cut-0009"]
    with NamedTemporaryFile(suffix=".jsonl.gz") as f:
        cuts.to_file(f.name)
        cuts = cuts.from_jsonl_lazy(f.name)
        subcuts = cuts.subset(cut_ids=cut_ids)
        cut1, cut2, cut3 = subcuts
        assert cut1.id == "dummy-mono-cut-0010"
        assert cut2.id == "dummy-mono-cut-0171"
        assert cut3.id == "dummy-mono-cut-0009"


def test_cut_set_decompose():
    c = dummy_cut(
        0,
        start=5.0,
        duration=10.0,
        supervisions=[dummy_supervision(0, start=0.0), dummy_supervision(1, start=6.5)],
    )
    assert c.start == 5.0
    assert c.end == 15.0
    cuts = CutSet.from_cuts([c])

    recs, sups, feats = cuts.decompose()

    assert isinstance(recs, RecordingSet)
    assert len(recs) == 1
    assert recs[0].id == "dummy-recording-0000"

    assert isinstance(sups, SupervisionSet)
    assert len(sups) == 2
    assert sups[0].id == "dummy-segment-0000"
    assert sups[0].start == 5.0
    assert sups[0].end == 6.0
    assert sups[1].id == "dummy-segment-0001"
    assert sups[1].start == 11.5
    assert sups[1].end == 12.5

    assert isinstance(feats, FeatureSet)
    assert len(feats) == 1


def test_cut_set_decompose_doesnt_duplicate_recording():
    c = dummy_cut(0)
    c2 = dummy_cut(0)
    c2.id = "dummy-cut-0001"  # override cut ID, retain identical recording ID as `c`
    cuts = CutSet.from_cuts([c, c2])

    recs, sups, feats = cuts.decompose()

    assert isinstance(recs, RecordingSet)
    # deduplicated recording
    assert len(recs) == 1
    assert recs[0].id == "dummy-recording-0000"

    assert sups is None

    assert isinstance(feats, FeatureSet)
    # not deduplicated features
    assert len(feats) == 2


def test_cut_set_decompose_output_dir():
    c = dummy_cut(
        0,
        start=5.0,
        duration=10.0,
        supervisions=[dummy_supervision(0, start=0.0), dummy_supervision(1, start=6.5)],
    )
    assert c.start == 5.0
    assert c.end == 15.0
    cuts = CutSet.from_cuts([c])

    with TemporaryDirectory() as td:
        td = Path(td)
        recs, sups, feats = cuts.decompose(output_dir=td)
        assert list(recs) == list(load_manifest(td / "recordings.jsonl.gz"))
        assert list(sups) == list(load_manifest(td / "supervisions.jsonl.gz"))
        assert list(feats) == list(load_manifest(td / "features.jsonl.gz"))


def test_cut_set_decompose_output_dir_doesnt_duplicate_recording():
    c = dummy_cut(0)
    c2 = dummy_cut(0)
    c2.id = "dummy-cut-0001"  # override cut ID, retain identical recording ID as `c`
    cuts = CutSet.from_cuts([c, c2])

    with TemporaryDirectory() as td:
        td = Path(td)
        cuts.decompose(output_dir=td)

        recs = load_manifest(td / "recordings.jsonl.gz")
        assert isinstance(recs, RecordingSet)
        # deduplicated recording
        assert len(recs) == 1
        assert recs[0].id == "dummy-recording-0000"


@pytest.mark.parametrize("lazy", [False, True])
def test_cut_set_decompose_and_recompose_after_feature_extraction(tmp_path, lazy):
    rec0 = Recording(
        id="rec-0",
        sources=[
            AudioSource(type="file", channels=[0, 1], source="test/fixtures/stereo.wav")
        ],
        sampling_rate=8000,
        num_samples=8000,
        duration=1.0,
    )
    rec1 = Recording(
        id="rec-1",
        sources=[
            AudioSource(type="file", channels=[0, 1], source="test/fixtures/stereo.wav")
        ],
        sampling_rate=8000,
        num_samples=8000,
        duration=1.0,
    )
    mono = MonoCut(
        id="cut-0",
        start=0.2,
        duration=0.6,
        channel=0,
        recording=rec0,
        supervisions=[
            SupervisionSegment(
                id="sup-0",
                recording_id=rec0.id,
                start=0.1,
                duration=0.3,
                channel=0,
                text="hello",
            )
        ],
    )
    multi = MultiCut(
        id="cut-1",
        start=0.0,
        duration=1.0,
        channel=[0, 1],
        recording=rec1,
        supervisions=[
            SupervisionSegment(
                id="sup-1",
                recording_id=rec1.id,
                start=0.1,
                duration=0.5,
                channel=[0, 1],
                text="world",
            )
        ],
    )

    cuts = CutSet.from_cuts([mono, multi]).compute_and_store_features(
        extractor=Fbank(FbankConfig(sampling_rate=8000)),
        storage_path=tmp_path / "feats",
        storage_type=NumpyFilesWriter,
    )

    for cut in cuts:
        assert cut.features.recording_id == cut.recording_id
        dropped = cut.drop_recording()
        assert dropped.recording_id == cut.recording_id
        validate(dropped, read_data=True)

    recs, sups, feats = cuts.decompose(output_dir=tmp_path / "decomposed")
    recomposed = CutSet.from_manifests(
        recordings=recs,
        supervisions=sups,
        features=feats,
        output_path=tmp_path / "recomposed.jsonl.gz" if lazy else None,
        lazy=lazy,
    )

    recomposed_list = list(recomposed)
    assert len(recomposed_list) == 2
    validate(recomposed, read_data=True)

    for orig, recomp in zip(cuts, recomposed_list):
        assert type(recomp) is type(orig)
        assert recomp.recording == orig.recording
        assert recomp.features == orig.features
        assert recomp.supervisions == orig.supervisions
        assert recomp.start == orig.start
        assert recomp.duration == orig.duration
        assert recomp.channel == orig.channel
        orig_arr = orig.load_features()
        recomp_arr = recomp.load_features()
        assert recomp_arr.shape == orig_arr.shape
        assert recomp_arr.dtype == orig_arr.dtype
        np.testing.assert_array_equal(recomp_arr, orig_arr)


@pytest.mark.parametrize("to_disk", [False, True])
def test_cut_set_decompose_backfills_missing_feature_recording_id(tmp_path, to_disk):
    cut = dummy_cut(
        0,
        start=5.0,
        duration=10.0,
        supervisions=[dummy_supervision(0, start=0.5)],
    )
    cut.features = cut.features.copy_with(start=5.0, duration=10.0, recording_id=None)

    recs, sups, feats = CutSet.from_cuts([cut]).decompose(
        output_dir=tmp_path if to_disk else None
    )

    assert cut.features.recording_id is None
    assert list(feats)[0].recording_id == cut.recording_id

    recomposed = CutSet.from_manifests(
        recordings=recs, supervisions=sups, features=feats
    )
    assert len(recomposed) == 1
    assert recomposed[0].recording == cut.recording
    assert recomposed[0].supervisions == cut.supervisions
    assert recomposed[0].features == cut.features.copy_with(
        recording_id=cut.recording_id
    )


def test_cut_set_from_files():
    cs1 = DummyManifest(CutSet, begin_id=0, end_id=10)
    cs2 = DummyManifest(CutSet, begin_id=10, end_id=20)
    with (
        NamedTemporaryFile(suffix=".jsonl.gz") as f1,
        NamedTemporaryFile(suffix=".jsonl.gz") as f2,
    ):
        cs1.to_file(f1.name)
        f1.flush()
        cs2.to_file(f2.name)
        f2.flush()

        cs = CutSet.from_files([f1.name, f2.name], shuffle_iters=True, seed=0)
        # __getitem__ with int index iterates lazy manifets
        assert cs[0].id == "dummy-mono-cut-0000"
        # On second iteration, we see a different order
        assert cs[0].id == "dummy-mono-cut-0010"


def test_cut_set_duplicate_ids_allowed():
    cut = dummy_cut(0)
    cuts = CutSet.from_cuts([cut, cut])
    assert len(cuts) == 2
    assert cuts[0].id == cuts[1].id
