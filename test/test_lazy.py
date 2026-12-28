"""
Since the tests in this module handle very different types of *Set classes,
we try to leverage 'duration' attribute which is shared by all tested types of items
(cuts, features, recordings, supervisions).
"""

import random
import warnings
from concurrent.futures import ProcessPoolExecutor
from itertools import islice
from pathlib import Path

import pytest

import lhotse.lazy
from lhotse import CutSet, FeatureSet, RecordingSet, SupervisionSet, combine
from lhotse.cut.set import LazyCutMixer
from lhotse.cut.text import TextExample
from lhotse.lazy import (
    LazyFilter,
    LazyIteratorChain,
    LazyIteratorMultiplexer,
    LazyJsonlIterator,
    LazyRepeater,
    LazyTxtIterator,
    get_graph_origin,
)
from lhotse.testing.dummies import DummyManifest, as_lazy
from lhotse.testing.fixtures import with_dill_enabled
from lhotse.utils import fastcopy, is_module_available


@pytest.mark.parametrize(
    "manifest_type", [RecordingSet, SupervisionSet, FeatureSet, CutSet]
)
def test_combine_lazy(manifest_type):
    expected = DummyManifest(manifest_type, begin_id=0, end_id=200)
    with (
        as_lazy(DummyManifest(manifest_type, begin_id=0, end_id=68)) as part1,
        as_lazy(DummyManifest(manifest_type, begin_id=68, end_id=136)) as part2,
        as_lazy(DummyManifest(manifest_type, begin_id=136, end_id=200)) as part3,
    ):
        combined = combine(part1, part2, part3)
        # Equivalent under iteration
        assert list(combined) == list(expected)


@pytest.mark.parametrize(
    "manifest_type", [RecordingSet, SupervisionSet, FeatureSet, CutSet]
)
def test_combine_filtered_lazy(manifest_type):
    first = DummyManifest(manifest_type, begin_id=0, end_id=3)
    second = DummyManifest(manifest_type, begin_id=3, end_id=5)
    for idx, item in enumerate(first):
        item.duration = idx + 1

    def keep(item):
        return item.duration != 2

    with as_lazy(first) as lazy_first:
        combined = lazy_first.filter(keep) + second
        expected = [item for item in first if keep(item)] + list(second)
        for _ in range(2):
            assert list(combined) == expected
        with pytest.raises(TypeError):
            len(combined)


@pytest.mark.parametrize(
    "manifest_type", [RecordingSet, SupervisionSet, FeatureSet, CutSet]
)
def test_subset_first_lazy(manifest_type):
    any_set = DummyManifest(manifest_type, begin_id=0, end_id=200)
    expected = DummyManifest(manifest_type, begin_id=0, end_id=10)
    subset = any_set.subset(first=10)
    assert subset == expected


@pytest.mark.parametrize(
    "manifest_type", [RecordingSet, SupervisionSet, FeatureSet, CutSet]
)
def test_subset_last_lazy(manifest_type):
    any_set = DummyManifest(manifest_type, begin_id=0, end_id=200)
    expected = DummyManifest(manifest_type, begin_id=190, end_id=200)
    subset = any_set.subset(last=10)
    assert subset == expected


@pytest.mark.parametrize(
    "manifest_type", [RecordingSet, SupervisionSet, FeatureSet, CutSet]
)
@pytest.mark.parametrize(["first", "last"], [(None, None), (10, 10)])
def test_subset_raises_lazy(manifest_type, first, last):
    any_set = DummyManifest(manifest_type, begin_id=0, end_id=200)
    with pytest.raises(AssertionError):
        subset = any_set.subset(first=first, last=last)


@pytest.mark.parametrize(
    "manifest_type", [RecordingSet, SupervisionSet, FeatureSet, CutSet]
)
def test_map(manifest_type):

    expected = DummyManifest(manifest_type, begin_id=0, end_id=10)
    for item in expected:
        item.duration = 3.14

    def transform_fn(item):
        item.duration = 3.14
        return item

    data = DummyManifest(manifest_type, begin_id=0, end_id=10)
    eager_result = data.map(transform_fn)
    assert list(eager_result) == list(expected)

    with as_lazy(data) as lazy_data:
        lazy_result = lazy_data.map(transform_fn)
        assert list(lazy_result) == list(expected)


@pytest.mark.parametrize(
    "manifest_type", [RecordingSet, SupervisionSet, FeatureSet, CutSet]
)
def test_filter(manifest_type):

    expected = DummyManifest(manifest_type, begin_id=0, end_id=5)
    for idx, item in enumerate(expected):
        item.duration = idx

    def predicate(item):
        return item.duration < 5

    data = DummyManifest(manifest_type, begin_id=0, end_id=10)
    for idx, item in enumerate(data):
        item.duration = idx

    eager_result = data.filter(predicate)
    assert list(eager_result) == list(expected)

    with as_lazy(data) as lazy_data:
        lazy_result = lazy_data.filter(predicate)
        with pytest.raises(TypeError):
            len(lazy_result)
        assert list(lazy_result) == list(expected)


@pytest.mark.parametrize(
    "manifest_type", [RecordingSet, SupervisionSet, FeatureSet, CutSet]
)
@pytest.mark.parametrize("preserve_id", [True, False])
def test_repeat(manifest_type, preserve_id):
    data = DummyManifest(manifest_type, begin_id=0, end_id=10)

    expected = data + data

    eager_result = data.repeat(times=2, preserve_id=preserve_id)
    if preserve_id or manifest_type == FeatureSet:
        assert list(eager_result) == list(expected)
    else:
        items = list(eager_result)
        ref_items = list(expected)
        assert len(items) == len(ref_items)
        for i, refi in zip(items, ref_items):
            assert i.id.endswith("_repeat0") or i.id.endswith("_repeat1")
            i_modi = fastcopy(i, id=refi.id)
            assert i_modi == refi

    with as_lazy(data) as lazy_data:
        lazy_result = lazy_data.repeat(times=2, preserve_id=preserve_id)
        if preserve_id or manifest_type == FeatureSet:
            assert list(lazy_result) == list(expected)
        else:
            items = list(lazy_result)
            ref_items = list(expected)
            assert len(items) == len(ref_items)
            for i, refi in zip(items, ref_items):
                assert i.id.endswith("_repeat0") or i.id.endswith("_repeat1")
                i_modi = fastcopy(i, id=refi.id)
                assert i_modi == refi


@pytest.mark.parametrize(
    "manifest_type", [RecordingSet, SupervisionSet, FeatureSet, CutSet]
)
def test_repeat_infinite(manifest_type):
    data = DummyManifest(manifest_type, begin_id=0, end_id=10)

    # hard to test infinite iterables, iterate it 10x more times than the original size
    eager_result = data.repeat()
    for idx, item in enumerate(eager_result):
        if idx == 105:
            break
    assert idx == 105

    with as_lazy(data) as lazy_data:
        lazy_result = lazy_data.repeat()
        for idx, item in enumerate(lazy_result):
            if idx == 105:
                break
        assert idx == 105


def test_repeat_infinite_terminates_with_empty_iterable():
    data = []
    repeated_iter = LazyRepeater(data)
    result = list(repeated_iter)
    assert len(result) == 0


def _cut_number(cut):
    return int(cut.id.split("-")[-1])


def _two_filters_over_one_repeat(data, times):
    # Both filters iterate the same repeater object, each with its own iterator.
    repeat = LazyRepeater(data, times=times, preserve_id=True)
    return LazyIteratorMultiplexer(
        LazyFilter(repeat, lambda c: _cut_number(c) == 0),
        LazyFilter(repeat, lambda c: _cut_number(c) % 2 == 1),
        seed=0,
    )


@pytest.mark.parametrize("indexed", [False, True])
def test_filters_sharing_an_infinite_repeat_keep_both_branches(tmp_path, indexed):
    path = tmp_path / "cuts.jsonl"
    DummyManifest(CutSet, begin_id=0, end_id=10).to_jsonl(path)
    data = CutSet.from_file(path, indexed=indexed)
    # A finite repeat has no dead-source guard and reads the same as an
    # infinite one for the passes it has.
    expected = [c.id for c in islice(_two_filters_over_one_repeat(data, 1000), 200)]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        actual = [c.id for c in islice(_two_filters_over_one_repeat(data, None), 200)]
    assert actual == expected


@pytest.mark.parametrize("eager_copy_of_indexed", [False, True])
def test_random_filter_over_infinite_repeat_of_non_indexed_source_keeps_repeating(
    tmp_path, eager_copy_of_indexed
):
    if eager_copy_of_indexed:
        # Not indexed, but its items keep the graph origin of the indexed source.
        path = tmp_path / "cuts.jsonl"
        DummyManifest(CutSet, begin_id=0, end_id=3).to_jsonl(path)
        data = CutSet.from_file(path, indexed=True).to_eager()
    else:
        data = [1, 2, 3]

    def keep_randomly(x):
        return rng.random() < 0.2

    def key(x):
        return getattr(x, "id", x)

    rng = random.Random(0)
    finite = LazyFilter(LazyRepeater(data, times=10**6), keep_randomly)
    expected = [key(x) for x in islice(finite, 1000)]
    rng = random.Random(0)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        infinite = LazyFilter(LazyRepeater(data), keep_randomly)
        actual = [key(x) for x in islice(infinite, 1000)]
    assert len(actual) == 1000
    assert actual == expected


def test_filter_over_finite_repeat_is_unchanged():
    # Not an infinite repeat: every pass is read.
    seen = []

    def reject_and_record(x):
        seen.append(x)
        return False

    assert list(LazyFilter(LazyRepeater([1, 2], times=3), reject_and_record)) == []
    assert seen == [1, 2] * 3


@pytest.mark.parametrize(
    "manifest_type", [RecordingSet, SupervisionSet, FeatureSet, CutSet]
)
def test_to_eager(manifest_type):
    data = DummyManifest(manifest_type, begin_id=0, end_id=10)

    with as_lazy(data) as lazy_data:
        eager_data = lazy_data.to_eager()
        assert isinstance(eager_data.data, type(data.data))
        assert eager_data == data
        assert list(eager_data) == list(data)


@pytest.mark.parametrize(
    "manifest_type",
    [
        RecordingSet,
        SupervisionSet,
        pytest.param(
            FeatureSet,
            marks=pytest.mark.xfail(reason="FeatureSet does not support shuffling."),
        ),
        CutSet,
    ],
)
def test_shuffle(manifest_type):
    data = DummyManifest(manifest_type, begin_id=0, end_id=4)
    for idx, item in enumerate(data):
        item.duration = idx

    expected_durations = [2, 1, 3, 0]

    rng = random.Random(42)

    eager_result = data.shuffle(rng=rng)
    assert [item.duration for item in eager_result] == list(expected_durations)

    with as_lazy(data) as lazy_data:
        lazy_result = lazy_data.shuffle(rng=rng)
        assert [item.duration for item in lazy_result] == list(expected_durations)


def test_composable_operations():
    expected_durations = [0, 2, 4, 6, 8, 0, 2, 4, 6, 8]

    data = DummyManifest(CutSet, begin_id=0, end_id=10)
    for idx, cut in enumerate(data):
        cut.duration = idx

    def less_than_5s(item):
        return item.duration < 5

    def double_duration(item):
        return fastcopy(item, duration=item.duration * 2)

    eager_result = data.repeat(2).filter(less_than_5s).map(double_duration)
    assert [c.duration for c in eager_result] == expected_durations

    with as_lazy(data) as lazy_data:
        lazy_result = lazy_data.repeat(2).filter(less_than_5s).map(double_duration)
        assert [item.duration for item in lazy_result] == list(expected_durations)


def _get_ids(cuts):
    return [cut.id for cut in cuts]


@pytest.mark.xfail(
    not is_module_available("dill"),
    reason="This test will fail when 'dill' module is not installed as it won't be able to pickle a lambda.",
    raises=AttributeError,
)
def test_dillable(with_dill_enabled):
    cuts = DummyManifest(CutSet, begin_id=0, end_id=2)
    with as_lazy(cuts) as lazy_cuts:
        lazy_cuts = lazy_cuts.map(lambda c: fastcopy(c, id=c.id + "-random-suffix"))
        with ProcessPoolExecutor(1) as ex:
            # Moves the cutset which has a lambda stored somewhere to another process,
            # iterates it there, and gets results back to the main process.
            # Should work with dill, shouldn't work with just pickle.
            ids = list(ex.map(_get_ids, [lazy_cuts]))

        assert ids[0] == [
            "dummy-mono-cut-0000-random-suffix",
            "dummy-mono-cut-0001-random-suffix",
        ]


def test_lazy_jsonl_iterator_caches_len():
    cuts = DummyManifest(CutSet, begin_id=0, end_id=200)
    expected_len = 200
    with as_lazy(cuts) as cuts_lazy:
        path = cuts_lazy.data.path
        print(path)
        it = LazyJsonlIterator(path)
        assert it._len is None
        for _ in it:
            pass
        assert it._len is not None
        assert it._len == expected_len
        assert len(it) == expected_len


def test_lazy_txt_iterator(tmp_path: Path):
    txt = tmp_path / "test.txt"
    txt.write_text("a\nb\nc\n")

    it = LazyTxtIterator(txt)

    # Supports len
    assert len(it) == 3

    # Can be iterated, strips newlines
    texts = [t for t in it]
    assert texts == [TextExample("a"), TextExample("b"), TextExample("c")]

    # Can be iterated again
    texts = [t for t in it]
    assert texts == [TextExample("a"), TextExample("b"), TextExample("c")]


def test_lazy_txt_iterator_raw_text(tmp_path: Path):
    txt = tmp_path / "test.txt"
    txt.write_text("a\nb\nc\n")

    it = LazyTxtIterator(txt, as_text_example=False)

    # Supports len
    assert len(it) == 3

    # Can be iterated, strips newlines
    texts = [t for t in it]
    assert texts == ["a", "b", "c"]

    # Can be iterated again
    texts = [t for t in it]
    assert texts == ["a", "b", "c"]


@pytest.mark.parametrize(
    "make_node",
    [
        lambda a, b: LazyIteratorChain(a, b),
        lambda a, b: LazyIteratorMultiplexer(a, b, seed=0),
    ],
    ids=["chain", "mux"],
)
def test_iteration_checks_constant_time_access_once_per_pass(make_node, monkeypatch):
    # ``has_constant_time_access`` walks the whole source graph, so checking it per item makes
    # iteration cost grow with the graph size for every item.
    calls = []
    supports_graph_restore = lhotse.lazy.supports_graph_restore
    monkeypatch.setattr(
        lhotse.lazy,
        "supports_graph_restore",
        lambda *args, **kwargs: calls.append(1)
        or supports_graph_restore(*args, **kwargs),
    )
    a = DummyManifest(CutSet, begin_id=0, end_id=50).data
    b = DummyManifest(CutSet, begin_id=50, end_id=100).data
    node = make_node(a, b)

    assert len(list(node)) == 100
    assert len(calls) == 1


@pytest.fixture
def count_constant_time_access_checks(monkeypatch):
    # ``has_constant_time_access`` walks the whole source graph, so checking it per
    # item makes the cost of every item grow with the graph size.
    calls = []
    prop = LazyCutMixer.has_constant_time_access
    monkeypatch.setattr(
        LazyCutMixer,
        "has_constant_time_access",
        property(lambda self: calls.append(1) or prop.fget(self)),
    )
    return calls


def indexed_mix(tmp_path: Path):
    DummyManifest(CutSet, begin_id=0, end_id=40).to_jsonl(tmp_path / "speech.jsonl")
    DummyManifest(CutSet, begin_id=100, end_id=110).to_jsonl(tmp_path / "noise.jsonl")
    speech = CutSet.from_file(tmp_path / "speech.jsonl", indexed=True)
    noise = CutSet.from_file(tmp_path / "noise.jsonl", indexed=True)
    return speech.mix(noise, snr=(10, 20), seed=0, preserve_id="left")


def test_cut_set_mixing_checks_constant_time_access_once_per_pass(
    tmp_path, count_constant_time_access_checks
):
    mixed = indexed_mix(tmp_path)

    assert len(list(mixed)) == 40
    assert len(count_constant_time_access_checks) == 1


def test_cut_set_mixing_getitem_rejects_non_indexed_source(tmp_path):
    speech = DummyManifest(CutSet, begin_id=0, end_id=4)
    speech.to_jsonl(tmp_path / "speech.jsonl")
    DummyManifest(CutSet, begin_id=100, end_id=102).to_jsonl(tmp_path / "noise.jsonl")
    noise = CutSet.from_file(tmp_path / "noise.jsonl", indexed=True)
    mixed = CutSet.from_file(tmp_path / "speech.jsonl").mix(noise, seed=0)

    for _ in range(2):
        with pytest.raises(TypeError, match="constant-time indexed access"):
            mixed.data[0]


def test_cut_set_mixing_checks_noise_access_once_per_pass(tmp_path, monkeypatch):
    calls = []
    noise_is_indexed = LazyCutMixer._noise_is_indexed
    monkeypatch.setattr(
        LazyCutMixer,
        "_noise_is_indexed",
        lambda self: calls.append(1) or noise_is_indexed(self),
    )
    mixed = indexed_mix(tmp_path)

    assert len(list(mixed)) == 40
    # Once in has_constant_time_access and once for the pass, not per noise draw.
    assert len(calls) == 2


def test_cut_set_mixing_getitem_rejects_random_seed_set_later(tmp_path):
    mixed = indexed_mix(tmp_path)
    token = get_graph_origin(next(iter(mixed)))
    mixed.data[token]

    mixed.data.seed = random.Random(0)

    with pytest.raises(TypeError, match="constant-time indexed access"):
        mixed.data[token]


def test_cut_set_mixing_getitem_ignores_streaming_noise_iterator(tmp_path):
    DummyManifest(CutSet, begin_id=0, end_id=40).to_jsonl(tmp_path / "speech.jsonl")
    DummyManifest(CutSet, begin_id=100, end_id=110).to_jsonl(tmp_path / "noise.jsonl")

    def build(inner_seed):
        speech = CutSet.from_file(tmp_path / "speech.jsonl", indexed=True)
        noise = CutSet.from_file(tmp_path / "noise.jsonl", indexed=True)
        # A random.Random seed disables constant-time access of the nested mixer,
        # so the outer mixer streams its noise until the seed is replaced.
        nested_noise = noise.mix(noise, seed=inner_seed, preserve_id="left")
        return speech.mix(nested_noise, snr=(10, 20), seed=0, preserve_id="left")

    mixed = build(inner_seed=random.Random(1))
    next(iter(mixed))
    mixed.data.mix_in_cuts.data.seed = 3
    expected = build(inner_seed=3).data[0].to_dict()

    assert mixed.data.has_constant_time_access
    assert [mixed.data[0].to_dict() for _ in range(5)] == [expected] * 5
