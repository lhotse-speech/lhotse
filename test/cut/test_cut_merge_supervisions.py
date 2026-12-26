import pytest

from lhotse import CutSet, MonoCut
from lhotse.cut import PaddingCut
from lhotse.supervision import AlignmentItem, SupervisionSegment
from lhotse.testing.dummies import (
    DummyManifest,
    dummy_cut,
    dummy_multi_cut,
    dummy_supervision,
)


@pytest.mark.parametrize("merge_policy", ["delimiter", "keep_first"])
def test_mono_cut_merge_supervisions(merge_policy):
    cut = dummy_cut(
        0,
        duration=10,
        supervisions=[
            dummy_supervision(0, start=1, duration=2),
            dummy_supervision(1, start=5, duration=3),
        ],
    )
    assert len(cut.supervisions) == 2

    mcut = cut.merge_supervisions(merge_policy=merge_policy)

    # original not modified
    assert len(cut.supervisions) == 2
    assert len(mcut.supervisions) == 1

    s = mcut.supervisions[0]
    assert s.recording_id == "dummy-recording-0000"  # not changed
    assert s.recording_id == cut.supervisions[0].recording_id
    assert s.start == 1
    assert s.end == 8
    assert s.duration == 7
    assert s.channel == 0
    assert s.text == "irrelevant irrelevant"
    assert s.custom is not None
    if merge_policy == "delimiter":
        assert s.id == "cat#dummy-segment-0000#dummy-segment-0001"
        assert s.language == "cat#irrelevant#irrelevant"
        assert s.speaker == "cat#irrelevant#irrelevant"
        assert s.gender == "cat#irrelevant#irrelevant"
        assert s.custom["custom_field"] == "cat#irrelevant#irrelevant"
    else:
        assert s.id == "dummy-segment-0000"
        assert s.language == "irrelevant"
        assert s.speaker == "irrelevant"
        assert s.gender == "irrelevant"
        assert s.custom["custom_field"] == "irrelevant"


@pytest.mark.parametrize("merge_policy", ["delimiter", "keep_first"])
@pytest.mark.parametrize("empty_alignment_index", [None, 0, 1, 2])
def test_mono_cut_merge_supervisions_alignments(merge_policy, empty_alignment_index):
    word_alignments = [
        (
            []
            if i == empty_alignment_index
            else [AlignmentItem(f"word-{i}", start=i + 0.1, duration=0.2, score=0.9)]
        )
        for i in range(3)
    ]
    phone_alignment = [AlignmentItem("phone", start=1.1, duration=0.2)]
    supervisions = [
        dummy_supervision(
            i,
            start=i,
            duration=0.5,
            alignment={"word": alignment},
        )
        for i, alignment in enumerate(word_alignments)
    ]
    supervisions[1].alignment["phone"] = phone_alignment
    cut = dummy_cut(
        0,
        duration=3,
        supervisions=[supervisions[2], supervisions[0], supervisions[1]],
    )
    original = cut.to_dict()
    expected_words = [item for alignment in word_alignments for item in alignment]

    merged_cut = cut.merge_supervisions(merge_policy=merge_policy)

    assert len(merged_cut.supervisions) == 1
    merged_alignment = merged_cut.supervisions[0].alignment
    assert merged_alignment == {"word": expected_words, "phone": phone_alignment}
    assert all(merged_alignment["word"] is not source for source in word_alignments)
    assert merged_alignment["phone"] is phone_alignment
    assert cut.to_dict() == original
    assert MonoCut.from_dict(merged_cut.to_dict()) == merged_cut

    merged_alignment["word"].clear()
    assert cut.to_dict() == original


def test_mono_cut_merge_supervisions_identity():
    cut = dummy_cut(0, supervisions=[dummy_supervision(0)])
    mcut = cut.merge_supervisions()
    assert cut == mcut


def test_mono_cut_merge_supervisions_no_supervisions():
    cut = dummy_cut(0, supervisions=[])
    mcut = cut.merge_supervisions()
    assert cut == mcut


def test_mono_cut_merge_supervisions_empty_fields():
    cut = dummy_cut(
        0,
        duration=2,
        supervisions=[dummy_supervision(0), dummy_supervision(1, start=1)],
    )
    # set the fields to None to check if the merged spvn also has None
    cut.supervisions[0].speaker = None
    cut.supervisions[1].speaker = None
    mcut = cut.merge_supervisions()
    assert mcut.supervisions[0].speaker is None


def test_mono_cut_merge_supervisions_custom_merge_fn():
    cut = dummy_cut(
        0,
        duration=2,
        supervisions=[dummy_supervision(0), dummy_supervision(1, start=1)],
    )
    # Note: in tests, by default there exists one custom field called "custom_field"
    #       we add custom field "a" and define a different merging behavior for it.
    cut.supervisions[0].custom["a"] = 20
    cut.supervisions[1].custom["a"] = -13
    mcut = cut.merge_supervisions(
        custom_merge_fn=lambda k, vs: sum(vs) if k == "a" else None
    )
    assert isinstance(mcut.supervisions[0].custom, dict)
    assert mcut.supervisions[0].custom["a"] == 7
    # "dummy_supervision" object has a "custom_field" set by default
    assert mcut.supervisions[0].custom["custom_field"] is None


def test_padding_cut_merge_supervisions():
    cut = PaddingCut("x", 1, 16000, 0)
    mcut = cut.merge_supervisions()
    assert cut == mcut


@pytest.mark.parametrize("merge_policy", ["delimiter", "keep_first"])
def test_mixed_cut_merge_supervisions(merge_policy):
    cut0 = dummy_cut(0, supervisions=[dummy_supervision(0)])
    cut1 = dummy_cut(1, supervisions=[dummy_supervision(1)])
    # overlapping supervisions -- note that we don't do anything smart for them.
    mixed = cut0.mix(cut1, offset_other_by=0.5)
    assert len(mixed.supervisions) == 2

    mcut = mixed.merge_supervisions(merge_policy=merge_policy)

    # original not modified
    assert len(mixed.supervisions) == 2
    assert len(mcut.supervisions) == 1

    s = mcut.supervisions[0]
    assert s.custom is not None
    if merge_policy == "delimiter":
        assert s.id == "cat#dummy-segment-0000#dummy-segment-0001"
        assert s.recording_id == "cat#dummy-recording-0000#dummy-recording-0001"
        assert s.language == "cat#irrelevant#irrelevant"
        assert s.speaker == "cat#irrelevant#irrelevant"
        assert s.gender == "cat#irrelevant#irrelevant"
        assert s.custom["custom_field"] == "cat#irrelevant#irrelevant"
    else:
        assert s.id == "dummy-segment-0000"
        assert s.recording_id == "dummy-recording-0000"
        assert s.language == "irrelevant"
        assert s.speaker == "irrelevant"
        assert s.gender == "irrelevant"
        assert s.custom["custom_field"] == "irrelevant"
    assert s.start == 0
    assert s.end == 1.5
    assert s.duration == 1.5
    assert s.channel == -1
    assert s.text == "irrelevant irrelevant"


def test_mixed_cut_merge_supervisions_identity():
    cut = dummy_cut(0, supervisions=[dummy_supervision(0)])
    cut = cut.append(cut.drop_supervisions())
    mcut = cut.merge_supervisions()
    assert cut == mcut


@pytest.mark.parametrize("merge_policy", ["delimiter", "keep_first"])
def test_multi_cut_merge_supervisions_simple(merge_policy):
    cut = dummy_multi_cut(
        0,
        duration=10,
        supervisions=[
            dummy_supervision(0, start=1, duration=2),
            dummy_supervision(1, start=5, duration=3),
        ],
    )
    assert len(cut.supervisions) == 2

    mcut = cut.merge_supervisions(merge_policy=merge_policy)

    # original not modified
    assert len(cut.supervisions) == 2
    assert len(mcut.supervisions) == 1

    s = mcut.supervisions[0]
    assert s.recording_id == "dummy-recording-0000"  # not changed
    assert s.recording_id == cut.supervisions[0].recording_id
    assert s.start == 1
    assert s.end == 8
    assert s.duration == 7
    assert s.channel == [0]
    assert s.text == "irrelevant irrelevant"
    assert s.custom is not None
    if merge_policy == "delimiter":
        assert s.id == "cat#dummy-segment-0000#dummy-segment-0001"
        assert s.language == "cat#irrelevant#irrelevant"
        assert s.speaker == "cat#irrelevant#irrelevant"
        assert s.gender == "cat#irrelevant#irrelevant"
        assert s.custom["custom_field"] == "cat#irrelevant#irrelevant"
    else:
        assert s.id == "dummy-segment-0000"
        assert s.language == "irrelevant"
        assert s.speaker == "irrelevant"
        assert s.gender == "irrelevant"
        assert s.custom["custom_field"] == "irrelevant"


@pytest.mark.parametrize("merge_channels", [True, False])
def test_multi_cut_merge_supervisions_per_channel(merge_channels):
    cut = dummy_multi_cut(
        0,
        duration=10,
        supervisions=[
            dummy_supervision(0, start=1, duration=2, channel=[0, 1]),
            dummy_supervision(1, start=5, duration=3, channel=[0, 1]),
            dummy_supervision(2, start=2, duration=3, channel=[5, 6]),
        ],
    )
    assert len(cut.supervisions) == 3

    mcut = cut.merge_supervisions(merge_channels=merge_channels)

    # original not modified
    assert len(cut.supervisions) == 3
    assert len(mcut.supervisions) == (1 if merge_channels else 2)

    s = mcut.supervisions[0]
    if merge_channels:
        assert s.id == "cat#dummy-segment-0000#dummy-segment-0002#dummy-segment-0001"
        assert s.recording_id == "dummy-recording-0000"  # not changed
        assert s.recording_id == cut.supervisions[0].recording_id
        assert s.start == 1
        assert s.end == 8
        assert s.duration == 7
        assert s.channel == [0, 1, 5, 6]
        assert s.text == "irrelevant irrelevant irrelevant"
        assert s.language == "cat#irrelevant#irrelevant#irrelevant"
        assert s.speaker == "cat#irrelevant#irrelevant#irrelevant"
        assert s.gender == "cat#irrelevant#irrelevant#irrelevant"
        assert s.custom is not None
        assert s.custom["custom_field"] == "cat#irrelevant#irrelevant#irrelevant"
    else:
        assert s.id == "cat#dummy-segment-0000#dummy-segment-0001"
        assert s.recording_id == "dummy-recording-0000"  # not changed
        assert s.recording_id == cut.supervisions[0].recording_id
        assert s.start == 1
        assert s.end == 8
        assert s.duration == 7
        assert s.channel == [0, 1]
        assert s.text == "irrelevant irrelevant"
        assert s.language == "cat#irrelevant#irrelevant"
        assert s.speaker == "cat#irrelevant#irrelevant"
        assert s.gender == "cat#irrelevant#irrelevant"
        assert s.custom is not None
        assert s.custom["custom_field"] == "cat#irrelevant#irrelevant"


def test_cut_set_merge_supervisions():
    cuts = DummyManifest(CutSet, begin_id=0, end_id=2)
    mcuts = cuts.merge_supervisions()
    assert cuts == mcuts


@pytest.mark.parametrize("inner_start", [0.25, 0.5])
def test_mono_cut_merge_nested_supervisions(inner_start):
    cut = dummy_cut(0)
    cut.supervisions = [
        SupervisionSegment("a", cut.recording_id, 0.25, 0.75, text="outer"),
        SupervisionSegment("b", cut.recording_id, inner_start, 0.125, text="inner"),
    ]

    with pytest.warns(UserWarning, match="merging overlapping"):
        merged = cut.merge_supervisions()

    (sup,) = merged.supervisions
    assert sup.text == "outer inner"
    assert (sup.start, sup.end) == (0.25, 1.0)
    (trimmed,) = merged.trim_to_supervisions()
    assert trimmed.num_samples == 12000


@pytest.mark.parametrize("merge_channels", [True, False])
def test_multi_cut_merge_nested_supervisions(merge_channels):
    cut = dummy_multi_cut(0)
    cut.supervisions = [
        SupervisionSegment("a", cut.recording_id, 0, 1, channel=[0]),
        SupervisionSegment("b", cut.recording_id, 0.25, 0.25, channel=[0]),
        SupervisionSegment("c", cut.recording_id, 0.5, 0.25, channel=[1]),
    ]

    merged = cut.merge_supervisions(merge_channels=merge_channels)

    assert [(s.channel, s.start, s.end) for s in merged.supervisions] == (
        [([0, 1], 0, 1)] if merge_channels else [([0], 0, 1), ([1], 0.5, 0.75)]
    )


def test_mixed_cut_merge_nested_supervisions():
    outer = dummy_cut(0, supervisions=[dummy_supervision(0, text=None, alignment=None)])
    inner = dummy_cut(
        1,
        supervisions=[dummy_supervision(1, duration=0.25, text=None, alignment=None)],
    )
    mixed = outer.mix(inner, offset_other_by=0.25)

    (sup,) = mixed.merge_supervisions().supervisions

    assert (sup.start, sup.end, sup.channel) == (0, 1, -1)


def test_merge_nested_supervisions_after_left_padding():
    from lhotse.dataset.speech_recognition import validate_for_asr

    cut = dummy_multi_cut(0).drop_features()
    words = [AlignmentItem("outer", 0, 1), AlignmentItem("inner", 0.25, 0.25)]
    cut.supervisions = [
        SupervisionSegment(
            id=w.symbol,
            recording_id=cut.recording_id,
            start=w.start,
            duration=w.duration,
            channel=[0, 1],
            alignment={"word": [w]},
        )
        for w in words
    ]
    padded = cut.pad(duration=1.25, direction="left")

    merged = padded.merge_supervisions()
    validate_for_asr(CutSet.from_cuts([merged]))
    (sup,) = merged.supervisions
    assert (sup.start, sup.end) == (0.25, 1.25)
    assert sup.alignment["word"] == words
    (trimmed,) = merged.trim_to_supervisions(keep_all_channels=True)
    assert trimmed.num_samples == 16000
