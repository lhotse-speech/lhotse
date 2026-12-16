from pathlib import Path
from typing import Dict, List

import pytest

from lhotse.supervision import AlignmentItem, SupervisionSegment, SupervisionSet
from lhotse.testing.dummies import (
    DummyManifest,
    dummy_alignment,
    dummy_supervision,
    remove_spaces_from_segment_text,
)
from lhotse.utils import fastcopy


@pytest.fixture
def external_supervision_set() -> SupervisionSet:
    return SupervisionSet.from_json(
        "test/fixtures/supervision.json"
    ).with_alignment_from_ctm("test/fixtures/supervision.ctm")


@pytest.fixture
def external_supervision_set_with_scores() -> SupervisionSet:
    return SupervisionSet.from_json(
        "test/fixtures/supervision.json"
    ).with_alignment_from_ctm("test/fixtures/supervision_with_scores.ctm")


@pytest.fixture
def external_alignment() -> Dict[str, List[AlignmentItem]]:
    return {
        "word": [
            AlignmentItem("transcript", 0.1, 0.08),
            AlignmentItem("of", 0.18, 0.02),
            AlignmentItem("the", 0.2, 0.03),
            AlignmentItem("first", 0.23, 0.07),
            AlignmentItem("segment", 0.3, 0.1),
        ]
    }


@pytest.fixture
def external_alignment_with_scores() -> Dict[str, List[AlignmentItem]]:
    return {
        "word": [
            AlignmentItem("transcript", 0.1, 0.08, 0.9),
            AlignmentItem("of", 0.18, 0.02, 0.8),
            AlignmentItem("the", 0.2, 0.03, 0.85),
            AlignmentItem("first", 0.23, 0.07, 0.7),
            AlignmentItem("segment", 0.3, 0.1, 0.98),
        ]
    }


def test_supervision_map(external_supervision_set):
    for s in external_supervision_set.map(remove_spaces_from_segment_text):
        if s.text is not None:
            assert " " not in s.text


def test_supervision_transform_text(external_supervision_set):
    for s in external_supervision_set.transform_text(lambda text: "dummy"):
        if s.text is not None:
            assert s.text == "dummy"


def test_supervision_transform_alignment(external_supervision_set, type="word"):
    for s in external_supervision_set.transform_alignment(lambda symbol: "dummy"):
        if s.alignment is not None:
            assert all([a.symbol == "dummy" for a in s.alignment[type]])


def test_supervision_with_alignment(external_supervision_set, type="word"):
    sup = dummy_supervision(0, alignment=None)
    ali = [AlignmentItem("irrelevant", 0, 1.0)]
    sup_ali = sup.with_alignment("word", ali)
    assert sup.alignment is None
    assert isinstance(sup_ali.alignment, dict)
    assert "word" in sup_ali.alignment
    assert sup_ali.alignment["word"] == ali


def test_alignment_serialize_deserialize():
    item = AlignmentItem("ciao", start=0, duration=2.0, score=0.96)
    item_rec = AlignmentItem.deserialize(item.serialize())

    assert item == item_rec


def test_supervision_with_alignment_serialize_deserialize():
    ali = dummy_alignment()
    sup = dummy_supervision(0, alignment=ali)
    sup_rec = SupervisionSegment.from_dict(sup.to_dict())

    assert sup == sup_rec


def test_supervision_segment_with_full_metadata(
    external_supervision_set, external_alignment
):
    segment = external_supervision_set["segment-1"]
    assert "segment-1" == segment.id
    assert "recording-1" == segment.recording_id
    assert 0 == segment.channel
    assert 0.1 == segment.start
    assert 0.3 == segment.duration
    assert 0.4 == segment.end
    assert "transcript of the first segment" == segment.text
    assert "english" == segment.language
    assert "Norman Dyhrentfurth" == segment.speaker
    assert external_alignment == segment.alignment


def test_supervision_segment_with_no_metadata(external_supervision_set):
    segment = external_supervision_set["segment-2"]
    assert "segment-2" == segment.id
    assert "recording-1" == segment.recording_id
    assert 0 == segment.channel  # implicitly filled default value
    assert 0.5 == segment.start
    assert 0.4 == segment.duration
    assert 0.9 == segment.end
    assert segment.text is None
    assert segment.language is None
    assert segment.speaker is None


def test_create_supervision_segment_with_minimum_metadata():
    SupervisionSegment(id="X", recording_id="X", start=0.0, duration=0.1)


def test_supervision_custom_attributes():
    sup = SupervisionSegment(id="X", recording_id="X", start=0.0, duration=0.1)
    sup.eye_color = "green"
    sup.wer = 0.41

    assert sup.eye_color == "green"
    assert sup.custom["eye_color"] == "green"

    assert sup.wer == 0.41
    assert sup.custom["wer"] == 0.41

    with pytest.raises(AttributeError):
        sup.nonexistent_attr


def test_supervision_custom_attributes_serialization():
    sup = SupervisionSegment(id="X", recording_id="X", start=0.0, duration=0.1)
    sup.eye_color = "green"
    sup.wer = 0.41

    sup2 = SupervisionSegment.from_dict(sup.to_dict())

    assert sup2.eye_color == "green"
    assert sup2.custom["eye_color"] == "green"

    assert sup2.wer == 0.41
    assert sup2.custom["wer"] == 0.41

    with pytest.raises(AttributeError):
        sup.nonexistent_attr


def test_create_supervision_segment_with_all_metadata():
    SupervisionSegment(
        id="X",
        recording_id="X",
        start=0.0,
        duration=0.1,
        channel=0,
        text="wysokie szczyty",
        language="polish",
        speaker="Janusz",
        gender="male",
        alignment={
            "word": [
                AlignmentItem(symbol="wysokie", start=0.0, duration=0.05),
                AlignmentItem(symbol="szczyty", start=0.05, duration=0.05),
            ]
        },
    )


def test_supervision_set_from_rttm(tmpdir):
    rttm_str = """SPEAKER reco1 1 130.430000 2.350 <NA> <NA> juliet <NA> <NA>
                  SPEAKER reco1 1 157.610000 3.060 <NA> <NA> tbc <NA> <NA>
                  SPEAKER reco2 1 130.490000 0.450 <NA> <NA> chek <NA> <NA>"""
    tmpdir = Path(tmpdir)
    rttm_dir = tmpdir / "rttm"
    rttm_dir.mkdir()
    rttm_file = rttm_dir / "example.rttm"
    rttm_file.write_text(rttm_str)

    supervision_set = SupervisionSet.from_rttm(rttm_file)
    assert len(supervision_set) == 3


def test_supervision_set_with_alignment_from_ctm(
    external_supervision_set, external_alignment
):
    segment = external_supervision_set["segment-1"]
    assert external_alignment == segment.alignment
    assert external_supervision_set["segment-2"].alignment == {"word": []}
    assert external_supervision_set["segment-3"].alignment == {"word": []}
    for seg in external_supervision_set:
        assert type(seg) == SupervisionSegment


def test_supervision_set_with_alignment_from_ctm_with_scores(
    external_supervision_set_with_scores, external_alignment_with_scores
):
    segment = external_supervision_set_with_scores["segment-1"]
    assert external_alignment_with_scores == segment.alignment
    assert external_supervision_set_with_scores["segment-2"].alignment == {"word": []}
    assert external_supervision_set_with_scores["segment-3"].alignment == {"word": []}
    for seg in external_supervision_set_with_scores:
        assert type(seg) == SupervisionSegment


def test_supervision_set_write_alignment_to_ctm(external_supervision_set, tmp_path):
    tmp_ctm_file = tmp_path / "alignment.ctm"
    external_supervision_set.write_alignment_to_ctm(tmp_ctm_file)
    assert tmp_ctm_file.read_text() == Path("test/fixtures/supervision.ctm").read_text()


def test_supervision_set_iteration():
    supervision_set = SupervisionSet(
        segments={
            "X": SupervisionSegment(
                id="X", recording_id="X", channel=0, start=2.0, duration=2.5
            ),
            "Y": SupervisionSegment(
                id="Y", recording_id="X", channel=0, start=5.0, duration=5.0
            ),
        }
    )
    assert 2 == len(supervision_set)
    assert 2 == len(list(supervision_set))


def test_add_supervision_sets():
    expected = DummyManifest(SupervisionSet, begin_id=0, end_id=10)
    supervision_set_1 = DummyManifest(SupervisionSet, begin_id=0, end_id=5)
    supervision_set_2 = DummyManifest(SupervisionSet, begin_id=5, end_id=10)
    combined = supervision_set_1 + supervision_set_2
    assert list(combined) == list(expected)


@pytest.fixture
def search_supervision_set():
    return SupervisionSet.from_segments(
        [
            SupervisionSegment(
                id="s1", recording_id="r1", start=0, duration=5.0, channel=0
            ),
            SupervisionSegment(
                id="s2", recording_id="r1", start=4.5, duration=2.0, channel=1
            ),
            SupervisionSegment(
                id="s3", recording_id="r1", start=8.0, duration=3.0, channel=0
            ),
            SupervisionSegment(
                id="s4", recording_id="r2", start=1, duration=5.0, channel=0
            ),
        ]
    )


@pytest.mark.parametrize("adjust_offset", [False, True])
def test_supervision_set_find_recording_id(search_supervision_set, adjust_offset):
    segments = list(
        search_supervision_set.find(recording_id="r1", adjust_offset=adjust_offset)
    )
    assert len(segments) == 3
    assert segments[0].id == "s1"
    assert segments[0].start == 0
    assert segments[1].id == "s2"
    assert segments[1].start == 4.5
    assert segments[2].id == "s3"
    assert segments[2].start == 8.0


@pytest.mark.parametrize("adjust_offset", [False, True])
def test_supervision_set_find_channel(search_supervision_set, adjust_offset):
    segments = list(
        search_supervision_set.find(
            recording_id="r1", channel=0, adjust_offset=adjust_offset
        )
    )
    assert len(segments) == 2
    assert segments[0].id == "s1"
    assert segments[0].start == 0
    assert segments[1].id == "s3"
    assert segments[1].start == 8.0


@pytest.mark.parametrize(
    ["adjust_offset", "expected_start0", "expected_start1"],
    [(False, 4.5, 8.0), (True, 4.0, 7.5)],
)
def test_supervision_set_find_start_after(
    search_supervision_set, adjust_offset, expected_start0, expected_start1
):
    segments = list(
        search_supervision_set.find(
            recording_id="r1", start_after=0.5, adjust_offset=adjust_offset
        )
    )
    assert len(segments) == 2
    assert segments[0].id == "s2"
    assert segments[0].start == expected_start0
    assert segments[1].id == "s3"
    assert segments[1].start == expected_start1


@pytest.mark.parametrize(
    ["adjust_offset", "expected_start"], [(False, 4.5), (True, 4.0)]
)
def test_supervision_set_find_start_after_end_before(
    search_supervision_set, adjust_offset, expected_start
):
    segments = list(
        search_supervision_set.find(
            recording_id="r1",
            start_after=0.5,
            end_before=10.0,
            adjust_offset=adjust_offset,
        )
    )
    assert len(segments) == 1
    assert segments[0].id == "s2"
    assert segments[0].start == expected_start


@pytest.fixture
def supervision():
    return SupervisionSegment("sup", "rec", start=-5, duration=18)


@pytest.mark.parametrize(
    ["trim_end", "expected_end"],
    [
        (10, 10),
        (18, 13),
        (20, 13),
    ],
)
def test_supervision_trim(supervision, trim_end, expected_end):
    trimmed = supervision.trim(trim_end)
    assert trimmed.start == 0
    assert trimmed.duration == expected_end


def test_supervision_trim_outside_the_window_has_no_duration():
    segment = SupervisionSegment(
        "sup",
        "rec",
        start=10,
        duration=2,
        alignment={"word": [AlignmentItem(symbol="hi", start=10, duration=2)]},
    )
    trimmed = segment.trim(end=5)
    assert trimmed.start == 5
    assert trimmed.duration == 0
    assert trimmed.end == 5
    assert trimmed.alignment["word"][0].duration == 0
    assert trimmed.alignment["word"][0].start == 5

    earlier = SupervisionSegment("sup", "rec", start=-3, duration=1)
    trimmed = earlier.trim(end=10)
    assert trimmed.start == 0
    assert trimmed.duration == 0


@pytest.mark.parametrize("start", [0, 5])
def test_supervision_trim_does_not_affect_nonnegative_start(supervision, start):
    supervision = fastcopy(supervision, start=start)
    trimmed = supervision.trim(50)
    assert trimmed.start == start


@pytest.mark.parametrize("score", [None, 0.0, 0.95, -2.0])
@pytest.mark.parametrize(
    "start,end,expected_start,expected_duration",
    [
        (0.0, 4.0, 1.0, 2.0),
        (1.5, 4.0, 1.5, 1.5),
        (0.0, 2.0, 1.0, 1.0),
        (1.5, 2.5, 1.5, 1.0),
    ],
)
def test_alignment_trim_preserves_score(
    score, start, end, expected_start, expected_duration
):
    item = AlignmentItem("word", start=1.0, duration=2.0, score=score)
    actual = item.trim(start=start, end=end)
    assert actual.symbol == "word"
    assert actual.start == expected_start
    assert actual.duration == expected_duration
    assert actual.score == score
    assert item == AlignmentItem("word", start=1.0, duration=2.0, score=score)


@pytest.mark.parametrize("start,end", [(0.0, 0.5), (0.15, 0.35)])
def test_supervision_trim_preserves_ctm_scores(
    external_supervision_set_with_scores, start, end
):
    original = external_supervision_set_with_scores["segment-1"]
    actual = original.trim(start=start, end=end)
    assert [item.score for item in actual.alignment["word"]] == [
        0.9,
        0.8,
        0.85,
        0.7,
        0.98,
    ]
    assert [item.score for item in original.alignment["word"]] == [
        0.9,
        0.8,
        0.85,
        0.7,
        0.98,
    ]


def test_supervision_set_with_alignment_from_ctm_letter_channels(tmp_path):
    ctm = tmp_path / "letters.ctm"
    ctm.write_text(
        "rec B 0.50 0.20 there\n" "rec A 0.10 0.30 hello\n" "rec A 1.10 0.20 bye\n"
    )
    sups = SupervisionSet.from_segments(
        [
            SupervisionSegment(
                id="a", recording_id="rec", start=0, duration=2, channel=0
            ),
            SupervisionSegment(
                id="b", recording_id="rec", start=0, duration=2, channel=1
            ),
        ]
    ).with_alignment_from_ctm(ctm, match_channel=True)
    assert [a.symbol for a in sups["a"].alignment["word"]] == ["hello", "bye"]
    assert [a.symbol for a in sups["b"].alignment["word"]] == ["there"]


def test_supervision_set_write_alignment_to_ctm_skips_unaligned(
    external_supervision_set, tmp_path
):
    unaligned = SupervisionSegment(
        id="unaligned", recording_id="recording-1", start=5, duration=1, channel=0
    )
    sups = SupervisionSet.from_segments(list(external_supervision_set) + [unaligned])
    tmp_ctm_file = tmp_path / "alignment.ctm"
    sups.write_alignment_to_ctm(tmp_ctm_file)
    assert tmp_ctm_file.read_text() == Path("test/fixtures/supervision.ctm").read_text()
