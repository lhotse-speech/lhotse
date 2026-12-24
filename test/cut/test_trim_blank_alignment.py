import pytest

from lhotse import MonoCut, Recording, SupervisionSegment
from lhotse.supervision import AlignmentItem


@pytest.mark.parametrize(
    "symbols",
    [["", "x", "y"], [" ", "x", "y"], ["x", "", "y"], ["", " ", ""], ["x", "y"]],
)
@pytest.mark.parametrize("max_pause", [None, 1])
@pytest.mark.parametrize("cut_start", [0, 1])
def test_trim_to_alignments_skips_all_blank_symbols(symbols, max_pause, cut_start):
    items = [
        AlignmentItem(symbol=s, start=cut_start + i * 0.25, duration=0.125)
        for i, s in enumerate(symbols)
    ]
    sup = SupervisionSegment(
        id="sup",
        recording_id="rec",
        start=0,
        duration=1,
        channel=0,
        alignment={"word": list(items)},
    )
    cut = MonoCut(
        id="cut",
        start=cut_start,
        duration=1,
        channel=0,
        supervisions=[sup],
        recording=Recording(
            id="rec", sources=[], sampling_rate=8000, num_samples=24000, duration=3
        ),
    )
    out = list(cut.trim_to_alignments("word", max_pause=max_pause))
    actual = [s.text for c in out for s in c.supervisions]
    expected = [s for s in symbols if s.strip()]
    if max_pause is not None and expected:
        expected = [" ".join(expected)]
    assert actual == expected
    assert cut.supervisions[0].alignment["word"] == items
    expected_items = [item for item in items if item.symbol.strip()]
    if expected_items:
        assert out[0].start == expected_items[0].start
