import sys
import types

from lhotse.workflows.forced_alignment import mms_aligner


def test_word_tokenize_korean_uses_kss_default_signature(monkeypatch):
    # kss 6 removed the ``return_pos`` argument; kss 4.x-6.x all return
    # (morpheme, POS tag) pairs by default.
    def split_morphemes(text, backend="auto", num_workers="auto", drop_space=True):
        assert text == "가나안에는 큰 숲이"
        return [
            ("가나안", "NNG"),
            ("에", "JKB"),
            ("는", "JX"),
            ("큰", "VA+ETM"),
            ("숲", "NNG"),
            ("이", "JKS"),
        ]

    kss = types.SimpleNamespace(
        __spec__=types.SimpleNamespace(name="kss"), split_morphemes=split_morphemes
    )
    monkeypatch.setitem(sys.modules, "kss", kss)
    # Avoid depending on the optional ``langcodes`` package.
    monkeypatch.setattr(mms_aligner, "_normalize_language", lambda language: language)

    assert mms_aligner._word_tokenize("가나안에는 큰 숲이", language="ko") == [
        "가나안",
        "에",
        "는",
        "큰",
        "숲",
        "이",
    ]
