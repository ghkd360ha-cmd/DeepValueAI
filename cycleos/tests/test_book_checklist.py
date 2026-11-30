import pandas as pd
import pytest
from cycleos.book import CAUSAL_CHAIN, CHAPTERS, PRINCIPLES, chapter, load_user_quotes
from cycleos.checklist import (SUCCESS_ITEMS, TEMPERATURE_ITEMS, compare_with_quant, success_warning, temperature)
from cycleos.registry import PILLAR_CHAPTERS
from cycleos.regime import REGIMES


def test_all_18_chapters_complete():
    assert [c.no for c in CHAPTERS] == list(range(1, 19))
    for c in CHAPTERS:
        for f in (c.title_en, c.title_ko, c.core, c.logic, c.limits, c.program, c.question):
            assert f and len(f) > 5


def test_every_chapter_reference_exists():
    refs = {n for v in PILLAR_CHAPTERS.values() for n in v} | {n for r in REGIMES.values() for n in r.chapters}
    refs |= {it.chapter for it in TEMPERATURE_ITEMS}
    for n in refs:
        chapter(n)
    with pytest.raises(KeyError):
        chapter(19)


def test_causal_chain_is_closed_loop():
    for (a, b), (c, _) in zip(CAUSAL_CHAIN, CAUSAL_CHAIN[1:] + CAUSAL_CHAIN[:1]):
        assert b == c
    assert len(PRINCIPLES) >= 6


def test_user_quotes_require_source(tmp_path):
    p = tmp_path / "q.csv"
    p.write_text("chapter,page,edition,quote,note\n7,123,원서 2018,짧은 인용,\n8,,원서 2018,쪽수 없음,\n"
                 "20,1,원서,범위 밖,\nx,1,원서,숫자 아님,\n9,5,,판본 없음,\n", encoding="utf-8")
    ok, problems = load_user_quotes(p)
    assert list(ok["chapter"]) == [7] and len(problems) == 4


def test_user_quotes_missing_file_and_columns(tmp_path):
    ok, problems = load_user_quotes(tmp_path / "none.csv")
    assert ok.empty and problems == []
    p = tmp_path / "bad.csv"
    p.write_text("a,b\n1,2\n", encoding="utf-8")
    ok, problems = load_user_quotes(p)
    assert ok.empty and problems


def test_temperature_scoring():
    all5 = {it.key: 5 for it in TEMPERATURE_ITEMS}
    all1 = {it.key: 1 for it in TEMPERATURE_ITEMS}
    assert temperature(all5) == 100 and temperature(all1) == 0
    few = {TEMPERATURE_ITEMS[0].key: 5}
    assert temperature(few) is None
    with pytest.raises(ValueError):
        temperature({it.key: 6 for it in TEMPERATURE_ITEMS})


def test_compare_and_success():
    assert compare_with_quant(80, 75).startswith("일치")
    assert "불일치" in compare_with_quant(90, 40)
    assert compare_with_quant(None, 40).startswith("비교 불가")
    assert success_warning({k: True for k, _ in SUCCESS_ITEMS})[1].startswith("높음")
    assert success_warning({})[0] == 0
