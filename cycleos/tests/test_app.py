"""Streamlit 앱을 실제로 실행하는 스모크 테스트(streamlit.testing.AppTest)."""
import os
import pytest
from conftest import ROOT

st_testing = pytest.importorskip("streamlit.testing.v1")
APP = str(ROOT / "app.py")


def run(at):
    at.run(timeout=120)
    assert not at.exception, [e.value for e in at.exception]
    return at


def test_default_kr_from_other_cwd(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)        # 상대경로 의존 회귀 방지
    at = run(st_testing.AppTest.from_file(APP, default_timeout=120))
    labels = [m.label for m in at.metric]
    assert "시장 과열" in labels and "데이터 신뢰도" in labels
    at.radio(key="src_KR").set_value("데모(합성)")
    run(at)
    assert any("합성" in i.value for i in at.info)


def test_real_data_backtest_tab():
    at = run(st_testing.AppTest.from_file(APP, default_timeout=180))
    if not (ROOT / "data" / "real" / "kr_monthly.csv").exists():
        pytest.skip("실데이터 미구축")
    assert at.radio(key="src_KR").value.startswith("실데이터")
    assert any("결론" in md.value for md in at.markdown)


def test_us_and_compare_views():
    at = run(st_testing.AppTest.from_file(APP, default_timeout=120))
    at.radio(key="view").set_value("미국")
    run(at)
    at.radio(key="view").set_value("한국+미국 비교")
    run(at)
    assert len([m for m in at.metric if m.label == "시장 과열"]) == 2


def test_parameter_changes_and_upload_mode():
    at = run(st_testing.AppTest.from_file(APP, default_timeout=120))
    at.checkbox(key="lag").uncheck()
    at.slider(key="window").set_value(60)
    run(at)
    at.radio(key="src_KR").set_value("CSV 업로드")
    run(at)
    assert any("업로드" in w.value for w in at.warning)


def test_checklist_affects_temperature():
    at = run(st_testing.AppTest.from_file(APP, default_timeout=120))
    for it in __import__("cycleos.checklist", fromlist=["x"]).TEMPERATURE_ITEMS:
        at.select_slider(key=f"t_{it.key}").set_value("5")
    run(at)
    assert any(m.label == "보완 문항 온도" and m.value == "100/100" for m in at.metric)


def test_poor_mans_guide_original_rows_drive_score():
    from cycleos.poor_mans_guide import ROWS
    at = run(st_testing.AppTest.from_file(APP, default_timeout=120))
    for r in ROWS[:15]:
        radio = at.radio(key=f"pmg_{r.key}")
        radio.set_value(radio.options[0])          # 왼쪽(과열 쪽)
    run(at)
    assert any(m.label == "왼쪽(과열 쪽) 비율" and m.value == "100%" for m in at.metric)
    assert any("지갑" in md.value for md in at.markdown)


def test_v04_tabs_render_with_real_us():
    if not (ROOT / "data" / "real" / "us_monthly.csv").exists():
        pytest.skip("실데이터 미구축")
    at = run(st_testing.AppTest.from_file(APP, default_timeout=180))
    at.radio(key="view").set_value("한국+미국 비교")
    run(at)
    labels = [m.label for m in at.metric]
    assert labels.count("기업 R-zone") == 2 and labels.count("가계 R-zone") == 2
    md = " ".join(m.value for m in at.markdown)
    assert "확장 쪽 고리" in md and "막스의 판단과 같았습니다" in md
    assert "기대값" in md and "배수 변화 효과" in md


def test_v05_summary_tab_and_personal_risk():
    if not (ROOT / "data" / "real" / "kr_monthly.csv").exists():
        pytest.skip("실데이터 미구축")
    at = run(st_testing.AppTest.from_file(APP, default_timeout=180))
    labels = [m.label for m in at.metric]
    assert "과열" in labels and "국면 다이얼" in labels               # 한 장 요약 지표
    text = " ".join(x.value for x in at.markdown) + " ".join(x.value for x in at.warning) + " ".join(x.value for x in at.error) \
        + " ".join(x.value for x in at.success)
    assert "종합:" in text and "이익 사이클" in text
    assert "주식 비중 상한" in text                                   # 나의 위험 감내
    at.number_input(key="ps_ml").set_value(40.0)
    run(at)
    assert any("주식 비중 상한 80%" in x.value for x in at.markdown)   # 40 ÷ 50 × 100


def test_demo_summary_has_no_real_flash():
    at = run(st_testing.AppTest.from_file(APP, default_timeout=120))
    at.radio(key="src_KR").set_value("데모(합성)")
    run(at)
    assert not any("기준월 이후 속보" in x.value for x in at.info)    # 합성 데이터에 실제 KRX 속보가 섞이면 안 됨
