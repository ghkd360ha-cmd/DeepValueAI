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
    assert any(m.label == "정성 시장 온도" and m.value == "100/100" for m in at.metric)
