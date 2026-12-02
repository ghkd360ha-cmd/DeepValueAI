"""v0.4.3 레드팀 지적 대응: ECOS 세부항목 혼입, 실효 가중치, 원값/방향 점수 분리, R-zone 근거, 최신성, 속보."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from conftest import ROOT

from cycleos.data_io import load_frame
from cycleos.engine import assess_quality, score_market
from cycleos.flash import flash_kr
from cycleos.fragility import compute_rzone
from cycleos.sources import ecos

REAL = ROOT / "data" / "real"


def _kr():
    f, rep = load_frame(REAL / "kr_monthly.csv", "KR")
    return score_market(f, "KR"), rep


def test_ecos_series_rejects_unspecified_item2(monkeypatch):
    rows = [{"TIME": "202608", "DATA_VALUE": "0.9", "ITEM_NAME2": "은행전체"},
            {"TIME": "202608", "DATA_VALUE": "1.0", "ITEM_NAME2": "특수은행"}]
    monkeypatch.setattr(ecos, "_rows", lambda *a, **k: rows)
    with pytest.raises(ecos.EcosError, match="item2"):
        ecos.series("901Y054", "M", "202601", "202612", "MO3AA")
    monkeypatch.setattr(ecos, "_rows", lambda *a, **k: rows[:1] * 2)    # 같은 값 중복은 허용
    assert ecos.series("901Y054", "M", "202601", "202612", "MO3AA").iloc[0] == 0.9


def test_build_requests_all_banks_delinquency(monkeypatch):
    from cycleos.sources import build
    calls = []
    def fake(code, cycle, start, end, item1, item2="", item3="", refresh=False):
        calls.append((code, item1, item2))
        raise RuntimeError("stop")
    monkeypatch.setattr(build.ecos, "series", fake)
    src = (ROOT / "cycleos" / "sources" / "build.py").read_text(encoding="utf-8")
    assert 'E("901Y054", "MO3AA", "AB")' in src


def test_effective_weights_reproduce_heat():
    r, _ = _kr()
    eff = r.effective_weights()
    assert sum(eff.values()) == pytest.approx(100)
    heat = sum(r.pillars[p].iloc[-1] * w / 100 for p, w in eff.items() if w > 0)
    assert heat == pytest.approx(r.scores["market_heat"].iloc[-1])
    pl = r.pillar_latest()
    assert "실효 가중치(%)" in pl.columns


def test_raw_percentile_and_direction_score_are_consistent():
    r, _ = _kr()
    ev = r.evidence().set_index("key")
    for k, row in ev.iterrows():
        a, b = row["원값 백분위"], row["점수(방향 반영)"]
        if a is None or pd.isna(a):
            continue
        assert (a == pytest.approx(b)) if row["방향"].startswith("높을수록") else (a + b == pytest.approx(100))


def test_rzone_threshold_text_shows_values():
    r, _ = _kr()
    txt = compute_rzone(r, pd.read_csv(REAL / "kr_price.csv")).threshold_text()
    assert "임계 9.0%p" in txt and "임계 26.6%" in txt and "임계 7.6%p" in txt and "임계 12.7%" in txt   # v0.5: 한국도 논문 임계값
    f, _ = load_frame(REAL / "kr_monthly.csv", "KR")
    r2 = score_market(f.drop(columns=["bus_debt_gdp_pct", "hh_debt_gdp_pct"]), "KR")
    assert "직접 비교 불가" in compute_rzone(r2, pd.read_csv(REAL / "kr_price.csv")).threshold_text()


def test_staleness_flags_missing_recent_value():
    f, rep = load_frame(REAL / "kr_monthly.csv", "KR")
    f = f.copy()
    f.loc[f.index[-4]:, "corp_loan_delinq_pct"] = np.nan       # 최근 4개월 공백
    q = assess_quality(score_market(f, "KR"), rep, today=pd.Timestamp("2026-11-15"))
    assert any("갱신 지연" in x for x in q.reasons)


def test_flash_uses_only_completed_months_after_asof(tmp_path):
    r, _ = _kr()
    days = pd.bdate_range("2025-01-01", "2026-12-01")
    close = pd.Series(np.linspace(4000, 5000, len(days)), index=days)
    d = pd.DataFrame({"pbr": 1.2, "close": close, "per": 9.0}, index=days)
    d.index.name = "date"
    p = tmp_path / "krx_daily.csv"
    d.to_csv(p)
    fl = flash_kr(r, p, today=pd.Timestamp("2026-12-02"))
    assert list(fl["월"]) == ["2026-11"]                       # 기준월(10월) 이후 + 진행 중 12월 제외
    assert fl["말일"].iloc[0] == "2026-11-30"


def test_krx_daily_saved_and_merged(tmp_path):
    sys.path.insert(0, str(ROOT / "tools"))
    import krx_to_manual as k
    a = pd.DataFrame({"pbr": [1.0], "close": [100.0], "per": [10.0]}, index=pd.to_datetime(["2026-11-30"]))
    b = pd.DataFrame({"pbr": [1.1], "close": [110.0], "per": [11.0]}, index=pd.to_datetime(["2026-12-01"]))
    p = tmp_path / "d.csv"
    assert k.save_daily([a], p) == 1 and k.save_daily([b], p) == 2


def test_stress_composition_distinguishes_lagging_from_market():
    from cycleos.regime import stress_composition
    r, _ = _kr()
    txt = stress_composition(r)
    assert "후행" in txt and "평온" in txt          # 2026-10: 연체 90·어음 70 vs 스프레드 변화 51


def test_report_contains_redteam_fixes():
    from cycleos.report import build_report
    r, rep = _kr()
    md = build_report(r, assess_quality(r, rep), rep, rzone=compute_rzone(r, pd.read_csv(REAL / "kr_price.csv")))
    for s in ("실효 가중치", "원값 백분위", "점수(방향 반영)", "판정 근거", "신용 스트레스 구성", "은행 기업대출 연체율(1일 이상)"):
        assert s in md, s
