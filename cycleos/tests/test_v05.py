"""v0.5: 정상화 PER·이익 사이클, 한 장 요약, 개인 위험 점검, 스냅샷·월간 갱신."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from conftest import ROOT

from cycleos import earnings as E
from cycleos import personal as P
from cycleos import snapshots as SN
from cycleos import summary as S
from cycleos.data_io import load_frame
from cycleos.engine import assess_quality, score_market
from cycleos.fragility import compute_rzone

REAL = ROOT / "data" / "real"


def _kr():
    f, rep = load_frame(REAL / "kr_monthly.csv", "KR")
    r = score_market(f, "KR")
    return r, rep, pd.read_csv(REAL / "kr_price.csv")


# ---------------- 정상화 PER ----------------
def test_cape_matches_bruteforce_definition():
    idx = pd.period_range("2000-01", periods=150, freq="M")
    rng = np.random.default_rng(3)
    price = pd.Series(1000 * np.exp(np.cumsum(rng.normal(0.005, 0.04, 150))), index=idx)
    pe = pd.Series(rng.uniform(8, 20, 150), index=idx)
    cpi = pd.Series(100 * 1.002 ** np.arange(150), index=idx)
    c = E.cape(price, pe, cpi)
    t = 140
    e_real = (price / pe) / cpi.shift(1)
    exp = (price.iloc[t] / cpi.iloc[t - 1]) / e_real.iloc[t - 119:t + 1].mean()
    assert c.iloc[t] == pytest.approx(exp)
    assert c.iloc[:120].isna().all()                       # 120개월 실질 이익(+CPI 시차) 전에는 없음
    g = E.cycle_position(price, pe, cpi)
    assert g.iloc[t] == pytest.approx(c.iloc[t] / pe.iloc[t])   # 이익 위치 = CAPE ÷ PER


def test_cape_no_lookahead():
    idx = pd.period_range("2000-01", periods=160, freq="M")
    rng = np.random.default_rng(4)
    price = pd.Series(np.exp(np.cumsum(rng.normal(0, 0.03, 160))) * 500, index=idx)
    pe = pd.Series(rng.uniform(5, 25, 160), index=idx)
    cpi = pd.Series(np.linspace(80, 120, 160), index=idx)
    full = E.cape(price, pe, cpi)
    cut = E.cape(price.iloc[:140], pe.iloc[:140], cpi.iloc[:140])
    pd.testing.assert_series_equal(full.iloc[:140], cut)


def test_kr_valuation_uses_cape_with_per_rank_fallback():
    r, _, _ = _kr()
    fb = r.fallback_used["kospi_cape"]
    assert fb.loc["2010-01"] and not fb.iloc[-1]          # 과거엔 PER 순위로 대체, 지금은 CAPE 자체
    ev = r.evidence().set_index("key")
    assert ev.at["kospi_per", "상태"].startswith("맥락")      # 후행 PER은 채점 제외
    assert ev.at["kospi_cape", "상태"] == "사용"
    # 대체 구간의 순위는 후행 PER 자신의 순위와 같아야 함(수준을 이어 붙이지 않음)
    from cycleos.engine import rolling_percentile
    p_per, _ = rolling_percentile(r.features["kospi_per"].to_numpy(float), 120, 36)
    m = fb.to_numpy()
    np.testing.assert_allclose(r.pct["kospi_cape"].to_numpy()[m], p_per[m])


def test_dropping_cape_reproduces_v043_heat():
    f, _ = load_frame(REAL / "kr_monthly.csv", "KR")
    f = f.copy(); f["kospi_cape"] = np.nan
    assert score_market(f, "KR").latest()["market_heat"] == pytest.approx(32.829365, abs=1e-5)   # v0.4.3 과열 그대로


def test_gauge_text_thresholds():
    assert "착시가 큽니다" in E.gauge_text(2.0)
    assert "보통" in E.gauge_text(1.0)
    assert "비싸 보이는" in E.gauge_text(0.7)
    assert "계산 불가" in E.gauge_text(None)


def test_long_percentile_and_us_long_file():
    assert E.long_percentile(pd.Series(range(100)), 99) == pytest.approx(99.5)
    assert E.long_percentile(pd.Series(range(10)), 5) is None      # 표본 36개 미만
    lg = pd.read_csv(REAL / "us_long.csv")
    assert lg["date"].iloc[0] <= "1881-01" and lg["cape"].notna().sum() > 1500


# ---------------- 한 장 요약 ----------------
def test_summary_checklists_follow_preregistered_rules():
    r, rep, p = _kr()
    s = S.build(r, assess_quality(r, rep), compute_rzone(r, p), p)
    assert [c.label for c in s.opportunity] == ["과열 < 40", "PBR 원값 백분위 ≤ 30", "시장 신용 가격 스트레스 ≥ 65"]
    assert len(s.caution) == 3
    on = [c for c in s.caution if c.ok]
    met = sum(1 for c in s.opportunity if c.ok)
    exp = "관망·방어" if on else ("적극 검토(분할)" if met == 3 else "분할·소액(선별)")
    assert s.stance == exp
    md = S.to_markdown(s)
    for key in ("한 장 요약", "사전 점검표", "이익 사이클", "R-zone", "다음 확인", "매수·매도 권고가 아닙니다"):
        assert key in md


@pytest.mark.parametrize("opp,caution,exp", [
    ([True, True, True], [False, False, False], "적극 검토(분할)"),
    ([True, True, True], [False, True, False], "관망·방어"),
    ([True, False, True], [False, False, None], "분할·소액(선별)"),
])
def test_stance_rule_table(opp, caution, exp):
    st, _ = S.stance([S.Check(str(i), v, "") for i, v in enumerate(opp)], [S.Check(f"c{i}", v, "") for i, v in enumerate(caution)])
    assert st == exp


def test_movers_are_largest_changes():
    r, _, _ = _kr()
    mv = S.movers(r, 3)
    assert len(mv) == 3 and abs(mv[0]["변화"]) >= abs(mv[1]["변화"]) >= abs(mv[2]["변화"])


def test_us_summary_has_long_anchor():
    f, rep = load_frame(REAL / "us_monthly.csv", "US")
    r = score_market(f, "US")
    p = pd.read_csv(REAL / "us_price.csv")
    s = S.build(r, assess_quality(r, rep), compute_rzone(r, p), p)
    assert s.anchors and "1881" in s.anchors[0]
    assert s.earnings["gauge"] is not None


# ---------------- 개인 위험 점검 ----------------
def test_personal_cap_is_min_of_constraints():
    r = P.assess(P.Profile(10, 10, 25, 50))
    assert r["cap_pct"] == pytest.approx(50) and r["binding"] == "버틸 수 있는 손실"
    r = P.assess(P.Profile(10, 70, 40, 50))
    assert r["cap_pct"] == pytest.approx(30) and r["binding"] == "3년 안에 쓸 돈"
    assert r["loss_at_cap_pct"] == pytest.approx(15)


def test_personal_band_and_warnings():
    r = P.assess(P.Profile(3, 0, 30, 40, leverage=True, emergency_months=2, sold_in_past_crash=True), "관망·방어")
    a, b = r["band_pct"]
    assert a == pytest.approx(r["cap_pct"] * 0.6) and b == pytest.approx(r["cap_pct"] * 0.8)
    assert len(r["warnings"]) == 5                    # 레버리지·과거 매도·비상금·짧은 기간·낮은 가정 폭락
    with pytest.raises(ValueError):
        P.assess(P.Profile(10, 10, 120, 50))


def test_default_stress_from_price():
    p = pd.read_csv(REAL / "kr_price.csv")
    w = P.worst_drawdown(p)
    assert 40 < w[0] < 60 and w[1] == "2007-10"
    assert P.default_stress(p) >= 50


# ---------------- 스냅샷·월간 ----------------
def _write(folder: Path, name: str, df: pd.DataFrame):
    folder.mkdir(parents=True, exist_ok=True)
    df.to_csv(folder / name, index=False)


def test_snapshot_diff_classifies_changes(tmp_path):
    a = pd.DataFrame({"date": ["2026-01", "2026-02"], "x": [1.0, 2.0], "y": [5.0, 5.0]})
    b = pd.DataFrame({"date": ["2026-01", "2026-02", "2026-03"], "x": [1.0, 2.5, 3.0], "y": [5.0, np.nan, 6.0], "z": [0, 0, 0]})
    _write(tmp_path / "2026-11-01", "kr_monthly.csv", a)
    _write(tmp_path / "2026-12-01", "kr_monthly.csv", b)
    d = SN.diff(tmp_path / "2026-11-01", tmp_path / "2026-12-01")
    kinds = d.groupby("종류").size().to_dict()
    assert kinds == {"new": 2, "new_column": 1, "removed": 1, "revised": 1}
    txt = SN.summarize_diff(d, "2026-11-01", "2026-12-01")
    assert "수정된 값 1칸" in txt and "새 열" in txt


def test_heavy_revision_warning(tmp_path):
    months = [str(p) for p in pd.period_range("2020-01", periods=30, freq="M")]
    _write(tmp_path / "2026-11-01", "kr_monthly.csv", pd.DataFrame({"date": months, "x": 1.0}))
    _write(tmp_path / "2026-12-01", "kr_monthly.csv", pd.DataFrame({"date": months, "x": 1.5}))
    txt = SN.summarize_diff(SN.diff(tmp_path / "2026-11-01", tmp_path / "2026-12-01"), "a", "b")
    assert "칸 이상 수정된 계열" in txt


def test_snapshot_save_record_and_vintage(tmp_path):
    real = tmp_path / "real"
    _write(real, "kr_monthly.csv", pd.DataFrame({"date": ["2026-01"], "x": [1.0]}))
    snap = tmp_path / "snap"
    d1 = SN.save("2026-11-01", real, snap)
    assert "첫 스냅샷" in SN.record(d1, snap)
    _write(real, "kr_monthly.csv", pd.DataFrame({"date": ["2026-01", "2026-02"], "x": [1.0, 2.0]}))
    d2 = SN.save("2026-12-01", real, snap)
    assert "새로 공개된 값 1칸" in SN.record(d2, snap)
    assert len(SN.load_vintage("2026-11-01", "KR", snap)) == 1
    assert (snap / "CHANGELOG.md").read_text(encoding="utf-8").count("###") == 2


def test_monthly_run_skip_build(tmp_path, monkeypatch):
    sys.path.insert(0, str(ROOT / "tools"))
    import krx_to_manual as k
    from cycleos import monthly as M
    monkeypatch.setattr(k, "MANUAL", tmp_path / "manual_kr.csv")
    monkeypatch.setattr(k, "DAILY", tmp_path / "krx_daily.csv")
    inbox = tmp_path / "inbox"
    inbox.mkdir()
    (inbox / "krx.csv").write_bytes("일자,종가,PER,PBR\n2020/01/31,2119,15,0.9\n2020/02/28,1987,14,0.85\n".encode("cp949"))
    out = M.run(skip_build=True, out_root=tmp_path / "reports", today="2026-12-02", inbox=inbox, do_snapshot=False)
    assert (out / "summary.md").exists() and (out / "report_kr.md").exists() and (out / "run_log.txt").exists()
    assert not (inbox / "krx.csv").exists() and (inbox / "processed" / "2026-12-02" / "krx.csv").exists()
    assert "PBR 2개월 반영" in (out / "run_log.txt").read_text(encoding="utf-8")
    assert (tmp_path / "manual_kr.csv").exists()


def test_launchers_ascii():
    for f in ("update_monthly.bat",):
        b = (ROOT / f).read_bytes()
        b.decode("ascii")
        assert b.count(b"\r\n") >= 10
    assert (ROOT / "update_monthly.sh").read_bytes().count(b"\r\n") == 0


def test_us_manual_merge_respects_source_priority(tmp_path):
    from cycleos.sources.build import merge_manual
    months = [str(p) for p in pd.period_range("2020-01", periods=30, freq="M")]
    base = pd.DataFrame({"date": months, "cape": np.linspace(25, 35, 30), "baa_spread_bp": 200.0,
                         "margin_debt_mcap_pct": [1.5] + [np.nan] * 29})
    man = pd.DataFrame({"date": months, "margin_debt_mcap_pct": 2.0, "aaii_bull_bear_pct": 5.0, "fwd_pe": 20.0})
    p = tmp_path / "manual_us.csv"; man.to_csv(p, index=False)
    out, filled = merge_manual(base, p, "US")
    assert set(filled) == {"margin_debt_mcap_pct", "aaii_bull_bear_pct", "fwd_pe"}
    assert out["margin_debt_mcap_pct"].iloc[0] == 1.5 and out["margin_debt_mcap_pct"].iloc[1] == 2.0   # 원천 우선


def test_checklist_backtest_and_valuation_compare_run():
    from cycleos.backtest import checklist_outcomes, load_price, valuation_compare
    r, _, p = _kr()
    pr = load_price(REAL / "kr_price.csv")
    co = checklist_outcomes(r, pr, compute_rzone(r, p))
    assert co["n"] > 200 and set(co["by_stance"]["종합"]) <= {"관망·방어", "분할·소액(선별)", "적극 검토(분할)"}
    vc = valuation_compare(r, pr).set_index("지표")
    assert vc.at["KOSPI 정상화 PER(CAPE)", "ρ(값↔향후 12M)"] < 0      # 비쌀수록 이후 수익 낮음(현재 빈티지 회귀 고정)


def test_snapshot_detects_small_revision(tmp_path):
    a = pd.DataFrame({"date": ["2026-01"], "x": [100.0]})
    b = pd.DataFrame({"date": ["2026-01"], "x": [100.05]})         # 0.05% 수정도 '수정'으로 잡아야 함
    _write(tmp_path / "2026-11-01", "kr_monthly.csv", a)
    _write(tmp_path / "2026-12-01", "kr_monthly.csv", b)
    d = SN.diff(tmp_path / "2026-11-01", tmp_path / "2026-12-01")
    assert (d["종류"] == "revised").sum() == 1


def test_kr_rzone_real_price_uses_lagged_cpi():
    r, _, p = _kr()
    rz = compute_rzone(r, p)
    px = p.copy(); px.index = pd.PeriodIndex(px["date"], freq="M")
    px = px.reindex(r.frame.index)
    real = np.log(px["index_level"]) - np.log(px["cpi"]).shift(1)          # 한국 CPI는 다음 달 초 공표 → 1개월 시차
    exp = (real - real.shift(36)) * 100
    assert rz.table["bus_price"].iloc[-1] == pytest.approx(exp.iloc[-1])


def test_report_flash_only_for_real_data():
    from cycleos.report import build_report
    f, rep = load_frame(ROOT / "data" / "demo_kr_SYNTHETIC.csv", "KR")
    r = score_market(f, "KR")
    q = assess_quality(r, rep)
    assert "채점 제외," not in build_report(r, q, rep, synthetic=True, flash=True)      # 합성 데이터엔 실제 속보 금지
    r2, rep2, _ = _kr()
    q2 = assess_quality(r2, rep2)
    assert "채점 제외," not in build_report(r2, q2, rep2, flash=False)
    assert "채점 제외," in build_report(r2, q2, rep2, flash=True)


def test_changelog_same_day_rerun_replaces_entry(tmp_path):
    real = tmp_path / "real"
    _write(real, "kr_monthly.csv", pd.DataFrame({"date": ["2026-01"], "x": [1.0]}))
    snap = tmp_path / "snap"
    for _ in range(3):
        SN.record(SN.save("2026-12-01", real, snap), snap)
    assert (snap / "CHANGELOG.md").read_text(encoding="utf-8").count("### 2026-12-01") == 1
