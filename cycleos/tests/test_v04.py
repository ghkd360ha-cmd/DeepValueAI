"""v0.4: 1차 출처 라이브러리, 원문 '가난한 자의 지침', R-zone(Greenwood 외 2022), 인과 사슬, 계산기, 5대 마켓 콜 비교, 기록장."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from cycleos import calculators as C
from cycleos import journal as J
from cycleos.causal import chain_links, summarize
from cycleos.casebook import agreement_summary, compare_calls
from cycleos.data_io import load_frame
from cycleos.engine import score_market
from cycleos.fragility import PAPER, _log3y_from_yoy, compute_rzone, expanding_percentile
from cycleos.library import FACT_CHECKS, MARKS_CALLS, MEMOS, PAPERS, validate_library
from cycleos.poor_mans_guide import IMPLICATIONS, ROWS, data_suggestions, score as pmg_score

ROOT = Path(__file__).resolve().parents[1]
REAL = ROOT / "data" / "real"
HAS_US = (REAL / "us_monthly.csv").exists() and "hh_debt_gdp_pct" in (REAL / "us_monthly.csv").read_text().splitlines()[0]


def _us():
    f, _ = load_frame(REAL / "us_monthly.csv", "US")
    return score_market(f, "US"), pd.read_csv(REAL / "us_price.csv")


# ---------------- 라이브러리 -----------------------------------------------------------------------
def test_library_integrity():
    assert validate_library() == []
    assert len(MEMOS) >= 20 and len(PAPERS) >= 6
    dates = [m.date for m in MEMOS]
    assert all(pd.Timestamp(d) <= pd.Timestamp("2026-12-01") for d in dates)


def test_fact_check_2008_deployment_matches_primary_source():
    fc = [f for f in FACT_CHECKS if "2008" in f.claim and "투입" in f.claim][0]
    assert fc.verdict == "정정"
    assert "4억" in fc.evidence and "60억" in fc.evidence and "75억" in fc.evidence


def test_five_calls_dates_from_memo():
    assert [c["period"] for c in MARKS_CALLS] == ["2000-01", "2004말~2007중반", "2008말", "2012-03", "2020-03"]


# ---------------- 가난한 자의 시장평가 지침(원문) ---------------------------------------------------------
def test_guide_matches_2006_original_structure():
    assert len(ROWS) == 23                     # 원문 평가 행 수(흔히 말하는 21이 아님)
    assert len(IMPLICATIONS) == 5
    assert len({r.key for r in ROWS}) == 23
    first, last = ROWS[0], ROWS[-1]
    assert (first.category_en, first.left_en, first.right_en) == ("Economy", "Vibrant", "Sluggish")
    assert (last.left_en, last.right_en) == ("Broad reach", "Selectivity")
    pr = [r for r in ROWS if r.category_en == "Prospective returns"][0]
    assert (pr.left_en, pr.right_en) == ("Low", "High")   # 왼쪽 = 과열 쪽(기대수익 낮음)


def test_guide_score_tiers_and_validation():
    keys = [r.key for r in ROWS]
    assert pmg_score({k: "L" for k in keys[:20]})["left_pct"] == 100
    assert "지갑" in pmg_score({k: "L" for k in keys[:20]})["reading"]
    assert pmg_score({k: "R" for k in keys[:20]})["left_pct"] == 0
    mixed = {k: ("L" if i % 2 else "R") for i, k in enumerate(keys[:20])}
    assert "섞여" in pmg_score(mixed)["reading"]
    assert pmg_score({k: "L" for k in keys[:5]})["left_pct"] is None   # 응답 부족
    with pytest.raises(ValueError):
        pmg_score({"economy": "X"})
    with pytest.raises(ValueError):
        pmg_score({"nope": "L"})


# ---------------- R-zone -----------------------------------------------------------------------
def test_log3y_from_yoy_exact():
    idx = pd.period_range("2000-01", periods=80, freq="M")
    lvl = pd.Series(100 * np.exp(np.cumsum(np.random.default_rng(1).normal(0.004, 0.01, 80))), index=idx)
    yoy = (lvl / lvl.shift(12) - 1) * 100
    exact = (np.log(lvl) - np.log(lvl.shift(36))) * 100
    got = _log3y_from_yoy(yoy)
    assert np.allclose(got.dropna(), exact.reindex(got.dropna().index), atol=1e-9)


def test_expanding_percentile_no_lookahead():
    x = pd.Series(np.random.default_rng(2).normal(size=200))
    full = expanding_percentile(x, 30)
    cut = expanding_percentile(x.iloc[:120], 30)
    assert np.allclose(full.iloc[:120].dropna(), cut.dropna())
    assert full.iloc[:29].isna().all()


def test_paper_thresholds_from_table1():
    assert (PAPER["bus_debt_pp"], PAPER["hh_debt_pp"]) == (8.99, 7.60)
    assert (PAPER["equity_real_log_pct"], PAPER["house_real_log_pct"]) == (26.56, 12.67)


@pytest.mark.skipif(not HAS_US, reason="미국 실데이터(부채/GDP 포함) 없음")
def test_us_household_rzone_reproduces_paper_2002_2006():
    r, p = _us()
    rz = compute_rzone(r, p)
    ep = rz.episodes()
    hh = ep[ep["종류"] == "가계"]
    assert len(hh) >= 1
    first = hh.iloc[0]
    assert pd.Period(first["시작"], "M") <= pd.Period("2002-12", "M")
    assert pd.Period(first["끝"], "M") >= pd.Period("2006-12", "M")
    assert pd.Period(first["끝"], "M") <= pd.Period("2008-06", "M")


@pytest.mark.skipif(not HAS_US, reason="미국 실데이터 없음")
def test_rzone_truncation_invariance():
    f, _ = load_frame(REAL / "us_monthly.csv", "US")
    p = pd.read_csv(REAL / "us_price.csv")
    full = compute_rzone(score_market(f, "US"), p).table
    cut_f = f.loc[:pd.Period("2010-12", "M")]
    cut = compute_rzone(score_market(cut_f, "US"), p[p["date"] <= "2010-12"]).table
    a = full.loc[cut.index, ["bus_credit", "hh_credit", "bus_price", "hh_price"]]
    b = cut[["bus_credit", "hh_credit", "bus_price", "hh_price"]]
    assert np.allclose(a.to_numpy(float), b.to_numpy(float), equal_nan=True)


def test_kr_rzone_paper_method_with_bis_credit():
    f, _ = load_frame(REAL / "kr_monthly.csv", "KR")
    r = score_market(f, "KR")
    rz = compute_rzone(r, pd.read_csv(REAL / "kr_price.csv"))
    assert rz.method == "paper"
    ep = rz.episodes()
    starts = set(ep["시작"].str[:4])
    assert {"2003", "2021"} <= starts            # 카드 대란기·2021 고점(가계·기업)을 잡음(회귀 고정, 현재 빈티지)
    assert rz.latest()["any"] is False


def test_kr_rzone_falls_back_without_debt():
    f, _ = load_frame(REAL / "kr_monthly.csv", "KR")
    f = f.drop(columns=["bus_debt_gdp_pct", "hh_debt_gdp_pct"])
    r = score_market(f, "KR")
    rz = compute_rzone(r, pd.read_csv(REAL / "kr_price.csv"))
    assert rz.method == "own_history"
    assert any("옮겨 쓸 수 없" in n for n in rz.notes)


# ---------------- 인과 사슬 ---------------------------------------------------------------------
def test_chain_has_eight_links_and_marks_missing():
    f, _ = load_frame(REAL / "kr_monthly.csv", "KR")
    r = score_market(f, "KR")
    links = chain_links(r, None)
    assert [l.no for l in links] == list(range(1, 9))
    assert links[5].status == "측정 불가"          # R-zone 없이 호출 → 빈칸을 채우지 않음
    for l in links:
        if l.score is not None:
            assert 0 <= l.score <= 100
            assert l.status == ("강함" if l.score >= 65 else "약함" if l.score <= 35 else "중간")
    assert "측정 불가" in summarize(links)


# ---------------- 계산기 ------------------------------------------------------------------------
def test_expected_value_examples_from_attached_report():
    a = C.expected_value(0.7, 10, 0.3, 15)
    b = C.expected_value(0.4, 40, 0.6, 10)
    assert a["ev_pct"] == pytest.approx(2.5) and b["ev_pct"] == pytest.approx(10.0)
    assert a["breakeven_p_win"] == pytest.approx(0.45)
    with pytest.raises(ValueError):
        C.expected_value(0.7, 10, 0.4, 10)


def test_return_decomposition_exact_and_approx():
    r = C.return_decomposition(2, 6, 20, 20, 5)
    assert r["multiple_effect_pct"] == pytest.approx(0) and r["exact_pct"] == pytest.approx(8)
    r = C.return_decomposition(0, 0, 20, 10, 1)
    assert r["exact_pct"] == pytest.approx(-50)
    with pytest.raises(ValueError):
        C.return_decomposition(2, 6, -1, 20, 5)


def test_credit_cushion_and_joint_probability():
    c = C.credit_cushion(500, 4, 50)
    assert (c["expected_loss_bp"], c["cushion_bp"], c["breakeven_pd_pct"]) == pytest.approx((200, 300, 10))
    j = C.joint_probability([0.6] * 4)
    assert j["independent"] == pytest.approx(0.1296) and j["perfectly_correlated"] == 0.6


def test_sell_check_separates_outlook_from_psyche():
    assert "심리" in C.sell_check({"up_lock": True, "down_fear": True})["verdict"]
    assert "전망" in C.sell_check({"thesis_broken": True})["verdict"]
    assert "섞여" in C.sell_check({"thesis_broken": True, "up_lock": True})["verdict"]


def test_company_check_survival_overrides_cheapness():
    out = C.company_check(15, 8, 1.2, 5, 90, price=50, intrinsic_value=100, dial=2)
    assert "생존력" in out["verdict"]            # 아무리 싸도 재무 생존력 미달이면 제외
    good = C.company_check(15, 8, 10, 1, 90, price=60, intrinsic_value=100, dial=1)
    assert good["passed"] == 5
    pricey = C.company_check(15, 8, 10, 1, 90, price=90, intrinsic_value=100, dial=-1)
    assert "좋은 매수 가격" in pricey["verdict"]


def test_position_from_risk_budget():
    assert C.position_from_risk_budget(2, 40)["weight_pct"] == pytest.approx(5)


# ---------------- 5대 마켓 콜 비교 ----------------------------------------------------------------
@pytest.mark.skipif(not HAS_US, reason="미국 실데이터 없음")
def test_marks_calls_comparison_is_reported_honestly():
    r, p = _us()
    rz = compute_rzone(r, p)
    df = compare_calls(r, p, rz)
    assert len(df) == 5
    assert df["일치"].notna().all()
    assert int(df["일치"].sum()) == 3                # 1999-12·2008-11·2020-03 일치, 2007-06·2012-03 불일치(회귀 고정)
    assert list(df["일치"]) == [True, False, True, False, True]
    txt = agreement_summary(df)
    assert "통계적 증거가 아닙니다" in txt
    row = df[df["막스 시기"] == "2004말~2007중반"].iloc[0]
    assert row["기간 중 R-zone 비율(%)"] >= 80      # 과열 지수가 놓친 구간을 신용 경보가 잡음(회귀 고정)


# ---------------- 기록장 -----------------------------------------------------------------------
def _toy_price(n=30, up=True):
    idx = pd.period_range("2020-01", periods=n, freq="M")
    lvl = 100 * (1.02 if up else 0.98) ** np.arange(n)
    return pd.DataFrame({"index_level": lvl, "dividend_yield_pct": 0.0, "cash_rate_pct": 1.2}, index=idx)


def test_journal_roundtrip_and_scoring(tmp_path):
    path = tmp_path / "journal.csv"
    e1 = J.make_entry("2020-02-01", "KR", "2020-01", 1, "공포 국면, 분할 매수", "스트레스가 더 오르면 중단", 6, model_dial=1)
    e2 = J.make_entry("2020-02-01", "KR", "2020-01", -1, "방어", "", 6, model_dial=0)
    e3 = J.make_entry("2021-12-01", "KR", "2021-12", 1, "대기 중", "x", 12)
    J.append(path, e1); J.append(path, e2)
    df = J.append(path, e3)
    assert len(J.load(path)) == 3
    sc = J.score(df, {"KR": _toy_price(up=True)})
    assert list(sc["채점 상태"][:2]) == ["완료", "완료"]
    assert sc.loc[0, "내 방향 적중"] is True and sc.loc[1, "내 방향 적중"] is False
    assert pd.isna(sc.loc[1, "모델 방향 적중"])   # 모델 다이얼 0 → 채점 안 함
    assert sc.loc[1, "과정"].startswith("미흡")
    assert sc.loc[2, "채점 상태"].startswith("대기")
    assert "채점 완료 2건" in J.summary(sc)


def test_journal_validation():
    with pytest.raises(ValueError):
        J.make_entry("2020-02-01", "KR", "2020-01", 3, "x", "y")
    with pytest.raises(ValueError):
        J.make_entry("2020-02-01", "JP", "2020-01", 1, "x", "y")
    with pytest.raises(ValueError):
        J.make_entry("2020-02-01", "KR", "2020-01", 1, "  ", "y")


def _fake_us(debt_pp_3y, real_eq_log_3y, hh_pp_3y, real_house_log_3y, n=60):
    """논문 임계값 경계 검증용 합성 입력: 36개월 전 대비 지정한 변화가 나오도록 선형 경로 구성(CPI 고정)."""
    from types import SimpleNamespace
    idx = pd.period_range("2000-01", periods=n, freq="M")
    t = np.arange(n)
    feats = pd.DataFrame({
        "bus_debt_gdp_pct": 50 + debt_pp_3y * t / 36,
        "hh_debt_gdp_pct": 60 + hh_pp_3y * t / 36,
        # 주택 yoy 를 일정하게 두면 3년 로그상승 = 3·log(1+yoy)
        "home_price_yoy_pct": np.full(n, (np.exp(real_house_log_3y / 100 / 3) - 1) * 100),
    }, index=idx)
    price = pd.DataFrame({"date": idx.astype(str), "index_level": 100 * np.exp(real_eq_log_3y / 100 * t / 36), "cpi": 100.0})
    res = SimpleNamespace(market="US", frame=feats, features=feats)
    return compute_rzone(res, price)


def test_paper_threshold_boundaries_synthetic():
    on = _fake_us(10, 30, 8, 14).latest()
    assert on["business"] is True and on["household"] is True
    assert _fake_us(10, 20, 8, 14).latest()["business"] is False   # 주가 26.56% 미달
    assert _fake_us(5, 30, 8, 14).latest()["business"] is False    # 부채 8.99%p 미달
    assert _fake_us(10, 30, 5, 14).latest()["household"] is False  # 가계부채 7.60%p 미달
    assert _fake_us(10, 30, 8, 10).latest()["household"] is False  # 주택 12.67% 미달
    assert _fake_us(-10, -30, -8, -14).latest()["any"] is False


def test_expanding_percentile_matches_bruteforce():
    x = pd.Series(np.random.default_rng(5).integers(0, 10, 90).astype(float))
    got = expanding_percentile(x, 10)
    for t in (9, 40, 89):
        h = x.iloc[:t + 1].to_numpy()
        exp = 100 * ((h < h[-1]).sum() + 0.5 * (h == h[-1]).sum()) / len(h)
        assert got.iloc[t] == pytest.approx(exp)


def test_report_escapes_tilde_in_chain_summary():
    from cycleos.engine import assess_quality
    from cycleos.report import build_report
    f, rep = load_frame(REAL / "kr_monthly.csv", "KR")
    r = score_market(f, "KR")
    md = build_report(r, assess_quality(r, rep), rep, rzone=compute_rzone(r, pd.read_csv(REAL / "kr_price.csv")))
    line = [l for l in md.splitlines() if l.startswith("확장 쪽 고리")][0]
    assert "①\\~⑥" in line and "⑦\\~⑧" in line
