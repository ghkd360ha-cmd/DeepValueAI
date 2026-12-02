import numpy as np
import pandas as pd
import pytest
from cycleos.data_io import load_frame
from cycleos.engine import (assess_quality, build_features, export_frame, redundancy, rolling_percentile,
                            score_market, validate_heat_weights)
from cycleos.registry import DEFAULT_HEAT_WEIGHTS, HEAT_PILLARS, REGISTRY, indicators, validate_registry
from conftest import ROOT, TODAY, kr_frame


def load(df, m="KR"):
    return load_frame(df, m, today=TODAY)


def test_registry_integrity():
    assert validate_registry() == []


def test_no_raw_column_scored_twice():
    for m, inds in REGISTRY.items():
        direct = [i.raw_column for i in inds if i.scored and i.derive is None]
        assert len(direct) == len(set(direct)), m


def test_spread_no_longer_mechanical_complement(kr_df):
    # v0.1 회귀: access 백분위 + stress 백분위 ≈ 100, 상관 -1.0
    res = score_market(load(kr_df)[0], "KR", window=60, min_periods=24)
    a, b = res.pct["aa_spread_bp"], res.pct["aa_spread_chg_6m_bp"]
    both = pd.concat([a, b], axis=1).dropna()
    assert len(both) > 20
    assert (both.sum(axis=1) - 100).abs().max() > 5
    assert both.iloc[:, 0].corr(both.iloc[:, 1]) > -0.95


def test_publication_lag_alignment():
    df = kr_frame(n=40)
    df["credit_growth_yoy_pct"] = np.arange(40, dtype=float)      # lag 2
    pf = np.full(40, np.nan)
    pf[2::3] = np.arange(len(pf[2::3])) + 100.0                    # 분기말(3,6,9,12월)만, lag 3
    df["pf_arrears_pct"] = pf
    frame, _ = load(df)
    feats, obs = build_features(frame, "KR", apply_lag=True)
    assert np.isnan(feats["credit_growth_yoy_pct"].iloc[1])
    assert feats["credit_growth_yoy_pct"].iloc[10] == 8.0
    assert obs["credit_growth_yoy_pct"].iloc[10] == str(frame.index[8])
    # 2018-03 관측(100) → lag4 → 2018-07 부터 사용, 최대 2개월 이월 후 다음 분기값(2018-06 관측 → 2018-10)
    s = feats["pf_arrears_pct"]
    assert np.isnan(s.loc[pd.Period("2018-06", "M")])
    assert s.loc[pd.Period("2018-07", "M")] == 100 and s.loc[pd.Period("2018-09", "M")] == 100
    assert s.loc[pd.Period("2018-10", "M")] == 101
    assert obs["pf_arrears_pct"].loc[pd.Period("2018-09", "M")] == "2018-03"
    f0, _ = build_features(frame, "KR", apply_lag=False)
    assert f0["credit_growth_yoy_pct"].iloc[10] == 10.0


def test_quarterly_carry_is_limited():
    df = kr_frame(n=40)
    pf = np.full(40, np.nan)
    pf[2] = 1.0   # 한 번만 관측
    df["pf_arrears_pct"] = pf
    feats, _ = build_features(load(df)[0], "KR", apply_lag=False)
    assert feats["pf_arrears_pct"].notna().sum() == 3     # 관측월 + 2개월


def test_derived_diff():
    df = kr_frame(n=30)
    df["aa_spread_bp"] = np.arange(30, dtype=float) * 2
    feats, _ = build_features(load(df)[0], "KR", apply_lag=False)
    assert feats["aa_spread_chg_6m_bp"].iloc[10] == 12.0 and np.isnan(feats["aa_spread_chg_6m_bp"].iloc[5])


def test_composite_matches_independent_recomputation(kr_df):
    w = {"valuation": 3, "credit_supply": 2, "leverage_sentiment": 2, "trend": 1.5, "real_estate": 1.5}
    res = score_market(load(kr_df)[0], "KR", window=48, min_periods=12, heat_weights=w)
    specs = [i for i in indicators("KR") if i.scored]
    t = len(res.scores) - 1
    # 1) 지표 백분위 = 정렬값에 독립 percentile 적용
    for i in specs:
        sign = -1 if i.direction == "low" else 1
        x = res.features[i.key].to_numpy(float) * sign
        p, _ = rolling_percentile(x, 48, 12)
        if i.fallback:   # v0.5: 이력 부족 달은 대체 지표의 자기 이력 순위(수준 아님)
            p2, _ = rolling_percentile(res.features[i.fallback].to_numpy(float) * sign, 48, 12)
            p = np.where(np.isnan(p), p2, p)
        np.testing.assert_allclose(res.pct[i.key].to_numpy(), p, equal_nan=True)
    # 2) 축·종합 재계산(순수 파이썬)
    pillars, cov = {}, {}
    for pl in set(i.pillar for i in specs):
        mem = [i for i in specs if i.pillar == pl]
        av = [(res.pct[i.key].iloc[t], i.weight) for i in mem if not np.isnan(res.pct[i.key].iloc[t])]
        c = sum(wt for _, wt in av) / sum(i.weight for i in mem)
        cov[pl] = c
        pillars[pl] = (sum(v * wt for v, wt in av) / sum(wt for _, wt in av)) if av and c >= 0.5 else None
    tot = sum(w.values())
    num = sum(w[p] / tot * cov[p] * pillars[p] for p in HEAT_PILLARS if pillars[p] is not None)
    den = sum(w[p] / tot * cov[p] for p in HEAT_PILLARS if pillars[p] is not None)
    exp_heat = num / den if den >= 0.6 else None
    lt = res.latest()
    assert lt["market_heat"] == pytest.approx(exp_heat)
    assert lt["credit_stress"] == pytest.approx(pillars["credit_stress"])
    assert lt["momentum"] == pytest.approx(pillars["momentum"])


def test_full_pipeline_no_lookahead(kr_df):
    full = score_market(load(kr_df)[0], "KR", window=36, min_periods=12).scores
    part = score_market(load(kr_df.iloc[:50])[0], "KR", window=36, min_periods=12).scores
    cols = ["market_heat", "credit_stress", "momentum", "heat_coverage_pct"]
    pd.testing.assert_frame_equal(full[cols].iloc[:50], part[cols])


def test_sparse_last_row_does_not_reuse_stale_values(kr_df):
    # v0.1 회귀: 마지막 행이 거의 비어도 커버리지 100%, 과열 점수 산출
    df = kr_df.copy()
    cols = df.columns.drop(["date", "kospi_per"])
    df.loc[df.index[-1], cols] = np.nan
    frame, rep = load(df)
    res = score_market(frame, "KR", window=60, min_periods=24, apply_lag=False)
    lt = res.latest()
    assert lt["market_heat"] is None and lt["heat_coverage_pct"] < 60
    assert lt["last_heat_month"] == str(frame.index[-2])
    q = assess_quality(res, rep, today=TODAY)
    assert q.grade in ("C", "D") and not q.usable


def test_heat_coverage_threshold(kr_df):
    df = kr_df.drop(columns=["kospi_per", "kospi_pbr", "erp_pct", "aa_spread_bp", "credit_growth_yoy_pct"])
    res = score_market(load(df)[0], "KR", window=60, min_periods=24)
    assert res.latest()["market_heat"] is None       # 남은 과열 축 가중치 50% < 60%


@pytest.mark.parametrize("bad", [{"credit_stress": 1}, {"foo": 1}, {"valuation": -1, "trend": 2},
                                 {"valuation": 0, "trend": 0}, {"valuation": float("nan")}])
def test_weight_validation(bad):
    with pytest.raises(ValueError):
        validate_heat_weights(bad)


def test_weights_normalized():
    w = validate_heat_weights({"valuation": 2, "trend": 2})
    assert w["valuation"] == 0.5 and w["credit_supply"] == 0 and sum(w.values()) == pytest.approx(1)
    assert validate_heat_weights(None) == pytest.approx(DEFAULT_HEAT_WEIGHTS)


def test_scores_bounded_and_types(kr_df):
    res = score_market(load(kr_df)[0], "KR", window=60, min_periods=24)
    for c in ["market_heat", "credit_stress", "momentum"]:
        s = res.scores[c].dropna()
        assert len(s) and s.between(0, 100).all()


def test_rejects_unvalidated_input(kr_df):
    with pytest.raises(ValueError):
        score_market(kr_df, "KR")


def test_export_and_evidence(kr_df):
    res = score_market(load(kr_df)[0], "KR", window=60, min_periods=24)
    ex = export_frame(res)
    assert len(ex) == 72 and {"month", "market", "market_heat", "pct_kospi_cape", "raw_kospi_per"} <= set(ex.columns)
    ev = res.evidence()
    assert set(ev["key"]) == {i.key for i in indicators("KR")}
    assert (ev.loc[ev["key"] == "lending_attitude_idx", "상태"] == "결측/미공개").all()


def test_demo_files_score_both_markets():
    for m, f in (("KR", "demo_kr_SYNTHETIC.csv"), ("US", "demo_us_SYNTHETIC.csv")):
        frame, rep = load_frame(ROOT / "data" / f, m, today=TODAY)
        res = score_market(frame, m)
        lt = res.latest()
        assert lt["market_heat"] is not None and lt["credit_stress"] is not None
        assert assess_quality(res, rep, today=TODAY).grade in ("A", "B")


def test_redundancy_detects_duplicate_signal(kr_df):
    df = kr_df.copy()
    df["kospi_pbr"] = df["margin_debt_mcap_pct"] * 0.1 + 0.001
    red = redundancy(score_market(load(df)[0], "KR", window=60, min_periods=24))
    assert ((red["지표 A"] == "KOSPI PBR") & (red["지표 B"] == "신용융자/시가총액")).any()


def test_staleness_lowers_quality(kr_df):
    frame, rep = load(kr_df)
    res = score_market(frame, "KR", window=60, min_periods=24)
    fresh = assess_quality(res, rep, today=pd.Timestamp("2024-01-15"))
    stale = assess_quality(res, rep, today=pd.Timestamp("2026-11-30"))
    assert stale.score < fresh.score
