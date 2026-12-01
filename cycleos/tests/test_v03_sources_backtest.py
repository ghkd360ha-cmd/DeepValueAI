import json
import numpy as np
import pandas as pd
import pytest
from cycleos import backtest as bt
from cycleos.data_io import load_frame
from cycleos.engine import score_market
from cycleos.sources import ecos, shiller
from cycleos.sources.build import yoy
from conftest import ROOT, TODAY, kr_frame


# ---------- Shiller 날짜 함정 ----------
@pytest.mark.parametrize("x,exp", [(2026.1, "2026-10"), (2026.01, "2026-01"), (2026.11, "2026-11"),
                                   (1871.12, "1871-12"), (2025.09, "2025-09")])
def test_shiller_decimal_dates(x, exp):
    assert str(shiller.decimal_to_period(x)) == exp


def test_shiller_bad_month():
    with pytest.raises(ValueError):
        shiller.decimal_to_period(2026.13)


# ---------- ECOS 파서(네트워크 없이) ----------
def test_ecos_paging_and_parse(monkeypatch):
    rows = [{"TIME": f"2024{m:02d}", "DATA_VALUE": str(m), "UNIT_NAME": "%", "ITEM_NAME1": "x"} for m in range(1, 13)]
    calls = []
    def fake_get(tail, refresh=False):
        calls.append(tail)
        a, b = map(int, tail.split("/")[3:5])
        return {"StatisticSearch": {"list_total_count": 12, "row": rows[a - 1:b]}}
    monkeypatch.setattr(ecos, "_get", fake_get)
    monkeypatch.setattr(ecos, "_key", lambda: "sample")
    s = ecos.series("T", "M", "202401", "202412", "I")
    assert len(calls) == 2 and len(s) == 12 and str(s.index[-1]) == "2024-12" and s.iloc[-1] == 12


def test_ecos_quarterly_to_quarter_end_and_errors(monkeypatch):
    monkeypatch.setattr(ecos, "_key", lambda: "sample")
    monkeypatch.setattr(ecos, "_get", lambda t, r=False: {"StatisticSearch": {"list_total_count": 1,
                        "row": [{"TIME": "2024Q2", "DATA_VALUE": "1.5", "UNIT_NAME": "%", "ITEM_NAME1": "q"}]}})
    assert str(ecos.series("T", "Q", "2024Q1", "2024Q4", "I").index[0]) == "2024-06"
    monkeypatch.setattr(ecos, "_get", lambda t, r=False: {"RESULT": {"CODE": "INFO-200", "MESSAGE": "없음"}})
    with pytest.raises(ecos.EcosError):
        ecos.series("T", "M", "202401", "202412", "I")
    monkeypatch.setattr(ecos, "_get", lambda t, r=False: {"RESULT": {"CODE": "ERROR-100", "MESSAGE": "키 오류"}})
    with pytest.raises(ecos.EcosError, match="ERROR-100"):
        ecos.series("T", "M", "202401", "202412", "I")


def test_ecos_cache_name_excludes_key(monkeypatch, tmp_path):
    monkeypatch.setattr(ecos, "CACHE", tmp_path)
    monkeypatch.setenv("ECOS_API_KEY", "SECRETKEY123")
    class R:
        def __init__(self, url): self.url = url
        def read(self): return json.dumps({"ok": 1}).encode()
        def __enter__(self): return self
        def __exit__(self, *a): pass
    seen = []
    monkeypatch.setattr(ecos.urllib.request, "urlopen", lambda url, timeout: (seen.append(url), R(url))[1])
    ecos._get("StatisticSearch/json/kr/1/10/X")
    assert "SECRETKEY123" in seen[0]
    for f in tmp_path.iterdir():
        assert "SECRETKEY123" not in f.name and "SECRETKEY123" not in f.read_text()


def test_yoy_handles_gaps():
    s = pd.Series([100.0] * 12 + [110.0], index=pd.period_range("2023-01", periods=13, freq="M"))
    s = s.drop(s.index[5])
    y = yoy(s)
    assert y.loc[pd.Period("2024-01", "M")] == pytest.approx(10.0) and y.loc[pd.Period("2024-01", "M")] is not None


# ---------- 백테스트 산식(손계산) ----------
def price_df(levels, div=0.0, cash=0.0):
    idx = pd.period_range("2010-01", periods=len(levels), freq="M")
    return pd.DataFrame({"index_level": levels, "dividend_yield_pct": div, "cash_rate_pct": cash}, index=idx)


def test_monthly_and_forward_returns():
    p = price_df([100, 110, 99, 120], div=12.0, cash=6.0)
    eq, cash = bt.monthly_returns(p)
    assert eq.iloc[1] == pytest.approx(0.10 + 0.01) and cash.iloc[1] == pytest.approx(0.005)
    fo = bt.forward_outcomes(price_df([100, 110, 99, 120, 100, 90, 95, 100, 101, 102, 103, 104, 105, 50]))
    assert fo["fwd_3m"].iloc[0] == pytest.approx(0.20)
    assert fo["fwd_mdd_12m"].iloc[0] == pytest.approx(90 / 120 - 1)
    assert fo["fwd_mdd_12m"].iloc[1] == pytest.approx(50 / 120 - 1)
    assert np.isnan(fo["fwd_mdd_12m"].iloc[2])


def test_perf_metrics_hand_computed():
    r = pd.Series([0.01] * 24, index=pd.period_range("2010-01", periods=24, freq="M"))
    m = bt.perf(r, pd.Series(0.0, index=r.index))
    assert m["CAGR(%)"] == pytest.approx((1.01 ** 12 - 1) * 100) and m["MDD(%)"] == pytest.approx(0)
    r2 = pd.Series([0.1, -0.5, 0.2] + [0.0] * 21, index=r.index)
    assert bt.perf(r2, pd.Series(0.0, index=r.index))["MDD(%)"] == pytest.approx(-50)


def _fake_result(heat, stress):
    idx = pd.period_range("2010-01", periods=len(heat), freq="M")
    class R:
        pass
    r = R()
    r.scores = pd.DataFrame({"market_heat": heat, "credit_stress": stress}, index=idx)
    return r


def test_simulate_uses_previous_month_signal_and_costs():
    # 1월 말 신호 = 낙관(비중 50%) → 2월 수익에 적용. 2월 말 신호 = 저열(100%) → 3월 적용
    res = _fake_result([80, 20, 20, 20], [10, 10, 10, 10])
    p = price_df([100, 110, 121, 133.1], cash=12.0)
    table, paths = bt.simulate(res, p, start="2010-01", cost_bp=100)
    w = paths["비중"]
    assert list(w.index.astype(str)) == ["2010-02", "2010-03", "2010-04"]
    assert w.tolist() == [0.5, 1.0, 1.0]
    s = paths["전략"]
    assert s.iloc[0] == pytest.approx(0.5 * 0.10 + 0.5 * 0.01)               # 첫 달 회전 0
    assert s.iloc[1] == pytest.approx(1.0 * 0.10 - 0.5 * 0.01)                # 비중 0.5 증가 × 100bp


def test_simulate_no_lookahead_on_truncation():
    rng = np.random.default_rng(0)
    n = 80
    res = _fake_result(rng.uniform(0, 100, n), rng.uniform(0, 100, n))
    p = price_df(100 * np.cumprod(1 + rng.normal(0.005, 0.04, n)))
    _, full = bt.simulate(res, p, start="2010-01")
    res2 = _fake_result(res.scores["market_heat"].iloc[:50].values, res.scores["credit_stress"].iloc[:50].values)
    _, part = bt.simulate(res2, p.iloc[:50], start="2010-01")
    pd.testing.assert_series_equal(full["전략"].iloc[:len(part)], part["전략"])


def test_confirm_rule_delays_switch():
    res = _fake_result([80, 20, 80, 80, 80], [10] * 5)
    w = bt.weights_from_scores(res.scores, 40, 65, confirm=2)
    assert w.tolist() == [0.5, 0.5, 0.5, 0.5, 0.5]
    w1 = bt.weights_from_scores(res.scores, 40, 65, confirm=1)
    assert w1.tolist() == [0.5, 1.0, 0.5, 0.5, 0.5]


def test_bootstrap_detects_perfect_and_null():
    idx = pd.period_range("2000-01", periods=120, freq="M")
    x = pd.Series(np.arange(120.0), index=idx)
    rho, lo, hi, n = bt.block_bootstrap_spearman(x, x * 2)
    assert rho == pytest.approx(1) and lo > 0.9
    rng = np.random.default_rng(5)
    rho, lo, hi, n = bt.block_bootstrap_spearman(x, pd.Series(rng.normal(size=120), index=idx))
    assert lo < 0 < hi


def test_price_gap_rejected(tmp_path):
    f = tmp_path / "p.csv"
    f.write_text("date,index_level\n2020-01,1\n2020-03,2\n")
    with pytest.raises(ValueError):
        bt.load_price(f)


# ---------- 실데이터 통합(파일이 있을 때만) ----------
REAL = ROOT / "data" / "real"


@pytest.mark.skipif(not (REAL / "kr_monthly.csv").exists(), reason="실데이터 미구축")
@pytest.mark.parametrize("m", ["KR", "US"])
def test_real_data_pipeline(m):
    frame, rep = load_frame(REAL / f"{m.lower()}_monthly.csv", m)
    assert not rep.cell_issues and not rep.gap_months
    res = score_market(frame, m)
    assert res.latest()["market_heat"] is not None
    ev = bt.evaluate(res, bt.load_price(REAL / f"{m.lower()}_price.csv"))
    assert ev["n_months"] > 200 and not ev["full"].empty


def test_manual_merge_fills_only_missing(tmp_path):
    from cycleos.sources.build import merge_manual
    base = kr_frame(n=40)
    base["kospi_pbr"] = np.nan
    base["pf_arrears_pct"] = np.nan
    base.loc[0, "kospi_pbr"] = 9.99            # ECOS 값이 있는 칸은 보존
    man = pd.DataFrame({"date": base["date"], "kospi_pbr": 1.0,
                        "pf_arrears_pct": [2.0 if i % 3 == 2 else np.nan for i in range(40)]})
    f = tmp_path / "m.csv"; man.to_csv(f, index=False)
    out, filled = merge_manual(base, f)
    assert set(filled) == {"kospi_pbr", "pf_arrears_pct"}
    assert out["kospi_pbr"].iloc[0] == 9.99 and out["kospi_pbr"].iloc[1] == 1.0
    assert out["pf_arrears_pct"].notna().sum() == 13


def test_manual_merge_rejects_bad_file(tmp_path):
    from cycleos.sources.build import merge_manual
    f = tmp_path / "m.csv"; f.write_text("date,kospi_pbr\n2020-01,1\n2020-01,2\n")
    with pytest.raises(ValueError):
        merge_manual(kr_frame(n=40), f)


def test_shiller_partial_last_month_flag():
    import io as _io
    rows = [[None] * 7 for _ in range(3)] + [["Date", "P", "D", "E", "CPI", "F", "GS10"]]
    rows += [[2026.09, 100, 1, 5, 300, 0, 4.0], [2026.1, 101, None, None, 301, 0, 4.1], [2026.11, 99, None, None, 302, 0, 4.2],
             [None, "Nov price is Nov 12th close", None, None, None, None, None]]
    df = pd.DataFrame(rows)
    for c in range(7, 13):
        df[c] = None
    df.loc[4:6, 12] = [30, 31, 29]
    buf = _io.BytesIO()
    df.to_excel(buf, sheet_name="Data", header=False, index=False)
    out = shiller.parse(buf.getvalue())
    assert str(out.index[-1]) == "2026-11" and out.attrs["partial_last"] is True
    assert str(out.index[1]) == "2026-10"


def test_manual_values_beyond_asof_do_not_extend_dataset(tmp_path):
    from cycleos.sources.build import merge_manual
    base = kr_frame(n=40)                                  # 2018-01 ~ 2021-04
    base["kospi_pbr"] = np.nan
    man = pd.DataFrame({"date": [str(p) for p in pd.period_range("2019-01", "2021-08", freq="M")], "kospi_pbr": 1.1})
    f = tmp_path / "m.csv"; man.to_csv(f, index=False)
    out, _ = merge_manual(base, f)
    assert out["date"].iloc[-1] == "2021-04" and len(out) == 40
