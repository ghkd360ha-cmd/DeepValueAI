import numpy as np
import pandas as pd
import pytest

import backtest as bt


def bars(n=1500, mu=0.0, sigma=0.02, seed=1, with_open=True):
    rng = np.random.default_rng(seed)
    r = rng.normal(mu, sigma, n)
    c = 10_000 * np.exp(np.cumsum(r))
    pc = np.r_[c[0], c[:-1]]
    o = pc * np.exp(rng.normal(0, sigma * 0.3, n))
    h = np.maximum(o, c) * 1.01
    lo = np.minimum(o, c) * 0.99
    df = pd.DataFrame({"date": pd.bdate_range("2015-01-01", periods=n), "open": o, "high": h, "low": lo, "close": c})
    return df if with_open else df.drop(columns="open")


ZERO = bt.CostModel(commission=0, sell_tax=0, slippage=0, cash_rate=0)


def test_buy_and_hold_matches_price_path_without_costs():
    df = bt.prepare_bars(bars())
    s = bt.simulate(df, bt.BASELINE, ZERO, start=10)
    growth = np.prod(1 + s.returns)
    assert growth == pytest.approx(df.close.iat[-1] / df.close.iat[10], rel=1e-9)


def test_stop_never_hit_equals_buy_and_hold():
    df = bt.prepare_bars(bars(mu=0.003, sigma=0.002))     # 꾸준히 오르는 경로
    a = bt.simulate(df, bt.BASELINE, ZERO, start=30).returns
    b = bt.simulate(df, bt.Rule("FIXED", pct=0.5), ZERO, start=30).returns
    assert np.allclose(a, b)


def test_no_lookahead_future_bars_do_not_change_past():
    df = bt.prepare_bars(bars())
    rule = bt.Rule("CHANDELIER", k=3, n=22)
    full = bt.simulate(df, rule, bt.CostModel(), start=300)
    cut = 900
    alt = df.copy()
    alt.loc[cut:, ["open", "high", "low", "close"]] *= 0.5     # 미래를 크게 바꿔도
    part = bt.simulate(alt, rule, bt.CostModel(), start=300)
    k = cut - 300
    assert np.allclose(full.returns[:k], part.returns[:k])     # 과거 성과는 동일해야 한다


def test_stop_exits_next_bar_at_open_and_gap_loss_exceeds_plan():
    n = 60
    c = np.full(n, 100.0)
    c[40] = 95.0           # 종가가 -5%: -4% 손절선 이탈 → 41일 시가 체결
    o = c.copy()
    o[41] = 80.0           # 다음날 갭하락 시가
    c[41:] = 82.0
    df = bt.prepare_bars(pd.DataFrame({"date": pd.bdate_range("2020-01-01", periods=n), "open": o,
                                       "high": np.maximum(o, c) + 1, "low": np.minimum(o, c) - 1, "close": c}))
    s = bt.simulate(df, bt.Rule("FIXED", pct=0.04, reentry="none"), ZERO, start=5)
    assert len(s.trades) == 1
    t = s.trades[0]
    assert t["exit"] == pytest.approx(80.0)
    assert t["ret"] == pytest.approx(-0.20)                   # 계획 -4%보다 큰 손실
    assert s.exposure[-1] == 0


def test_costs_reduce_returns_and_sell_tax_applies():
    df = bt.prepare_bars(bars())
    rule = bt.Rule("TRAIL", pct=0.05)
    a = np.prod(1 + bt.simulate(df, rule, ZERO, start=30).returns)
    b = np.prod(1 + bt.simulate(df, rule, bt.CostModel(cash_rate=0), start=30).returns)
    assert b < a


def test_partial_take_profit_then_breakeven():
    n = 80
    c = np.r_[np.full(20, 100.0), np.linspace(100, 140, 20), np.linspace(140, 90, 40)]
    df = bt.prepare_bars(pd.DataFrame({"date": pd.bdate_range("2020-01-01", periods=n), "open": c,
                                       "high": c * 1.001, "low": c * 0.999, "close": c}))
    rule = bt.Rule("FIXED", pct=0.10, tp_r=2.0, tp_frac=1 / 3, reentry="none")
    s = bt.simulate(df, rule, ZERO, start=5)
    assert s.exposure.max() > 0.99
    assert any(0.5 < e < 0.9 for e in s.exposure)             # 1/3 매도 후 약 2/3 보유
    assert s.exposure[-1] == 0                                 # 본전 손절로 나머지 청산
    assert s.trades[0]["partial"]
    assert s.trades[0]["ret"] > 0                              # 익절 후에는 이긴 거래가 진 거래로 바뀌지 않음


def test_works_without_open_column():
    s = bt.simulate(bt.prepare_bars(bars(with_open=False)), bt.Rule("SMA", n=50), bt.CostModel())
    assert np.isfinite(s.returns).all()


def test_deflated_sharpe_penalises_many_trials():
    one = bt.deflated_sharpe(0.05, 1000, 1, 0.0, 0.0, 3.0)
    many = bt.deflated_sharpe(0.05, 1000, 30, 0.03 ** 2, 0.0, 3.0)
    assert one > 0.9 and many < one


def test_norm_ppf_inverse():
    for p in (0.01, 0.2, 0.5, 0.9, 0.999):
        assert bt.norm_cdf(bt.norm_ppf(p)) == pytest.approx(p, abs=1e-7)


def test_bootstrap_identical_series_has_zero_delta():
    r = np.random.default_rng(0).normal(0, 0.01, 500)
    out = bt.paired_bootstrap(r, r.copy(), 0.0, reps=50)
    assert out["Sharpe"]["delta"] == 0 and out["Sharpe"]["lo95"] == 0 and out["Sharpe"]["hi95"] == 0


def test_shuffle_preserves_return_multiset():
    df = bt.prepare_bars(bars(n=300))
    sh = bt.shuffle_bars(df, np.random.default_rng(3))
    r0 = np.sort(np.diff(np.log(df.close)))
    r1 = np.sort(np.diff(np.log(sh.close)))
    assert np.allclose(r0, r1)
    assert sh.close.iat[-1] == pytest.approx(df.close.iat[-1])
    assert (sh.high >= sh.low).all()


def test_walk_forward_only_uses_past_for_selection():
    df = bt.prepare_bars(bars(n=252 * 6))
    wf = bt.walk_forward(df, bt.RULE_GRID["추적 손절"], bt.CostModel(), train_years=3)
    first_test_year = df.date.dt.year.min() + 3
    assert wf["picks"][0]["시험연도"] >= first_test_year
    assert len(wf["strat"]) == len(wf["base"])


def test_short_history_raises():
    with pytest.raises(ValueError):
        bt.walk_forward(bt.prepare_bars(bars(n=400)), bt.RULE_GRID["고정 손절"], train_years=3)


def test_panel_refuses_verdict_with_too_few_symbols():
    data = {f"S{i}": bars(n=252 * 5, seed=i) for i in range(3)}
    out = bt.verify_panel(data, grid={"추적 손절": bt.RULE_GRID["추적 손절"][:2]}, boot_reps=50)
    assert out["판정"].str.startswith("종목 수 부족").all()


def test_exposure_matched_baseline():
    df = bt.prepare_bars(bars(n=252 * 6))
    wf = bt.walk_forward(df, [bt.Rule("FIXED", pct=0.99)], ZERO)      # 사실상 손절 없음 → 비중 100%
    assert wf["exposure"] == pytest.approx(1.0)
    assert np.allclose(wf["matched"], wf["base"])
    wf2 = bt.walk_forward(df, bt.RULE_GRID["추적 손절"], ZERO)
    assert 0 < wf2["exposure"] < 1
    assert abs(bt.metrics(wf2["matched"])["MDD"]) <= abs(bt.metrics(wf2["base"])["MDD"]) + 1e-12


# ---- 2차 기능 ----
def test_voltarget_scales_exposure_down_in_high_vol():
    df = bt.prepare_bars(bars(n=600, sigma=0.04))            # 연 약 63%
    s = bt.simulate(df, bt.Rule("VOLTARGET", tv=0.20, n=60), ZERO)
    assert 0.2 < s.exposure[100:].mean() < 0.5
    low = bt.prepare_bars(bars(n=600, sigma=0.005))           # 연 약 8%
    assert bt.simulate(low, bt.Rule("VOLTARGET", tv=0.20, n=60), ZERO).exposure[100:].min() > 0.99


def test_market_filter_needs_and_uses_market_column():
    df = bt.prepare_bars(bars(n=600))
    with pytest.raises(ValueError):
        bt.simulate(df, bt.Rule("MKT", n=50), ZERO)
    m = df.copy()
    m["mkt"] = np.r_[np.full(300, 100.0), np.linspace(100, 50, 300)]   # 후반 지수 하락
    m = bt.prepare_bars(m)
    s = bt.simulate(m, bt.Rule("MKT", n=50), ZERO)
    assert s.exposure[-100:].max() == 0                        # 지수가 이평 아래 → 현금


def test_no_reentry_stays_out_and_sma_reentry_returns():
    n = 500
    c = np.r_[np.full(250, 100.0), np.full(20, 70.0), np.linspace(70, 200, 230)]
    df = bt.prepare_bars(pd.DataFrame({"date": pd.bdate_range("2020-01-01", periods=n), "open": c,
                                       "high": c * 1.001, "low": c * 0.999, "close": c}))
    out = bt.simulate(df, bt.Rule("TRAIL", pct=0.2, reentry="none"), ZERO, start=210)
    assert out.exposure[-1] == 0
    back = bt.simulate(df, bt.Rule("TRAIL", pct=0.2, reentry="sma", re_n=200), ZERO, start=210)
    assert back.exposure[-1] > 0.99


def test_attach_market_and_current_plan():
    df = bars(n=900)
    idx = df[["date", "close"]].iloc[::2].assign(close=lambda x: x.close * 0 + 100)
    m = bt.attach_market(df, idx)
    assert m["mkt"].notna().all()
    plan = bt.current_plan(df, bt.RULE_GRID["추적 손절"], bt.CostModel())
    assert set(["규칙", "손절선", "내일 행동", "현재 비중"]) <= set(plan)


def test_panel_date_block_runs_and_requires_min_symbols():
    data = {f"S{i}": bars(n=252 * 5, seed=i) for i in range(3)}
    out = bt.verify_panel(data, grid={"추적 손절": bt.RULE_GRID["추적 손절"][:2]}, boot_reps=30)
    assert out["판정"].str.startswith("종목 수 부족").all()


def test_limit_down_lock_delays_sell():
    n = 60
    c = np.full(n, 100.0)
    c[40] = 95.0                       # 손절 신호
    c[41] = 66.5                       # 다음날 하한가 잠김(시가=고가=저가=종가)
    c[42:] = 60.0
    o = c.copy(); o[42] = 62.0
    h = np.maximum(o, c) + 0.5; lo = np.minimum(o, c) - 0.5
    h[41] = lo[41] = o[41] = 66.5
    df = bt.prepare_bars(pd.DataFrame({"date": pd.bdate_range("2020-01-01", periods=n), "open": o, "high": h, "low": lo, "close": c}))
    s = bt.simulate(df, bt.Rule("FIXED", pct=0.04, reentry="none"), ZERO, start=5)
    assert s.trades[0]["exit"] == pytest.approx(62.0)      # 41일이 아니라 42일 시가에 체결
