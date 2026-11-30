import numpy as np
import pandas as pd
import pytest

import portfolio_plan as pp
import repository as repo
import data_feed
import backtest as bt


def bars(price=100.0, sigma=0.02, n=300, seed=0):
    rng = np.random.default_rng(seed)
    c = price * np.exp(np.cumsum(rng.normal(0, sigma, n)))
    c = c * price / c[-1]                                   # 마지막 종가 = price
    return pd.DataFrame({"date": pd.bdate_range("2025-01-01", periods=n), "high": c * 1.01, "low": c * 0.99, "close": c})


def test_concentrated_position_is_cut_and_binding_limit_reported():
    h = pd.DataFrame([{"symbol": "A", "name": "A", "qty": 600, "price": 100.0},
                      {"symbol": "B", "name": "B", "qty": 100, "price": 100.0}])
    t, s = pp.plan(h, {"A": bars(), "B": bars(seed=1)}, cash=30_000, policy=pp.PlanPolicy(max_weight=0.2))
    a = t.set_index("종목").loc["A"]
    assert s["총자산"] == pytest.approx(100_000)
    assert a["비중"] == pytest.approx(0.6)
    assert a["목표 수량"] <= 200 and a["조정 수량"] < 0
    assert a["조정 후 비중"] <= 0.2 + 1e-9
    assert t.set_index("종목").loc["B", "조정 수량"] <= 0          # 매수 권유 없음


def test_risk_budget_math():
    h = pd.DataFrame([{"symbol": "A", "name": "A", "qty": 10, "price": 100.0, "stop": 90.0}])
    pol = pp.PlanPolicy(risk_per_stop=0.01, max_weight=1.0, annual_loss_cap=0.5, sell_cost=0.0)
    t, _ = pp.plan(h, {"A": bars()}, cash=99_000, policy=pol)
    assert t.iloc[0]["한도: 손절 위험예산"] == 100                  # 1% × 100,000 ÷ 10원
    assert pp.downside_95(0.4) == pytest.approx(1 - np.exp(-1.645 * 0.4))


def test_trim_schedule_sums():
    assert sum(pp.trim_schedule(310, 48, 3)) == 262
    assert pp.trim_schedule(10, 20) == [0]


def test_repository_open_column_roundtrip(tmp_path):
    db = tmp_path / "t.sqlite3"
    repo.init_db(db)
    b = bars(n=5).assign(symbol="005930", open=lambda x: x.close)
    repo.upsert_bars(b, db)
    g = repo.get_bars("005930", db)
    assert "open" in g and len(g) == 5
    repo.upsert_bars(bars(n=5).assign(symbol="000660"), db)        # 시가 없는 자료
    assert "open" not in repo.get_bars("000660", db)


def test_halted_days_block_fills():
    n = 60
    c = np.full(n, 100.0); c[40] = 95.0; c[41:] = 80.0
    o = c.copy(); h = c + 1; lo = c - 1
    o[41] = h[41] = lo[41] = 0                                   # 41일 거래정지
    df = bt.prepare_bars(pd.DataFrame({"date": pd.bdate_range("2020-01-01", periods=n), "open": o, "high": h, "low": lo, "close": c}))
    assert df["halted"].sum() == 1
    s = bt.simulate(df, bt.Rule("FIXED", pct=0.04, reentry="none"), bt.CostModel(0, 0, 0, 0), start=5)
    assert s.trades[0]["exit_date"] == df["date"].iat[42]


def test_data_feed_parses_naver_xml(monkeypatch):
    xml = '<item data="20260102|100|110|90|105|1000" /><item data="20260105|0|0|0|105|0" />'
    class R:
        text = xml
    monkeypatch.setattr(data_feed.requests, "get", lambda *a, **k: R())
    d = data_feed.fetch_daily("005930")
    assert len(d) == 2 and d["close"].tolist() == [105, 105]
    with pytest.raises(ValueError):
        data_feed.fetch_daily("삼성전자")
