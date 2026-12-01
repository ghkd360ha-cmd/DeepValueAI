"""외부 감사(2026-12-01)에서 재현한 결함의 회귀 테스트. 각 테스트 이름 = 결함 번호."""
from datetime import datetime

import numpy as np
import pandas as pd
import pytest

import backtest as bt
import data_feed
import importer
import portfolio_plan as pp
import repository as repo
from risk_engine import select_holding_stop, calculate_holding_risk, RiskSettings


def bars(n=300, p=100.0, seed=0, sigma=0.02):
    rng = np.random.default_rng(seed)
    c = p * np.exp(np.cumsum(rng.normal(0, sigma, n)))
    c = c * p / c[-1]
    return pd.DataFrame({"date": pd.bdate_range("2025-01-01", periods=n), "open": c, "high": c * 1.01,
                         "low": c * 0.99, "close": c, "volume": 1000})


def H(rows):
    return pd.DataFrame(rows)


def test_D1_missing_data_is_never_reported_as_within_limits():
    t, s = pp.plan(H([{"symbol": "삼성SDS", "name": "삼성SDS", "qty": 15, "price": 100.0}]), {}, cash=8500)
    assert t.iloc[0]["상태"].startswith("판단 불가")
    assert s["판단 불가 종목 수"] == 1


def test_D1b_concentration_still_flagged_without_data():
    t, _ = pp.plan(H([{"symbol": "X", "name": "X", "qty": 60, "price": 100.0}]), {}, cash=4000)
    assert t.iloc[0]["상태"].startswith("축소 필요") and "일부 한도만" in t.iloc[0]["상태"]


def test_D2_winning_holding_stop_above_cost_is_valid():
    assert select_holding_stop("ATR", atr_stop=380_000) == 380_000
    r = calculate_holding_risk(quantity=40, current_price=430_000, average_cost=270_000, stop_price=380_000,
                               account_equity=1e8, risk_pct=0.01, settings=RiskSettings())
    assert r["status"] != "" and not r["stop_breached"]


def test_D3_halted_zero_ohl_rows_do_not_inflate_atr():
    b = bars()
    clean = pp.indicators(b, pp.PlanPolicy())
    b2 = b.copy()
    b2.loc[b2.index[-5], ["open", "high", "low"]] = 0
    dirty = pp.indicators(b2, pp.PlanPolicy())
    assert dirty["atr"] == pytest.approx(clean["atr"], rel=0.15)


def test_D4_same_stock_in_two_accounts_is_aggregated():
    # 손절가를 낮게 직접 지정해 '손절선 이탈'이 아닌 집중도만 보이게 한다
    t, _ = pp.plan(H([{"symbol": "A", "name": "A", "qty": 150, "price": 100.0, "stop": 50.0},
                      {"symbol": "A", "name": "A", "qty": 150, "price": 100.0, "stop": 50.0},
                      {"symbol": "B", "name": "B", "qty": 700, "price": 100.0, "stop": 50.0}]),
                   {"A": bars(), "B": bars(seed=2)}, cash=0, policy=pp.PlanPolicy(max_weight=0.2))
    a = t.set_index("종목").loc["A"]
    assert a["보유수량"] == 300 and a["계좌 수"] == 2 and a["비중"] == pytest.approx(0.3)
    assert a["상태"].startswith("축소 필요")


@pytest.mark.parametrize("price", [0.0, float("nan"), -5.0])
def test_D5_bad_price_does_not_crash(price):
    t, s = pp.plan(H([{"symbol": "A", "name": "A", "qty": 1, "price": price},
                      {"symbol": "B", "name": "B", "qty": 1, "price": 100.0}]), {}, cash=100)
    assert t.set_index("종목").loc["A", "상태"].startswith("판단 불가")
    assert s["총자산"] == pytest.approx(200)


def test_D5b_fractional_or_negative_qty_flagged():
    t, _ = pp.plan(H([{"symbol": "A", "name": "A", "qty": 1.5, "price": 10.0},
                      {"symbol": "B", "name": "B", "qty": -1, "price": 10.0}]), {}, cash=100)
    assert t["상태"].str.startswith("판단 불가").all()


def test_D6_entry_date_after_data_is_rejected():
    with pytest.raises(ValueError):
        bt.current_plan(bars(800), bt.RULE_GRID["추적 손절"], entry_date="2030-01-01")


def test_D6b_recent_entry_date_works_and_is_labelled():
    b = bars(800)
    p = bt.current_plan(b, bt.RULE_GRID["추적 손절"], entry_date=str(b["date"].iat[-3].date()))
    assert p["시작 기준"].startswith("실제 매수일")
    assert bt.current_plan(b, bt.RULE_GRID["추적 손절"])["시작 기준"].startswith("가상 시작")


def test_D7_risk_sum_reports_coverage():
    t, s = pp.plan(H([{"symbol": "A", "name": "A", "qty": 100, "price": 100.0}]), {}, cash=0)
    assert s["손절 손실 산출 종목 비중"] == 0.0


def test_D8_no_phantom_interest_on_start_day():
    b = bt.prepare_bars(bars(100))
    r = bt.simulate(b, bt.BASELINE, bt.CostModel(0, 0, 0, cash_rate=0.25), start=10).returns
    assert np.prod(1 + r) == pytest.approx(b.close.iat[-1] / b.close.iat[10], rel=1e-12)


def test_D9_price_comes_from_latest_bar_not_stale_input():
    b = bars(p=50_000.0)
    t, _ = pp.plan(H([{"symbol": "123450", "name": "예시종목", "qty": 10, "price": 48_000.0}]), {"123450": b}, cash=0)
    assert t.iloc[0]["현재가"] == pytest.approx(50_000.0)


def test_D10_stale_bars_flagged():
    b = bars()
    t, _ = pp.plan(H([{"symbol": "A", "name": "A", "qty": 1, "price": 100.0}]), {"A": b}, cash=0,
                   as_of=str((b["date"].iat[-1] + pd.Timedelta(days=30)).date()))
    assert t.iloc[0]["상태"].startswith("판단 불가") and "오래됨" in t.iloc[0]["데이터 상태"]


def test_D11_short_history_uses_available_window_and_says_so():
    t, _ = pp.plan(H([{"symbol": "A", "name": "A", "qty": 1, "price": 100.0}]), {"A": bars(n=120)}, cash=1000)
    assert t.iloc[0]["변동성 기간(일)"] == 119 and "119일" in t.iloc[0]["데이터 상태"]


def test_D12_intraday_bar_dropped_before_close():
    from zoneinfo import ZoneInfo
    b = bars(n=5)
    now = datetime.combine(b["date"].iat[-1].date(), datetime.min.time()).replace(hour=11, tzinfo=ZoneInfo("Asia/Seoul"))
    out, dropped = data_feed.drop_intraday_bar(b, now=now)
    assert dropped and len(out) == 4
    out2, d2 = data_feed.drop_intraday_bar(b, now=now.replace(hour=16))
    assert not d2 and len(out2) == 5


def test_D13_name_to_code_resolution_exact_alias_ambiguous():
    lst = pd.DataFrame({"short_code": ["018260", "034730", "000660", "302440", "005930"],
                        "codeName": ["삼성에스디에스", "SK", "SK하이닉스", "SK바이오사이언스", "삼성전자"],
                        "marketCode": ["STK"] * 5})
    m = data_feed.resolve_codes(["삼성SDS", "SK", "SK하이", "삼성", "없는회사", "005930"], listing=lst)
    assert m["삼성SDS"]["code"] == "018260" and m["삼성SDS"]["how"] == "별칭"
    assert m["SK"]["code"] == "034730" and m["SK"]["how"] == "정확"     # 'SK'가 SK하이닉스로 새지 않음
    assert m["SK하이"]["code"] == "000660" and m["SK하이"]["how"] == "부분(유일)"
    assert m["삼성"]["code"] is None and m["삼성"]["how"] == "후보 여러 개"
    assert m["없는회사"]["code"] is None
    assert m["005930"]["code"] == "005930"


def test_D14_excel_import_is_atomic_and_uses_codes(tmp_path):
    sheet = pd.DataFrame({"계좌": ["A", "A"], "종목명": ["예시종목", "불량"], "보유수량": [100, 2],
                          "평균매입가": [50000, 0], "현재가": [48000, 100]})
    rows, problems = importer.to_holding_rows(sheet, {"예시종목": {"code": "123450"}})
    assert problems and len(rows) == 1 and rows[0]["symbol"] == "123450"
    db = tmp_path / "t.sqlite3"
    repo.init_db(db)
    bad = rows + [{**rows[0], "symbol": "X", "average_cost": -1}]
    with pytest.raises(Exception):
        repo.upsert_holdings_atomic(bad, db)
    assert repo.list_holdings(db) == []                       # 일부만 저장되지 않음


def test_D15_symbol_change_and_price_refresh(tmp_path):
    db = tmp_path / "t.sqlite3"
    repo.init_db(db)
    repo.upsert_holding({"account": "A", "symbol": "예시종목", "name": "예시종목", "quantity": 1, "average_cost": 1.0,
                         "current_price": 48000.0, "logical_stop": None, "stop_mode": "ATR", "fair_value": None,
                         "note": ""}, db)
    repo.change_holding_symbol("A", "예시종목", "123450", db)
    repo.upsert_bars(bars(n=5, p=50000.0).assign(symbol="123450"), db)
    assert repo.refresh_holding_prices(db) == 1
    h = repo.list_holdings(db)[0]
    assert h["symbol"] == "123450" and h["current_price"] == pytest.approx(50000.0) and h["price_date"]


def test_D16_read_portfolio_sheet_finds_header(tmp_path):
    f = tmp_path / "p.xlsx"
    with pd.ExcelWriter(f) as w:
        pd.DataFrame([["제목"], [None], ["번호", "계좌", "종목명", "보유수량", "평균매입가", "현재가"],
                      [1, "A", "예시종목", 100, 50000, 48000]]).to_excel(w, sheet_name="포트폴리오", header=False, index=False)
    df = importer.read_portfolio_sheet(f)
    assert df["종목명"].iloc[0] == "예시종목"


def test_D17_adjusted_price_rounding_is_repaired_not_rejected():
    from risk_engine import analyse_bars
    b = bars(n=120).drop(columns=["volume"])
    b.loc[50, "close"] = b.loc[50, "high"] + 1e-3 * b.loc[50, "high"]      # 0.1% 반올림 오차
    assert analyse_bars("X", b).status == "정상"
    fixed = data_feed.repair_ohlc(b)
    assert fixed.attrs["repaired_rows"] == 1 and (fixed["close"] <= fixed["high"]).all()
    b.loc[60, "close"] = b.loc[60, "high"] * 1.05                          # 5%는 원자료 오류로 남긴다
    with pytest.raises(ValueError):
        analyse_bars("X", b)


def test_D18_missing_price_is_not_treated_as_zero_even_across_accounts():
    t, _ = pp.plan(H([{"symbol": "A", "name": "A", "qty": 5, "price": float("nan")},
                      {"symbol": "B", "name": "B", "qty": 10, "price": 100.0},
                      {"symbol": "B", "name": "B", "qty": 10, "price": float("nan")},
                      {"symbol": "C", "name": "C", "qty": 1, "price": 100.0}]), {}, cash=0)
    st = t.set_index("종목")["상태"]
    assert st["A"].startswith("판단 불가: 가격 없음")
    assert st["B"].startswith("판단 불가: 가격 없음")         # 한 계좌 가격 누락 → 평균가 왜곡 대신 판단 불가


def test_D19_reimport_replaces_legacy_name_rows(tmp_path):
    db = tmp_path / "t.sqlite3"
    repo.init_db(db)
    legacy = {"account": "A", "symbol": "예시종목", "name": "예시종목", "quantity": 100, "average_cost": 1.0,
              "current_price": 2.0, "logical_stop": None, "stop_mode": "ATR", "fair_value": None, "note": ""}
    repo.upsert_holding(legacy, db)
    repo.upsert_holdings_atomic([{**legacy, "symbol": "123450"}], db)
    h = repo.list_holdings(db)
    assert len(h) == 1 and h[0]["symbol"] == "123450"


def test_D20_cash_only_and_empty_holdings():
    t, s = pp.plan(pd.DataFrame(columns=["symbol", "name", "qty", "price"]), {}, cash=1000)
    assert len(t) == 0 and s["총자산"] == 1000 and s["최대 비중"] == 0
    with pytest.raises(ValueError):
        pp.plan(pd.DataFrame(columns=["symbol", "name", "qty", "price"]), {}, cash=0)


def test_D21_kst_now_works_without_timezone_database(monkeypatch):
    import builtins
    real_import = builtins.__import__

    def fake_import(name, *a, **k):          # 윈도우에서 tzdata가 없는 상황 흉내
        if name == "zoneinfo":
            raise ModuleNotFoundError("no tz db")
        return real_import(name, *a, **k)
    monkeypatch.setattr(builtins, "__import__", fake_import)
    now = data_feed.kst_now()
    assert now.utcoffset().total_seconds() == 9 * 3600
