import numpy as np
import pandas as pd
import pytest
from risk_engine import (
    RiskSettings, analyse_bars, choose_stop, calculate_position_size,
    calculate_holding_risk, trailing_stop, simulate_gap_down_loss, classify_volatility,
)


def sample_bars(n=100, sigma=0.01, seed=7):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2025-01-02", periods=n)
    returns = rng.normal(0.0002, sigma, n)
    close = 50_000 * np.exp(np.cumsum(returns))
    high = close * (1 + rng.uniform(0.005, 0.02, n))
    low = close * (1 - rng.uniform(0.005, 0.02, n))
    return pd.DataFrame({"date": dates, "high": high, "low": low, "close": close})


def test_analyse_has_valid_indicators():
    out = analyse_bars("TEST", sample_bars())
    assert out.status == "정상"
    assert out.valid_returns >= 60
    assert out.atr is not None and out.atr > 0
    assert out.atr_stop is not None


def test_insufficient_data_does_not_classify():
    out = analyse_bars("SHORT", sample_bars(30))
    assert out.volatility_bucket == "데이터 부족/확인 필요"
    assert out.volatility_annual is None


def test_zero_atr_is_not_accepted():
    dates = pd.bdate_range("2025-01-01", periods=70)
    flat = pd.DataFrame({"date": dates, "high": 100.0, "low": 100.0, "close": 100.0})
    out = analyse_bars("FLAT", flat)
    assert out.atr == 0
    assert out.atr_stop is None
    assert out.status != "정상"


def test_duplicate_date_rejected():
    df = sample_bars(70)
    df.loc[1, "date"] = df.loc[0, "date"]
    with pytest.raises(ValueError, match="중복"):
        analyse_bars("DUP", df)


def test_invalid_logical_stop_rejected():
    with pytest.raises(ValueError, match="이상"):
        choose_stop("LOGICAL", 100_000, logical_stop=101_000)


def test_conservative_stop_chooses_higher_price():
    assert choose_stop("CONSERVATIVE", 100_000, 88_000, 92_000) == 92_000


def test_cost_included_sizing_and_integer_rounding():
    cfg = RiskSettings()
    result = calculate_position_size(entry_price=100_000, stop_price=90_000,
        account_equity=100_000_000, risk_pct=0.01, available_cash=1_000_000, settings=cfg)
    assert isinstance(result["max_quantity"], int)
    assert result["max_quantity"] <= 9  # cash cap including costs
    assert result["risk_per_share"] > 10_000


def test_partial_take_profit_quantity_floors():
    cfg = RiskSettings(partial_sell_fraction=1/3)
    result = calculate_position_size(entry_price=100_000, stop_price=90_000,
        account_equity=100_000_000, risk_pct=0.01, available_cash=5_000_000,
        settings=cfg, planned_quantity=10)
    assert result["partial_take_profit_quantity"] == result["max_quantity"] // 3
    assert result["target_price_r"] == pytest.approx(120_000)


def test_holding_breach_is_flagged():
    cfg = RiskSettings()
    result = calculate_holding_risk(quantity=10, current_price=89_000, average_cost=100_000,
        stop_price=90_000, account_equity=10_000_000, risk_pct=0.01, settings=cfg)
    assert result["stop_breached"] is True
    assert "돌파" in result["status"]


def test_trailing_stop_never_moves_down():
    value = trailing_stop(recent_high=100_000, atr=2_000, multiple=3, previous_trailing_stop=95_000)
    assert value == 95_000


def test_gap_down_exceeds_planned_loss():
    cfg = RiskSettings()
    result = simulate_gap_down_loss(quantity=100, entry_price=100_000, stop_price=90_000,
        gap_down_pct=0.05, settings=cfg)
    assert result["gap_scenario_loss_estimate"] > result["planned_stop_loss_estimate"]
    assert result["additional_loss_vs_plan"] > 0


def test_volatility_bucket_boundaries():
    cfg = RiskSettings()
    assert classify_volatility(0.29999, cfg) == "저변동"
    assert classify_volatility(0.30, cfg) == "중변동"
    assert classify_volatility(0.49999, cfg) == "중변동"
    assert classify_volatility(0.50, cfg) == "고변동"


def test_no_price_stop_does_not_return_fake_quantity():
    cfg = RiskSettings()
    result = calculate_position_size(entry_price=100_000, stop_price=None,
        account_equity=10_000_000, risk_pct=0.01, available_cash=1_000_000, settings=cfg)
    assert result["max_quantity"] is None
    assert "불가" in result["status"]


def test_bad_ohlc_close_outside_range_rejected():
    df = sample_bars(70)
    df.loc[4, "close"] = df.loc[4, "high"] * 1.5
    with pytest.raises(ValueError, match="범위"):
        analyse_bars("BAD", df)


def test_risk_settings_reject_zero_atr_multiple():
    with pytest.raises(ValueError, match="0보다 커야"):
        RiskSettings(atr_multiple_mid=0).validate()
