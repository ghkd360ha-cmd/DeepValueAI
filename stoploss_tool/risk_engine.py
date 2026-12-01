"""Pure calculation layer for a personal stock risk-management tool.

All functions are deterministic and independent of Streamlit, FastAPI, and SQLite.
Prices are KRW per share unless stated otherwise. Long-only MVP.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from math import floor, log, sqrt
from typing import Any, Iterable, Literal

import numpy as np
import pandas as pd

StopMode = Literal["ATR", "LOGICAL", "CONSERVATIVE", "NO_PRICE_STOP"]


@dataclass(frozen=True)
class RiskSettings:
    low_vol_max: float = 0.30
    mid_vol_max: float = 0.50
    min_returns: int = 60
    atr_period: int = 22
    annualization_days: int = 252
    atr_multiple_low: float = 2.5
    atr_multiple_mid: float = 3.0
    atr_multiple_high: float = 3.5
    account_risk_pct: float = 0.01
    buy_fee_rate: float = 0.00015
    sell_fee_rate: float = 0.00015
    slippage_rate: float = 0.001
    take_profit_r: float = 2.0
    partial_sell_fraction: float = 1 / 3

    def validate(self) -> None:
        if not (0 < self.low_vol_max < self.mid_vol_max < 5):
            raise ValueError("변동성 기준은 0 < 저변동 상한 < 중변동 상한이어야 합니다.")
        if self.min_returns < 2 or self.atr_period < 2:
            raise ValueError("최소 수익률 관측 수와 ATR 기간은 2 이상이어야 합니다.")
        for name in ("atr_multiple_low", "atr_multiple_mid", "atr_multiple_high", "take_profit_r"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} 값은 0보다 커야 합니다.")
        if not (0 < self.account_risk_pct <= 0.1):
            raise ValueError("계좌 위험률은 0 초과 10% 이하여야 합니다.")
        for name in ("buy_fee_rate", "sell_fee_rate", "slippage_rate"):
            value = getattr(self, name)
            if not (0 <= value < 0.2):
                raise ValueError(f"{name} 값은 0 이상 20% 미만이어야 합니다.")
        if not (0 < self.partial_sell_fraction <= 1):
            raise ValueError("부분익절 비율은 0 초과 100% 이하여야 합니다.")

    def atr_multiple(self, bucket: str) -> float | None:
        return {
            "저변동": self.atr_multiple_low,
            "중변동": self.atr_multiple_mid,
            "고변동": self.atr_multiple_high,
        }.get(bucket)


@dataclass
class IndicatorResult:
    symbol: str
    status: str
    volatility_annual: float | None = None
    volatility_bucket: str = "데이터 부족/확인 필요"
    valid_returns: int = 0
    atr: float | None = None
    atr_count: int = 0
    recent_high: float | None = None
    last_close: float | None = None
    atr_multiple: float | None = None
    atr_stop: float | None = None
    as_of: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _normalise_bars(bars: pd.DataFrame) -> pd.DataFrame:
    """Validate and normalise OHLC input. Expected columns: date, high, low, close."""
    required = {"date", "high", "low", "close"}
    missing = required - set(bars.columns)
    if missing:
        raise ValueError(f"일봉 데이터 필수 열 누락: {', '.join(sorted(missing))}")
    df = bars.loc[:, ["date", "high", "low", "close"]].copy()
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    for col in ("high", "low", "close"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    if df.isna().any().any():
        raise ValueError("날짜·고가·저가·종가에 빈값 또는 숫자가 아닌 값이 있습니다.")
    if df["date"].duplicated().any():
        raise ValueError("중복 거래일이 있습니다. 종목별 날짜를 한 행씩만 입력하세요.")
    if (df[["high", "low", "close"]] <= 0).any().any():
        raise ValueError("가격은 모두 0보다 커야 합니다.")
    if (df["high"] < df["low"]).any():
        raise ValueError("고가가 저가보다 낮은 행이 있습니다.")
    # 수정주가 반올림 오차(0.5% 이내)는 고가·저가를 넓혀 보정하고, 그보다 큰 불일치만 오류로 본다
    near = (df["close"] <= df["high"] * 1.005) & (df["close"] >= df["low"] * 0.995)
    if (~near).any():
        d0 = df.loc[~near, "date"].iloc[0]
        raise ValueError(f"종가가 해당 행의 저가~고가 범위를 0.5% 넘게 벗어났습니다(예: {pd.Timestamp(d0).date()}). 원자료를 확인하세요.")
    df["high"] = df[["high", "close"]].max(axis=1)
    df["low"] = df[["low", "close"]].min(axis=1)
    return df.sort_values("date").reset_index(drop=True)


def classify_volatility(volatility_annual: float | None, settings: RiskSettings) -> str:
    if volatility_annual is None or not np.isfinite(volatility_annual) or volatility_annual < 0:
        return "데이터 부족/확인 필요"
    if volatility_annual < settings.low_vol_max:
        return "저변동"
    if volatility_annual < settings.mid_vol_max:
        return "중변동"
    return "고변동"


def analyse_bars(symbol: str, bars: pd.DataFrame, settings: RiskSettings | None = None) -> IndicatorResult:
    """Calculate annualised realised volatility, ATR, and Chandelier-style stop."""
    cfg = settings or RiskSettings()
    cfg.validate()
    df = _normalise_bars(bars)
    if df.empty:
        return IndicatorResult(symbol=symbol, status="일봉 데이터 없음")

    close = df["close"].astype(float)
    log_returns = np.log(close / close.shift(1)).dropna()
    valid_returns = len(log_returns)
    tr_components = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - close.shift(1)).abs(),
            (df["low"] - close.shift(1)).abs(),
        ],
        axis=1,
    )
    true_range = tr_components.max(axis=1, skipna=True)
    atr_count = min(len(true_range), cfg.atr_period)
    atr_values = true_range.tail(cfg.atr_period)
    atr = float(atr_values.mean()) if len(atr_values) >= cfg.atr_period else None
    recent_high = float(df["high"].tail(cfg.atr_period).max()) if len(df) >= cfg.atr_period else None
    vol = None
    if valid_returns >= cfg.min_returns:
        vol = float(log_returns.tail(cfg.min_returns).std(ddof=1) * sqrt(cfg.annualization_days))
    bucket = classify_volatility(vol, cfg)
    multiple = cfg.atr_multiple(bucket)
    atr_stop = None
    if atr is not None and atr > 0 and recent_high is not None and multiple is not None:
        atr_stop = recent_high - multiple * atr
    enough = valid_returns >= cfg.min_returns and atr is not None and atr > 0 and atr_stop is not None
    status = "정상" if enough else "데이터 부족/ATR 확인 필요"
    return IndicatorResult(
        symbol=symbol,
        status=status,
        volatility_annual=vol,
        volatility_bucket=bucket,
        valid_returns=valid_returns,
        atr=atr,
        atr_count=atr_count,
        recent_high=recent_high,
        last_close=float(close.iloc[-1]),
        atr_multiple=multiple,
        atr_stop=atr_stop,
        as_of=df["date"].iloc[-1].strftime("%Y-%m-%d"),
    )


def choose_stop(
    mode: StopMode,
    entry_price: float,
    atr_stop: float | None = None,
    logical_stop: float | None = None,
) -> float | None:
    """Select a long-position stop. CONSERVATIVE chooses the higher/earlier stop.

    A higher stop limits planned price loss but is more likely to be hit by noise.
    """
    if entry_price <= 0:
        raise ValueError("진입가는 0보다 커야 합니다.")
    if mode == "NO_PRICE_STOP":
        return None
    if mode == "ATR":
        selected = atr_stop
    elif mode == "LOGICAL":
        selected = logical_stop
    elif mode == "CONSERVATIVE":
        candidates = [x for x in (atr_stop, logical_stop) if x is not None]
        selected = max(candidates) if candidates else None
    else:
        raise ValueError("알 수 없는 손절 모드입니다.")
    if selected is None:
        raise ValueError("선택한 손절 모드에 필요한 손절 가격이 없습니다.")
    if not np.isfinite(selected) or selected <= 0:
        raise ValueError("손절가는 0보다 큰 숫자여야 합니다.")
    if selected >= entry_price:
        raise ValueError("손절가가 진입가 이상입니다. 입력값 또는 이미 손절선을 돌파했는지 확인하세요.")
    return float(selected)


def estimate_round_trip_risk_per_share(
    entry_price: float,
    stop_price: float,
    settings: RiskSettings,
) -> float:
    """Price loss plus estimated buy/sell fees and per-side slippage."""
    if entry_price <= 0 or stop_price <= 0 or stop_price >= entry_price:
        raise ValueError("진입가와 손절가를 확인하세요. 0 < 손절가 < 진입가여야 합니다.")
    cfg = settings
    entry_cost = entry_price * (cfg.buy_fee_rate + cfg.slippage_rate)
    exit_cost = stop_price * (cfg.sell_fee_rate + cfg.slippage_rate)
    return float(entry_price - stop_price + entry_cost + exit_cost)


def calculate_position_size(
    *,
    entry_price: float,
    stop_price: float | None,
    account_equity: float,
    risk_pct: float,
    available_cash: float,
    settings: RiskSettings,
    planned_quantity: int | None = None,
) -> dict[str, Any]:
    """Risk-budget sizing capped by cash. No order is placed."""
    if entry_price <= 0 or account_equity <= 0 or available_cash < 0:
        raise ValueError("진입가·계좌자산은 양수, 사용가능 현금은 0 이상이어야 합니다.")
    if not (0 < risk_pct <= 0.1):
        raise ValueError("위험률은 0 초과 10% 이하여야 합니다.")
    if stop_price is None:
        return {"status": "가격손절 미사용: 위험기준 수량 계산 불가", "max_quantity": None}
    risk_per_share = estimate_round_trip_risk_per_share(entry_price, stop_price, settings)
    risk_budget = account_equity * risk_pct
    risk_qty = floor(risk_budget / risk_per_share)
    cash_per_share = entry_price * (1 + settings.buy_fee_rate + settings.slippage_rate)
    cash_qty = floor(available_cash / cash_per_share)
    max_qty = max(0, min(risk_qty, cash_qty))
    investment_amount = max_qty * cash_per_share
    actual_risk = max_qty * risk_per_share
    result: dict[str, Any] = {
        "status": "정상" if max_qty > 0 else "매수 가능 수량 0주: 현금 또는 위험예산 부족",
        "risk_budget": risk_budget,
        "risk_per_share": risk_per_share,
        "risk_limited_quantity": risk_qty,
        "cash_limited_quantity": cash_qty,
        "max_quantity": max_qty,
        "investment_amount_including_buy_cost": investment_amount,
        "actual_estimated_risk": actual_risk,
        "account_risk_pct_used": actual_risk / account_equity,
        "target_price_r": entry_price + (entry_price - stop_price) * settings.take_profit_r,
        "partial_take_profit_quantity": floor(max_qty * settings.partial_sell_fraction),
        "breakeven_stop_including_costs": (
            entry_price * (1 + settings.buy_fee_rate + settings.slippage_rate)
            / (1 - settings.sell_fee_rate - settings.slippage_rate)
        ),
    }
    if planned_quantity is not None:
        if planned_quantity < 0:
            raise ValueError("예정 수량은 음수일 수 없습니다.")
        result["planned_quantity"] = int(planned_quantity)
        result["planned_risk"] = int(planned_quantity) * risk_per_share
        result["planned_risk_pct"] = int(planned_quantity) * risk_per_share / account_equity
        result["planned_quantity_exceeds_limit"] = planned_quantity > max_qty
    return result


def calculate_holding_risk(
    *,
    quantity: int,
    current_price: float,
    average_cost: float,
    stop_price: float | None,
    account_equity: float,
    risk_pct: float,
    settings: RiskSettings,
) -> dict[str, Any]:
    """Estimate remaining mark-to-stop risk for an existing long holding."""
    if quantity < 0 or current_price <= 0 or average_cost <= 0 or account_equity <= 0:
        raise ValueError("수량은 0 이상, 가격과 계좌자산은 양수여야 합니다.")
    if stop_price is None:
        return {"status": "가격손절 미사용: 가격 기준 잔여위험 산출 불가"}
    if stop_price <= 0:
        raise ValueError("손절가는 0보다 커야 합니다.")
    breached = current_price <= stop_price
    # Buy-side fee is sunk for an existing position; estimate only exit cost.
    per_share = max(current_price - stop_price, 0) + stop_price * (settings.sell_fee_rate + settings.slippage_rate)
    risk_value = quantity * per_share
    risk_budget = account_equity * risk_pct
    max_qty = floor(risk_budget / per_share) if per_share > 0 else None
    status = "손절선 하향 돌파: 즉시 검토" if breached else ("위험한도 초과" if risk_value > risk_budget else "정상")
    return {
        "status": status,
        "stop_breached": breached,
        "remaining_risk_per_share": per_share,
        "remaining_risk_value": risk_value,
        "remaining_risk_pct": risk_value / account_equity,
        "risk_budget": risk_budget,
        "max_quantity_at_current_risk": max_qty,
        "excess_quantity": max(0, quantity - max_qty) if max_qty is not None else None,
    }


def trailing_stop(
    *,
    recent_high: float,
    atr: float,
    multiple: float,
    previous_trailing_stop: float | None = None,
) -> float:
    """Chandelier-style long trailing stop; it never moves down."""
    if recent_high <= 0 or atr < 0 or multiple <= 0:
        raise ValueError("고점·ATR·배수 입력을 확인하세요.")
    candidate = recent_high - atr * multiple
    if previous_trailing_stop is not None:
        candidate = max(candidate, previous_trailing_stop)
    return float(candidate)


def simulate_gap_down_loss(
    *, quantity: int, entry_price: float, stop_price: float, gap_down_pct: float,
    settings: RiskSettings,
) -> dict[str, float]:
    """Illustrate loss when execution occurs below the planned stop after a gap."""
    if quantity < 0 or entry_price <= 0 or stop_price <= 0 or not (0 <= gap_down_pct < 1):
        raise ValueError("갭하락 시뮬레이션 입력값을 확인하세요.")
    fill_price = stop_price * (1 - gap_down_pct)
    buy_cash = entry_price * quantity * (1 + settings.buy_fee_rate + settings.slippage_rate)
    sell_proceeds = fill_price * quantity * (1 - settings.sell_fee_rate - settings.slippage_rate)
    loss = buy_cash - sell_proceeds
    planned = quantity * estimate_round_trip_risk_per_share(entry_price, stop_price, settings)
    return {
        "gap_fill_price": fill_price,
        "planned_stop_loss_estimate": planned,
        "gap_scenario_loss_estimate": loss,
        "additional_loss_vs_plan": max(0.0, loss - planned),
    }


def select_holding_stop(mode: StopMode, atr_stop: float | None = None,
                        logical_stop: float | None = None) -> float | None:
    """이미 보유 중인 종목의 손절가 선택. choose_stop과 달리 '손절가 < 매입가'를 요구하지 않는다.
    수익 중인 종목은 추적 손절가가 평균매입가보다 높은 것이 정상이기 때문이다.
    손절가가 현재가 이상이면 calculate_holding_risk가 '손절선 하향 돌파'로 표시한다."""
    if mode == "NO_PRICE_STOP":
        return None
    if mode == "ATR":
        selected = atr_stop
    elif mode == "LOGICAL":
        selected = logical_stop
    elif mode == "CONSERVATIVE":
        cands = [x for x in (atr_stop, logical_stop) if x is not None]
        selected = max(cands) if cands else None
    else:
        raise ValueError("알 수 없는 손절 모드입니다.")
    if selected is None:
        raise ValueError("선택한 손절 모드에 필요한 손절 가격이 없습니다(일봉 부족 또는 무효화 가격 미입력).")
    if not np.isfinite(selected) or selected <= 0:
        raise ValueError("손절가는 0보다 큰 숫자여야 합니다.")
    return float(selected)
