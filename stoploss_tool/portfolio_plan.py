"""포트폴리오 위험 점검과 비중 조정 계획 (순수 계산, 화면·DB와 무관).

세 가지 독립 한도 중 가장 작은 수량을 '목표 수량'으로 본다.
1. 손절 기준 위험예산: (현재가 − 손절가) × 수량 ≤ 총자산 × 종목당 위험률
   - 손절가를 실제로 지킬 때만 의미가 있다. 검증 결과 가격 손절의 초과 성과는 입증되지 않았으므로
     이 한도는 '손실 허용 한계를 정하는 장치'로 쓴다.
2. 변동성 기준 위험예산(손절 없이 보유할 때): 1년 하위 5% 시나리오 손실 ≤ 총자산 × 연간 종목 손실 한도
   - 1년 하위 5% 하락률 ≈ 1 − exp(−1.645 × 연변동성). 정규분포 가정이라 실제 꼬리(갭·상장폐지)는 더 두껍다.
3. 집중 한도: 종목 평가액 ≤ 총자산 × 최대 비중
모든 결과는 주문 전 검토용 수치이며, 매매를 권유하지 않는다.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import exp, floor, log, sqrt

import numpy as np
import pandas as pd

Z95 = 1.645


@dataclass(frozen=True)
class PlanPolicy:
    risk_per_stop: float = 0.01        # 손절 시 종목당 최대 손실(총자산 대비)
    annual_loss_cap: float = 0.03      # 손절 없이 보유할 때 1년 하위5% 시나리오 손실 한도(총자산 대비)
    max_weight: float = 0.20           # 종목당 최대 비중
    atr_period: int = 22
    atr_mult: float = 3.0
    vol_window: int = 250            # 1년 실현변동성(60일은 너무 출렁임)
    sell_cost: float = 0.0025          # 매도 수수료+세금+슬리피지 합(편도)

    def validate(self) -> None:
        if not (0 < self.risk_per_stop <= 0.1 and 0 < self.annual_loss_cap <= 0.5 and 0 < self.max_weight <= 1):
            raise ValueError("정책 값 범위를 확인하세요(위험률 0~10%, 연 손실 한도 0~50%, 최대 비중 0~100%).")


def indicators(bars: pd.DataFrame, policy: PlanPolicy) -> dict[str, float | None]:
    """최근 일봉으로 ATR·샹들리에 손절가·연변동성. 데이터 부족 시 None."""
    d = bars.sort_values("date")
    c, h, lo = (d[k].astype(float).to_numpy() for k in ("close", "high", "low"))
    out: dict[str, float | None] = {"atr": None, "stop": None, "vol": None, "as_of": None}
    if len(c) == 0:
        return out
    out["as_of"] = pd.Timestamp(d["date"].iloc[-1]).date().isoformat()
    if len(c) > policy.atr_period:
        pc = np.r_[np.nan, c[:-1]]
        tr = np.nanmax(np.vstack([h - lo, np.abs(h - pc), np.abs(lo - pc)]), axis=0)[-policy.atr_period:]
        atr = float(np.mean(tr))
        if atr > 0:
            out["atr"] = atr
            out["stop"] = float(h[-policy.atr_period:].max() - policy.atr_mult * atr)
    if len(c) > policy.vol_window:
        r = np.diff(np.log(c))[-policy.vol_window:]
        out["vol"] = float(np.std(r, ddof=1) * sqrt(252))
    return out


def downside_95(vol: float) -> float:
    """연변동성 → 1년 하위 5% 하락률(로그정규, 기대수익 0 가정)."""
    return 1 - exp(-Z95 * vol)


def plan(holdings: pd.DataFrame, bars_by_symbol: dict[str, pd.DataFrame], cash: float,
         policy: PlanPolicy = PlanPolicy()) -> tuple[pd.DataFrame, dict[str, float]]:
    """holdings 열: symbol, name, qty, price[, avg_cost, stop(직접 지정 손절가)].
    반환: 종목별 표, 포트폴리오 요약."""
    policy.validate()
    h = holdings.copy()
    h["value"] = h["qty"] * h["price"]
    equity = float(h["value"].sum() + cash)
    if equity <= 0:
        raise ValueError("총자산이 0 이하입니다.")
    rows = []
    for r in h.itertuples(index=False):
        ind = indicators(bars_by_symbol[r.symbol], policy) if r.symbol in bars_by_symbol else \
            {"atr": None, "stop": None, "vol": None, "as_of": None}
        manual = getattr(r, "stop", None)
        stop = float(manual) if manual is not None and not pd.isna(manual) and manual > 0 else ind["stop"]
        per_share_stop = (r.price - stop) + stop * policy.sell_cost if stop is not None and stop < r.price else None
        vol = ind["vol"]
        dd95 = downside_95(vol) if vol else None
        q_stop = floor(policy.risk_per_stop * equity / per_share_stop) if per_share_stop else None
        q_vol = floor(policy.annual_loss_cap * equity / (r.price * dd95)) if dd95 else None
        q_cap = floor(policy.max_weight * equity / r.price)
        cands = {"손절 위험예산": q_stop, "변동성 위험예산": q_vol, "집중 한도": q_cap}
        valid = {k: v for k, v in cands.items() if v is not None}
        binding = min(valid, key=valid.get)
        target = valid[binding]
        rows.append({
            "종목": r.name, "보유수량": int(r.qty), "현재가": r.price, "평가액": r.value,
            "비중": r.value / equity,
            "연변동성": vol, "1년 하위5% 하락률": dd95,
            "손절가": stop, "손절까지 하락률": (r.price - stop) / r.price if stop and stop < r.price else None,
            "손절 시 손실(총자산 대비)": r.qty * per_share_stop / equity if per_share_stop else None,
            "하위5% 시나리오 손실(총자산 대비)": r.value * dd95 / equity if dd95 else None,
            "한도: 손절 위험예산": q_stop, "한도: 변동성 위험예산": q_vol, "한도: 집중": q_cap,
            "목표 수량": target, "구속 한도": binding,
            "조정 수량": min(0, target - int(r.qty)),          # 이 도구는 매수를 권하지 않는다
            "추가 여유 수량": max(0, target - int(r.qty)),
            "조정 후 비중": min(target, int(r.qty)) * r.price / equity,
            "지표 기준일": ind["as_of"],
            "상태": ("손절선 이탈" if stop is not None and r.price <= stop else
                   "축소 필요" if target < r.qty else "한도 이내"),
        })
    t = pd.DataFrame(rows)
    summary = {
        "총자산": equity, "현금": cash, "현금 비중": cash / equity,
        "최대 비중": float(t["비중"].max()),
        "손절 시 합산 손실": float(t["손절 시 손실(총자산 대비)"].fillna(0).sum()),
        "하위5% 시나리오 합산 손실(상관 1 가정, 최악)": float(t["하위5% 시나리오 손실(총자산 대비)"].fillna(0).sum()),
        "축소 필요 종목 수": int((t["조정 수량"] < 0).sum()),
    }
    return t, summary


def trim_schedule(qty_now: int, qty_target: int, steps: int = 3) -> list[int]:
    """한 번에 다 팔지 않고 나눠 줄이는 수량 계획(시장 충격·후회 회피). 합계 = 줄일 수량."""
    cut = max(0, qty_now - qty_target)
    if cut == 0 or steps <= 1:
        return [cut]
    base = cut // steps
    sched = [base] * steps
    for i in range(cut - base * steps):
        sched[i] += 1
    return sched
