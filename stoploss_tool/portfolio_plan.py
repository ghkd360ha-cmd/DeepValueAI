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
from math import exp, floor, sqrt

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


MIN_VOL_DAYS = 60          # 변동성 계산 최소 관측일(신규 상장 종목은 짧은 기간으로 계산하고 표시)
STALE_DAYS = 10            # 시세 마지막 날짜가 기준일보다 이만큼(달력일) 오래되면 "시세 오래됨"(설·추석 연휴 감안)


def clean_bars(bars: pd.DataFrame) -> pd.DataFrame:
    """원자료 정리: 날짜 정렬·중복 제거, 종가 0 이하 제거, 거래정지일(시가·고가·저가 0)은 종가로 채움.
    정리하지 않으면 정지일의 고가−저가 = 0, |고가−전일종가| = 전일종가 가 되어 ATR이 크게 부풀려진다."""
    d = bars.copy()
    d["date"] = pd.to_datetime(d["date"])
    d = d.sort_values("date").drop_duplicates("date", keep="last")
    for c in ("open", "high", "low", "close"):
        if c in d:
            d[c] = pd.to_numeric(d[c], errors="coerce")
    d = d[d["close"] > 0]
    for c in ("open", "high", "low"):
        if c in d:
            bad = ~(d[c] > 0)
            d.loc[bad, c] = d.loc[bad, "close"]
    d["high"] = d[["high", "close"]].max(axis=1)
    d["low"] = d[["low", "close"]].min(axis=1)
    return d.reset_index(drop=True)


def indicators(bars: pd.DataFrame, policy: PlanPolicy) -> dict:
    """최근 일봉으로 ATR·샹들리에 손절가·연변동성. 데이터 부족 항목은 None."""
    out: dict = {"atr": None, "stop": None, "vol": None, "vol_days": 0, "as_of": None, "last_close": None}
    if bars is None or len(bars) == 0:
        return out
    d = clean_bars(bars)
    if len(d) == 0:
        return out
    c, h, lo = (d[k].astype(float).to_numpy() for k in ("close", "high", "low"))
    out["as_of"] = d["date"].iloc[-1].date().isoformat()
    out["last_close"] = float(c[-1])
    if len(c) > policy.atr_period:
        pc = np.r_[np.nan, c[:-1]]
        tr = np.nanmax(np.vstack([h - lo, np.abs(h - pc), np.abs(lo - pc)]), axis=0)[-policy.atr_period:]
        atr = float(np.mean(tr))
        if atr > 0:
            out["atr"] = atr
            out["stop"] = float(h[-policy.atr_period:].max() - policy.atr_mult * atr)
    n_ret = len(c) - 1
    if n_ret >= MIN_VOL_DAYS:
        w = min(policy.vol_window, n_ret)
        r = np.diff(np.log(c))[-w:]
        out["vol"] = float(np.std(r, ddof=1) * sqrt(252))
        out["vol_days"] = int(w)
    return out


def downside_95(vol: float) -> float:
    """연변동성 → 1년 하위 5% 하락률(로그정규, 기대수익 0 가정)."""
    return 1 - exp(-Z95 * vol)


def _validate_holdings(h: pd.DataFrame) -> pd.DataFrame:
    need = {"symbol", "name", "qty", "price"}
    if need - set(h.columns):
        raise ValueError(f"보유종목 열 누락: {', '.join(sorted(need - set(h.columns)))}")
    h = h.copy()
    h["qty"] = pd.to_numeric(h["qty"], errors="coerce")
    h["price"] = pd.to_numeric(h["price"], errors="coerce")
    if "stop" not in h:
        h["stop"] = np.nan
    h["stop"] = pd.to_numeric(h["stop"], errors="coerce")
    h["symbol"] = h["symbol"].astype(str).str.strip()
    # 같은 종목이 여러 계좌에 있으면 합산해야 집중도를 제대로 본다(계좌별로 보면 한도를 빠져나간다)
    h["_val"] = h["qty"] * h["price"]
    agg = h.groupby("symbol", as_index=False, sort=False).agg(
        name=("name", "first"), qty=("qty", lambda x: x.sum(skipna=False)),
        _val=("_val", lambda x: x.sum(skipna=False)), price=("price", "last"),
        stop=("stop", "max"), n_accounts=("name", "size"))
    agg["price"] = np.where(agg["qty"] > 0, agg["_val"] / agg["qty"], agg["price"])
    return agg.drop(columns="_val")


COLUMNS = ["종목", "코드", "계좌 수", "보유수량", "현재가", "평가액", "비중", "연변동성", "변동성 기간(일)",
           "1년 하위5% 하락률", "손절가", "손절가 출처", "손절까지 하락률", "손절 시 손실(총자산 대비)",
           "하위5% 시나리오 손실(총자산 대비)", "한도: 손절 위험예산", "한도: 변동성 위험예산", "한도: 집중",
           "목표 수량", "구속 한도", "조정 수량", "조정 후 비중", "지표 기준일", "데이터 상태", "상태"]


def plan(holdings: pd.DataFrame, bars_by_symbol: dict[str, pd.DataFrame], cash: float,
         policy: PlanPolicy = PlanPolicy(), as_of: str | None = None) -> tuple[pd.DataFrame, dict]:
    """holdings 열: symbol, name, qty, price[, stop(직접 지정 손절가)]. 같은 symbol은 합산.
    시세(bars)가 있으면 그 마지막 종가로 평가한다. 데이터가 없거나 부족하면 '판단 불가'로 표시하고
    절대 '한도 이내'라고 하지 않는다(실패 시 안전한 쪽으로)."""
    policy.validate()
    if cash is None or not np.isfinite(cash) or cash < 0:
        raise ValueError("현금은 0 이상의 숫자여야 합니다.")
    h = _validate_holdings(holdings)
    inds = {s: indicators(bars_by_symbol.get(s), policy) for s in h["symbol"]}
    for i, s in enumerate(h["symbol"]):                     # 평가 가격 = 최신 종가(있으면)
        if inds[s]["last_close"] is not None:
            h.loc[h.index[i], "price"] = inds[s]["last_close"]
    bad_input = ~(np.isfinite(h["qty"]) & (h["qty"] >= 0) & (h["qty"] == np.floor(h["qty"]))
                  & np.isfinite(h["price"]) & (h["price"] > 0))
    h["value"] = np.where(bad_input, 0.0, h["qty"] * h["price"])
    equity = float(h["value"].sum() + cash)
    if equity <= 0:
        raise ValueError("총자산이 0 이하입니다. 수량·가격·현금을 확인하세요.")
    ref_date = pd.Timestamp(as_of) if as_of else max(
        [pd.Timestamp(v["as_of"]) for v in inds.values() if v["as_of"]], default=None)
    rows = []
    for k, r in enumerate(h.itertuples(index=False)):
        ind = inds[r.symbol]
        if bad_input.iloc[k]:
            why = ("가격 없음(시세 실패 또는 미입력)" if not np.isfinite(r.price) else
                   "입력 오류(수량은 0 이상 정수, 가격은 양수)")
            rows.append({"종목": r.name, "코드": r.symbol, "보유수량": r.qty, "현재가": r.price,
                         "상태": "판단 불가: " + why, "데이터 상태": why})
            continue
        qty, price = int(r.qty), float(r.price)
        stop = float(r.stop) if np.isfinite(r.stop) and r.stop > 0 else ind["stop"]
        stop_src = "직접 지정" if np.isfinite(r.stop) and r.stop > 0 else ("ATR" if ind["stop"] is not None else None)
        breached = stop is not None and price <= stop
        per_share_stop = (price - stop) + stop * policy.sell_cost if stop is not None and not breached else None
        vol = ind["vol"]
        dd95 = downside_95(vol) if vol else None
        q_stop = floor(policy.risk_per_stop * equity / per_share_stop) if per_share_stop else None
        q_vol = floor(policy.annual_loss_cap * equity / (price * dd95)) if dd95 else None
        q_cap = floor(policy.max_weight * equity / price)
        valid = {k_: v for k_, v in {"손절 위험예산": q_stop, "변동성 위험예산": q_vol, "집중 한도": q_cap}.items()
                 if v is not None}
        binding = min(valid, key=valid.get)
        target = valid[binding]
        stale = (ind["as_of"] is not None and ref_date is not None
                 and (ref_date - pd.Timestamp(ind["as_of"])).days > STALE_DAYS)
        if ind["as_of"] is None:
            data_state = "시세 없음(종목코드 확인)"
        elif stale:
            data_state = f"시세 오래됨({ind['as_of']})"
        elif vol is None:
            data_state = "시세 부족(60거래일 미만)"
        elif ind["vol_days"] < policy.vol_window:
            data_state = f"정상(변동성 {ind['vol_days']}일 기준)"
        else:
            data_state = "정상"
        complete = data_state.startswith("정상") and stop is not None
        if stale:                     # 오래된 시세로는 이탈·축소 판단 모두 믿을 수 없다
            status = "판단 불가: " + data_state + (" (오래된 시세 기준 손절선 아래)" if breached else "")
        elif breached:
            status = "손절선 이탈(가설 점검)"
        elif target < qty:
            status = "축소 필요" + ("" if complete else " — 일부 한도만 계산됨")
        elif not complete:
            status = "판단 불가: " + data_state if not data_state.startswith("정상") else "판단 불가: 손절가 없음"
        else:
            status = "한도 이내"
        rows.append({
            "종목": r.name, "코드": r.symbol, "계좌 수": int(r.n_accounts), "보유수량": qty, "현재가": price,
            "평가액": qty * price, "비중": qty * price / equity,
            "연변동성": vol, "변동성 기간(일)": ind["vol_days"] or None, "1년 하위5% 하락률": dd95,
            "손절가": stop, "손절가 출처": stop_src,
            "손절까지 하락률": (price - stop) / price if stop is not None and not breached else None,
            "손절 시 손실(총자산 대비)": qty * per_share_stop / equity if per_share_stop else None,
            "하위5% 시나리오 손실(총자산 대비)": qty * price * dd95 / equity if dd95 else None,
            "한도: 손절 위험예산": q_stop, "한도: 변동성 위험예산": q_vol, "한도: 집중": q_cap,
            "목표 수량": target, "구속 한도": binding,
            "조정 수량": min(0, target - qty),            # 이 도구는 매수를 권하지 않는다
            "조정 후 비중": min(target, qty) * price / equity,
            "지표 기준일": ind["as_of"], "데이터 상태": data_state, "상태": status,
        })
    t = pd.DataFrame(rows).reindex(columns=COLUMNS)
    covered = t["손절 시 손실(총자산 대비)"].notna() if "손절 시 손실(총자산 대비)" in t else pd.Series(False, index=t.index)
    vcov = t["하위5% 시나리오 손실(총자산 대비)"].notna() if "하위5% 시나리오 손실(총자산 대비)" in t else covered
    w = t.get("비중", pd.Series(0.0, index=t.index)).fillna(0)
    summary = {
        "총자산": equity, "현금": cash, "현금 비중": cash / equity,
        "최대 비중": float(w.max()) if len(w) else 0.0,
        "손절 시 합산 손실": float(t.get("손절 시 손실(총자산 대비)", pd.Series(dtype=float)).fillna(0).sum()),
        "손절 손실 산출 종목 비중": float(w[covered].sum()),
        "하위5% 시나리오 합산 손실(상관 1 가정, 최악)": float(t.get("하위5% 시나리오 손실(총자산 대비)", pd.Series(dtype=float)).fillna(0).sum()),
        "하위5% 산출 종목 비중": float(w[vcov].sum()),
        "축소 필요 종목 수": int((t.get("조정 수량", pd.Series(dtype=float)) < 0).sum()),
        "판단 불가 종목 수": int(t["상태"].astype(str).str.startswith("판단 불가").sum()),
        "기준일": ref_date.date().isoformat() if ref_date is not None else None,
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
