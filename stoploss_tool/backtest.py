"""손절·익절 규칙의 '과학적 검증' 엔진.

핵심 질문: "이 손절·익절 규칙이 *내 종목에서* 매수 후 보유(Buy & Hold)보다 낫다는 것을
우연이 아니라고 말할 수 있는가?"

검증 절차 (사전에 고정된 규칙 → 표본 외 검증 → 통계 검정 → 다중검정 보정 → 귀무모형 비교)
1. 사전 등록: 문헌에서 온 규칙과 파라미터 후보를 데이터를 보기 전에 고정한다(RULE_GRID).
2. 워크포워드: 과거 구간에서만 파라미터를 고르고, 바로 다음 구간(표본 외)에 적용한 수익만 평가한다.
3. 쌍대 정상 블록 부트스트랩(Politis-Romano 1994): 전략과 B&H의 일간 수익을 같은 날짜 블록으로
   재표집해 ΔSharpe·ΔMDD·ΔCVaR·ΔCAGR의 신뢰구간과 p값을 낸다(자기상관 보존).
4. 디플레이티드 샤프(Bailey & López de Prado 2014): 시험한 규칙 수만큼 '운 좋은 최고값'을 할인한다.
5. 귀무모형(Kaminski & Lo 2014): 일봉 순서를 무작위로 섞어 추세·국면 구조를 없앤 가상 경로에서도
   같은 개선이 나오는지 본다. 섞은 경로에서도 나오는 개선은 '추세를 잡아서'가 아니다.

체결 가정(룩어헤드 방지): 신호는 t일 종가로 판정, 체결은 t+1일 시가(없으면 t+1일 종가).
갭하락은 다음 날 시가 체결로 자연스럽게 반영된다. 롱·현금주식·단일 종목 기준.
이 모듈은 DB·화면 라이브러리에 의존하지 않는다.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from math import erf, exp, log, sqrt
from typing import Any, Iterable

import numpy as np
import pandas as pd

TRADING_DAYS = 252


# ---------------------------------------------------------------------------
# 통계 보조 함수 (scipy 없이)
# ---------------------------------------------------------------------------
def norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + erf(x / sqrt(2.0)))


def norm_ppf(p: float) -> float:
    """표준정규 역누적분포 (Acklam 근사, 상대오차 ~1e-9)."""
    if not 0.0 < p < 1.0:
        raise ValueError("p는 0과 1 사이여야 합니다.")
    a = [-3.969683028665376e01, 2.209460984245205e02, -2.759285104469687e02,
         1.383577518672690e02, -3.066479806614716e01, 2.506628277459239e00]
    b = [-5.447609879822406e01, 1.615858368580409e02, -1.556989798598866e02,
         6.680131188771972e01, -1.328068155288572e01]
    c = [-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e00,
         -2.549732539343734e00, 4.374664141464968e00, 2.938163982698783e00]
    d = [7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e00, 3.754408661907416e00]
    lo, hi = 0.02425, 1 - 0.02425
    if p < lo:
        q = sqrt(-2 * log(p))
        return (((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1)
    if p > hi:
        q = sqrt(-2 * log(1 - p))
        return -(((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1)
    q = p - 0.5
    r = q * q
    return (((((a[0]*r+a[1])*r+a[2])*r+a[3])*r+a[4])*r+a[5])*q / (((((b[0]*r+b[1])*r+b[2])*r+b[3])*r+b[4])*r+1)


# ---------------------------------------------------------------------------
# 입력·설정
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class CostModel:
    """한국 주식 기본값. 세율·수수료는 시점·시장·증권사별로 다르므로 반드시 확인 후 수정."""
    commission: float = 0.00015      # 편도 위탁수수료
    sell_tax: float = 0.0020         # 매도 시 거래세+농특세 (2026년 코스피 가정치, 확인 필요)
    slippage: float = 0.0010         # 편도 슬리피지(호가·충격비용 추정)
    cash_rate: float = 0.025         # 현금 보유 시 연 수익률(CMA·MMF 가정치)

    @property
    def buy_cost(self) -> float:
        return self.commission + self.slippage

    @property
    def sell_cost(self) -> float:
        return self.commission + self.slippage + self.sell_tax


@dataclass(frozen=True)
class Rule:
    """청산·재진입 규칙 한 개. kind:
    BH          매수 후 보유(기준선)
    FIXED       매수가 대비 -pct 종가 이탈 시 청산
    TRAIL       보유 중 최고 종가 대비 -pct 종가 이탈 시 청산
    CHANDELIER  최근 n일 최고가 − k×ATR(n) 종가 이탈 시 청산(손절선은 올리기만)
    SMA         종가가 n일 이동평균 아래면 청산, 위로 회복하면 재진입(Faber 2007 일봉판)
    MKT         시장지수(bars의 mkt 열)가 n일 이동평균 아래면 청산, 위면 보유(시계열 추세 필터)
    VOLTARGET   비중 = min(1, tv ÷ 최근 n일 실현변동성). 변동성이 커지면 덜 보유(Moreira-Muir 2017).
                목표와 현재 비중 차이가 10%p를 넘을 때만 재조정
    tp_r/tp_frac  +tp_r R에서 보유분의 tp_frac 매도(1.0=전량 목표가 익절), 이후 손절선을 본전으로
    reentry     청산 후 재진입: "breakout"=직전 re_n일 최고 종가 돌파, "sma"=종가가 re_n일 이평 위,
                "none"=재진입 안 함(가설 훼손 시 영구 매도의 근사)
    """
    kind: str = "BH"
    pct: float = 0.0
    k: float = 0.0
    n: int = 22
    tp_r: float | None = None
    tp_frac: float = 1 / 3
    reentry: str = "breakout"
    re_n: int = 20
    tv: float = 0.0

    @property
    def label(self) -> str:
        base = {
            "BH": "매수 후 보유",
            "FIXED": f"고정 손절 -{self.pct:.0%}",
            "TRAIL": f"추적 손절 -{self.pct:.0%}",
            "CHANDELIER": f"샹들리에 {self.n}일 {self.k:g}ATR",
            "SMA": f"{self.n}일 이평선 이탈",
            "MKT": f"시장지수 {self.n}일 이평 필터",
            "VOLTARGET": f"변동성 목표 {self.tv:.0%}({self.n}일)",
        }[self.kind]
        if self.tp_r is not None:
            base += f" + {self.tp_r:g}R {'전량' if self.tp_frac >= 1 else f'{self.tp_frac:.0%}'} 익절"
        if self.kind in ("FIXED", "TRAIL", "CHANDELIER"):
            if self.reentry == "none":
                base += " (재진입 없음)"
            elif self.reentry == "sma":
                base += f" (재진입: {self.re_n}일선 위)"
        return base

    @property
    def lookback(self) -> int:
        need = {"BH": 1, "FIXED": 1, "TRAIL": 1, "CHANDELIER": self.n + 1, "SMA": self.n,
                "MKT": self.n, "VOLTARGET": self.n + 1}[self.kind]
        return max(need, self.re_n + 1) if self.kind in ("FIXED", "TRAIL", "CHANDELIER") else need


def prepare_bars(bars: pd.DataFrame) -> pd.DataFrame:
    """date, high, low, close 필수, open 선택. 수정주가(분할·배당 조정) 일관성은 사용자가 확인."""
    cols = {c.lower(): c for c in bars.columns}
    need = ["date", "high", "low", "close"]
    miss = [c for c in need if c not in cols]
    if miss:
        raise ValueError(f"필수 열 누락: {', '.join(miss)}")
    use = need + [c for c in ("open", "mkt", "volume") if c in cols]
    df = bars[[cols[c] for c in use]].copy()
    df.columns = use
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    for c in use[1:]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna().sort_values("date")
    # 거래정지일: 시가·고가·저가가 0이고 종가만 있는 행 → 가격은 종가로 채우고 halted 표시(그날 체결 불가)
    ohl = [c for c in ("open", "high", "low") if c in df]
    halted = (df[ohl] <= 0).any(axis=1) & (df["close"] > 0)
    if "volume" in df:
        halted |= df["volume"] <= 0
    for c_ in ohl:
        df.loc[halted, c_] = df.loc[halted, "close"]
    if halted.any():
        df["halted"] = halted
    if df["date"].duplicated().any():
        raise ValueError("중복 거래일이 있습니다.")
    px = df[[c for c in use[1:] if c not in ("mkt", "volume")]]
    if (px <= 0).any().any() or (df["high"] < df["low"]).any():
        raise ValueError("가격이 0 이하이거나 고가<저가인 행이 있습니다.")
    if "open" in df:
        df["open"] = df["open"].clip(lower=df["low"], upper=df["high"])
    return df.reset_index(drop=True)


# ---------------------------------------------------------------------------
# 시뮬레이터
# ---------------------------------------------------------------------------
@dataclass
class SimResult:
    rule: Rule
    dates: pd.DatetimeIndex
    returns: np.ndarray            # 일간 포트폴리오 수익률
    exposure: np.ndarray           # 종가 시점 주식 비중
    trades: list[dict[str, Any]] = field(default_factory=list)
    state: dict[str, Any] = field(default_factory=dict)   # 마지막 종가 기준 상태(실전 신호용)


def _indicators(df: pd.DataFrame, n: int, kind: str = "", re_n: int = 20) -> dict[str, np.ndarray]:
    c = df["close"].to_numpy(float)
    if kind == "MKT":
        if "mkt" not in df:
            raise ValueError("시장지수 필터에는 mkt(지수 종가) 열이 필요합니다.")
        sig = df["mkt"].to_numpy(float)
    else:
        sig = c
    h = df["high"].to_numpy(float)
    lo = df["low"].to_numpy(float)
    pc = np.r_[np.nan, c[:-1]]
    tr = np.nanmax(np.vstack([h - lo, np.abs(h - pc), np.abs(lo - pc)]), axis=0)
    s = pd.Series
    return {
        "atr": s(tr).rolling(n).mean().to_numpy(),
        "hh": s(h).rolling(n).max().to_numpy(),
        "sma": s(sig).rolling(n).mean().to_numpy(),
        "sig": sig,
        "re_sma": s(c).rolling(re_n).mean().to_numpy(),
        "vol": s(np.log(c / pc)).rolling(n).std().to_numpy() * sqrt(TRADING_DAYS),
    }


def simulate(bars: pd.DataFrame, rule: Rule, cost: CostModel = CostModel(), start: int | None = None,
             min_days: int = 30) -> SimResult:
    """일 단위 이벤트 시뮬레이션. bars는 prepare_bars를 거친 DataFrame."""
    df = bars
    c = df["close"].to_numpy(float)
    o = df["open"].to_numpy(float) if "open" in df else c   # 시가가 없으면 다음날 종가 체결
    hi_ = df["high"].to_numpy(float)
    lo_ = df["low"].to_numpy(float)
    halt_ = df["halted"].to_numpy(bool) if "halted" in df else np.zeros(len(c), bool)
    T = len(c)
    start = rule.lookback if start is None else start
    if T - start < min_days:
        raise ValueError(f"시뮬레이션 구간이 너무 짧습니다({min_days}거래일 미만).")
    ind = _indicators(df, rule.n, rule.kind, rule.re_n)
    band = 0.10
    prev_c = pd.Series(c).shift(1).rolling(rule.re_n).max().to_numpy()   # 직전 re_n일 최고 종가
    cash_d = (1 + cost.cash_rate) ** (1 / TRADING_DAYS) - 1

    cash, shares = 1.0, 0.0
    pending: tuple[str, float] | None = ("BUY", 1.0)    # 시작일 다음 체결로 매수
    entry = stop = risk0 = peak = 0.0
    tp_done = False
    rets = np.zeros(T)
    expo = np.zeros(T)
    trades: list[dict[str, Any]] = []
    cur_trade: dict[str, Any] | None = None
    v_prev = 1.0

    for t in range(start, T):
        if t > start:                 # 시작일에는 이자를 붙이지 않는다(매수 전 하루치 이자가 붙던 결함 수정)
            cash *= 1 + cash_d
        # 1) 전일 종가 신호의 체결
        if pending is not None and t > start:
            side, q = pending
            # 하한가 잠김(고가=저가, 전일 대비 -29% 이하) 또는 거래정지: 체결되지 않고 다음 날로 넘어간다
            if halt_[t] or (side in ("SELL", "TARGET") and hi_[t] == lo_[t] and c[t] <= c[t - 1] * 0.71):
                v = cash + shares * c[t]
                rets[t] = v / v_prev - 1
                v_prev = v
                expo[t] = shares * c[t] / v if v > 0 else 0.0
                continue
            px = o[t]
            if side == "BUY" and cash > 0:
                shares = cash / (px * (1 + cost.buy_cost))
                cash = 0.0
                entry, peak, tp_done = px, c[t], False
                stop, risk0 = _initial_stop(rule, t, c, ind, entry)
                cur_trade = {"entry_date": df["date"].iat[t], "entry": px, "risk0": risk0, "proceeds": 0.0,
                             "cost": shares * px * (1 + cost.buy_cost), "partial": False}
            elif side == "TARGET":
                v_now = cash + shares * px
                gap = q * v_now - shares * px
                if gap > 0:
                    buy = min(gap, cash)
                    shares += buy / (px * (1 + cost.buy_cost))
                    cash -= buy
                elif gap < 0:
                    sell = min(-gap / px, shares)
                    shares -= sell
                    cash += sell * px * (1 - cost.sell_cost)
            elif side == "SELL" and shares > 0:
                sell = shares * q
                cash += sell * px * (1 - cost.sell_cost)
                shares -= sell
                if cur_trade is not None:
                    cur_trade["proceeds"] += sell * px * (1 - cost.sell_cost)
                    cur_trade["partial"] |= q < 1
                if shares <= 1e-12:
                    shares = 0.0
                    if cur_trade is not None:
                        cur_trade.update(exit_date=df["date"].iat[t], exit=px,
                                         ret=cur_trade["proceeds"] / cur_trade["cost"] - 1,
                                         r_multiple=((px - cur_trade["entry"]) / cur_trade["risk0"])
                                         if cur_trade["risk0"] > 0 else None)
                        trades.append(cur_trade)
                        cur_trade = None
            pending = None
        elif pending is not None and t == start:
            # 시작일: 종가에 B&H와 동일 조건으로 매수(모든 규칙 공통 출발점)
            w0 = 1.0
            if rule.kind == "VOLTARGET" and not np.isnan(ind["vol"][t]) and ind["vol"][t] > 0:
                w0 = min(1.0, rule.tv / ind["vol"][t])
            if rule.kind in ("SMA", "MKT") and not np.isnan(ind["sma"][t]) and ind["sig"][t] < ind["sma"][t]:
                w0 = 0.0                       # 추세 필터는 첫날부터 규칙대로
            shares = cash * w0 / (c[t] * (1 + cost.buy_cost))
            cash = cash * (1 - w0)
            entry, peak, tp_done = c[t], c[t], False
            stop, risk0 = _initial_stop(rule, t, c, ind, entry)
            cur_trade = {"entry_date": df["date"].iat[t], "entry": c[t], "risk0": risk0, "proceeds": 0.0,
                         "cost": shares * c[t] * (1 + cost.buy_cost), "partial": False}
            pending = None

        v = cash + shares * c[t]
        rets[t] = v / v_prev - 1 if t > start else v - 1   # 시작일 매수비용 반영
        v_prev = v
        expo[t] = shares * c[t] / v if v > 0 else 0.0

        # 2) 종가 기준 신호 판정 → 다음 체결일에 실행
        if rule.kind == "BH":
            continue
        if rule.kind == "VOLTARGET":
            vt = ind["vol"][t]
            w = min(1.0, rule.tv / vt) if vt and not np.isnan(vt) and vt > 0 else 1.0
            if abs(w - expo[t]) > band:
                pending = ("TARGET", w)
            continue
        if shares > 0:
            peak = max(peak, c[t])
            stop = _update_stop(rule, t, c, ind, entry, peak, stop)
            if tp_done:
                stop = max(stop, entry * (1 + cost.buy_cost) / (1 - cost.sell_cost))   # 본전 손절
            if rule.kind in ("SMA", "MKT"):
                hit = not np.isnan(ind["sma"][t]) and ind["sig"][t] < ind["sma"][t]
                if tp_done:
                    hit = hit or c[t] <= stop
            else:
                hit = c[t] <= stop
            if hit:
                pending = ("SELL", 1.0)
            elif rule.tp_r is not None and not tp_done and risk0 > 0 and c[t] >= entry + rule.tp_r * risk0:
                pending = ("SELL", min(1.0, rule.tp_frac))
                tp_done = True
        else:
            if rule.kind in ("SMA", "MKT"):
                if not np.isnan(ind["sma"][t]) and ind["sig"][t] > ind["sma"][t]:
                    pending = ("BUY", 1.0)
            elif rule.reentry == "breakout" and not np.isnan(prev_c[t]) and c[t] > prev_c[t]:
                pending = ("BUY", 1.0)
            elif rule.reentry == "sma" and not np.isnan(ind["re_sma"][t]) and c[t] > ind["re_sma"][t]:
                pending = ("BUY", 1.0)

    s = slice(start, T)
    state = {"date": df["date"].iat[T - 1], "close": c[T - 1], "exposure": expo[T - 1],
             "stop": stop if shares > 0 and stop > 0 else None, "entry": entry if shares > 0 else None,
             "next_action": pending, "take_profit_done": tp_done,
             "take_profit_price": (entry + rule.tp_r * risk0) if (shares > 0 and rule.tp_r and risk0 > 0 and not tp_done) else None}
    return SimResult(rule, pd.DatetimeIndex(df["date"].iloc[s]), rets[s], expo[s], trades, state)


def _initial_stop(rule: Rule, t: int, c, ind, entry: float) -> tuple[float, float]:
    if rule.kind == "FIXED" or rule.kind == "TRAIL":
        st_ = entry * (1 - rule.pct)
    elif rule.kind == "CHANDELIER":
        a, hh = ind["atr"][t], ind["hh"][t]
        st_ = hh - rule.k * a if not (np.isnan(a) or np.isnan(hh)) else entry * 0.8
        st_ = min(st_, entry * 0.999)
    elif rule.kind == "SMA":
        sma = ind["sma"][t]
        st_ = sma if not np.isnan(sma) and sma < entry else 0.0
    else:
        st_ = 0.0
    return st_, max(entry - st_, 0.0) if st_ > 0 else 0.0


def _update_stop(rule: Rule, t: int, c, ind, entry: float, peak: float, stop: float) -> float:
    if rule.kind == "TRAIL":
        return max(stop, peak * (1 - rule.pct))
    if rule.kind == "CHANDELIER":
        a, hh = ind["atr"][t], ind["hh"][t]
        if not (np.isnan(a) or np.isnan(hh)):
            return max(stop, hh - rule.k * a)
    return stop


# ---------------------------------------------------------------------------
# 성과 지표
# ---------------------------------------------------------------------------
def max_drawdown(r: np.ndarray) -> float:
    eq = np.cumprod(1 + r)
    peak = np.maximum.accumulate(np.r_[1.0, eq])[1:]
    return float((eq / peak - 1).min())


def metrics(r: np.ndarray, rf: float = 0.0) -> dict[str, float]:
    r = np.asarray(r, float)
    n = len(r)
    years = n / TRADING_DAYS
    growth = float(np.prod(1 + r))
    ex = r - ((1 + rf) ** (1 / TRADING_DAYS) - 1)
    sd = r.std(ddof=1)
    q = np.quantile(r, 0.05)
    tail = r[r <= q]
    return {
        "CAGR": growth ** (1 / years) - 1 if years > 0 and growth > 0 else -1.0,
        "변동성": sd * sqrt(TRADING_DAYS),
        "Sharpe": ex.mean() / sd * sqrt(TRADING_DAYS) if sd > 0 else 0.0,
        "MDD": max_drawdown(r),
        "CVaR5(일)": float(tail.mean()) if len(tail) else 0.0,
    }


# ---------------------------------------------------------------------------
# 통계 검정
# ---------------------------------------------------------------------------
def stationary_bootstrap_indices(n: int, mean_block: float, rng: np.random.Generator) -> np.ndarray:
    p = 1.0 / mean_block
    idx = np.empty(n, dtype=np.int64)
    idx[0] = rng.integers(n)
    jumps = rng.random(n) < p
    starts = rng.integers(n, size=n)
    for i in range(1, n):
        idx[i] = starts[i] if jumps[i] else (idx[i - 1] + 1) % n
    return idx


def paired_bootstrap(strat: np.ndarray, base: np.ndarray, rf: float, reps: int = 1000,
                     mean_block: float = 20.0, seed: int = 0) -> dict[str, dict[str, float]]:
    """전략−기준선 지표 차이의 부트스트랩 분포. p_better = 개선이 아닐 확률(단측)."""
    rng = np.random.default_rng(seed)
    real_s, real_b = metrics(strat, rf), metrics(base, rf)
    keys = ["CAGR", "Sharpe", "MDD", "CVaR5(일)"]
    draws = {k: np.empty(reps) for k in keys}
    for i in range(reps):
        ix = stationary_bootstrap_indices(len(strat), mean_block, rng)
        ms, mb = metrics(strat[ix], rf), metrics(base[ix], rf)
        for k in keys:
            draws[k][i] = ms[k] - mb[k]
    out = {}
    for k in keys:
        d = draws[k]
        out[k] = {"delta": real_s[k] - real_b[k], "lo95": float(np.quantile(d, 0.025)),
                  "hi95": float(np.quantile(d, 0.975)),
                  "p_not_better": float((d <= 0).mean()),    # 모든 지표가 '클수록 좋음'(MDD·CVaR는 음수)
                  "p_not_worse": float((d >= 0).mean())}
    return out


def deflated_sharpe(sr_daily: float, n_obs: int, n_trials: int, var_trials_sr: float,
                    skew: float, kurt: float) -> float:
    """Bailey & López de Prado(2014). 입력 SR은 비연환산(일) 기준. 반환값=진짜 SR>0일 확률."""
    if n_trials < 1 or n_obs < 3:
        return float("nan")
    g = 0.5772156649
    if n_trials > 1 and var_trials_sr > 0:
        sr0 = sqrt(var_trials_sr) * ((1 - g) * norm_ppf(1 - 1 / n_trials) + g * norm_ppf(1 - 1 / (n_trials * exp(1))))
    else:
        sr0 = 0.0
    den = 1 - skew * sr_daily + (kurt - 1) / 4 * sr_daily ** 2
    if den <= 0:
        return float("nan")
    return norm_cdf((sr_daily - sr0) * sqrt(n_obs - 1) / sqrt(den))


def _sr_stats(x: np.ndarray) -> tuple[float, float, float]:
    sd = x.std(ddof=1)
    if sd == 0:
        return 0.0, 0.0, 3.0
    z = (x - x.mean()) / sd
    return x.mean() / sd, float((z ** 3).mean()), float((z ** 4).mean())


def shuffle_bars(bars: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """일봉을 하루 단위로 섞어 추세·자기상관을 제거한 가상 경로(일중 모양은 유지)."""
    c = bars["close"].to_numpy(float)
    r = np.log(c[1:] / c[:-1])
    hi = np.log(bars["high"].to_numpy(float)[1:] / c[1:])
    lo = np.log(bars["low"].to_numpy(float)[1:] / c[1:])
    has_o = "open" in bars
    op = np.log(bars["open"].to_numpy(float)[1:] / c[:-1]) if has_o else None
    p = rng.permutation(len(r))
    nc = c[0] * np.exp(np.r_[0.0, np.cumsum(r[p])])
    out = {"date": bars["date"].to_numpy(),
           "close": nc,
           "high": np.r_[bars["high"].iat[0], nc[1:] * np.exp(hi[p])],
           "low": np.r_[bars["low"].iat[0], nc[1:] * np.exp(lo[p])]}
    if has_o:
        out["open"] = np.r_[bars["open"].iat[0], nc[:-1] * np.exp(op[p])]
        out["open"] = np.clip(out["open"], out["low"], out["high"])
    return pd.DataFrame(out)


# ---------------------------------------------------------------------------
# 사전 등록된 규칙 후보 (데이터를 보기 전에 고정. 바꾸면 n_trials가 늘어난다)
# ---------------------------------------------------------------------------
RULE_GRID: dict[str, list[Rule]] = {
    "고정 손절": [Rule("FIXED", pct=p) for p in (0.08, 0.10, 0.15, 0.20, 0.25)],
    "추적 손절": [Rule("TRAIL", pct=p) for p in (0.10, 0.15, 0.20, 0.25, 0.30)],
    "샹들리에 ATR": [Rule("CHANDELIER", k=k, n=22) for k in (2.0, 2.5, 3.0, 3.5, 4.0, 5.0)],
    "이평선 이탈": [Rule("SMA", n=n) for n in (50, 100, 150, 200)],
    "샹들리에+2R 부분익절": [Rule("CHANDELIER", k=k, n=22, tp_r=2.0, tp_frac=1 / 3) for k in (2.5, 3.0, 3.5, 4.0)],
    "고정 손절+2R 전량익절": [Rule("FIXED", pct=p, tp_r=2.0, tp_frac=1.0) for p in (0.10, 0.15, 0.20)],
}
# 2차 등록(2026-11-30, 1차 실데이터 결과를 본 뒤 추가 → 같은 데이터에서의 결과는 탐색적,
# 판정은 별도 홀드아웃 종목군에서 내린다. 시험 수는 DSR·본페로니에 모두 합산된다)
RULE_GRID_V2: dict[str, list[Rule]] = {
    "추적 손절+추세 재진입": [Rule("TRAIL", pct=p, reentry="sma", re_n=200) for p in (0.15, 0.20, 0.25, 0.30)],
    "재앙 손절(재진입 없음)": [Rule("TRAIL", pct=p, reentry="none") for p in (0.30, 0.40, 0.50)],
    "변동성 목표 비중": [Rule("VOLTARGET", tv=v, n=60) for v in (0.20, 0.25, 0.30, 0.40)],
    "시장 추세 필터": [Rule("MKT", n=n) for n in (100, 150, 200)],
}
FULL_GRID: dict[str, list[Rule]] = {**RULE_GRID, **RULE_GRID_V2}
BASELINE = Rule("BH")


def usable_grid(df: pd.DataFrame, grid: dict[str, list[Rule]]) -> dict[str, list[Rule]]:
    """mkt 열이 없으면 시장 필터 규칙군을 뺀다."""
    return {k: v for k, v in grid.items() if "mkt" in df or all(r.kind != "MKT" for r in v)}


def attach_market(bars: pd.DataFrame, index_bars: pd.DataFrame) -> pd.DataFrame:
    """종목 일봉에 같은 날짜의 지수 종가(mkt)를 붙인다. 지수가 없는 날은 직전 값."""
    a = bars.copy()
    a["date"] = pd.to_datetime(a["date"])
    m = index_bars[["date", "close"]].rename(columns={"close": "mkt"}).copy()
    m["date"] = pd.to_datetime(m["date"])
    return pd.merge_asof(a.sort_values("date"), m.sort_values("date"), on="date")


def n_trials(grid: dict[str, list[Rule]] = RULE_GRID) -> int:
    return sum(len(v) for v in grid.values())


# ---------------------------------------------------------------------------
# 워크포워드 (표본 외 성과만 남긴다)
# ---------------------------------------------------------------------------
def walk_forward(bars: pd.DataFrame, family: list[Rule], cost: CostModel = CostModel(),
                 train_years: int = 3, test_years: int = 1, objective: str = "Sharpe",
                 start: int | None = None) -> dict[str, Any]:
    """각 시험 구간 직전 train_years의 성과로 파라미터를 고르고 다음 test_years에만 적용."""
    start = max(r.lookback for r in family + [BASELINE]) if start is None else start
    sims = {r: simulate(bars, r, cost, start) for r in family}
    base = simulate(bars, BASELINE, cost, start)
    dates = base.dates
    years = dates.year
    uniq = sorted(set(years))
    first_test = uniq[0] + train_years
    oos_s, oos_b, oos_e, oos_d, picks = [], [], [], [], []
    for y0 in range(first_test, uniq[-1] + 1, test_years):
        test = (years >= y0) & (years < y0 + test_years)
        train = (years >= y0 - train_years) & (years < y0)
        if test.sum() < 20 or train.sum() < TRADING_DAYS * train_years * 0.7:
            continue
        best = max(family, key=lambda r: metrics(sims[r].returns[train], cost.cash_rate)[objective])
        picks.append({"시험연도": y0, "선택 규칙": best.label})
        oos_s.append(sims[best].returns[test])
        oos_b.append(base.returns[test])
        oos_e.append(sims[best].exposure[test])
        oos_d.append(dates[test])
    if not oos_s:
        raise ValueError(f"워크포워드에 필요한 기간이 부족합니다(훈련 {train_years}년 + 시험 1년 이상, 지표 준비기간 별도).")
    s, b, e = np.concatenate(oos_s), np.concatenate(oos_b), np.concatenate(oos_e)
    # 동일비중 기준선: 전략의 평균 주식비중만큼만 계속 보유(나머지 현금). 손절이 '덜 보유해서' 얻는
    # 낙폭 감소와 '타이밍으로' 얻는 낙폭 감소를 구분하기 위한 비교 대상(재조정 비용은 무시 → 기준선에 약간 유리).
    w = float(e.mean())
    cash_d = (1 + cost.cash_rate) ** (1 / TRADING_DAYS) - 1
    return {"strat": s, "base": b, "matched": w * b + (1 - w) * cash_d, "exposure": w, "picks": picks,
            "dates": pd.DatetimeIndex(np.concatenate([d.to_numpy() for d in oos_d])),
            "last_pick": best_rule_now(sims, base, years, uniq[-1], train_years, objective, cost)}


def best_rule_now(sims, base, years, last_year, train_years, objective, cost):
    """실전용: 가장 최근 train_years 성과로 고른 '지금 쓸' 설정(표본외 성과와 무관)."""
    train = (years > last_year - train_years) & (years <= last_year)
    return max(sims, key=lambda r: metrics(sims[r].returns[train], cost.cash_rate)[objective])


# ---------------------------------------------------------------------------
# 단일 종목 검증
# ---------------------------------------------------------------------------
@dataclass
class Verdict:
    family: str
    label: str
    detail: str


def _verdict(boot: dict, boot_m: dict, dsr: float, p_null: float, alpha: float = 0.05) -> tuple[str, str]:
    """boot: 전략 vs B&H(샤프·수익), boot_m: 전략 vs 동일비중 B&H(낙폭·꼬리손실)."""
    sh, cg = boot["Sharpe"], boot["CAGR"]
    md, cv = boot_m["MDD"], boot_m["CVaR5(일)"]
    if sh["p_not_better"] < alpha and dsr >= 1 - alpha and p_null < alpha:
        return "수익·위험 개선 입증", "샤프 개선이 부트스트랩·다중검정·귀무모형 검정을 모두 통과"
    if sh["p_not_worse"] < alpha:
        return "유해(입증)", f"샤프가 유의하게 악화 (Δ{sh['delta']:+.2f})"
    if md["p_not_better"] < alpha and cv["p_not_better"] < alpha:
        return "보험 효과 입증", f"같은 평균비중으로 보유한 것보다 최대낙폭·꼬리손실이 유의하게 작음, B&H 대비 연수익 {cg['delta']:+.1%}p"
    if md["p_not_better"] < alpha:
        return "낙폭 축소만 입증", f"동일비중 대비 최대낙폭은 작으나 꼬리손실 감소는 미입증, B&H 대비 연수익 {cg['delta']:+.1%}p"
    if md["p_not_worse"] < alpha:
        return "효과 미입증", f"같은 평균비중으로 그냥 보유한 것보다 낙폭이 큼(타이밍 손해), B&H 대비 연수익 {cg['delta']:+.1%}p"
    if boot["MDD"]["p_not_better"] < alpha:
        return "효과 미입증", "B&H보다 낙폭은 작지만 주식을 덜 보유한 만큼의 효과일 뿐(동일비중 보유와 구분 안 됨)"
    return "효과 미입증", "B&H와 통계적으로 구분되지 않음(데이터가 더 필요하거나 효과가 없음)"


def verify_symbol(bars: pd.DataFrame, cost: CostModel = CostModel(), grid: dict[str, list[Rule]] | None = None,
                  train_years: int = 3, boot_reps: int = 500, null_reps: int = 100,
                  seed: int = 0, progress=None) -> dict[str, Any]:
    """한 종목에 대해 규칙군별 워크포워드 → 부트스트랩 → DSR → 귀무모형 검정."""
    df = prepare_bars(bars)
    grid = usable_grid(df, grid or FULL_GRID)
    start = max(r.lookback for fam in grid.values() for r in fam)
    trials = n_trials(grid)
    # 모든 후보의 '전체기간 초과수익 샤프' 분산 → DSR의 다중검정 기준선
    base_full = simulate(df, BASELINE, cost, start)
    srs = []
    for fam in grid.values():
        for r in fam:
            x = simulate(df, r, cost, start).returns - base_full.returns
            srs.append(_sr_stats(x)[0])
    var_sr = float(np.var(srs, ddof=1)) if len(srs) > 1 else 0.0

    rng = np.random.default_rng(seed)
    null_paths = [shuffle_bars(df, rng) for _ in range(null_reps)]
    rows, details = [], {}
    for i, (name, fam) in enumerate(grid.items()):
        if progress:
            progress(i / len(grid), name)
        wf = walk_forward(df, fam, cost, train_years=train_years, start=start)
        s, b = wf["strat"], wf["base"]
        boot = paired_bootstrap(s, b, cost.cash_rate, reps=boot_reps, seed=seed + i)
        boot_m = paired_bootstrap(s, wf["matched"], cost.cash_rate, reps=boot_reps, seed=seed + 100 + i)
        sr, sk, ku = _sr_stats(s - b)
        dsr = deflated_sharpe(sr, len(s), trials, var_sr, sk, ku)
        # 귀무모형: 섞인 경로에서도 같은 규칙군(같은 워크포워드)이 내는 ΔSharpe 분포
        real_d = boot["Sharpe"]["delta"]
        null_d = []
        for path in null_paths:
            try:
                w = walk_forward(path, fam, cost, train_years=train_years, start=start)
            except ValueError:
                continue
            null_d.append(metrics(w["strat"], cost.cash_rate)["Sharpe"] - metrics(w["base"], cost.cash_rate)["Sharpe"])
        p_null = float((np.array(null_d) >= real_d).mean()) if null_d else float("nan")
        label, why = _verdict(boot, boot_m, dsr, p_null)
        ms, mb = metrics(s, cost.cash_rate), metrics(b, cost.cash_rate)
        rows.append({
            "규칙군": name, "판정": label, "근거": why,
            "표본외 일수": len(s),
            "CAGR(전략)": ms["CAGR"], "CAGR(B&H)": mb["CAGR"],
            "Sharpe(전략)": ms["Sharpe"], "Sharpe(B&H)": mb["Sharpe"],
            "MDD(전략)": ms["MDD"], "MDD(B&H)": mb["MDD"],
            "평균 주식비중": wf["exposure"], "MDD(동일비중 B&H)": metrics(wf["matched"], cost.cash_rate)["MDD"],
            "ΔSharpe 95%CI": f"[{boot['Sharpe']['lo95']:+.2f}, {boot['Sharpe']['hi95']:+.2f}]",
            "p(샤프 개선 아님)": boot["Sharpe"]["p_not_better"],
            "p(낙폭 개선 아님, 동일비중 대비)": boot_m["MDD"]["p_not_better"],
            "DSR": dsr, "p(귀무모형)": p_null,
        })
        details[name] = {"wf": wf, "boot": boot, "null": null_d}
    if progress:
        progress(1.0, "완료")
    return {"table": pd.DataFrame(rows), "details": details, "n_trials": trials,
            "start_date": base_full.dates[0], "end_date": base_full.dates[-1]}


# ---------------------------------------------------------------------------
# 여러 종목 패널 검증 (한 종목 결과보다 이것이 결론의 근거가 되어야 한다)
# ---------------------------------------------------------------------------
def _panel_matrix(bars_by_symbol, fam, cost, train_years, start):
    S, B, M, E = {}, {}, {}, {}
    for sym, raw in bars_by_symbol.items():
        try:
            df = prepare_bars(raw)
            wf = walk_forward(df, fam, cost, train_years=train_years, start=start)
        except ValueError:
            continue
        S[sym] = pd.Series(wf["strat"], wf["dates"])
        B[sym] = pd.Series(wf["base"], wf["dates"])
        M[sym] = pd.Series(wf["matched"], wf["dates"])
        E[sym] = wf["exposure"]
    if not S:
        return None
    S = pd.DataFrame(S).sort_index()
    return S, pd.DataFrame(B).reindex(S.index), pd.DataFrame(M).reindex(S.index), E


def _col_stats(X: np.ndarray, rf_d: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """열(종목)별 샤프·연로그수익·MDD. NaN(미상장일)은 제외/무변동 처리."""
    mu = np.nanmean(X, axis=0)
    sd = np.nanstd(X, axis=0, ddof=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        sharpe = np.where(sd > 1e-12, (mu - rf_d) / sd * sqrt(TRADING_DAYS), 0.0)
    lg = np.nanmean(np.log1p(X), axis=0) * TRADING_DAYS
    eq = np.cumprod(1 + np.nan_to_num(X), axis=0)
    mdd = (eq / np.maximum.accumulate(eq, axis=0) - 1).min(axis=0)
    return sharpe, lg, mdd


def verify_panel(bars_by_symbol: dict[str, pd.DataFrame], cost: CostModel = CostModel(),
                 grid: dict[str, list[Rule]] | None = None, train_years: int = 3,
                 boot_reps: int = 2000, seed: int = 0, progress=None, min_symbols: int = 10,
                 mean_block: float = 20.0, n_tests: int | None = None) -> pd.DataFrame:
    """여러 종목 표본외 결과의 평균 효과를 '날짜 블록 동시 재표집'으로 검정한다.
    모든 종목에서 같은 날짜 블록을 함께 뽑으므로 종목 간 상관(공통 시장 충격)이 보존된다.
    여러 규칙군을 동시에 시험하므로 신뢰구간은 본페로니 보정(1 − 0.05/규칙군 수)으로 넓힌다."""
    grid = grid or FULL_GRID
    any_df = prepare_bars(next(iter(bars_by_symbol.values())))
    grid = usable_grid(any_df, grid)
    k = n_tests or len(grid)
    lo_q, hi_q = 0.025 / k, 1 - 0.025 / k
    start = max(r.lookback for fam in grid.values() for r in fam)
    rf_d = (1 + cost.cash_rate) ** (1 / TRADING_DAYS) - 1
    rng = np.random.default_rng(seed)
    rows = []
    for i, (name, fam) in enumerate(grid.items()):
        if progress:
            progress(i / len(grid), name)
        pm = _panel_matrix(bars_by_symbol, fam, cost, train_years, start)
        if pm is None:
            continue
        S, B, M, E = pm
        Sx, Bx, Mx = S.to_numpy(), B.to_numpy(), M.to_numpy()

        def stat(ix):
            ss, sl, sm = _col_stats(Sx[ix], rf_d)
            bs, bl, bm = _col_stats(Bx[ix], rf_d)
            _, _, mm = _col_stats(Mx[ix], rf_d)
            return np.array([np.mean(ss - bs), np.mean(sl - bl), np.mean(sm - mm), np.mean(sm - bm)])

        real = stat(np.arange(len(S)))
        bt_ = np.array([stat(stationary_bootstrap_indices(len(S), mean_block, rng)) for _ in range(boot_reps)])
        q = lambda j: (np.quantile(bt_[:, j], lo_q), np.quantile(bt_[:, j], hi_q))
        sh_lo, sh_hi = q(0)
        mm_lo, mm_hi = q(2)
        port_s = metrics(np.nan_to_num(S.mean(axis=1).to_numpy()), cost.cash_rate)
        port_b = metrics(np.nan_to_num(B.mean(axis=1).to_numpy()), cost.cash_rate)
        n = S.shape[1]
        if n < min_symbols:
            verdict = f"종목 수 부족(최소 {min_symbols}개, 참고용)"
        elif sh_lo > 0:
            verdict = "샤프 개선 입증"
        elif sh_hi < 0:
            verdict = "샤프 악화 입증"
        elif mm_lo > 0:
            verdict = "보험 효과 입증(동일비중 대비 낙폭 축소, 샤프 손실 미입증)"
        elif mm_hi < 0:
            verdict = "역효과: 비중만 줄인 것보다 낙폭 큼"
        else:
            verdict = "효과 미입증"
        rows.append({
            "규칙군": name, "종목 수": n, "평균 주식비중": float(np.mean(list(E.values()))),
            "평균 ΔSharpe": real[0], f"ΔSharpe {1 - 0.05 / k:.1%}CI": f"[{sh_lo:+.2f}, {sh_hi:+.2f}]",
            "평균 Δ연수익(로그)": real[1], "평균 ΔMDD(동일비중 대비)": real[2],
            f"ΔMDD(동일비중) CI": f"[{mm_lo:+.1%}, {mm_hi:+.1%}]",
            "동일가중 포트 CAGR 전략/B&H": f"{port_s['CAGR']:.1%} / {port_b['CAGR']:.1%}",
            "동일가중 포트 MDD 전략/B&H": f"{port_s['MDD']:.0%} / {port_b['MDD']:.0%}",
            "판정": verdict,
        })
    if progress:
        progress(1.0, "완료")
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 실전 신호: 오늘 종가 기준으로 내일 할 일
# ---------------------------------------------------------------------------
def current_plan(bars: pd.DataFrame, family: list[Rule], cost: CostModel = CostModel(),
                 train_years: int = 3, entry_date: str | None = None) -> dict[str, Any]:
    """규칙군에서 최근 train_years 성과로 고른 설정을 적용한 현재 상태와 다음 거래일 행동.
    설정 선택은 전체 이력으로 하고, entry_date가 있으면 그 날 매수한 것으로 보고 손절선을 다시 계산한다."""
    df = prepare_bars(bars)
    look = max(r.lookback for r in family)
    sims = {r: simulate(df, r, cost, look) for r in family}
    years = sims[family[0]].dates.year
    rule = (best_rule_now(sims, None, years, int(years.max()), train_years, "Sharpe", cost)
            if len(set(years)) > train_years else family[0])
    if entry_date is not None:
        ed = pd.Timestamp(entry_date)
        if ed > df["date"].iat[-1]:
            raise ValueError(f"매수일 {ed.date()}이(가) 시세 마지막 날({df['date'].iat[-1].date()})보다 뒤입니다.")
        if ed < df["date"].iat[0]:
            raise ValueError(f"매수일 {ed.date()}이(가) 시세 시작일({df['date'].iat[0].date()})보다 앞입니다.")
        pos = int(np.searchsorted(df["date"].to_numpy(), np.datetime64(ed)))
        if pos < rule.lookback:
            raise ValueError(f"매수일 이전 지표 준비 기간({rule.lookback}거래일)이 부족합니다.")
        st_ = simulate(df, rule, cost, pos, min_days=1).state
    else:
        st_ = sims[rule].state
    act = st_["next_action"]
    idle = ("보유 유지" if st_["exposure"] > 0.01 else
            "규칙상 미보유(현금) — 실제로 보유 중이면 규칙 기준 매도 대상, 재진입 조건 대기")
    action = (idle if act is None else
              "전량 매도" if act[0] == "SELL" and act[1] >= 1 else
              f"{act[1]:.0%} 부분 매도" if act[0] == "SELL" else
              "매수(재진입)" if act[0] == "BUY" else f"비중을 {act[1]:.0%}로 조정")
    return {"규칙": rule.label, "기준일": st_["date"], "종가": st_["close"], "현재 비중": st_["exposure"],
            "시작 기준": f"실제 매수일 {entry_date}" if entry_date else "가상 시작(매수일 미입력 → 실제 보유와 다를 수 있음)",
            "손절선": st_["stop"], "익절가": st_["take_profit_price"], "내일 행동": action}


def load_multi_csv(path_or_buffer) -> dict[str, pd.DataFrame]:
    raw = pd.read_csv(path_or_buffer)
    raw.columns = [c.strip().lower() for c in raw.columns]
    raw = raw.rename(columns={"티커": "symbol", "종목코드": "symbol", "날짜": "date", "시가": "open",
                              "고가": "high", "저가": "low", "종가": "close"})
    if "symbol" not in raw:
        raw["symbol"] = "UNKNOWN"
    return {str(s): g.drop(columns="symbol") for s, g in raw.groupby("symbol")}
