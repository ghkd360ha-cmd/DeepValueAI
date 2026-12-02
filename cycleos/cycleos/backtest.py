"""워크포워드 검증(설계서 8장).

질문은 '고점을 맞혔는가'가 아니라 '점수를 쓰면 비용 차감 후 위험조정 성과와 큰 손실 빈도가 나아졌는가'.

방법
- 점수는 엔진이 이미 시점 정합(발표 시차 반영, 과거 창만 사용)으로 계산한다. t월 말 점수로 t+1월 비중을 정한다.
- 결과 변수: 향후 3·6·12개월 총수익(가격+배당), 향후 12개월 최대낙폭.
- 통계: 스피어만 상관 + 블록 부트스트랩 신뢰구간(겹치는 수익률의 자기상관 반영).
- 사전 고정 규칙(pre-registered): 다이얼 → 주식 비중 {−2:25%, −1:50%, 0:75%, +1:100%, +2:100%, 보류:75%}.
  비교 기준: 100% 보유, 그리고 전략의 평균 비중과 같은 '고정 비중'(노출 차이에 따른 착시 제거).
- 개발(≤2015)/검증(≥2016) 분리. 임계값 격자 탐색은 개발 구간에서만, 검증 구간은 확인용.
한계: 현재 빈티지 데이터(수정치 소급), 생존편향 없는 지수지만 지수 구성 변화는 반영 못 함, 세금 미반영.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd

from .engine import MarketResult
from .regime import REGIMES, classify

DIAL_WEIGHT = {-2: 0.25, -1: 0.50, 0: 0.75, 1: 1.0, 2: 1.0, None: 0.75}


def load_price(path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df.index = pd.PeriodIndex(df.pop("date"), freq="M")
    full = pd.period_range(df.index.min(), df.index.max(), freq="M")
    if len(full) != len(df):
        raise ValueError("가격 시계열에 빠진 월이 있습니다.")
    for c in ("dividend_yield_pct", "cash_rate_pct"):
        if c not in df:
            df[c] = 0.0
    return df


def monthly_returns(price: pd.DataFrame) -> Tuple[pd.Series, pd.Series]:
    """r(t) = t-1월 말 → t월 말 총수익(가격 + 전월 배당수익률/12), 현금 = 전월 정책금리/12."""
    p = price["index_level"].astype(float)
    eq = p / p.shift(1) - 1 + price["dividend_yield_pct"].shift(1).fillna(0) / 1200
    cash = price["cash_rate_pct"].shift(1).ffill().fillna(0) / 1200
    return eq, cash


def forward_outcomes(price: pd.DataFrame, horizons=(3, 6, 12)) -> pd.DataFrame:
    eq, _ = monthly_returns(price)
    growth = (1 + eq.fillna(0)).cumprod()
    out = pd.DataFrame(index=price.index)
    for h in horizons:
        out[f"fwd_{h}m"] = growth.shift(-h) / growth - 1
    # 향후 12개월 최대낙폭(t월 말 포함 경로의 고점 대비 최저)
    lvl = price["index_level"].to_numpy(float)
    mdd = np.full(len(lvl), np.nan)
    for t in range(len(lvl) - 12):
        path = lvl[t:t + 13]
        mdd[t] = np.min(path / np.maximum.accumulate(path)) - 1
    out["fwd_mdd_12m"] = mdd
    return out


def block_bootstrap_spearman(x: pd.Series, y: pd.Series, block: int = 12, reps: int = 2000,
                             seed: int = 0) -> Tuple[float, float, float, int]:
    d = pd.concat([x, y], axis=1).dropna()
    n = len(d)
    if n < 3 * block:
        return np.nan, np.nan, np.nan, n
    rx, ry = d.iloc[:, 0].rank().to_numpy(), d.iloc[:, 1].rank().to_numpy()
    rho = float(np.corrcoef(rx, ry)[0, 1])
    rng = np.random.default_rng(seed)
    nb = int(np.ceil(n / block))
    vals = []
    for _ in range(reps):
        starts = rng.integers(0, n - block + 1, nb)
        idx = np.concatenate([np.arange(s, s + block) for s in starts])[:n]
        a, b = pd.Series(rx[idx]).rank(), pd.Series(ry[idx]).rank()
        vals.append(np.corrcoef(a, b)[0, 1])
    lo, hi = np.nanpercentile(vals, [2.5, 97.5])
    return rho, float(lo), float(hi), n


def perf(r: pd.Series, cash: pd.Series) -> Dict[str, float]:
    r = r.dropna()
    if len(r) < 12:
        return {}
    c = cash.reindex(r.index).fillna(0)
    g = (1 + r).cumprod()
    years = len(r) / 12
    ex = r - c
    vol = r.std() * np.sqrt(12)
    return {"CAGR(%)": (g.iloc[-1] ** (1 / years) - 1) * 100, "변동성(%)": vol * 100,
            "샤프": ex.mean() * 12 / vol if vol > 0 else np.nan,
            "MDD(%)": (g / g.cummax() - 1).min() * 100,
            "최악 12개월(%)": ((1 + r).rolling(12).apply(np.prod, raw=True) - 1).min() * 100,
            "개월": len(r)}


def weights_from_scores(scores: pd.DataFrame, lo: float, hi: float, confirm: int = 1) -> pd.Series:
    w = []
    for h, s in zip(scores["market_heat"], scores["credit_stress"]):
        h = None if pd.isna(h) else float(h)
        s = None if pd.isna(s) else float(s)
        w.append(DIAL_WEIGHT[classify(h, s, lo, hi).dial])
    w = pd.Series(w, index=scores.index)
    if confirm > 1:   # 같은 비중이 confirm개월 연속일 때만 변경(15장: 성급한 전환 방지)
        out, cur = [], w.iloc[0]
        for i in range(len(w)):
            win = w.iloc[max(0, i - confirm + 1): i + 1]
            if len(win) == confirm and win.nunique() == 1:
                cur = win.iloc[-1]
            out.append(cur)
        w = pd.Series(out, index=w.index)
    return w


def simulate(result: MarketResult, price: pd.DataFrame, lo: float = 40, hi: float = 65,
             start: str = "2005-01", end: Optional[str] = None, cost_bp: float = 20,
             confirm: int = 1) -> Tuple[pd.DataFrame, pd.DataFrame]:
    eq, cash = monthly_returns(price)
    w_signal = weights_from_scores(result.scores, lo, hi, confirm).reindex(price.index)
    w = w_signal.shift(1)                       # t월 말 신호 → t+1월 적용(룩어헤드 방지)
    idx = price.index[(price.index >= pd.Period(start, "M"))]
    if end:
        idx = idx[idx <= pd.Period(end, "M")]
    idx = idx[w.reindex(idx).notna() & eq.reindex(idx).notna()]
    w, eq, cash = w.reindex(idx), eq.reindex(idx), cash.reindex(idx)
    turn = w.diff().abs().fillna(0)
    strat = w * eq + (1 - w) * cash - turn * cost_bp / 10000
    avg_w = float(w.mean())
    static = avg_w * eq + (1 - avg_w) * cash
    paths = pd.DataFrame({"전략": strat, "100% 보유": eq, f"고정 {avg_w:.0%}": static, "비중": w})
    rows = []
    for name in ["전략", "100% 보유", f"고정 {avg_w:.0%}"]:
        m = perf(paths[name], cash)
        if m:
            m["평균 비중(%)"] = avg_w * 100 if name != "100% 보유" else 100.0
            m["연 회전율"] = float(turn.mean() * 12) if name == "전략" else 0.0
            rows.append({"구분": name, **m})
    return pd.DataFrame(rows), paths


def evaluate(result: MarketResult, price: pd.DataFrame, lo: float = 40, hi: float = 65,
             start: str = "2005-01", split: str = "2015-12") -> Dict[str, object]:
    fo = forward_outcomes(price).reindex(result.scores.index)
    sc = result.scores.copy()
    sample = sc.index >= pd.Period(start, "M")
    d = pd.concat([sc, fo], axis=1)[sample]
    d = d[d["market_heat"].notna()]
    out: Dict[str, object] = {"n_months": len(d), "first": str(d.index.min()) if len(d) else None,
                              "last_with_fwd12": str(d["fwd_12m"].dropna().index.max()) if d["fwd_12m"].notna().any() else None}
    corr = []
    for score in ["market_heat", "credit_stress", "momentum"]:
        for tgt in ["fwd_12m", "fwd_mdd_12m"]:
            rho, lo_ci, hi_ci, n = block_bootstrap_spearman(d[score], d[tgt])
            corr.append({"점수": score, "결과": tgt, "ρ": rho, "95% CI 하단": lo_ci, "95% CI 상단": hi_ci, "n": n,
                         "판정": "유의(0 미포함)" if (lo_ci > 0 or hi_ci < 0) else "불확실(0 포함)"})
    out["correlations"] = pd.DataFrame(corr)
    reg = [classify(None if pd.isna(h) else h, None if pd.isna(s) else s, lo, hi).label
           for h, s in zip(d["market_heat"], d["credit_stress"])]
    g = d.assign(국면=reg).groupby("국면")
    tab = pd.DataFrame({"개월": g.size(), "12M 평균수익(%)": g["fwd_12m"].mean() * 100,
                        "12M 중앙값(%)": g["fwd_12m"].median() * 100,
                        "12M 손실확률(%)": g["fwd_12m"].apply(lambda s: (s.dropna() < 0).mean() * 100),
                        "12M 평균 최대낙폭(%)": g["fwd_mdd_12m"].mean() * 100})
    out["by_regime"] = tab.reset_index().sort_values("12M 평균수익(%)", ascending=False)
    bucket = pd.cut(d["market_heat"], [-0.01, lo, hi, 100.01], right=False, labels=[f"<{lo:.0f}", f"{lo:.0f}~{hi:.0f}", f"≥{hi:.0f}"])
    g2 = d.groupby(bucket, observed=False)
    out["by_heat"] = pd.DataFrame({"개월": g2.size(), "12M 평균수익(%)": g2["fwd_12m"].mean() * 100,
                                   "12M 손실확률(%)": g2["fwd_12m"].apply(lambda s: (s.dropna() < 0).mean() * 100 if len(s.dropna()) else np.nan),
                                   "12M 평균 최대낙폭(%)": g2["fwd_mdd_12m"].mean() * 100}).reset_index(names="과열 구간")
    out["full"], out["paths"] = simulate(result, price, lo, hi, start)
    out["dev"], _ = simulate(result, price, lo, hi, start, split)
    nxt = str(pd.Period(split, "M") + 1)
    out["test"], _ = simulate(result, price, lo, hi, nxt)
    out["confirm2_full"], _ = simulate(result, price, lo, hi, start, confirm=2)
    return out


def threshold_grid(result: MarketResult, price: pd.DataFrame, start: str = "2005-01", split: str = "2015-12",
                   los=(30, 35, 40, 45, 50), his=(55, 60, 65, 70, 75)) -> pd.DataFrame:
    """개발 구간 성과로 임계값을 고르면 검증 구간에서 얼마나 유지되는가(과적합 점검)."""
    rows = []
    nxt = str(pd.Period(split, "M") + 1)
    for lo in los:
        for hi in his:
            if lo >= hi:
                continue
            dev, _ = simulate(result, price, lo, hi, start, split)
            test, _ = simulate(result, price, lo, hi, nxt)
            if dev.empty or test.empty:
                continue
            ds, ts = dev.set_index("구분"), test.set_index("구분")
            rows.append({"lo": lo, "hi": hi,
                         "개발 샤프(전략−고정)": ds.loc["전략", "샤프"] - ds.iloc[2]["샤프"],
                         "검증 샤프(전략−고정)": ts.loc["전략", "샤프"] - ts.iloc[2]["샤프"],
                         "개발 MDD 개선(%p)": ds.loc["전략", "MDD(%)"] - ds.loc["100% 보유", "MDD(%)"],
                         "검증 MDD 개선(%p)": ts.loc["전략", "MDD(%)"] - ts.loc["100% 보유", "MDD(%)"]})
    return pd.DataFrame(rows)


STANCE_WEIGHT = {"관망·방어": 0.7, "분할·소액(선별)": 0.8, "적극 검토(분할)": 0.9}   # personal.STANCE_BAND 의 중간값(상한 대비)


def checklist_outcomes(result: MarketResult, price: pd.DataFrame, rzone=None, lo: float = 40, hi: float = 65,
                       start: str = "2005-01") -> Dict[str, object]:
    """사전 점검표(summary.checklists·stance)의 과거 성과 — 결과를 보고 규칙을 바꾸지 않는다(1회 평가)."""
    from .summary import checklists, stance
    fo = forward_outcomes(price).reindex(result.scores.index)
    rows = []
    for i, m in enumerate(result.scores.index):
        if m < pd.Period(start, "M") or pd.isna(result.scores["market_heat"].iloc[i]):
            continue
        opp, caution = checklists(result, rzone, lo, hi, i)
        st, _ = stance(opp, caution)
        rows.append({"month": m, "종합": st, "적극 조건 충족 수": sum(c.ok is True for c in opp),
                     "방어 조건 켜짐": any(c.ok for c in caution),
                     "fwd_12m": fo.at[m, "fwd_12m"], "fwd_mdd_12m": fo.at[m, "fwd_mdd_12m"]})
    d = pd.DataFrame(rows).set_index("month") if rows else pd.DataFrame()
    out: Dict[str, object] = {"n": len(d)}
    if d.empty:
        return out

    def tab(key):
        g = d.groupby(key)
        return pd.DataFrame({"개월": g.size(), "12M 평균수익(%)": g["fwd_12m"].mean() * 100,
                             "12M 손실확률(%)": g["fwd_12m"].apply(lambda s: (s.dropna() < 0).mean() * 100 if len(s.dropna()) else np.nan),
                             "12M 평균 최대낙폭(%)": g["fwd_mdd_12m"].mean() * 100}).reset_index()
    out["by_stance"] = tab("종합")
    out["by_opp"] = tab("적극 조건 충족 수")
    # 종합 판단 → 비중(상한 대비 중간값) 전략 vs 같은 평균 비중의 고정 배분
    eq, cash = monthly_returns(price)
    w = d["종합"].map(STANCE_WEIGHT).reindex(price.index).shift(1)
    idx = w.dropna().index.intersection(eq.dropna().index)
    if len(idx) >= 24:
        w, e, c = w.reindex(idx), eq.reindex(idx), cash.reindex(idx)
        turn = w.diff().abs().fillna(0)
        strat = w * e + (1 - w) * c - turn * 20 / 10000
        avg = float(w.mean())
        static = avg * e + (1 - avg) * c
        rows = []
        for name, r in (("점검표 전략", strat), (f"고정 {avg:.0%}", static)):
            m = perf(r, c)
            if m:
                rows.append({"구분": name, **m, "평균 비중(%)": avg * 100})
        out["strategy"] = pd.DataFrame(rows)
    return out


def valuation_compare(result: MarketResult, price: pd.DataFrame, since: str = "2016-11") -> pd.DataFrame:
    """한국: 정상화 PER(CAPE) vs 후행 PER vs PBR — 값 자체와 향후 12개월 수익의 순위상관(같은 기간)."""
    fo = forward_outcomes(price).reindex(result.scores.index)
    rows = []
    for k in ("kospi_cape", "kospi_per", "kospi_pbr", "cape"):
        if k not in result.features or result.features[k].loc[since:].notna().sum() < 36:
            continue
        x = result.features[k].loc[since:]
        rho, lo_ci, hi_ci, n = block_bootstrap_spearman(x, fo["fwd_12m"].reindex(x.index))
        label = next((s.label for s in result.specs if s.key == k), k)
        rows.append({"지표": label, "기간": f"{since}~", "ρ(값↔향후 12M)": rho, "95% CI 하단": lo_ci, "95% CI 상단": hi_ci, "n": n,
                     "판정": "유의(0 미포함)" if (lo_ci > 0 or hi_ci < 0) else "불확실(0 포함)"})
    return pd.DataFrame(rows)
