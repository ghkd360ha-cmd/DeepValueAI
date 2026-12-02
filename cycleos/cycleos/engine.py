"""점수 엔진.

정의(문서·테스트와 동일)
  지표 백분위 P(t) = 100 × [ #(w < x_t) + 0.5 × #(w = x_t) ] / n
    w = 직전 window개월(현재 포함) 중 유효값, n = len(w) ≥ min_periods, x_t 가 결측이면 P(t) = 결측.
  → 상수 시계열 = 50, 'low' 방향 = 100 − 'high' 방향(정확히 대칭), 최소·최댓값은 0·100에 근접하되 도달하지 않음.
  축 점수 = 가용 지표 백분위의 가중평균. 가용 가중치 / 전체 가중치 < min_pillar_coverage 이면 결측.
  시장 과열 = 과열 5개 축의 가중평균(유효가중치 = 축 가중치 × 축 커버리지). 유효가중치 합 < min_heat_coverage 이면 결측.
  신용 스트레스·모멘텀 = 각 축 점수.

v0.1 대비 수정된 결함
- 현재 값이 결측이어도 '직전 유효값'으로 백분위를 내던 문제(낡은 값이 최신값처럼 표시) → 결측 반환
- 상수·동률 시 '≤' 계산으로 100(최대 과열)이 되던 편향 → midrank
- 발표 시차 미반영(룩어헤드) → 지표별 lag_months 만큼 시점 이동(기본 적용)
- 과열 가중치에 스트레스 축·음수 가중치·미지의 키가 섞이던 문제 → 검증 후 오류
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from .registry import (DEFAULT_HEAT_WEIGHTS, HEAT_PILLARS, PILLAR_CHAPTERS, PILLAR_LABELS,
                       Indicator, indicators)

MAX_QUARTERLY_CARRY = 2


def rolling_percentile(values, window: int, min_periods: int) -> Tuple[np.ndarray, np.ndarray]:
    """룩어헤드 없는 midrank 백분위와 표본 수."""
    if window < 2 or min_periods < 2 or min_periods > window:
        raise ValueError("window ≥ 2, 2 ≤ min_periods ≤ window 이어야 합니다.")
    x = np.asarray(values, dtype=float)
    n = len(x)
    pct = np.full(n, np.nan)
    nobs = np.zeros(n, dtype=int)
    finite = np.isfinite(x)
    for t in range(n):
        lo = max(0, t - window + 1)
        w = x[lo:t + 1][finite[lo:t + 1]]
        nobs[t] = len(w)
        if not finite[t] or len(w) < min_periods:
            continue
        cur = x[t]
        pct[t] = 100.0 * ((w < cur).sum() + 0.5 * (w == cur).sum()) / len(w)
    return pct, nobs


def _derive(raw: pd.Series, spec: Tuple[str, int]) -> pd.Series:
    kind, n = spec
    if kind == "diff":
        return raw - raw.shift(n)
    if kind == "pct":
        prev = raw.shift(n)
        return (raw / prev - 1.0).where(prev.abs() > 1e-12) * 100.0
    raise ValueError(f"알 수 없는 파생 규칙 {spec}")


def build_features(frame: pd.DataFrame, market: str, apply_lag: bool = True
                   ) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """관측 시점 기준 원천값 → '그 달에 실제로 알 수 있었던 값'으로 정렬.

    반환: (지표값, 해당 값의 관측월 문자열)
    """
    idx = frame.index
    feats, obs = {}, {}
    ordinal = pd.Series(np.arange(len(idx), dtype=float), index=idx)
    for ind in indicators(market):
        raw = frame[ind.raw_column] if ind.raw_column in frame.columns else pd.Series(np.nan, index=idx)
        val = _derive(raw, ind.derive) if ind.derive else raw.astype(float)
        src = ordinal.where(val.notna())
        if ind.freq == "Q":
            val = val.ffill(limit=MAX_QUARTERLY_CARRY)
            src = src.ffill(limit=MAX_QUARTERLY_CARRY)
        if apply_lag and ind.lag_months:
            val = val.shift(ind.lag_months)
            src = src.shift(ind.lag_months)
        feats[ind.key] = val
        obs[ind.key] = src.map(lambda o: str(idx[int(o)]) if pd.notna(o) else None)
    return pd.DataFrame(feats, index=idx), pd.DataFrame(obs, index=idx)


def validate_heat_weights(weights: Optional[Dict[str, float]]) -> Dict[str, float]:
    w = dict(DEFAULT_HEAT_WEIGHTS if weights is None else weights)
    unknown = [k for k in w if k not in HEAT_PILLARS]
    if unknown:
        raise ValueError(f"과열 지수 가중치에 허용되지 않은 축: {unknown} (허용: {list(HEAT_PILLARS)})")
    for k, v in w.items():
        if v is None or not np.isfinite(v) or v < 0:
            raise ValueError(f"가중치는 0 이상의 유한수여야 합니다: {k}={v}")
    total = sum(w.values())
    if total <= 0:
        raise ValueError("과열 지수 가중치 합계는 0보다 커야 합니다.")
    return {k: w.get(k, 0.0) / total for k in HEAT_PILLARS}


@dataclass
class MarketResult:
    market: str
    params: Dict[str, object]
    frame: pd.DataFrame            # 원천(관측월 기준)
    features: pd.DataFrame         # 시차 정렬 후 지표값
    obs_month: pd.DataFrame
    pct: pd.DataFrame              # 지표 백분위
    nobs: pd.DataFrame
    pillars: pd.DataFrame
    pillar_cov: pd.DataFrame
    scores: pd.DataFrame           # date, market_heat, credit_stress, momentum, coverage...
    weights: Dict[str, float]
    specs: List[Indicator] = field(default_factory=list)
    fallback_used: Optional[pd.DataFrame] = None   # 지표별로 대체 순위를 쓴 달(True)

    @property
    def latest_month(self):
        return self.scores.index[-1]

    def latest(self) -> Dict[str, Optional[float]]:
        row = self.scores.iloc[-1]
        out = {k: _f(row[k]) for k in ["market_heat", "credit_stress", "momentum", "heat_coverage_pct",
                                         "stress_coverage_pct", "momentum_coverage_pct",
                                         "heat_chg_3m", "stress_chg_3m"]}
        out["month"] = str(self.scores.index[-1])
        out["date"] = self.scores["date"].iloc[-1]
        heat_valid = self.scores["market_heat"].dropna()
        out["last_heat_month"] = str(heat_valid.index[-1]) if len(heat_valid) else None
        return out

    def effective_weights(self, i: int = -1) -> Dict[str, float]:
        """과열 지수에 실제로 들어간 축별 비중(%) = 설정 가중치 × 축 커버리지, 산출된 축끼리 재정규화."""
        raw = {}
        for p, w in self.weights.items():
            v = self.pillars[p].iloc[i] if p in self.pillars else np.nan
            if w > 0 and pd.notna(v):
                raw[p] = w * self.pillar_cov[p].iloc[i] / 100.0
        tot = sum(raw.values())
        return {p: (raw[p] / tot * 100 if p in raw and tot > 0 else 0.0) for p in self.weights}

    def pillar_latest(self) -> pd.DataFrame:
        rows = []
        eff = self.effective_weights()
        for p in self.pillars.columns:
            rows.append({"축": PILLAR_LABELS[p], "key": p,
                         "점수": _f(self.pillars[p].iloc[-1]),
                         "커버리지(%)": _f(self.pillar_cov[p].iloc[-1]),
                         "과열 가중치(%)": round(self.weights.get(p, 0) * 100, 1) if p in HEAT_PILLARS else None,
                         "실효 가중치(%)": round(eff.get(p, 0), 1) if p in HEAT_PILLARS else None,
                         "근거 장": ", ".join(f"{c}장" for c in PILLAR_CHAPTERS[p])})
        return pd.DataFrame(rows)

    def evidence(self, month=None) -> pd.DataFrame:
        i = -1 if month is None else self.scores.index.get_loc(pd.Period(month, freq="M"))
        rows = []
        for ind in self.specs:
            val = self.features[ind.key].iloc[i]
            pct = self.pct[ind.key].iloc[i] if ind.key in self.pct else np.nan
            n = int(self.nobs[ind.key].iloc[i]) if ind.key in self.nobs else 0
            fb = (self.fallback_used is not None and ind.key in self.fallback_used
                  and bool(self.fallback_used[ind.key].iloc[i]))
            if not ind.scored:
                status = "맥락(채점 제외)" if pd.notna(val) else "미입력"
            elif fb:
                status = f"대체 순위 사용({ind.fallback})"
            elif pd.isna(val):
                status = "결측/미공개"
            elif pd.isna(pct):
                status = f"이력 부족(n={n})"
            else:
                status = "사용"
            rows.append({
                "축": PILLAR_LABELS[ind.pillar], "지표": ind.label, "key": ind.key,
                "값": _f(val), "단위": ind.unit, "관측월": self.obs_month[ind.key].iloc[i],
                "발표시차(월)": ind.lag_months if self.params.get("apply_lag") else 0,
                # '점수'는 방향을 반영한 값(낮을수록↑ 지표는 뒤집음) — 축 점수에 들어가는 값.
                # '원값 백분위'는 값 자체의 순위(높은 값 = 높은 백분위). 레드팀 지적으로 분리(v0.4.3).
                "점수(방향 반영)": _f(pct),
                "원값 백분위": (None if _f(pct) is None else (_f(pct) if ind.direction == "high" else 100 - _f(pct))),
                "표본수": n,
                "방향": {"high": "높을수록 ↑", "low": "낮을수록 ↑", "none": "-"}[ind.direction],
                "상태": status, "정의": ind.definition, "출처": ind.source,
            })
        return pd.DataFrame(rows)


def _f(v) -> Optional[float]:
    try:
        return None if v is None or pd.isna(v) else float(v)
    except (TypeError, ValueError):
        return None


def score_market(frame: pd.DataFrame, market: str, window: int = 120, min_periods: int = 36,
                 heat_weights: Optional[Dict[str, float]] = None, apply_lag: bool = True,
                 min_pillar_coverage: float = 0.5, min_heat_coverage: float = 0.6) -> MarketResult:
    market = market.upper()
    if not 0 < min_pillar_coverage <= 1 or not 0 < min_heat_coverage <= 1:
        raise ValueError("커버리지 기준은 (0, 1] 범위여야 합니다.")
    if "date" not in frame.columns or not isinstance(frame.index, pd.PeriodIndex):
        raise ValueError("score_market 입력은 data_io.load_frame()의 결과여야 합니다.")
    weights = validate_heat_weights(heat_weights)
    specs = indicators(market)
    feats, obs = build_features(frame, market, apply_lag)

    pct, nobs, used_fb = {}, {}, {}
    for ind in specs:
        if not ind.scored:
            continue
        x = feats[ind.key].to_numpy(dtype=float)
        if ind.direction == "low":
            x = -x
        p, n = rolling_percentile(x, window, min_periods)
        fb = np.zeros(len(p), dtype=bool)
        if ind.fallback and ind.fallback in feats:
            # 이력 부족으로 백분위가 없는 달만 대체 지표의 '자기 이력 안 순위'로 채운다(수준을 이어 붙이지 않음).
            y = feats[ind.fallback].to_numpy(dtype=float)
            if ind.direction == "low":
                y = -y
            p2, n2 = rolling_percentile(y, window, min_periods)
            fb = np.isnan(p) & ~np.isnan(p2)
            p = np.where(fb, p2, p)
            n = np.where(fb, n2, n)
        pct[ind.key], nobs[ind.key], used_fb[ind.key] = p, n, fb
    pct = pd.DataFrame(pct, index=frame.index)
    nobs = pd.DataFrame(nobs, index=frame.index)
    fallback_used = pd.DataFrame(used_fb, index=frame.index)

    pillars, cov = {}, {}
    for p in PILLAR_LABELS:
        members = [i for i in specs if i.pillar == p and i.scored]
        if not members:
            continue
        total = sum(i.weight for i in members)
        num = pd.Series(0.0, index=frame.index)
        avail = pd.Series(0.0, index=frame.index)
        for i in members:
            m = pct[i.key].notna()
            num[m] += pct[i.key][m] * i.weight
            avail[m] += i.weight
        c = avail / total
        pillars[p] = (num / avail.replace(0, np.nan)).where(c >= min_pillar_coverage - 1e-12)
        cov[p] = c * 100.0
    pillars = pd.DataFrame(pillars)
    cov = pd.DataFrame(cov)

    num = pd.Series(0.0, index=frame.index)
    eff = pd.Series(0.0, index=frame.index)
    for p, w in weights.items():
        if w <= 0:
            continue
        m = pillars[p].notna()
        ew = w * cov[p] / 100.0
        num[m] += pillars[p][m] * ew[m]
        eff[m] += ew[m]
    heat = (num / eff.replace(0, np.nan)).where(eff >= min_heat_coverage - 1e-12)

    scores = pd.DataFrame({
        "date": frame["date"],
        "market_heat": heat,
        "credit_stress": pillars["credit_stress"],
        "momentum": pillars["momentum"],
        "heat_coverage_pct": eff * 100.0,
        "stress_coverage_pct": cov["credit_stress"],
        "momentum_coverage_pct": cov["momentum"],
    }, index=frame.index)
    scores["heat_chg_3m"] = scores["market_heat"] - scores["market_heat"].shift(3)
    scores["stress_chg_3m"] = scores["credit_stress"] - scores["credit_stress"].shift(3)

    params = dict(window=window, min_periods=min_periods, apply_lag=apply_lag,
                  min_pillar_coverage=min_pillar_coverage, min_heat_coverage=min_heat_coverage)
    return MarketResult(market, params, frame, feats, obs, pct, nobs, pillars, cov, scores, weights, specs,
                        fallback_used)


def export_frame(result: MarketResult) -> pd.DataFrame:
    """CSV 다운로드용: 원천값(관측월 기준)·정렬값·백분위·축·종합 점수를 한 표로."""
    out = result.scores.copy()
    for p in result.pillars.columns:
        out[f"pillar_{p}"] = result.pillars[p]
        out[f"pillar_cov_{p}"] = result.pillar_cov[p]
    for c in result.features.columns:
        out[f"aligned_{c}"] = result.features[c]
    for c in result.pct.columns:
        out[f"pct_{c}"] = result.pct[c]
    for c in result.frame.columns:
        if c != "date":
            out[f"raw_{c}"] = result.frame[c]
    out.insert(0, "month", out.index.astype(str))
    out.insert(1, "market", result.market)
    out.attrs["params"] = result.params
    return out.reset_index(drop=True)


def redundancy(result: MarketResult, threshold: float = 0.8, min_overlap: int = 36) -> pd.DataFrame:
    """지표 간 순위상관(스피어만)이 높은 쌍 = 같은 현상의 중복 반영 가능성(설계서 4.4, 레드팀 5번)."""
    keys = [k for k in result.pct.columns if result.pct[k].notna().sum() >= min_overlap]
    label = {i.key: (i.label, PILLAR_LABELS[i.pillar]) for i in result.specs}
    rows = []
    for a_i, a in enumerate(keys):
        for b in keys[a_i + 1:]:
            pair = result.features[[a, b]].dropna()
            if len(pair) < min_overlap:
                continue
            rho = pair[a].rank().corr(pair[b].rank())
            if pd.notna(rho) and abs(rho) >= threshold:
                rows.append({"지표 A": label[a][0], "축 A": label[a][1], "지표 B": label[b][0],
                             "축 B": label[b][1], "스피어만 ρ": round(float(rho), 3), "겹친 개월": len(pair)})
    return pd.DataFrame(rows, columns=["지표 A", "축 A", "지표 B", "축 B", "스피어만 ρ", "겹친 개월"])


@dataclass
class Quality:
    grade: str
    score: float
    reasons: List[str]

    @property
    def usable(self) -> bool:
        return self.grade in ("A", "B")


def assess_quality(result: MarketResult, report=None, today: Optional[pd.Timestamp] = None) -> Quality:
    """데이터 신뢰도(0~100). 과열·스트레스 커버리지, 이력 깊이, 최신성, 입력 결함을 함께 본다."""
    lt = result.latest()
    reasons: List[str] = []
    heat_cov = lt["heat_coverage_pct"] or 0.0
    stress_cov = lt["stress_coverage_pct"] or 0.0
    s_cov = min(heat_cov, 100) / 100 * 40 + min(stress_cov, 100) / 100 * 20
    if lt["market_heat"] is None:
        reasons.append("최신 월 시장 과열 지수 미산출" + (f"(마지막 산출 월 {lt['last_heat_month']})" if lt["last_heat_month"] else ""))
    if lt["credit_stress"] is None:
        reasons.append("최신 월 신용 스트레스 미산출")
    window = int(result.params["window"])
    last_n = [int(result.nobs[k].iloc[-1]) for k in result.nobs.columns if result.pct[k].notna().iloc[-1]]
    depth = float(np.median(last_n)) / window if last_n else 0.0
    s_depth = min(depth, 1.0) * 20
    if depth < 0.75:
        reasons.append(f"비교 이력이 짧음(사용 지표 표본 중앙값 {int(depth * window)}개월 / 창 {window}개월) → 백분위가 불안정")
    today = pd.Timestamp.today() if today is None else pd.Timestamp(today)
    stale_n = (today.to_period("M") - result.latest_month).n
    s_fresh = 10 if stale_n <= 1 else 6 if stale_n <= 3 else 2 if stale_n <= 6 else 0
    if stale_n > 1:
        reasons.append(f"기준월 {result.latest_month}이 오늘({today.date()}) 기준 {stale_n}개월 전 — 그 사이 공개된 값은 반영되지 않음")
    s_issue = 10
    # 지표별 최신성(레드팀 지적): 발표 시차를 감안해도 기준월에 있어야 할 값이 없으면 '갱신 지연'으로 감점.
    stale = []
    last = result.latest_month
    for ind in result.specs:
        if not ind.scored or ind.raw_column not in result.frame or result.frame[ind.raw_column].notna().sum() == 0:
            continue
        expected = last - ind.lag_months - (2 if ind.freq == "Q" else 0)
        o = result.obs_month[ind.key].iloc[-1]
        o = None if o is None or (isinstance(o, float) and np.isnan(o)) else o
        if o is None or pd.Period(o, freq="M") < expected:
            stale.append(f"{ind.label}(마지막 {o or '없음'}, 기대 {expected} 이후)")
    missing = [ind.label for ind in result.specs if ind.scored and
               (ind.raw_column not in result.frame or result.frame[ind.raw_column].notna().sum() == 0)]
    if missing:   # 점수에는 커버리지로 이미 반영됨 — 여기서는 무엇이 빠졌는지 명시만
        reasons.append(f"미보유 지표 {len(missing)}개(커버리지로 반영): " + ", ".join(missing))
    if stale:
        s_issue -= min(6, 2 * len(stale))
        reasons.append("갱신 지연 지표 " + str(len(stale)) + "개: " + "; ".join(stale))
    if report is not None:
        recent_gaps = [g for g in report.gap_months if pd.Period(g, freq="M") > result.latest_month - window]
        if report.n_cell_issues:
            s_issue -= min(5, report.n_cell_issues)
            reasons.append(f"해석 불가 셀 {report.n_cell_issues}개")
        if recent_gaps:
            s_issue -= min(5, len(recent_gaps))
            reasons.append(f"비교 창 안 월 결측 {len(recent_gaps)}개")
        s_issue = max(s_issue, 0)
    score = round(s_cov + s_depth + s_fresh + s_issue, 1)
    grade = "A" if score >= 85 else "B" if score >= 70 else "C" if score >= 50 else "D"
    if lt["market_heat"] is None or lt["credit_stress"] is None:
        grade = "D" if grade in ("C", "D") else "C"
    if not reasons:
        reasons.append("주요 결함 없음(단, 원천 정의·빈티지·구조 변화는 프로그램이 검증할 수 없음)")
    return Quality(grade, score, reasons)
