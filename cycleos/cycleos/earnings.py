"""이익 사이클(책 6장)과 정상화 밸류에이션 — '이익 정점에서 후행 PER이 가장 싸 보인다'는 착시를 측정한다.

정의(교과서적, Shiller CAPE와 같은 방식)
  역산 이익          E_t      = 지수_t ÷ 후행 PER_t               (지수 포인트 단위의 후행 12개월 이익)
  실질 이익          e_t      = E_t ÷ CPI_(t−1)                   (CPI는 다음 달 초 발표 → 1개월 시차)
  정상화 이익        ē_t      = 최근 120개월 e 의 평균              (10년, 경기 한 바퀴 이상)
  정상화 PER(CAPE)   CAPE_t   = (지수_t ÷ CPI_(t−1)) ÷ ē_t
  이익 사이클 위치   G_t      = e_t ÷ ē_t = CAPE_t ÷ PER_t        (현재 이익이 10년 평균의 몇 배인가)

해석
  - G 가 1보다 크게 높으면 이익이 평소보다 크게 부풀어 있다 → 후행 PER은 '싸 보이는' 쪽으로 왜곡된다.
  - 한국 PER은 KRX 시점 값(당시 공개된 실적 기준)이라 미국 Shiller 이익처럼 추가 공개 시차를 두지 않는다.
  - 10년 창은 미국(Shiller CAPE)과 같게 미리 정했다(사후 조정 금지). 한국 PER 이력이 2004-01부터라 CAPE는 2013-12부터 나온다.
한계
  - 지수 구성 변화(신규 상장 대형주 등)가 '지수 포인트 이익'에 섞인다. 반도체처럼 소수 종목이 이익을 좌우하면 G가 크게 출렁인다.
  - 10년 평균에도 구조적 이익 성장이 있으면 CAPE는 장기적으로 높게 나온다 → 엔진은 수준이 아니라 자기 과거 대비 순위로 쓴다.
"""
from __future__ import annotations

from typing import Dict, Optional

import numpy as np
import pandas as pd

YEARS = 10
CPI_LAG = 1


def implied_earnings(index_level: pd.Series, pe: pd.Series) -> pd.Series:
    pe = pd.to_numeric(pe, errors="coerce")
    return (pd.to_numeric(index_level, errors="coerce") / pe.where(pe > 0)).rename("eps_index_pts")


def cape(index_level: pd.Series, pe: pd.Series, cpi: pd.Series, years: int = YEARS,
         cpi_lag: int = CPI_LAG) -> pd.Series:
    """월별 정상화 PER. 입력은 같은 월 인덱스(PeriodIndex)여야 한다. 120개월 실질 이익이 모두 있어야 값이 나온다."""
    cpi_l = pd.to_numeric(cpi, errors="coerce").shift(cpi_lag)
    e_real = implied_earnings(index_level, pe) / cpi_l
    avg = e_real.rolling(12 * years, min_periods=12 * years).mean()
    out = (pd.to_numeric(index_level, errors="coerce") / cpi_l) / avg
    return out.where(avg > 0).rename("cape")


def cycle_position(index_level: pd.Series, pe: pd.Series, cpi: pd.Series, years: int = YEARS,
                   cpi_lag: int = CPI_LAG) -> pd.Series:
    """현재 실질 이익 ÷ 10년 평균 실질 이익(= CAPE ÷ PER)."""
    cpi_l = pd.to_numeric(cpi, errors="coerce").shift(cpi_lag)
    e_real = implied_earnings(index_level, pe) / cpi_l
    avg = e_real.rolling(12 * years, min_periods=12 * years).mean()
    return (e_real / avg).where(avg > 0).rename("earnings_vs_norm")


def us_cycle_position(sh: pd.DataFrame, years: int = YEARS, e_lag: int = 3) -> pd.Series:
    """Shiller 자료: 이익 공개 시차 3개월(E(t−3))을 둔 실질 이익 ÷ 10년 평균."""
    e_real = (sh["earnings"] / sh["cpi"]).shift(e_lag)
    avg = (sh["earnings"] / sh["cpi"]).rolling(12 * years, min_periods=12 * years).mean().shift(e_lag)
    return (e_real / avg).rename("earnings_vs_norm")


def long_percentile(hist: pd.Series, x: Optional[float]) -> Optional[float]:
    """전체 이력(확장 창) 대비 midrank 백분위 — 120개월 창의 '기준선 이동'을 보완하는 참고값."""
    if x is None or not np.isfinite(x):
        return None
    h = pd.to_numeric(hist, errors="coerce").dropna().to_numpy()
    if len(h) < 36:
        return None
    return float(100.0 * ((h < x).sum() + 0.5 * (h == x).sum()) / len(h))


def gauge_text(g: Optional[float]) -> str:
    if g is None or not np.isfinite(g):
        return "계산 불가(10년 이익 이력 필요)"
    if g >= 1.5:
        return f"현재 이익이 10년 평균의 {g:.1f}배 — 이익이 크게 부풀어 있어 후행 PER이 '싸 보이는' 착시가 큽니다(6장)."
    if g >= 1.2:
        return f"현재 이익이 10년 평균의 {g:.1f}배 — 평소보다 높은 이익. 후행 PER을 할인해서 보세요."
    if g <= 0.8:
        return f"현재 이익이 10년 평균의 {g:.1f}배 — 이익이 눌려 있어 후행 PER이 '비싸 보이는' 착시가 있을 수 있습니다."
    return f"현재 이익이 10년 평균의 {g:.1f}배 — 보통 수준."


def summary(result, cycle: Optional[pd.Series], long_hist: Optional[Dict[str, pd.Series]] = None) -> Dict[str, object]:
    """요약 화면용: 이익 위치, 후행 PER·정상화 PER, 120개월·장기 백분위."""
    m = result.market
    feats = result.features
    pe_key, cape_key = ("kospi_per", "kospi_cape") if m == "KR" else (None, "cape")
    out: Dict[str, object] = {"market": m}
    g = None
    if cycle is not None and len(cycle.dropna()):
        c = cycle.reindex(result.frame.index)
        g = c.iloc[-1]
        g = None if pd.isna(g) else float(g)
    out["gauge"] = g
    out["gauge_text"] = gauge_text(g)
    if pe_key and pe_key in feats:
        v = feats[pe_key].iloc[-1]
        out["pe"] = None if pd.isna(v) else float(v)
    if cape_key in feats:
        v = feats[cape_key].iloc[-1]
        out["cape"] = None if pd.isna(v) else float(v)
        p = result.pct[cape_key].iloc[-1] if cape_key in result.pct else np.nan
        out["cape_pct120"] = None if pd.isna(p) else float(p)
        if long_hist and cape_key in long_hist:
            out["cape_pct_long"] = long_percentile(long_hist[cape_key], out["cape"])
            out["cape_long_since"] = str(long_hist[cape_key].dropna().index[0])
    return out
