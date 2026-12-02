"""미국 공개 데이터(FRED) 수집 어댑터 — API 키 불필요한 fredgraph.csv 엔드포인트 사용.

주의
- FRED 기본 데이터는 '현재 빈티지'(수정 반영본)다. INDPRO·UNRATE 등은 과거 값이 수정되므로
  엄밀한 백테스트에는 ALFRED(빈티지) 데이터가 필요하다. 진단용 현재 값에는 영향이 작다.
- CAPE·선행 PER·일드갭·마진부채·AAII는 FRED에 없으므로 사용자 CSV로 보완한다.
- 네트워크 정책상 FRED에 접근하지 못하면 FredUnavailable을 던진다(앱은 CSV만으로 동작).
"""
from __future__ import annotations

import io
import urllib.request
from typing import Callable, Dict, Optional, Tuple

import numpy as np
import pandas as pd

URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}"


class FredUnavailable(RuntimeError):
    pass


# column: (series_id, 변환, 월집계, 분기 기준점)
SERIES: Dict[str, Tuple[str, str, str, Optional[str]]] = {
    "baa_spread_bp": ("BAA10Y", "x100", "last", None),
    "nfci": ("NFCI", "none", "last", None),
    "bus_loan_delinq_pct": ("DRBLACBS", "none", "last", "end"),
    "sloos_net_tightening_pct": ("DRTSCILM", "none", "last", "start"),
    "indpro_yoy_pct": ("INDPRO", "yoy", "last", None),
    "unrate_pct": ("UNRATE", "none", "last", None),
    "policy_rate_pct": ("FEDFUNDS", "none", "last", None),
    "home_price_yoy_pct": ("CSUSHPINSA", "yoy", "last", None),
    "spx_vs_200dma_pct": ("SP500", "dma200", "last", None),
}


def http_get(url: str, timeout: float = 20.0) -> str:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:  # noqa: S310 (고정 https 호스트)
            return resp.read().decode("utf-8")
    except Exception as exc:  # 네트워크·프록시·HTTP 오류 일괄
        raise FredUnavailable(f"FRED 접속 실패: {exc}") from exc


def parse_fred_csv(text: str) -> pd.Series:
    df = pd.read_csv(io.StringIO(text), dtype=str)
    if df.shape[1] < 2:
        raise ValueError("FRED CSV 형식이 아닙니다.")
    dcol, vcol = df.columns[0], df.columns[1]
    dates = pd.to_datetime(df[dcol], format="%Y-%m-%d", errors="coerce")
    vals = pd.to_numeric(df[vcol].replace(".", np.nan), errors="coerce")
    s = pd.Series(vals.to_numpy(), index=dates).dropna()
    s = s[s.index.notna()].sort_index()
    if s.empty:
        raise ValueError("FRED 시계열에 유효한 값이 없습니다.")
    return s


def to_monthly(s: pd.Series, transform: str, how: str, q_anchor: Optional[str]) -> pd.Series:
    if transform == "dma200":
        s = (s / s.rolling(200, min_periods=200).mean() - 1.0) * 100.0
        s = s.dropna()
    per = s.index.to_period("M")
    m = s.groupby(per).last() if how == "last" else s.groupby(per).mean()
    if q_anchor == "end":
        m.index = m.index.asfreq("Q").asfreq("M", how="end")
    if transform == "x100":
        m = m * 100.0
    elif transform == "yoy":
        full = m.reindex(pd.period_range(m.index.min(), m.index.max(), freq="M"))
        m = (full / full.shift(12) - 1.0) * 100.0
    return m.dropna()


def build_us_frame(fetch: Callable[[str], str] = http_get, columns=None) -> Tuple[pd.DataFrame, Dict[str, str]]:
    """FRED에서 미국 지표 일부를 받아 data_io.load_frame에 넣을 수 있는 DataFrame으로."""
    cols = list(SERIES) if columns is None else list(columns)
    out, prov = {}, {}
    for col in cols:
        sid, tr, how, qa = SERIES[col]
        out[col] = to_monthly(parse_fred_csv(fetch(URL.format(sid=sid))), tr, how, qa)
        prov[col] = f"FRED {sid}"
    df = pd.DataFrame(out).sort_index()
    df.insert(0, "date", df.index.astype(str))
    return df.reset_index(drop=True), prov


# 부채/GDP(연준 Z.1 금융계정, 분기). Greenwood·Hanson·Shleifer·Sørensen(2022) 'R-zone'의 신용 측정과 같은 정의:
# 3년간 (부채/GDP) 변화. 부채 단위는 백만 달러(수준), GDP는 십억 달러(연율) → 비율(%) = 부채/1000/GDP×100.
DEBT_SERIES: Dict[str, str] = {
    "bus_debt_gdp_pct": "BCNSDODNS",   # 비금융 법인 부채증권+대출
    "hh_debt_gdp_pct": "CMDEBT",       # 가계·비영리 신용시장 부채
}


def debt_to_gdp(fetch: Callable[[str], str] = http_get) -> Tuple[pd.DataFrame, Dict[str, str]]:
    gdp = parse_fred_csv(fetch(URL.format(sid="GDP")))
    gdp.index = gdp.index.to_period("Q")
    out, prov = {}, {}
    for col, sid in DEBT_SERIES.items():
        d = parse_fred_csv(fetch(URL.format(sid=sid)))
        d.index = d.index.to_period("Q")
        r = (d / 1000.0 / gdp * 100.0).dropna()
        r.index = r.index.asfreq("M", how="end")        # 분기 말 월에 기록(관측월 기준)
        out[col] = r
        prov[col] = f"FRED {sid} ÷ GDP (Z.1, 분기)"
    df = pd.DataFrame(out).sort_index()
    df.insert(0, "date", df.index.astype(str))
    return df.reset_index(drop=True), prov


# BIS 총신용(대출+채무증권, % of GDP, 단절 조정) — FRED 재배포. Greenwood 외(2022)가 쓴 IMF GDD·BIS 총신용과 같은 개념.
BIS_SERIES: Dict[str, Dict[str, str]] = {
    "KR": {"bus_debt_gdp_pct": "QKRNAM770A", "hh_debt_gdp_pct": "QKRHAM770A"},
    "US": {"bus_debt_gdp_pct": "QUSNAM770A", "hh_debt_gdp_pct": "QUSHAM770A"},
}


def bis_credit_gdp(country: str, fetch: Callable[[str], str] = http_get) -> Tuple[pd.DataFrame, Dict[str, str]]:
    """분기 값을 분기말 월에 기록한 DataFrame(date 열 포함)."""
    out, prov = {}, {}
    for col, sid in BIS_SERIES[country].items():
        s = parse_fred_csv(fetch(URL.format(sid=sid)))
        s.index = s.index.to_period("Q").asfreq("M", how="end")
        out[col] = s
        prov[col] = f"BIS 총신용 % of GDP (FRED {sid}, 분기, 단절 조정)"
    df = pd.DataFrame(out).sort_index()
    df.insert(0, "date", df.index.astype(str))
    return df.reset_index(drop=True), prov


def combine(primary: pd.DataFrame, secondary: pd.DataFrame) -> pd.DataFrame:
    """load_frame 결과 2개 결합: primary(사용자 CSV) 우선, 비어 있는 칸만 secondary(FRED)로 채움."""
    # 과거 쪽으로는 이력을 늘릴 수 있지만, 기준월은 primary(사용자 데이터)의 마지막 월을 넘지 않는다.
    # (넘으면 밸류에이션이 비어 있는 '최신 월'이 생겨 과열 지수가 미산출되는 결함 — v0.3.2 수정)
    full = pd.period_range(min(primary.index.min(), secondary.index.min()), primary.index.max(), freq="M")
    a = primary.drop(columns="date").reindex(full)
    b = secondary.drop(columns="date").reindex(full)
    out = a.combine_first(b)[a.columns]
    out.insert(0, "date", full.to_timestamp(how="end").normalize())
    out.index.name = "month"
    return out
