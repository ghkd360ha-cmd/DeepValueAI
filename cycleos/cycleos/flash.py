"""기준월 이후 '속보' — 채점에는 넣지 않고 참고로만 보여 주는 가격 지표(레드팀 지적 3번 대응).

왜 채점에 넣지 않는가
- 기준월은 핵심 월간표(ECOS PER·종가·신용융자·거래대금)의 마지막 공개 월로 고정한다.
  가격 지표만 한 달 앞당겨 섞으면 '같은 시점 비교'가 깨지고(가격 축만 최신, 신용·심리는 지난달), 과열 지수의 의미가 흐려진다.
- 대신 사용자가 KRX에서 받은 일별 파일(data/real/krx_daily.csv)로 기준월 이후 '완결된' 달의 PER·PBR·200일선 괴리율과
  그 값이 120개월 비교 창에서 어디쯤인지(원값 백분위)를 따로 보여 준다.
- 검증: KRX 일별 종가로 계산한 200일선 괴리율은 ECOS 기반 값과 193개월 완전 일치, PER도 ECOS와 일치(2026-12-02 확인).
"""
from __future__ import annotations

from pathlib import Path
from typing import List, Optional

import numpy as np
import pandas as pd

from .engine import MarketResult

DAILY = Path(__file__).resolve().parents[1] / "data" / "real" / "krx_daily.csv"


def _pct(hist: pd.Series, x: float) -> float:
    h = hist.dropna().to_numpy()
    return float(100.0 * ((h < x).sum() + 0.5 * (h == x).sum()) / len(h))


def flash_kr(result: MarketResult, daily_path: Path = DAILY, today: Optional[pd.Timestamp] = None) -> pd.DataFrame:
    """기준월 이후 완결된 달의 속보 표. 데이터가 없으면 빈 표."""
    cols = ["월", "말일", "KOSPI 종가", "200일선 괴리율(%)", "괴리율 원값 백분위", "PER", "PER 원값 백분위", "PBR", "PBR 원값 백분위"]
    if result.market != "KR" or not Path(daily_path).exists():
        return pd.DataFrame(columns=cols)
    d = pd.read_csv(daily_path, index_col=0, parse_dates=True).sort_index()
    if "close" not in d:
        return pd.DataFrame(columns=cols)
    today = pd.Timestamp.today() if today is None else pd.Timestamp(today)
    dev = (d["close"] / d["close"].rolling(200, min_periods=200).mean() - 1) * 100
    asof = result.latest_month
    window = int(result.params["window"])
    rows = []
    for m in pd.period_range(asof + 1, today.to_period("M") - 1, freq="M"):   # 완결된 달만
        dm = d[d.index.to_period("M") == m]
        if dm.empty:
            continue
        t = dm.index[-1]
        row = {"월": str(m), "말일": str(t.date()), "KOSPI 종가": float(dm["close"].iloc[-1]),
               "200일선 괴리율(%)": None if pd.isna(dev[t]) else round(float(dev[t]), 2)}
        # 비교 창: 기준월까지의 기존 월별 값(최근 window−1개월) + 이번 속보 값
        for key, col, feat in (("괴리율 원값 백분위", "200일선 괴리율(%)", "kospi_vs_200dma_pct"),
                               ("PER 원값 백분위", "PER", "kospi_per"), ("PBR 원값 백분위", "PBR", "kospi_pbr")):
            if col in ("PER", "PBR"):
                v = dm[col.lower()].iloc[-1] if col.lower() in dm else np.nan
                row[col] = None if pd.isna(v) else float(v)
            x = row[col]
            hist = result.features[feat].loc[:asof].dropna().tail(window - 1) if feat in result.features else pd.Series(dtype=float)
            row[key] = None if x is None or len(hist) < 35 else round(_pct(pd.concat([hist, pd.Series([x])]), x), 1)
        rows.append(row)
    return pd.DataFrame(rows, columns=cols)


def flash_lines(df: pd.DataFrame) -> List[str]:
    if df.empty:
        return []
    out = []
    for _, r in df.iterrows():
        out.append(f"- **{r['월']}(채점 제외, {r['말일']} 종가 {r['KOSPI 종가']:,.2f})**: 200일선 괴리율 {r['200일선 괴리율(%)']:+.2f}% "
                   f"(원값 백분위 {r['괴리율 원값 백분위']}) · PER {r['PER']} (원값 백분위 {r['PER 원값 백분위']}) · "
                   f"PBR {r['PBR']} (원값 백분위 {r['PBR 원값 백분위']})")
    return out
