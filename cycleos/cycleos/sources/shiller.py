"""Robert Shiller 'ie_data.xls'(shillerdata.com) 파서 — S&P 500 월간 가격·이익·CAPE·GS10.

함정: 날짜가 실수(2026.1 = 2026년 10월, 2026.01 = 1월)로 저장돼 있어 문자열 변환 시 10월이 1월로 둔갑한다.
→ 소수부 × 100 을 반올림해 월을 구하고, 0.1 → 10 으로 해석한다(소수 둘째 자리까지 고정 포맷).
P는 월중 일별 종가 평균(월말 값 아님), 최근 월 E는 미공개(NaN)이며 Shiller 추정이 섞일 수 있다.
"""
from __future__ import annotations

import io
import re
import urllib.request
from pathlib import Path
from typing import Union

import numpy as np
import pandas as pd

PAGE = "https://shillerdata.com/"
CACHE = Path(__file__).resolve().parents[2] / "data" / "raw_cache" / "shiller" / "ie_data.xls"
WARNINGS: list = []


def decimal_to_period(x: float) -> pd.Period:
    s = f"{float(x):.2f}"
    year, frac = s.split(".")
    month = int(frac)
    if not 1 <= month <= 12:
        raise ValueError(f"Shiller 날짜 해석 불가: {x}")
    return pd.Period(year=int(year), month=month, freq="M")


def download(refresh: bool = False) -> Path:
    if CACHE.exists() and not refresh:
        return CACHE
    try:
        html = urllib.request.urlopen(PAGE, timeout=30).read().decode("utf-8", "ignore")  # noqa: S310
        m = re.search(r'href="(//img1\.wsimg\.com/[^"]+/ie_data\.xls[^"]*)"', html)
        if not m:
            raise RuntimeError("shillerdata.com 에서 ie_data.xls 링크를 찾지 못했습니다.")
        data = urllib.request.urlopen("https:" + m.group(1), timeout=60).read()  # noqa: S310
    except Exception as exc:
        if CACHE.exists():
            WARNINGS.append(f"Shiller 갱신 실패({type(exc).__name__}: {str(exc)[:120]})→이전 파일 사용")
            return CACHE
        raise
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    CACHE.write_bytes(data)
    return CACHE


def parse(source: Union[str, Path, bytes]) -> pd.DataFrame:
    raw = pd.read_excel(io.BytesIO(source) if isinstance(source, bytes) else source, sheet_name="Data", header=None)
    hdr = None
    for i in range(15):
        if str(raw.iloc[i, 0]).strip() == "Date":
            hdr = i
            break
    if hdr is None:
        raise ValueError("Shiller Data 시트 형식이 예상과 다릅니다(헤더 'Date' 없음).")
    body = raw.iloc[hdr + 1:]
    body = body[pd.to_numeric(body[0], errors="coerce").notna()]
    num = lambda c: pd.to_numeric(body[c], errors="coerce").to_numpy(dtype=float)
    idx = pd.PeriodIndex([decimal_to_period(v) for v in body[0]], freq="M")
    out = pd.DataFrame({"price": num(1), "dividend": num(2), "earnings": num(3), "cpi": num(4),
                        "gs10": num(6), "cape": num(12)}, index=idx)
    # 각주(예: "Nov price is Nov 12th close") → 마지막 월은 월중 값(미완성)
    notes = " ".join(str(v) for v in raw.iloc[hdr + 1:].astype(str).to_numpy().ravel())
    out.attrs["partial_last"] = bool(re.search(r"price is .*close", notes, re.I))
    if out.index.duplicated().any():
        raise ValueError("Shiller 날짜 중복 — 날짜 해석 오류 가능")
    full = pd.period_range(out.index.min(), out.index.max(), freq="M")
    if len(full) != len(out):
        raise ValueError("Shiller 월 누락 — 날짜 해석 오류 가능")
    return out
