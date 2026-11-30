"""시세 수집: 네이버 차트(https://fchart.stock.naver.com) 일봉. 수정주가, 최대 약 3,000거래일.

- 상장폐지 종목도 과거 시세(정리매매 포함)가 남아 있는 경우가 많다.
- 거래정지일은 시가·고가·저가가 0으로 온다 → 그대로 두고 backtest.prepare_bars가 '거래정지'로 처리한다.
- 공식 API가 아니므로 형식이 바뀌면 실패할 수 있다. 실패 시 CSV 업로드를 쓰면 된다.
"""
from __future__ import annotations

import re
import time

import pandas as pd
import requests

URL = "https://fchart.stock.naver.com/sise.nhn?symbol={code}&timeframe=day&count={count}&requestType=0"
INDEX = {"KOSPI": "KOSPI", "KOSDAQ": "KOSDAQ"}


def fetch_daily(code: str, count: int = 3000, timeout: int = 20) -> pd.DataFrame:
    """6자리 종목코드 또는 'KOSPI'/'KOSDAQ' → date,open,high,low,close,volume."""
    code = code.strip().upper()
    if not (re.fullmatch(r"\d{6}", code) or code in INDEX):
        raise ValueError(f"종목코드 형식이 아닙니다: {code}")
    text = requests.get(URL.format(code=INDEX.get(code, code), count=count), timeout=timeout,
                        headers={"User-Agent": "Mozilla/5.0"}).text
    rows = [r.split("|") for r in re.findall(r'data="([^"]+)"', text)]
    if not rows:
        raise ValueError(f"{code}: 시세를 받지 못했습니다(코드 확인 또는 서버 응답 변경).")
    df = pd.DataFrame(rows, columns=["date", "open", "high", "low", "close", "volume"])
    df["date"] = pd.to_datetime(df["date"], format="%Y%m%d")
    for c in ("open", "high", "low", "close", "volume"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df[df["close"] > 0].reset_index(drop=True)


def fetch_many(codes: list[str], pause: float = 0.25, progress=None) -> tuple[dict[str, pd.DataFrame], dict[str, str]]:
    ok, err = {}, {}
    for i, c in enumerate(codes):
        if progress:
            progress(i / max(len(codes), 1), c)
        try:
            ok[c] = fetch_daily(c)
        except Exception as exc:            # 네트워크·형식 오류는 종목별로 기록하고 계속
            err[c] = str(exc)
        time.sleep(pause)
    return ok, err
