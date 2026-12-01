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
    df = df[df["close"] > 0].reset_index(drop=True)
    return repair_ohlc(df)


def repair_ohlc(df: pd.DataFrame, tol: float = 0.005) -> pd.DataFrame:
    """수정주가 반올림 오차 보정: 종가·시가가 고가~저가를 0.5% 이내로 벗어나면 고가·저가를 넓힌다.
    (네이버 수정주가는 고가·저가·종가를 따로 반올림해 1~2원 어긋나는 날이 있다.)
    거래정지일(시가·고가·저가 0)은 그대로 둔다. 0.5%를 넘는 불일치는 고치지 않고 그대로 둬서 검사에서 드러나게 한다."""
    d = df.copy()
    live = (d["high"] > 0) & (d["low"] > 0)
    hi = d[["high", "close"] + (["open"] if "open" in d else [])].max(axis=1)
    lo = d[["low", "close"] + (["open"] if "open" in d else [])].min(axis=1)
    small = live & (hi <= d["high"] * (1 + tol)) & (lo >= d["low"] * (1 - tol))
    d.loc[small, "high"] = hi[small]
    d.loc[small, "low"] = lo[small]
    d.attrs["repaired_rows"] = int((small & ((hi != df["high"]) | (lo != df["low"]))).sum())
    return d


def fetch_many(codes: list[str], pause: float = 0.25, progress=None) -> tuple[dict[str, pd.DataFrame], dict[str, str]]:
    ok, err = {}, {}
    for i, c in enumerate(codes):
        if progress:
            progress(i / max(len(codes), 1), c)
        try:
            ok[c], _ = drop_intraday_bar(fetch_daily(c))
        except Exception as exc:            # 네트워크·형식 오류는 종목별로 기록하고 계속
            err[c] = str(exc)
        time.sleep(pause)
    return ok, err


# ---------------------------------------------------------------------------
# 한국 시간 (윈도우에는 시간대 DB가 없어 tzdata가 없으면 ZoneInfo가 실패 → 고정 +9시간으로 대체)
# ---------------------------------------------------------------------------
def kst_now():
    from datetime import datetime, timedelta, timezone
    try:
        from zoneinfo import ZoneInfo
        return datetime.now(ZoneInfo("Asia/Seoul"))
    except Exception:
        return datetime.now(timezone(timedelta(hours=9)))


# ---------------------------------------------------------------------------
# 장중 미완성 봉 제거
# ---------------------------------------------------------------------------
def drop_intraday_bar(df: pd.DataFrame, now=None, close_hm: tuple[int, int] = (15, 40)) -> tuple[pd.DataFrame, bool]:
    """한국 장 마감(15:30) + 여유 10분 전에는 오늘 날짜 봉이 '현재가 기준 미완성 봉'이다.
    손절 판정을 미완성 봉으로 하면 장중 흔들림에 반응하게 되므로 제거한다."""
    now = now or kst_now()
    if len(df) and pd.Timestamp(df["date"].iloc[-1]).date() == now.date() and (now.hour, now.minute) < close_hm:
        return df.iloc[:-1].reset_index(drop=True), True
    return df, False


# ---------------------------------------------------------------------------
# 종목명 → 종목코드 (KRX 정보데이터시스템 종목 검색, 로그인 불필요)
# ---------------------------------------------------------------------------
KRX_URL = "https://data.krx.co.kr/comm/bldAttendant/getJsonData.cmd"
KRX_HEADERS = {"User-Agent": "Mozilla/5.0", "Referer": "https://data.krx.co.kr/contents/MDC/MDI/outerLoader/index.cmd"}
# 증권사 화면 표기와 KRX 정식 종목명이 다른 경우
ALIASES = {"삼성SDS": "삼성에스디에스", "삼성에스디에스": "삼성에스디에스", "KT&G": "KT&G"}


def _norm(s: str) -> str:
    return re.sub(r"[\s·.\-()]", "", str(s)).upper()


def krx_listing(timeout: int = 30) -> pd.DataFrame:
    r = requests.post(KRX_URL, data={"mktsel": "ALL", "searchText": "", "bld": "dbms/comm/finder/finder_stkisu"},
                      headers=KRX_HEADERS, timeout=timeout)
    rows = r.json().get("block1", [])
    if not rows:
        raise ValueError("KRX 종목 목록을 받지 못했습니다.")
    df = pd.DataFrame(rows)[["short_code", "codeName", "marketCode"]]
    return df[df["marketCode"].isin(["STK", "KSQ", "KNX"])].reset_index(drop=True)


def resolve_codes(names: list[str], listing: pd.DataFrame | None = None) -> dict[str, dict]:
    """반환: {입력명: {"code": str|None, "matched": KRX명|None, "how": 정확|별칭|부분(유일)|후보 여러 개|없음, "candidates": [...]}}
    부분 일치는 후보가 하나일 때만 자동 채택한다(오매칭 방지)."""
    lst = listing if listing is not None else krx_listing()
    key = lst.assign(n=lst["codeName"].map(_norm))
    out = {}
    for name in names:
        n = _norm(ALIASES.get(str(name).strip(), name))
        if re.fullmatch(r"\d{6}", n):
            out[name] = {"code": n, "matched": None, "how": "이미 코드", "candidates": []}
            continue
        ex = key[key["n"] == n]
        if len(ex) == 1:
            how = "별칭" if str(name).strip() in ALIASES else "정확"
            out[name] = {"code": ex["short_code"].iat[0], "matched": ex["codeName"].iat[0], "how": how, "candidates": []}
            continue
        part = key[key["n"].str.contains(n, regex=False)] if n else key.iloc[0:0]
        cands = (part["short_code"] + " " + part["codeName"]).head(8).tolist()
        if len(part) == 1:
            out[name] = {"code": part["short_code"].iat[0], "matched": part["codeName"].iat[0], "how": "부분(유일)", "candidates": cands}
        else:
            out[name] = {"code": None, "matched": None, "how": "후보 여러 개" if len(part) > 1 else "없음", "candidates": cands}
    return out
