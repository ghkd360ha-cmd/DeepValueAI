"""KRX Open API 수집기 — 유가증권(KOSPI) 종목별 일별매매정보 → 월별 '상승/하락 종목 비율'(시장 폭).

확인한 사실(openapi.krx.co.kr 공식 명세, 2026-12-02)
- 지수·주식 API 응답에 **PER·PBR 항목은 없다**. 지수: 종가·등락률·거래량·거래대금·시가총액. 주식: 종목별 종가·등락률·거래량 등.
  → KOSPI PBR 이력은 이 API로 받을 수 없다(정보데이터시스템 [11004] 화면 다운로드 + tools/krx_to_manual.py 사용).
- 데이터 제공: 2010-01-04 이후. 호출 1회 = 하루치(basDd=YYYYMMDD). 인증키는 HTTP 헤더 AUTH_KEY.
- 이용약관: 키 1개당 1일 10,000회 이하, 키 유효기간 1년(연장 가능).

이 모듈이 채우는 지표: registry의 adv_decl_ratio(레버리지·심리 축, 가중치 0.7) — v0.3까지 비어 있던 열.
  정의: 월중 각 거래일의 (상승 종목 수 ÷ 하락 종목 수)의 평균. 거래량 0(거래정지) 종목은 제외. 보합은 분자·분모 모두 제외.

키 처리
- 키는 환경변수 KRX_API_KEY 에서만 읽는다. 캐시 파일 이름·내용, provenance 에 키를 쓰지 않는다.
- 캐시: data/raw_cache/krx/stk_bydd_trd/YYYYMMDD.json (응답 본문만). 이미 받은 날은 다시 부르지 않으므로
  최초 1회(2010~현재 약 4,300 거래일 + 휴일 호출)만 오래 걸리고, 이후 매월 갱신은 20여 회 호출로 끝난다.
- 한 번 실행에서 MAX_CALLS(기본 9,000)회를 넘기면 멈추고 다음 날 이어 받는다(1일 한도 10,000 보호).
"""
from __future__ import annotations

import json
import os
import sys
import time
import urllib.error
import urllib.request
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

BASE = "https://data-dbg.krx.co.kr/svc/apis/"
SAMPLE_BASE = "https://data-dbg.krx.co.kr/svc/sample/apis/"
# 공식 명세 페이지에 공개된 '샘플 인증키'(샘플 URL 전용, 10행만 반환). 실제 데이터 수집에는 쓸 수 없다.
SAMPLE_KEY = "74D1B99DFBF345BBA3FB4476510A4BED4C78D13A"
API = "sto/stk_bydd_trd"
FIRST_DAY = date(2010, 1, 4)
CACHE = Path(__file__).resolve().parents[2] / "data" / "raw_cache" / "krx"
MAX_CALLS = 9000
MIN_DAYS_PER_MONTH = 10


class KrxError(RuntimeError):
    pass


def _key() -> Optional[str]:
    k = os.environ.get("KRX_API_KEY", "").strip()
    return k or None


def http_get(url: str, key: str, timeout: float = 20.0) -> dict:
    req = urllib.request.Request(url, headers={"AUTH_KEY": key})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:   # noqa: S310 (고정 https 호스트)
            body = r.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", "replace")
        raise KrxError(f"HTTP {exc.code}: {body[:200]}") from exc
    except Exception as exc:  # 네트워크·프록시
        raise KrxError(f"KRX 접속 실패: {exc}") from exc
    data = json.loads(body)
    if "OutBlock_1" not in data:
        raise KrxError(f"예상하지 못한 응답: {body[:200]}")    # 예: {"respMsg":"Unauthorized Key","respCode":"401"}
    return data


def breadth_of_day(rows: List[dict]) -> Optional[Tuple[int, int, float]]:
    """(상승 수, 하락 수, 상승/하락). 하락이 0이거나 데이터가 없으면 None."""
    up = down = 0
    for r in rows:
        try:
            vol = float(str(r.get("ACC_TRDVOL", "0")).replace(",", "") or 0)
            fr = float(str(r.get("FLUC_RT", "")).replace(",", ""))
        except ValueError:
            continue
        if vol <= 0:
            continue
        up += fr > 0
        down += fr < 0
    if down == 0:
        return None
    return up, down, up / down


def _weekdays(start: date, end: date):
    d = start
    while d <= end:
        if d.weekday() < 5:
            yield d
        d += timedelta(days=1)


class Collector:
    def __init__(self, key: Optional[str] = None, fetch: Callable[[str, str], dict] = http_get,
                 cache: Path = CACHE, base: str = BASE, max_calls: int = MAX_CALLS, pause: float = 0.05):
        self.key = key or _key()
        if not self.key:
            raise KrxError("KRX_API_KEY 환경변수가 없습니다(openapi.krx.co.kr 에서 발급 → 'API 이용신청'에서 '유가증권 일별매매정보' 승인 필요).")
        self.fetch, self.cache, self.base = fetch, cache / API.replace("/", "_"), base
        self.max_calls, self.pause, self.calls = max_calls, pause, 0

    def day(self, d: date, today: Optional[date] = None) -> Optional[List[dict]]:
        """하루치 행. 캐시 우선. 호출 한도에 닿으면 None(미수집)."""
        today = today or date.today()
        f = self.cache / f"{d:%Y%m%d}.json"
        if f.exists():
            return json.loads(f.read_text(encoding="utf-8"))
        if self.calls >= self.max_calls:
            return None
        data = self.fetch(f"{self.base}{API}?basDd={d:%Y%m%d}", self.key)
        self.calls += 1
        rows = data["OutBlock_1"]
        # 최근 7일은 캐시하지 않음(전일 데이터가 다음 날 아침에 확정되는 경우 대비). 휴일의 빈 응답도 캐시해 재호출을 막는다.
        if (today - d).days > 7:
            self.cache.mkdir(parents=True, exist_ok=True)
            f.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
        if self.pause:
            time.sleep(self.pause)
        return rows

    def daily_breadth(self, start: date = FIRST_DAY, end: Optional[date] = None) -> Tuple[pd.DataFrame, bool]:
        """(일별 표, 완료 여부). 완료 여부 False = 호출 한도로 중단(다음 날 이어서 실행)."""
        end = end or (date.today() - timedelta(days=1))
        out, complete = [], True
        for d in _weekdays(max(start, FIRST_DAY), end):
            rows = self.day(d)
            if rows is None:
                complete = False
                break
            b = breadth_of_day(rows)
            if b is not None:
                out.append({"day": pd.Timestamp(d), "up": b[0], "down": b[1], "ratio": b[2]})
        df = pd.DataFrame(out, columns=["day", "up", "down", "ratio"])
        return df, complete


def monthly_breadth(daily: pd.DataFrame, min_days: int = MIN_DAYS_PER_MONTH) -> pd.DataFrame:
    if daily.empty:
        return pd.DataFrame(columns=["adv_decl_ratio", "trading_days"])
    g = daily.groupby(daily["day"].dt.to_period("M"))
    m = pd.DataFrame({"adv_decl_ratio": g["ratio"].mean(), "trading_days": g["ratio"].size()})
    m.loc[m["trading_days"] < min_days, "adv_decl_ratio"] = np.nan   # 진행 중이거나 일부만 받은 달은 비움
    return m


def check_sample(fetch: Callable[[str, str], dict] = http_get) -> str:
    """키 없이 공식 샘플 URL로 응답 형식이 바뀌지 않았는지 확인(10행 샘플)."""
    data = fetch(f"{SAMPLE_BASE}{API}?basDd=20200414", SAMPLE_KEY)
    rows = data["OutBlock_1"]
    need = {"BAS_DD", "FLUC_RT", "ACC_TRDVOL", "MKT_NM"}
    missing = need - set(rows[0]) if rows else need
    if missing:
        raise KrxError(f"응답 형식 변경: {missing} 없음")
    b = breadth_of_day(rows)
    return f"샘플 응답 정상: {len(rows)}행, 상승 {b[0]}·하락 {b[1]}" if b else f"샘플 응답 정상: {len(rows)}행"


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if "--check" in argv:
        print(check_sample())
        return 0
    col = Collector()
    daily, complete = col.daily_breadth()
    m = monthly_breadth(daily)
    print(f"호출 {col.calls}회 · 일별 {len(daily)}일 · 월별 {m['adv_decl_ratio'].notna().sum()}개월"
          + ("" if complete else " · 호출 한도로 중단 — 내일 다시 실행하면 이어서 받습니다"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
