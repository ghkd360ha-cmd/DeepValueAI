"""한국은행 ECOS Open API 수집기.

- API 키: 환경변수 ECOS_API_KEY. 없으면 ECOS 공개 'sample' 키(1회 최대 10건)로 페이지 단위 수집.
  sample 키는 시험용이므로 운영 시에는 본인 키를 발급(ecos.bok.or.kr → 인증키 신청)해 환경변수로 넣는다.
- 응답 원문을 캐시에 저장하고, 같은 요청은 캐시에서 읽는다(호출 수 최소화·재현성).
- 오류 응답(RESULT)과 INFO-200(데이터 없음)을 구분한다.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd

BASE = "https://ecos.bok.or.kr/api"
CACHE = Path(__file__).resolve().parents[2] / "data" / "raw_cache" / "ecos"


class EcosError(RuntimeError):
    pass


WARNINGS: List[str] = []   # 갱신 실패로 캐시를 쓴 요청 기록(provenance 에 남김)


def _key() -> str:
    return os.environ.get("ECOS_API_KEY", "").strip() or "sample"


def _page_size(key: str) -> int:
    return 10 if key == "sample" else 1000


def _get(url_tail: str, refresh: bool = False) -> dict:
    """url_tail 은 키 뒤의 경로. 캐시 파일명은 키를 제외한 경로의 해시(키 유출 방지)."""
    CACHE.mkdir(parents=True, exist_ok=True)
    f = CACHE / (hashlib.sha1(url_tail.encode()).hexdigest()[:20] + ".json")
    if f.exists() and not refresh:
        return json.loads(f.read_text(encoding="utf-8"))
    key = _key()
    url = f"{BASE}/{url_tail.split('/', 1)[0]}/{key}/{url_tail.split('/', 1)[1]}"
    last = None
    for attempt in range(4):
        try:
            with urllib.request.urlopen(url, timeout=30) as r:  # noqa: S310
                data = json.loads(r.read().decode("utf-8"))
            break
        except Exception as exc:  # 네트워크 재시도
            last = exc
            time.sleep(1.5 * (attempt + 1))
    else:
        if f.exists():                     # 오프라인: 이전 응답으로 진행하되 반드시 기록
            WARNINGS.append(f"ECOS 갱신 실패({type(last).__name__})→캐시 사용: {url_tail.split('/')[0]} {'/'.join(url_tail.split('/')[5:])}")
            return json.loads(f.read_text(encoding="utf-8"))
        raise EcosError(f"ECOS 접속 실패: {last}")
    f.write_text(json.dumps({"_request": url_tail, **data}, ensure_ascii=False), encoding="utf-8")
    return data


def _rows(service: str, tail: str, refresh: bool = False) -> List[dict]:
    size = _page_size(_key())
    out, start, total = [], 1, None
    while total is None or start <= total:
        end = start + size - 1
        d = _get(f"{service}/json/kr/{start}/{end}/{tail}", refresh)
        if service not in d:
            res = d.get("RESULT", {})
            if res.get("CODE") == "INFO-200":
                return []
            raise EcosError(f"ECOS 오류 {res.get('CODE')}: {res.get('MESSAGE', '')[:120]}")
        total = int(d[service]["list_total_count"])
        out.extend(d[service]["row"])
        start = end + 1
    return out


def item_list(stat_code: str) -> pd.DataFrame:
    return pd.DataFrame(_rows("StatisticItemList", stat_code))


def series(stat_code: str, cycle: str, start: str, end: str, item1: str, item2: str = "",
           item3: str = "", refresh: bool = False) -> pd.Series:
    """ECOS 시계열 → float Series. 월(M)은 PeriodIndex(M), 분기(Q)는 분기말 월, 일(D)은 DatetimeIndex."""
    items = "/".join(x for x in (item1, item2, item3) if x)
    tail = f"{stat_code}/{cycle}/{start}/{end}/{urllib.parse.quote(items)}"
    rows = _rows("StatisticSearch", tail, refresh)
    if not rows:
        raise EcosError(f"데이터 없음: {stat_code} {items}")
    t = [r["TIME"] for r in rows]
    v = pd.to_numeric(pd.Series([r["DATA_VALUE"] for r in rows]), errors="coerce").to_numpy()
    if cycle == "M":
        idx = pd.PeriodIndex([f"{x[:4]}-{x[4:6]}" for x in t], freq="M")
    elif cycle == "Q":
        idx = pd.PeriodIndex([f"{x[:4]}Q{x[-1]}" for x in t], freq="Q").asfreq("M", how="end")
    elif cycle == "D":
        idx = pd.to_datetime(t, format="%Y%m%d")
    else:
        raise ValueError(cycle)
    s = pd.Series(v, index=idx).dropna()
    # 한 시점에 값이 여러 개 = 항목2·3(예: 은행전체/일반은행/특수은행)을 지정하지 않은 것.
    # v0.4.2까지는 마지막 값을 조용히 골라 '특수은행' 연체율이 섞였다(레드팀 지적으로 발견) → 오류로 멈춘다.
    dup = s.index[s.index.duplicated(keep=False)]
    if len(dup):
        g = s[s.index.isin(dup)].groupby(level=0).nunique()
        if (g > 1).any():
            subs = sorted({str(r.get("ITEM_NAME2")) for r in rows})
            raise EcosError(f"{stat_code} {items}: 한 시점에 서로 다른 값이 여러 개입니다(세부 항목 {subs}) — item2를 지정하세요.")
    s = s[~s.index.duplicated(keep="last")].sort_index()
    s.attrs.update(source=f"ECOS {stat_code} {items}", unit=rows[0].get("UNIT_NAME"), name=rows[0].get("ITEM_NAME1"))
    return s
