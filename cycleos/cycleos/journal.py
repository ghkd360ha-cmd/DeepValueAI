"""의사결정 기록장 — 월별 판단을 남기고 3·6·12개월 뒤 결과로 채점한다(18장 '오늘의 판단을 기록하고 나중에 채점').

원칙
- 결과(운)와 과정(규율)을 따로 본다. 방향이 맞아도 무효화 조건이 없던 판단은 '과정 미흡'이다(16장 운과 실력).
- 방향 채점: 내 다이얼 > 0(공격)이면 '주식 총수익 > 현금', < 0(방어)이면 '주식 총수익 < 현금'일 때 적중. 0은 채점하지 않는다.
- 같은 기간 CycleOS 다이얼과 내 다이얼을 함께 기록해, '모델과 다르게 판단한 경우'가 더 나았는지 쌓아 볼 수 있다.
- 기록은 사용자 PC의 CSV(data/journal.csv)에만 저장한다. 저장소에는 올리지 않는다(.gitignore).
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Union

import numpy as np
import pandas as pd

from .backtest import monthly_returns

COLUMNS = ["decided_on", "market", "as_of_month", "heat", "stress", "momentum", "regime", "model_dial",
           "my_dial", "equity_weight_pct", "thesis", "invalidation", "review_months"]
DIALS = (-2, -1, 0, 1, 2)


def empty() -> pd.DataFrame:
    return pd.DataFrame(columns=COLUMNS)


def load(path: Union[str, Path]) -> pd.DataFrame:
    p = Path(path)
    if not p.exists():
        return empty()
    df = pd.read_csv(p, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    missing = [c for c in COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"기록장 파일에 열이 없습니다: {missing}")
    return df[COLUMNS]


def make_entry(decided_on: str, market: str, as_of_month: str, my_dial: int, thesis: str, invalidation: str,
               review_months: int = 6, equity_weight_pct: Optional[float] = None,
               latest: Optional[Dict[str, object]] = None, regime_label: str = "", model_dial: Optional[int] = None) -> Dict[str, str]:
    if my_dial not in DIALS:
        raise ValueError("내 다이얼은 −2~+2 정수여야 합니다.")
    if market.upper() not in ("KR", "US"):
        raise ValueError("시장은 KR 또는 US")
    pd.Period(as_of_month, freq="M")   # 형식 검증
    pd.Timestamp(decided_on)
    if review_months not in (3, 6, 12):
        raise ValueError("채점 시점은 3·6·12개월 중 하나")
    if not thesis.strip():
        raise ValueError("판단 근거(thesis)를 한 줄 이상 적어야 합니다.")
    if equity_weight_pct is not None and not 0 <= equity_weight_pct <= 100:
        raise ValueError("주식 비중은 0~100%")
    lt = latest or {}

    def fmt(v):
        return "" if v is None else f"{float(v):.1f}"
    return {"decided_on": str(pd.Timestamp(decided_on).date()), "market": market.upper(), "as_of_month": as_of_month,
            "heat": fmt(lt.get("market_heat")), "stress": fmt(lt.get("credit_stress")), "momentum": fmt(lt.get("momentum")),
            "regime": regime_label, "model_dial": "" if model_dial is None else str(model_dial),
            "my_dial": str(my_dial), "equity_weight_pct": "" if equity_weight_pct is None else f"{equity_weight_pct:g}",
            "thesis": thesis.strip(), "invalidation": invalidation.strip(), "review_months": str(review_months)}


def append(path: Union[str, Path], entry: Dict[str, str]) -> pd.DataFrame:
    df = load(path)
    df = pd.concat([df, pd.DataFrame([entry])[COLUMNS]], ignore_index=True)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, encoding="utf-8-sig")
    return df


def score(df: pd.DataFrame, prices: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """prices: {"KR": price_df, "US": price_df} (backtest.load_price 형식). 채점 가능한 항목만 결과를 채운다."""
    rows = []
    cache = {}
    for _, r in df.iterrows():
        out = dict(r)
        out.update({"채점 상태": "", "주식 총수익(%)": None, "현금(%)": None, "내 방향 적중": None,
                    "모델 방향 적중": None, "과정": "양호" if str(r["invalidation"]).strip() else "미흡(무효화 조건 없음)"})
        m = str(r["market"]).upper()
        if m not in prices:
            out["채점 상태"] = "가격 데이터 없음"
            rows.append(out)
            continue
        if m not in cache:
            eq, cash = monthly_returns(prices[m])
            cache[m] = (eq, cash)
        eq, cash = cache[m]
        start = pd.Period(r["as_of_month"], freq="M")
        h = int(r["review_months"])
        months = pd.period_range(start + 1, start + h, freq="M")
        if months[-1] > eq.index.max():
            out["채점 상태"] = f"대기({months[-1]} 이후 채점)"
            rows.append(out)
            continue
        e = float((1 + eq.reindex(months).fillna(0)).prod() - 1)
        c = float((1 + cash.reindex(months).fillna(0)).prod() - 1)
        out.update({"채점 상태": "완료", "주식 총수익(%)": round(e * 100, 2), "현금(%)": round(c * 100, 2)})

        def hit(dial):
            if dial in ("", None):
                return None
            d = int(dial)
            return None if d == 0 else (e > c) if d > 0 else (e < c)
        out["내 방향 적중"] = hit(r["my_dial"])
        out["모델 방향 적중"] = hit(r["model_dial"])
        rows.append(out)
    return pd.DataFrame(rows)


def summary(scored: pd.DataFrame) -> str:
    done = scored[scored["채점 상태"] == "완료"] if len(scored) else scored
    if done is None or len(done) == 0:
        return "채점 완료된 기록이 없습니다."
    mine = done["내 방향 적중"].dropna()
    model = done["모델 방향 적중"].dropna()
    diff = done[(done["my_dial"] != done["model_dial"]) & done["내 방향 적중"].notna() & done["모델 방향 적중"].notna()]
    txt = f"채점 완료 {len(done)}건 — 내 방향 적중 {int(mine.sum())}/{len(mine)}, 모델 방향 적중 {int(model.sum())}/{len(model)}."
    if len(diff):
        txt += f" 모델과 다르게 판단한 {len(diff)}건 중 내가 맞고 모델이 틀린 경우 {int((diff['내 방향 적중'] & ~diff['모델 방향 적중'].astype(bool)).sum())}건."
    bad = (done["과정"] != "양호").sum()
    if bad:
        txt += f" 무효화 조건 없이 내린 판단 {int(bad)}건(결과와 무관하게 과정 미흡)."
    return txt + " 표본이 20건 미만이면 적중률은 운의 영향이 큽니다."
