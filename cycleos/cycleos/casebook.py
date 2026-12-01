"""막스의 5대 마켓 콜(Taking the Temperature, 2023) vs CycleOS 판정 — 같은 시점에 이 프로그램은 무엇이라고 했을까.

- 기준월(as_of)은 메모 발행 직전 월로 개발자가 정했다. 데이터는 현재 빈티지(사후 수정 포함)라 '당시 알 수 있던 값'과 다를 수 있다.
- '일치'는 방향만 본다: 막스 '방어' ↔ 다이얼 < 0, '공격' ↔ 다이얼 > 0. 다이얼 0(중립)은 불일치로 센다.
- 다섯 사례는 막스 자신이 고른 '적중 사례'다(선택 편향). 이 비교로 CycleOS의 예측력을 입증할 수 없다.
  알 수 있는 것은 '측정 방식이 그의 판단과 같은 신호를 잡는가, 놓친다면 무엇 때문인가'다.
"""
from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

from .engine import MarketResult
from .library import MARKS_CALLS
from .regime import classify


def compare_calls(result: MarketResult, price: Optional[pd.DataFrame] = None, rzone=None,
                  lo: float = 40.0, hi: float = 65.0) -> pd.DataFrame:
    px = None
    if price is not None:
        px = price.copy()
        if not isinstance(px.index, pd.PeriodIndex):
            px.index = pd.PeriodIndex(px.pop("date"), freq="M")
        px = px["index_level"].astype(float)
    rows = []
    for c in MARKS_CALLS:
        m = pd.Period(c["as_of"], freq="M")
        row = {"마켓 콜": c["call"], "막스 시기": c["period"], "막스 입장": c["stance"], "근거 메모": c["memo"],
               "CycleOS 기준월": str(m)}
        if m not in result.scores.index:
            row.update({"과열": None, "스트레스": None, "국면": "데이터 없음", "다이얼": None, "일치": None})
        else:
            s = result.scores.loc[m]
            h = None if pd.isna(s["market_heat"]) else float(s["market_heat"])
            st = None if pd.isna(s["credit_stress"]) else float(s["credit_stress"])
            g = classify(h, st, lo, hi)
            agree = None
            if g.dial is not None:
                agree = (c["stance"] == "방어" and g.dial < 0) or (c["stance"] == "공격" and g.dial > 0)
            row.update({"과열": None if h is None else round(h, 1), "스트레스": None if st is None else round(st, 1),
                        "국면": g.label, "다이얼": g.dial, "일치": agree})
            if rzone is not None and m in rzone.table.index:
                v = rzone.table.loc[m, "any_rzone"]
                row["R-zone"] = None if pd.isna(v) else bool(v)
            if c.get("range"):
                # 기간형 콜: 기간 전체에서 방어 다이얼·R-zone이 켜진 비율(단일 월 선택에 따른 착시 방지)
                rng = pd.period_range(c["range"][0], c["range"][1], freq="M").intersection(result.scores.index)
                dials = [classify(None if pd.isna(result.scores.at[t, "market_heat"]) else float(result.scores.at[t, "market_heat"]),
                                  None if pd.isna(result.scores.at[t, "credit_stress"]) else float(result.scores.at[t, "credit_stress"]),
                                  lo, hi).dial for t in rng]
                dd = [d for d in dials if d is not None]
                row["기간 중 방어 다이얼 비율(%)"] = round(100 * np.mean([d < 0 for d in dd]), 0) if dd else None
                if rzone is not None:
                    rv = rzone.table["any_rzone"].reindex(rng).dropna()
                    row["기간 중 R-zone 비율(%)"] = round(100 * rv.astype(bool).mean(), 0) if len(rv) else None
        if px is not None and m in px.index:
            i = px.index.get_loc(m)
            for h in (12, 36):
                row[f"이후 {h}개월 지수(%)"] = (round((px.iloc[i + h] / px.iloc[i] - 1) * 100, 1)
                                          if i + h < len(px) else None)
        rows.append(row)
    return pd.DataFrame(rows)


def agreement_summary(df: pd.DataFrame) -> str:
    valid = df["일치"].dropna()
    if valid.empty:
        return "비교 가능한 시점이 없습니다."
    n, k = len(valid), int(valid.sum())
    txt = f"판정 가능한 {n}개 시점 중 {k}개에서 CycleOS 다이얼 방향이 막스의 판단과 같았습니다."
    if "R-zone" in df:
        rz_on = (df["R-zone"] == True)   # noqa: E712
        if "기간 중 R-zone 비율(%)" in df:
            rz_on = rz_on | (df["기간 중 R-zone 비율(%)"].fillna(0) >= 50)
        extra = df[(df["일치"] == False) & (df["막스 입장"] == "방어") & rz_on]   # noqa: E712
        if len(extra):
            txt += (f" 과열 지수가 놓친 방어 시점 중 {len(extra)}개({', '.join(extra['막스 시기'])})에서는 R-zone(신용+가격 동반 과열)이 켜져 있었습니다"
                    " — 상대 백분위(120개월 창)는 직전 거품을 '정상'으로 흡수하는 약점이 있고, 신용 기반 경보가 이를 보완합니다.")
    return txt + " (사례 5개·자기 선택 표본이므로 통계적 증거가 아닙니다.)"
