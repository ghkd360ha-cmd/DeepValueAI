"""인과 사슬 모니터 — 책 2·12장의 '과잉과 교정' 사슬의 각 고리를 데이터로 읽는다.

사슬(첨부 보고서 1-1절 + book.CAUSAL_CHAIN): ① 경제·이익 개선 → ② 낙관 → ③ 위험 회피 약화 → ④ 신용 공급 확대
→ ⑤ 가격 상승·기대수익 하락 → ⑥ 취약성 누적 → ⑦ 신용 경색·강제 매각 → ⑧ 비관 극단(가격 < 가치) → ①

원칙
- 각 고리는 CycleOS 축/지표 중 '가장 가까운 대리지표'로 읽는다. 대리지표가 없으면 '측정 불가'로 둔다(빈칸을 채우지 않음).
- 고리 점수는 0~100(높을수록 그 고리가 강하게 작동 중). ≥65 '강함', ≤35 '약함', 그 사이 '중간'.
- 사슬은 순서대로 진행된다고 보장되지 않는다(외생 충격, 정책 개입, 3장 '규칙성은 운율일 뿐').
  화면은 '현재 어느 고리가 켜져 있는가'를 보여 줄 뿐, 다음 고리가 언제 켜질지는 말하지 않는다.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import numpy as np
import pandas as pd

from .engine import MarketResult


@dataclass
class Link:
    no: int
    name: str
    chapters: str
    proxy: str
    score: Optional[float]
    chg_3m: Optional[float]
    status: str
    note: str = ""


def _last(s: Optional[pd.Series]) -> Optional[float]:
    if s is None or len(s) == 0:
        return None
    v = s.iloc[-1]
    return None if pd.isna(v) else float(v)


def _chg(s: Optional[pd.Series], n: int = 3) -> Optional[float]:
    if s is None or len(s) <= n:
        return None
    a, b = s.iloc[-1], s.iloc[-1 - n]
    return None if pd.isna(a) or pd.isna(b) else float(a - b)


def _status(v: Optional[float]) -> str:
    if v is None:
        return "측정 불가"
    return "강함" if v >= 65 else "약함" if v <= 35 else "중간"


def chain_links(result: MarketResult, rzone=None) -> List[Link]:
    P = result.pillars
    spread_key = "aa_spread_bp" if result.market == "KR" else "baa_spread_bp"
    pct = result.pct
    heat = result.scores["market_heat"]
    stress = result.scores["credit_stress"]

    def pill(k):
        return P[k] if k in P else None

    sent = pill("leverage_sentiment")
    sent_proxy = "레버리지·심리 축"
    if sent is None or _last(sent) is None:
        sent, sent_proxy = pill("trend"), "가격 추세 축(레버리지·심리 데이터 없음 → 대체)"
    spread = pct[spread_key] if spread_key in pct else None
    val = pill("valuation")
    # ⑧ 비관 극단: 가격이 차갑고(100−과열) 신용이 경색(스트레스)된 정도. 둘 중 약한 쪽이 고리의 강도.
    despair = pd.concat([100 - heat, stress], axis=1).min(axis=1, skipna=False)

    links = [
        Link(1, "경제·이익 개선", "4·6장", "경기·이익 모멘텀 축", _last(pill("momentum")), _chg(pill("momentum")), ""),
        Link(2, "투자자 낙관 증가", "7장", sent_proxy, _last(sent), _chg(sent), ""),
        Link(3, "위험 회피 약화", "8장", f"신용 스프레드 좁음({spread_key} 백분위)", _last(spread), _chg(spread), ""),
        Link(4, "신용 공급 확대", "9장", "신용 공급 축(스프레드·대출 증가·대출태도)", _last(pill("credit_supply")), _chg(pill("credit_supply")), ""),
        Link(5, "가격 상승·기대수익 하락", "12장", "밸류에이션 축", _last(val), _chg(val), ""),
    ]
    if rzone is not None:
        lt = rzone.latest()
        any_ = lt["any"]
        sc = None if any_ is None else (100.0 if any_ else min(100.0, lt["months_in_rzone_last36"] / 36 * 100))
        note = ("R-zone 진입" if any_ else f"최근 36개월 중 R-zone {lt['months_in_rzone_last36']}개월") if any_ is not None else "R-zone 계산 불가"
        links.append(Link(6, "취약성 누적(신용+가격 동반 과열)", "9·10장",
                          f"R-zone({'논문 임계값' if rzone.method == 'paper' else '자기 분포 변형'})", sc, None, "", note))
    else:
        links.append(Link(6, "취약성 누적(신용+가격 동반 과열)", "9·10장", "R-zone(가격 데이터 필요)", None, None, ""))
    links += [
        Link(7, "신용 경색·강제 매각", "9·10장", "신용 스트레스 축", _last(stress), _chg(stress), ""),
        Link(8, "비관 극단(가격 < 가치)", "7·12장", "min(100−과열, 스트레스)", _last(despair), _chg(despair), ""),
    ]
    for l in links:
        l.status = _status(l.score)
    return links


def summarize(links: List[Link]) -> str:
    exp = [l for l in links if l.no <= 6 and l.score is not None]
    con = [l for l in links if l.no >= 7 and l.score is not None]
    n_exp = sum(l.score >= 65 for l in exp)
    n_con = sum(l.score >= 65 for l in con)
    missing = [l.name for l in links if l.score is None]
    txt = f"확장 쪽 고리(①~⑥) {len(exp)}개 중 {n_exp}개 '강함', 수축 쪽 고리(⑦~⑧) {len(con)}개 중 {n_con}개 '강함'."
    if n_exp >= 4 and n_con == 0:
        txt += " 확장 사슬이 넓게 켜져 있습니다 — 12장의 '고점 쪽 조합'(낙관·신용 풍부·높은 가격)에 가까운지 점검하세요."
    elif n_con >= 1 and n_exp <= 1:
        txt += " 수축 사슬이 켜져 있습니다 — 18장의 '저점 쪽 조합'인지, 생존 가능한 자산이 있는지 점검하세요."
    elif n_exp and n_con:
        txt += " 확장과 수축 고리가 동시에 켜져 있습니다 — 전환 구간이거나 지표 간 시차일 수 있습니다."
    else:
        txt += " 어느 쪽도 뚜렷하지 않습니다."
    if missing:
        txt += f" 측정 불가: {', '.join(missing)}."
    return txt


def links_frame(links: List[Link]) -> pd.DataFrame:
    return pd.DataFrame([{"고리": f"{l.no}. {l.name}", "장": l.chapters, "대리지표": l.proxy,
                          "점수": None if l.score is None else round(l.score, 1),
                          "3개월 변화": None if l.chg_3m is None else round(l.chg_3m, 1),
                          "상태": l.status, "비고": l.note} for l in links])
