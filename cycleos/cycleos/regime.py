"""국면 판정(과열 × 신용 스트레스)과 포지셔닝 '출발점'.

v0.1 결함: 과열 40~65 구간에서는 스트레스가 99여도 '중간·혼합 / 중립'으로 분류됐다.
신용 창이 닫히는 국면(9장)을 놓치는 구조라, 스트레스 ≥ 상단 임계값이면 과열 수준과 무관하게
스트레스 계열 국면으로 판정하도록 바꿨다.

임계값(기본 40/65)은 검증되지 않은 운영 규칙이다. 경계값은 '이상(≥)'을 상위 구간에 포함한다.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple


@dataclass(frozen=True)
class Regime:
    code: str
    label: str
    stance: str
    dial: Optional[int]       # -2(최대 방어) … +2(적극) — 비중 지시가 아니라 숙고의 출발점
    caution: str
    chapters: Tuple[int, ...]
    invalidation: str


REGIMES = {
    "INSUFFICIENT": Regime("INSUFFICIENT", "판정 보류", "데이터 보강", None,
                           "과열 또는 신용 스트레스 점수를 산출할 데이터가 부족합니다.", (13,),
                           "필요 지표가 채워지면 다시 판정합니다."),
    "OVERHEAT_CRACK": Regime("OVERHEAT_CRACK", "과열 후 신용 균열", "자본 보전·유동성 우선", -2,
                             "가격은 아직 비싼데 신용이 깨지기 시작했습니다. 레버리지·만기·차환 위험을 먼저 점검합니다.",
                             (9, 12, 14), "스트레스가 상단 임계 아래로 내려가면 '낙관·위험선호'로 재평가."),
    "OPTIMISM": Regime("OPTIMISM", "낙관·위험선호 우위", "방어적 선별", -1,
                       "신용은 아직 안정적이지만 위험 보상이 줄었을 수 있습니다. 추격매수보다 가격과 질을 엄격히.",
                       (7, 8, 14), "과열이 상단 임계 아래로 떨어지거나 스트레스가 상단 임계 이상이면 판단 변경."),
    "STRESS_RISING": Regime("STRESS_RISING", "신용 스트레스 확대(가격 조정 진행)", "유동성 확보·취약 신용 점검", -1,
                            "가격이 아직 싸지 않은데 신용 창이 닫히고 있습니다. '싸 보인다'보다 생존력과 차환을 먼저 확인.",
                            (9, 10, 15), "과열이 하단 임계 아래로 내려가면 '공포·디레버리징', 스트레스가 내려가면 '중립'."),
    "FEAR_DELEVERAGING": Regime("FEAR_DELEVERAGING", "공포·디레버리징", "생존성 검증 후 분할 접근 검토", 1,
                                "가격과 심리가 모두 차갑고 신용이 경색됐습니다. 바닥은 단정할 수 없으며 생존 가능한 자산만 후보로.",
                                (10, 12, 14, 15), "스트레스가 더 오르는 동안은 분할 속도를 늦춥니다. 과열이 하단 임계 이상이면 재평가."),
    "PESSIMISM_WATCH": Regime("PESSIMISM_WATCH", "비관 우위·신용 경계", "선별적 기회 탐색", 1,
                              "가격은 차갑고 신용은 경계 수준입니다. 기대수익률이 높아진 자산을 개별 검증.",
                              (7, 13, 14), "스트레스가 상단 임계 이상이면 '공포·디레버리징'."),
    "COLD_CALM": Regime("COLD_CALM", "저열·저스트레스", "기회 탐색(가격 검증 전제)", 1,
                        "과열 증거가 적고 신용도 안정적입니다. 낮은 점수만으로 저평가를 확정하지 않습니다.",
                        (13, 14), "과열이 하단 임계 이상으로 오르면 '중립'."),
    "NEUTRAL": Regime("NEUTRAL", "중립·혼합", "중립·종목 선별", 0,
                      "지표가 엇갈립니다. 시장 총량 베팅보다 개별 자산의 가격과 펀더멘털을 우선합니다.",
                      (12, 14), "과열 또는 스트레스가 상단 임계를 넘으면 판단 변경."),
}


def classify(heat: Optional[float], stress: Optional[float], lo: float = 40.0, hi: float = 65.0) -> Regime:
    if not 0 <= lo < hi <= 100:
        raise ValueError("임계값은 0 ≤ lo < hi ≤ 100 이어야 합니다.")
    if heat is None or stress is None or heat != heat or stress != stress:   # None 또는 NaN
        return REGIMES["INSUFFICIENT"]
    if stress >= hi:
        if heat >= hi:
            return REGIMES["OVERHEAT_CRACK"]
        if heat < lo:
            return REGIMES["FEAR_DELEVERAGING"]
        return REGIMES["STRESS_RISING"]
    if heat >= hi:
        return REGIMES["OPTIMISM"]
    if heat < lo:
        return REGIMES["COLD_CALM"] if stress < lo else REGIMES["PESSIMISM_WATCH"]
    return REGIMES["NEUTRAL"]


def regime_history(heat: Sequence, stress: Sequence, lo: float = 40.0, hi: float = 65.0) -> List[str]:
    import math
    out = []
    for h, s in zip(heat, stress):
        h = None if h is None or (isinstance(h, float) and math.isnan(h)) else float(h)
        s = None if s is None or (isinstance(s, float) and math.isnan(s)) else float(s)
        out.append(classify(h, s, lo, hi).code)
    return out


def persistence(codes: Sequence[str]) -> int:
    """마지막 국면이 연속으로 유지된 개월 수(설계서 9장: 2~3개월 지속성 확인)."""
    if not codes:
        return 0
    last, n = codes[-1], 0
    for c in reversed(codes):
        if c != last:
            break
        n += 1
    return n


def counter_evidence(evidence_rows, heat: Optional[float], lo: float = 40.0, hi: float = 65.0, band: float = 35.0):
    """결론과 반대 방향을 가리키는 지표(스틸맨용 반대 증거)."""
    if heat is None:
        return []
    out = []
    for r in evidence_rows:
        if r.get("백분위") is None or r.get("축", "").startswith(("신용 스트레스", "경기·이익", "정책")):
            continue
        p = r["백분위"]
        if heat >= hi and p <= band:
            out.append((r["지표"], p, "과열 판정과 반대로 차가움"))
        elif heat < lo and p >= 100 - band:
            out.append((r["지표"], p, "저열 판정과 반대로 뜨거움"))
    return out


def cycle_warnings(heat: Optional[float], stress: Optional[float], momentum: Optional[float],
                   lo: float = 40.0, hi: float = 65.0, margin: float = 3.0) -> List[str]:
    """판정을 흔들 수 있는 구조적 경고(6장 이익 사이클, 15장 대처의 한계)."""
    out: List[str] = []
    if momentum is not None and momentum >= 80:
        msg = ("경기·이익 모멘텀이 과거 상위권입니다. 경기민감 이익의 정점에서는 후행 PER이 가장 싸게 보입니다(6장). "
               "실데이터 검증(2005~)에서도 모멘텀 상위 구간 뒤의 12개월 수익이 낮았습니다.")
        if heat is not None and heat < lo:
            msg += " → 지금의 '저열' 판정은 이익 정점 효과로 과소평가됐을 수 있습니다."
        out.append(msg)
    for name, v in (("과열", heat), ("스트레스", stress)):
        if v is None:
            continue
        for th in (lo, hi):
            if abs(v - th) < margin:
                out.append(f"{name} {v:.1f}이 임계값 {th:.0f}에 근접(±{margin:.0f}) — 1~2점 변화로 국면이 바뀝니다. 국면 이름보다 점수 자체를 보세요.")
    return out
