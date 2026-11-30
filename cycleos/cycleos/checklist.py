"""정성 점검: 13장 '시장 온도' 방식에서 착안한 대비 문항 + 16장 '성공의 사이클' 자가진단.

문항 문구는 개발자가 작성한 것으로, 책에 실린 목록의 복제가 아니다.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple


@dataclass(frozen=True)
class TempItem:
    key: str
    topic: str
    cold: str
    hot: str
    chapter: int


TEMPERATURE_ITEMS: List[TempItem] = [
    TempItem("economy", "경제 전망", "침체가 당연하다는 분위기", "호황이 계속된다는 확신", 4),
    TempItem("profits", "기업 이익 전망", "이익 회복을 아무도 믿지 않음", "이익 고성장이 상식처럼 받아들여짐", 6),
    TempItem("attitude", "투자자 태도", "주식 이야기를 꺼리고 회의적", "주식 이야기가 일상 대화의 중심", 7),
    TempItem("risk", "위험 인식", "작은 위험도 크게 두려워함", "위험을 거의 의식하지 않음", 8),
    TempItem("fomo", "주된 두려움", "돈을 잃을까 두려움", "기회를 놓칠까 두려움(FOMO)", 8),
    TempItem("credit", "자금 조달 여건", "우량 기업도 차입이 어려움", "신용이 약한 곳도 쉽게 조달", 9),
    TempItem("issuance", "신규 발행·IPO", "발행이 끊기고 조건이 까다로움", "발행이 급증하고 조건이 느슨함", 9),
    TempItem("leverage", "레버리지 사용", "부채를 줄이고 현금을 쌓음", "빚투·레버리지 상품이 인기", 7),
    TempItem("media", "언론 논조", "위기·파산 기사가 지배", "성공담·신고가 기사가 지배", 13),
    TempItem("newcomers", "신규 참여자", "개인 투자자가 시장을 떠남", "투자 경험 없던 사람들이 대거 유입", 13),
    TempItem("narrative", "가치 평가 논리", "어떤 가격에도 비싸다고 봄", "'이번엔 다르다', 새 잣대가 등장", 17),
    TempItem("valuation_talk", "가격에 대한 태도", "자산 가치보다 손실 회피를 중시", "가격보다 성장 스토리를 중시", 12),
]

SUCCESS_ITEMS: List[Tuple[str, str]] = [
    ("beat_market", "최근 12개월 내 수익률이 시장(지수)보다 크게 좋았다"),
    ("size_up", "최근 포지션 크기나 투자금을 늘렸다"),
    ("skip_check", "매수 전 확인 절차(가치평가·반대 논거 점검)를 생략한 적이 있다"),
    ("more_leverage", "레버리지(신용·미수·레버리지 ETF) 사용이 늘었다"),
    ("this_time", "'이번엔 다르다'는 논리를 받아들이게 됐다"),
    ("ignore_loss", "손실 시나리오를 생각하는 시간이 줄었다"),
]


def temperature(answers: Dict[str, Optional[int]], min_answered: float = 0.6) -> Optional[float]:
    """1(차가움)~5(뜨거움) 응답 → 0~100. 응답률 60% 미만이면 None."""
    vals = []
    for item in TEMPERATURE_ITEMS:
        v = answers.get(item.key)
        if v is None:
            continue
        if not 1 <= int(v) <= 5:
            raise ValueError(f"{item.key}: 1~5 범위 밖 응답 {v}")
        vals.append((int(v) - 1) / 4 * 100)
    if len(vals) < min_answered * len(TEMPERATURE_ITEMS):
        return None
    return sum(vals) / len(vals)


def compare_with_quant(qual: Optional[float], heat: Optional[float], tol: float = 25.0) -> str:
    if qual is None or heat is None:
        return "비교 불가(정성 응답 부족 또는 정량 과열 지수 미산출)"
    gap = qual - heat
    if abs(gap) < tol:
        return f"일치(차이 {gap:+.0f}점): 정성 관찰과 정량 지표가 같은 방향입니다."
    side = "정성 체감이 더 뜨겁습니다" if gap > 0 else "정량 지표가 더 뜨겁습니다"
    return (f"불일치(차이 {gap:+.0f}점): {side}. 주변 분위기(표본 편향)인지, 지표 누락·시차인지 "
            "어느 쪽이 틀렸는지 확인하세요.")


def success_warning(flags: Dict[str, bool]) -> Tuple[int, str]:
    n = sum(bool(flags.get(k)) for k, _ in SUCCESS_ITEMS)
    if n >= 4:
        return n, "높음 — 16장 '성공의 사이클' 경고 신호가 다수입니다. 신규 위험 확대를 멈추고 규칙을 재점검하세요."
    if n >= 2:
        return n, "주의 — 성과 이후 규율이 느슨해지는 징후가 있습니다."
    return n, "낮음 — 다만 자기평가는 과신 편향의 영향을 받습니다."
