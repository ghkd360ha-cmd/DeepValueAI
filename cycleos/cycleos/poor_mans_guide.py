"""'가난한 자의 시장평가 지침' — Howard Marks, memo "It Is What It Is" (2006-03-27) 원문 항목.

- 영문 항목(왼쪽·오른쪽 단어)은 원문 PDF 표를 그대로 옮겼다. 한국어는 개발자 번역이다.
- 원문 지시: 각 쌍에서 오늘을 더 잘 설명하는 쪽에 체크하라. 대부분이 왼쪽이면 "지갑을 꽉 쥐어라(hold on to your wallet)".
- 원문 표는 평가 23행 + 결론 5행(올바른 자질 2행, 저지를 수 있는 실수 3행)이다. 흔히 말하는 '21개 항목'은 원문과 다르다.
- 점수(왼쪽 비율)와 2/3·1/3 구분선은 개발자가 붙인 요약 장치다. 원문은 점수를 매기지 않는다.
- data_hint: 같은 내용을 CycleOS 정량 지표로 볼 수 있는 축/지표(있을 때만). 데이터가 가리키는 쪽을 '참고'로만 보여 준다.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

SOURCE = "Howard Marks, \"It Is What It Is\", Oaktree memo, 2006-03-27 — The Poor Man's Guide to Market Assessment"
SOURCE_URL = "https://www.oaktreecapital.com/docs/default-source/memos/2006-03-27-it-is-what-it-is.pdf"


@dataclass(frozen=True)
class GuideRow:
    key: str
    category_en: str
    left_en: str
    right_en: str
    category_ko: str
    left_ko: str
    right_ko: str
    chapter: int
    data_hint: Optional[Tuple[str, str]] = None   # ("pillar"|"indicator", key)


ROWS: List[GuideRow] = [
    GuideRow("economy", "Economy", "Vibrant", "Sluggish", "경제", "활기", "부진", 4, ("pillar", "momentum")),
    GuideRow("outlook", "Outlook", "Positive", "Negative", "전망", "긍정적", "부정적", 4),
    GuideRow("lenders", "Lenders", "Eager", "Reticent", "대출자", "적극적", "소극적", 9, ("indicator", "lending")),
    GuideRow("cap_markets", "Capital markets", "Loose", "Tight", "자본시장", "느슨함", "경색", 9, ("pillar", "credit_supply")),
    GuideRow("capital", "Capital", "Plentiful", "Scarce", "자본", "풍부", "부족", 9),
    GuideRow("terms", "Terms", "Easy", "Restrictive", "조건", "관대함", "까다로움", 9),
    GuideRow("rates", "Interest Rates", "Low", "High", "금리", "낮음", "높음", 5, ("indicator", "policy_rate_pct")),
    GuideRow("spreads", "Spreads", "Narrow", "Wide", "스프레드", "좁음", "넓음", 9, ("indicator", "spread")),
    GuideRow("inv_mood", "Investors", "Optimistic", "Pessimistic", "투자자", "낙관적", "비관적", 7, ("pillar", "leverage_sentiment")),
    GuideRow("inv_calm", "Investors", "Sanguine", "Distressed", "투자자", "태평함", "괴로워함", 7),
    GuideRow("inv_buy", "Investors", "Eager to buy", "Uninterested in buying", "투자자", "사고 싶어 안달", "살 생각이 없음", 7),
    GuideRow("owners", "Asset owners", "Happy to hold", "Rushing for the exits", "자산 보유자", "기꺼이 보유", "앞다퉈 출구로", 7),
    GuideRow("sellers", "Sellers", "Few", "Many", "매도자", "적음", "많음", 7),
    GuideRow("markets", "Markets", "Crowded", "Starved for attention", "시장", "붐빔", "관심에 굶주림", 12),
    GuideRow("fund_entry", "Funds", "Hard to gain entry", "Open to anyone", "펀드", "들어가기 어려움", "누구나 가입 가능", 16),
    GuideRow("fund_new", "Funds", "New ones daily", "Only the best can raise money", "펀드", "매일 새 펀드 출시", "최고만 자금 모집 가능", 16),
    GuideRow("fund_terms", "Funds", "GPs hold the cards on terms", "LPs have bargaining power", "펀드", "운용사(GP)가 조건 주도", "투자자(LP)가 협상력 보유", 16),
    GuideRow("recent_perf", "Recent performance", "Strong", "Weak", "최근 성과", "강함", "약함", 16, ("pillar", "trend")),
    GuideRow("prices", "Asset prices", "High", "Low", "자산 가격", "높음", "낮음", 12, ("pillar", "valuation")),
    GuideRow("prosp_ret", "Prospective returns", "Low", "High", "기대수익", "낮음", "높음", 12, ("pillar", "valuation")),
    GuideRow("risk", "Risk", "High", "Low", "위험", "높음", "낮음", 8),
    GuideRow("pop_aggr", "Popular qualities", "Aggressiveness", "Caution and discipline", "인기 있는 자질", "공격성", "신중함과 규율", 14),
    GuideRow("pop_reach", "Popular qualities", "Broad reach", "Selectivity", "인기 있는 자질", "폭넓은 투자", "선별성", 14),
]

# 원문 표 마지막의 결론부(체크 항목이 아니라 '왼쪽이 많을 때 / 오른쪽이 많을 때'의 함의)
IMPLICATIONS: List[Tuple[str, str, str, str, str]] = [
    # (구분, 왼쪽 열 영문, 오른쪽 열 영문, 왼쪽 한국어, 오른쪽 한국어)
    ("The right qualities / 올바른 자질", "Caution and discipline", "Aggressiveness", "신중함과 규율", "공격성"),
    ("The right qualities / 올바른 자질", "Selectivity", "Broad reach", "선별성", "폭넓은 투자"),
    ("Available mistakes / 저지를 수 있는 실수", "Buying too much", "Buying too little", "너무 많이 사기", "너무 적게 사기"),
    ("Available mistakes / 저지를 수 있는 실수", "Paying up", "Walking away", "비싸게 사기", "그냥 지나치기"),
    ("Available mistakes / 저지를 수 있는 실수", "Taking too much risk", "Taking too little risk", "위험을 너무 많이 지기", "위험을 너무 적게 지기"),
]

LEFT, RIGHT = "L", "R"


def score(answers: Dict[str, Optional[str]], min_answered: int = 12) -> Dict[str, object]:
    """answers: key → "L"(왼쪽, 과열 쪽) | "R"(오른쪽, 위축 쪽) | None(모름).
    반환: 왼쪽 개수·오른쪽 개수·응답 수·왼쪽 비율(%)·해석. 응답이 min_answered 미만이면 비율 None."""
    keys = {r.key for r in ROWS}
    bad = [k for k in answers if k not in keys]
    if bad:
        raise ValueError(f"알 수 없는 항목: {bad}")
    n_l = n_r = 0
    for k, v in answers.items():
        if v is None:
            continue
        if v not in (LEFT, RIGHT):
            raise ValueError(f"{k}: 응답은 'L', 'R', None 중 하나여야 합니다({v!r}).")
        n_l += v == LEFT
        n_r += v == RIGHT
    n = n_l + n_r
    if n < min_answered:
        return {"left": n_l, "right": n_r, "answered": n, "left_pct": None,
                "reading": f"응답 {n}개 — {min_answered}개 이상 답해야 요약합니다."}
    pct = 100.0 * n_l / n
    if pct >= 200 / 3:
        reading = ("왼쪽(과열 쪽)이 대부분입니다. 원문 결론: 지갑을 꽉 쥐어라. "
                   "이때 필요한 자질은 신중함과 규율·선별성이고, 저지르기 쉬운 실수는 너무 많이 사기·비싸게 사기·위험을 너무 많이 지기입니다.")
    elif pct <= 100 / 3:
        reading = ("오른쪽(위축 쪽)이 대부분입니다. 원문 표의 오른쪽 결론: 이때 필요한 자질은 공격성·폭넓은 투자이고, "
                   "저지르기 쉬운 실수는 너무 적게 사기·그냥 지나치기·위험을 너무 적게 지기입니다. 단, 생존 가능성 검증이 먼저입니다.")
    else:
        reading = "양쪽이 섞여 있습니다. 극단이 아니므로 시장 전체에 대한 큰 베팅보다 개별 자산의 가격과 질을 우선합니다(15장)."
    return {"left": n_l, "right": n_r, "answered": n, "left_pct": pct, "reading": reading}


def _spread_key(market: str) -> str:
    return "aa_spread_bp" if market == "KR" else "baa_spread_bp"


def _lending_key(market: str) -> str:
    return "lending_attitude_idx" if market == "KR" else "sloos_net_tightening_pct"


def data_suggestions(result, hi: float = 65.0, lo: float = 35.0) -> Dict[str, Dict[str, object]]:
    """CycleOS 정량 결과가 각 행에서 어느 쪽을 가리키는지(참고용). 데이터가 없거나 중간이면 None.

    - pillar: 해당 축 점수 ≥ hi → 왼쪽, ≤ lo → 오른쪽. (prospective returns는 밸류에이션이 높을수록 '낮음' = 왼쪽)
    - spread/lending: 지표 백분위(엔진 방향 적용 후) 기준. 높을수록 느슨 = 왼쪽.
    - policy_rate_pct: 채점 제외 맥락 지표라 자기 10년 분포의 순위로만 본다(낮음=왼쪽).
    """
    from .engine import rolling_percentile
    out: Dict[str, Dict[str, object]] = {}
    for row in ROWS:
        if row.data_hint is None:
            continue
        kind, key = row.data_hint
        val, label = None, ""
        if kind == "pillar":
            if key in result.pillars:
                v = result.pillars[key].iloc[-1]
                val = None if v != v else float(v)
                label = f"{key} 축 {val:.0f}" if val is not None else f"{key} 축 미산출"
        elif key in ("spread", "lending"):
            k = _spread_key(result.market) if key == "spread" else _lending_key(result.market)
            if k in result.pct:
                v = result.pct[k].iloc[-1]
                val = None if v != v else float(v)
                label = f"{k} 백분위 {val:.0f}" if val is not None else f"{k} 데이터 없음"
            else:
                label = f"{k} 데이터 없음"
        elif key == "policy_rate_pct" and key in result.features:
            s = result.features[key]
            if s.notna().sum() >= 36:
                p, _ = rolling_percentile(-s.to_numpy(float), 120, 36)
                val = None if p[-1] != p[-1] else float(p[-1])
                label = f"기준금리 낮음 순위 {val:.0f}" if val is not None else "기준금리 이력 부족"
        side = None
        if val is not None:
            side = LEFT if val >= hi else RIGHT if val <= lo else None
        out[row.key] = {"side": side, "basis": label or "데이터 없음"}
    return out
