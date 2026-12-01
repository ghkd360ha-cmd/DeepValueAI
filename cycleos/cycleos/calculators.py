"""의사결정 계산기 — 사이클 위치를 '얼마에, 얼마나'의 판단으로 옮기는 도구.

모든 공식은 교과서적 정의이며, 입력값(확률·성장률·회수율 등)은 사용자의 가정이다.
결과는 가정이 맞을 때의 산술일 뿐 예측이 아니다. 각 함수는 입력을 검증하고, 결과와 함께 민감도를 돌려준다.

근거
- 기대값: 1장(확률 항아리) — 승률만이 아니라 손익의 크기를 본다.
- 기대수익 분해 R ≈ 배당수익률 + 이익성장률 + 배수 변화(연율): 12·18장 '가격이 기대수익을 정한다'.
  Asness·Ilmanen·Maloney(2017)도 밸류에이션 → 장기 기대수익 관계를 이렇게 본다.
- 기대손실 EL = PD × LGD, 스프레드 여유 = 스프레드 − EL: 9·10장 신용·부실채권.
- 다단계 판단의 결합 확률: 4·15장(예측의 한계). 독립 가정이 깨지면 값이 달라진다.
- 매도 점검: memo "Selling Out"(2022-01-13) — 매도 이유는 '투자자의 심리'가 아니라 '투자의 전망'과 상대 비교여야 한다.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple


def _check_prob(name: str, p: float) -> None:
    if p is None or not math.isfinite(p) or not 0 <= p <= 1:
        raise ValueError(f"{name}는 0~1 사이 확률이어야 합니다: {p}")


def expected_value(p_win: float, gain_pct: float, p_loss: float, loss_pct: float) -> Dict[str, float]:
    """EV = p_win·gain − p_loss·loss (손실은 양수로 입력). 나머지 확률은 손익 0."""
    _check_prob("p_win", p_win)
    _check_prob("p_loss", p_loss)
    if p_win + p_loss > 1 + 1e-12:
        raise ValueError("p_win + p_loss 는 1 이하여야 합니다.")
    if gain_pct < 0 or loss_pct < 0:
        raise ValueError("이익·손실 크기는 0 이상(손실도 양수)으로 입력합니다.")
    ev = p_win * gain_pct - p_loss * loss_pct
    be = loss_pct * p_loss / gain_pct if gain_pct > 0 else math.inf   # EV=0이 되는 p_win
    payoff = gain_pct / loss_pct if loss_pct > 0 else math.inf
    return {"ev_pct": ev, "breakeven_p_win": be, "payoff_ratio": payoff,
            "p_flat": round(max(0.0, 1 - p_win - p_loss), 12)}


def return_decomposition(div_yield_pct: float, growth_pct: float, multiple_now: float,
                         multiple_end: float, years: float) -> Dict[str, float]:
    """연 기대수익 ≈ 배당수익률 + 주당이익 성장률 + 배수 변화의 연율 효과.
    정확식: (1+g)·(M_end/M_now)^(1/T) − 1 + DY. 근사식은 세 항의 단순 합."""
    if multiple_now <= 0 or multiple_end <= 0:
        raise ValueError("배수(PER·CAPE)는 양수여야 합니다.")
    if years <= 0:
        raise ValueError("기간은 0보다 커야 합니다.")
    if growth_pct <= -100:
        raise ValueError("성장률은 −100%보다 커야 합니다.")
    dm = ((multiple_end / multiple_now) ** (1 / years) - 1) * 100
    approx = div_yield_pct + growth_pct + dm
    exact = ((1 + growth_pct / 100) * (1 + dm / 100) - 1) * 100 + div_yield_pct
    return {"multiple_effect_pct": dm, "approx_pct": approx, "exact_pct": exact}


def return_sensitivity(div_yield_pct: float, growth_pct: float, multiple_now: float, years: float,
                       end_multiples: Sequence[float], growths: Sequence[float]) -> List[Dict[str, float]]:
    rows = []
    for g in growths:
        for m in end_multiples:
            r = return_decomposition(div_yield_pct, g, multiple_now, m, years)
            rows.append({"성장률(%)": g, "종료 배수": m, "연 기대수익(%)": round(r["exact_pct"], 2)})
    return rows


def credit_cushion(spread_bp: float, pd_pct: float, lgd_pct: float) -> Dict[str, float]:
    """EL = PD × LGD. 여유 = 스프레드 − EL. 손익분기 부도율 = 스프레드 / LGD.
    스프레드에는 유동성·위험 프리미엄·옵션 가치도 섞여 있어 '여유'를 확정 초과수익으로 읽으면 안 된다."""
    if spread_bp < 0:
        raise ValueError("스프레드는 0 이상이어야 합니다.")
    for n, v in (("부도율", pd_pct), ("손실률(LGD)", lgd_pct)):
        if not 0 <= v <= 100:
            raise ValueError(f"{n}은 0~100% 범위여야 합니다: {v}")
    el_bp = pd_pct * lgd_pct / 100 * 100     # (%·%/100) → % → bp
    be_pd = spread_bp / 100 / (lgd_pct / 100) if lgd_pct > 0 else math.inf
    return {"expected_loss_bp": el_bp, "cushion_bp": spread_bp - el_bp, "breakeven_pd_pct": be_pd}


def joint_probability(probs: Sequence[float]) -> Dict[str, float]:
    """여러 판단이 모두 맞을 확률(독립 가정) = 곱. 완전 상관이면 = 최솟값. 실제는 그 사이."""
    if not probs:
        raise ValueError("확률을 하나 이상 입력하세요.")
    for i, p in enumerate(probs):
        _check_prob(f"p{i + 1}", p)
    prod = math.prod(probs)
    return {"independent": prod, "perfectly_correlated": min(probs)}


def position_from_risk_budget(risk_budget_pct: float, downside_pct: float, max_weight_pct: float = 100.0) -> Dict[str, float]:
    """'틀렸을 때 감당할 손실'에서 비중을 역산: 비중 = 감당 가능 손실(포트폴리오 %) ÷ 예상 하락폭(%)."""
    if risk_budget_pct <= 0 or downside_pct <= 0:
        raise ValueError("감당 가능 손실과 예상 하락폭은 양수여야 합니다.")
    w = risk_budget_pct / downside_pct * 100
    return {"weight_pct": min(w, max_weight_pct), "capped": w > max_weight_pct}


# ---- 매도 점검(Selling Out) -------------------------------------------------------------------------

@dataclass(frozen=True)
class SellQuestion:
    key: str
    text: str
    kind: str      # "outlook"(전망 근거 → 매도 사유가 될 수 있음) | "psyche"(심리 근거 → 매도 사유가 아님)


SELL_QUESTIONS: List[SellQuestion] = [
    SellQuestion("thesis_broken", "투자 논리(펀더멘털 전망)가 처음 기대대로 전개되지 않고 있다", "outlook"),
    SellQuestion("overvalued", "가격이 내가 추정한 내재가치를 크게 넘었다(기대수익이 낮아졌다)", "outlook"),
    SellQuestion("better_alt", "기대수익 대비 위험이 더 나은 다른 기회가 있다(상대적 선택)", "outlook"),
    SellQuestion("too_big", "상승으로 비중이 커져 포트폴리오 위험 한도를 넘었다", "outlook"),
    SellQuestion("need_cash", "정해진 용도의 현금이 필요하다", "outlook"),
    SellQuestion("up_lock", "많이 올라서 이익을 확정하고 싶다", "psyche"),
    SellQuestion("down_fear", "떨어지고 있어 더 잃을까 두렵다", "psyche"),
    SellQuestion("look_bad", "틀렸을 때 남들에게 어떻게 보일지 걱정된다", "psyche"),
    SellQuestion("predict_dip", "곧 하락이 올 것 같아 피했다가 다시 사려 한다", "psyche"),
]


def sell_check(answers: Dict[str, bool]) -> Dict[str, object]:
    keys = {q.key for q in SELL_QUESTIONS}
    bad = [k for k in answers if k not in keys]
    if bad:
        raise ValueError(f"알 수 없는 항목: {bad}")
    outlook = [q.text for q in SELL_QUESTIONS if q.kind == "outlook" and answers.get(q.key)]
    psyche = [q.text for q in SELL_QUESTIONS if q.kind == "psyche" and answers.get(q.key)]
    if outlook and not psyche:
        verdict = "매도 검토 근거가 '전망'에 있습니다. 전량·부분 매도와 대체 투자처를 비교하세요."
    elif outlook and psyche:
        verdict = "전망 근거와 심리 근거가 섞여 있습니다. 심리 근거를 지우고도 같은 결론인지 확인하세요."
    elif psyche:
        verdict = "근거가 모두 '심리'입니다. 원문 기준으로는 매도 사유가 아닙니다. 전망이 그대로라면 보유가 기본값입니다."
    else:
        verdict = "체크한 매도 근거가 없습니다."
    return {"outlook_reasons": outlook, "psyche_reasons": psyche, "verdict": verdict}


# ---- 3계층 점검: 시장(사이클) × 기업(경제성) × 가격(안전마진) -------------------------------------------

# 국면 다이얼별 '요구 안전마진'(내재가치 대비 할인율). 책에 있는 수치가 아니라 개발자 설계값이며 사용자가 바꿀 수 있다.
DEFAULT_REQUIRED_DISCOUNT = {-2: 40.0, -1: 30.0, 0: 25.0, 1: 20.0, 2: 15.0, None: 30.0}


def company_check(roic_pct: float, wacc_pct: float, interest_coverage: float, net_debt_to_ebitda: float,
                  fcf_conversion_pct: float, price: float, intrinsic_value: float, dial: Optional[int],
                  required_discount: Optional[Dict[Optional[int], float]] = None) -> Dict[str, object]:
    """시장 국면(dial)에 따라 요구 안전마진을 바꾸고, 기업의 경제성·재무 생존력과 함께 점검.
    저점(dial +)에서도 재무 생존력 경고는 완화하지 않는다(저점의 낮은 '가격 위험' ≠ 낮은 '사업·부도 위험')."""
    if intrinsic_value <= 0 or price <= 0:
        raise ValueError("가격과 내재가치는 양수여야 합니다.")
    req = (required_discount or DEFAULT_REQUIRED_DISCOUNT).get(dial, DEFAULT_REQUIRED_DISCOUNT[None])
    discount = (1 - price / intrinsic_value) * 100
    checks: List[Tuple[str, bool, str]] = [
        ("자본 효율", roic_pct > wacc_pct, f"ROIC {roic_pct:.1f}% vs WACC {wacc_pct:.1f}% (스프레드 {roic_pct - wacc_pct:+.1f}%p)"),
        ("이자 감당력", interest_coverage >= 3, f"이자보상배율 {interest_coverage:.1f}배 (기준 3배)"),
        ("부채 부담", net_debt_to_ebitda <= 3, f"순차입금/EBITDA {net_debt_to_ebitda:.1f}배 (기준 3배)"),
        ("현금 전환", fcf_conversion_pct >= 70, f"FCF/순이익 {fcf_conversion_pct:.0f}% (기준 70%)"),
        ("안전마진", discount >= req, f"내재가치 대비 할인 {discount:.1f}% vs 요구 {req:.0f}% (국면 다이얼 {dial})"),
    ]
    survival_ok = checks[1][1] and checks[2][1]
    passed = sum(c[1] for c in checks)
    if not survival_ok:
        verdict = "재무 생존력 미달 — 시장이 아무리 싸도 후보에서 제외하거나 비중을 크게 줄입니다(10장)."
    elif passed == len(checks):
        verdict = "모든 기준 통과 — 분할 매수 후보. 무효화 조건(논리가 깨지는 신호)을 함께 기록하세요."
    elif not checks[4][1]:
        verdict = "좋은 기업일 수 있으나 가격이 충분히 싸지 않습니다 — 좋은 기업 ≠ 좋은 매수 가격."
    else:
        verdict = "일부 기준 미달 — 미달 항목이 일시적인지 구조적인지 확인하세요."
    return {"checks": checks, "discount_pct": discount, "required_pct": req, "passed": passed, "verdict": verdict}
