"""나의 위험 감내 점검(책 14장 '사이클 포지셔닝'의 개인 버전) — 시장 위치가 아니라 '내 위치'에서 주식 비중의 한계를 정한다.

핵심 계산(산술, 가정은 사용자 입력)
  주식 비중 상한 = min( 100 − 3년 안에 쓸 돈(%),  버틸 수 있는 최대 손실(%) ÷ 가정 폭락(%) × 100 )
    예) 최대 손실 20%, 가정 폭락 50% → 상한 40%. 폭락이 와도 포트폴리오 손실이 20%를 넘지 않는다.
  가정 폭락의 기본값 = max(해당 시장 데이터의 최악 월말 낙폭, 50%). 월말 기준이라 장중 낙폭보다 작고,
    데이터 밖의 더 큰 폭락(한국 1994~98 외환위기 약 −75%, 미국 1929~32 약 −89%, 일본 1989~2009 약 −82%)도 있었다.

사이클에 따른 조정(개발자 설계값, 미검증)
  평상시 기본 비중 = 상한 × 0.8. 이번 달 종합 판단(사전 점검표)에 따라 범위만 조금 기울인다.
    관망·방어 → 상한 × 0.6~0.8 / 분할·소액(선별) → 상한 × 0.7~0.9(신규는 분할) / 적극 검토 → 상한 × 0.8~1.0
  백테스트에서 국면에 따른 비중 조절은 같은 평균 비중의 고정 배분을 이기지 못했다(Goyal·Welch 2008과 같은 방향).
  그래서 기울기는 상한의 ±10%p 수준으로 작게 두며(Asness 외 2017 '조금만 기울이기'), 확신이 없으면 기본 비중을 유지하는 편이 낫다.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import pandas as pd

STANCE_BAND: Dict[str, Tuple[float, float]] = {
    "관망·방어": (0.6, 0.8),
    "분할·소액(선별)": (0.7, 0.9),
    "적극 검토(분할)": (0.8, 1.0),
}
POLICY_SHARE = 0.8
MIN_STRESS = 50.0
REFERENCE_CRASHES = [("한국 1994~1998(외환위기)", -75), ("미국 1929~1932(대공황)", -89), ("일본 1989~2009", -82)]


@dataclass
class Profile:
    horizon_years: float            # 이 돈을 쓰지 않고 둘 수 있는 기간
    cash_need_3y_pct: float         # 3년 안에 쓸 돈(포트폴리오 대비 %)
    max_loss_pct: float             # 팔지 않고 버틸 수 있는 포트폴리오 최대 손실(%)
    stress_drawdown_pct: float      # 가정 폭락(주식, 양수 %)
    leverage: bool = False
    emergency_months: float = 6.0
    income_stable: bool = True
    sold_in_past_crash: bool = False


def worst_drawdown(price: pd.DataFrame) -> Optional[Tuple[float, str, str]]:
    """가격 파일의 최악 월말 낙폭(%, 양수)과 고점·저점 월."""
    if price is None or "index_level" not in price:
        return None
    p = pd.to_numeric(price["index_level"], errors="coerce")
    idx = pd.PeriodIndex(price["date"], freq="M") if "date" in price else price.index
    p.index = idx
    p = p.dropna()
    if p.empty:
        return None
    dd = p / p.cummax() - 1
    t = dd.idxmin()
    return float(-dd.min() * 100), str(p.loc[:t].idxmax()), str(t)


def default_stress(price: pd.DataFrame) -> float:
    w = worst_drawdown(price)
    return max(MIN_STRESS, round(w[0])) if w else MIN_STRESS


def assess(profile: Profile, stance: Optional[str] = None) -> Dict[str, object]:
    pr = profile
    for name, v, lo, hi in (("3년 안에 쓸 돈", pr.cash_need_3y_pct, 0, 100), ("최대 손실", pr.max_loss_pct, 0, 100),
                            ("가정 폭락", pr.stress_drawdown_pct, 1, 100)):
        if v is None or not lo <= v <= hi:
            raise ValueError(f"{name}은(는) {lo}~{hi}% 범위여야 합니다: {v}")
    if pr.horizon_years < 0 or pr.emergency_months < 0:
        raise ValueError("기간·비상금은 0 이상이어야 합니다.")
    by_need = 100.0 - pr.cash_need_3y_pct
    by_loss = pr.max_loss_pct / pr.stress_drawdown_pct * 100.0
    cap = max(0.0, min(100.0, by_need, by_loss))
    binding = "3년 안에 쓸 돈" if by_need <= by_loss else "버틸 수 있는 손실"
    warnings: List[str] = []
    if pr.leverage:
        warnings.append("레버리지를 쓰면 위 비중은 '자기자본 대비 실제 노출'로 계산해야 합니다. 반대매매는 '버티기'를 불가능하게 만듭니다(7·9장).")
    if pr.sold_in_past_crash:
        warnings.append("과거 급락 때 판 적이 있다면 '버틸 수 있는 손실'을 실제보다 높게 적었을 가능성이 큽니다. 그때 실제로 견딘 손실로 다시 계산해 보세요(16장).")
    if pr.emergency_months < 6 or not pr.income_stable:
        warnings.append("비상금이 6개월 미만이거나 소득이 불안정하면, 하락장에서 주식을 팔아 생활비를 마련하게 될 위험이 큽니다. 비상금을 먼저 확보하세요.")
    if pr.horizon_years < 5:
        warnings.append("투자 기간이 5년 미만이면 한 번의 하락장 회복을 기다리기 어려울 수 있습니다(한국·미국 2007~2009 하락은 회복까지 수년).")
    if pr.stress_drawdown_pct < MIN_STRESS:
        warnings.append(f"가정 폭락 {pr.stress_drawdown_pct:.0f}%는 낮습니다. 과거 사례: " +
                        ", ".join(f"{n} 약 {v}%" for n, v in REFERENCE_CRASHES))
    out: Dict[str, object] = {"cap_pct": cap, "binding": binding, "by_need": by_need, "by_loss": by_loss,
                              "policy_pct": cap * POLICY_SHARE, "warnings": warnings,
                              "loss_at_cap_pct": cap * pr.stress_drawdown_pct / 100.0}
    if stance in STANCE_BAND:
        lo, hi = STANCE_BAND[stance]
        out["band_pct"] = (cap * lo, cap * hi)
        out["stance"] = stance
    return out


def text(result: Dict[str, object]) -> List[str]:
    L = [f"주식 비중 상한 {result['cap_pct']:.0f}% (제약: {result['binding']}) — 상한까지 넣고 가정 폭락이 오면 포트폴리오 손실 약 {result['loss_at_cap_pct']:.0f}%",
         f"평상시 기본 비중 {result['policy_pct']:.0f}% (상한 × {POLICY_SHARE:g}, 설계값)"]
    if "band_pct" in result:
        a, b = result["band_pct"]
        L.append(f"이번 달 종합 판단 '{result['stance']}' → 범위 {a:.0f}~{b:.0f}% (작게 기울이기, 미검증)")
    return L
