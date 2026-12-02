"""이번 달 한 장 요약 — 점수·변화·근거 있는 신호·사전 점검표·다음 확인 사항을 한 화면에.

사전에 정한 점검표(2026-12-02 사용자 답변에서 먼저 제시하고, 결과를 본 뒤 바꾸지 않음)
  적극 검토(모두 충족):  ① 과열 < 하단 임계(40)  ② 가치: 한국 PBR·미국 CAPE 원값 백분위 ≤ 30
                         ③ 시장 신용 가격 스트레스(스프레드 변화·NFCI 점수) ≥ 65   (+ 종목별 생존 점검은 계산기에서)
  관망·방어(하나라도):   Ⓐ 과열 ≥ 상단 임계(65)  Ⓑ R-zone 진입
                         Ⓒ 가치 원값 백분위 ≥ 80 · 모멘텀 ≥ 80 · 시장 신용 가격 < 60 · 가격 추세 ≥ 50 이 모두 성립
                            ('비싼 가격 + 이익 정점 + 평온한 신용 + 오르는 가격' — 막스가 말한 고점 쪽 조합)
  종합: 관망·방어 조건이 하나라도 켜지면 '관망·방어', 아니면 적극 조건을 모두 채울 때만 '적극 검토', 그 밖은 '분할·소액(선별)'.
이 규칙은 책에 있는 수치가 아니라 개발자 설계값이며, 백테스트 보고서에서 사후 성과를 그대로 공개한다(통과 여부와 무관하게 고치지 않음).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from .engine import MarketResult, Quality
from .registry import MARKET_LABELS, PILLAR_LABELS
from .regime import MARKET_PRICED_STRESS, classify, cycle_warnings, persistence, regime_history, stress_composition

ROOT = Path(__file__).resolve().parents[1]
US_LONG = ROOT / "data" / "real" / "us_long.csv"
VALUE_KEY = {"KR": "kospi_pbr", "US": "cape"}          # 사전 점검표의 가치 조건(한국 PBR, 미국 CAPE)
OPP_VALUE_MAX, CAUTION_VALUE_MIN = 30.0, 80.0
OPP_STRESS_MIN, CALM_STRESS_MAX = 65.0, 60.0
MOMENTUM_HOT, TREND_UP = 80.0, 50.0


@dataclass
class Check:
    label: str
    ok: Optional[bool]
    detail: str


@dataclass
class Summary:
    market: str
    month: str
    scores: Dict[str, Optional[float]]
    deltas: Dict[str, Optional[float]]
    regime: str
    dial: Optional[int]
    persistence: int
    quality: str
    quality_reasons: List[str]
    stance: str
    stance_reason: str
    opportunity: List[Check]
    caution: List[Check]
    movers: List[Dict[str, object]]
    earnings: Dict[str, object]
    rzone: Optional[str]
    rzone_detail: Optional[str]
    stress_note: str
    warnings: List[str]
    flash: List[str]
    next_checks: List[str]
    anchors: List[str] = field(default_factory=list)


def _f(v) -> Optional[float]:
    try:
        return None if v is None or pd.isna(v) else float(v)
    except (TypeError, ValueError):
        return None


def raw_pct(result: MarketResult, key: str, i: int = -1) -> Optional[float]:
    """값 자체의 백분위(방향 보정 전). 대체 순위를 쓴 달이면 그 순위."""
    if key not in result.pct:
        return None
    p = _f(result.pct[key].iloc[i])
    if p is None:
        return None
    spec = next(s for s in result.specs if s.key == key)
    return p if spec.direction == "high" else 100 - p


def market_priced_stress(result: MarketResult, i: int = -1) -> Optional[float]:
    vals = [_f(result.pct[k].iloc[i]) for k in MARKET_PRICED_STRESS if k in result.pct]
    vals = [v for v in vals if v is not None]
    return float(np.mean(vals)) if vals else None


def movers(result: MarketResult, n: int = 3) -> List[Dict[str, object]]:
    """지난달 대비 점수(방향 반영)가 가장 크게 움직인 지표."""
    if len(result.pct) < 2:
        return []
    out = []
    for s in result.specs:
        if s.key not in result.pct:
            continue
        a, b = _f(result.pct[s.key].iloc[-2]), _f(result.pct[s.key].iloc[-1])
        if a is None or b is None or abs(b - a) < 1e-9:
            continue
        out.append({"지표": s.label, "축": PILLAR_LABELS[s.pillar], "이전": round(a, 1), "현재": round(b, 1), "변화": round(b - a, 1)})
    out.sort(key=lambda r: -abs(r["변화"]))
    return out[:n]


def earnings_cycle(result: MarketResult, price: Optional[pd.DataFrame], us_long: Path = US_LONG) -> Dict[str, object]:
    from .earnings import cycle_position, gauge_text, long_percentile
    out: Dict[str, object] = {"gauge": None}
    if result.market == "KR" and price is not None and "cpi" in price:
        px = price.copy()
        px.index = pd.PeriodIndex(px["date"], freq="M")
        idx = result.frame.index
        g = cycle_position(px["index_level"].reindex(idx), result.frame.get("kospi_per", pd.Series(np.nan, index=idx)),
                           px["cpi"].reindex(idx))
        out["gauge"] = _f(g.iloc[-1])
        out["pe"] = _f(result.features["kospi_per"].iloc[-1]) if "kospi_per" in result.features else None
        out["cape"] = _f(result.features["kospi_cape"].iloc[-1]) if "kospi_cape" in result.features else None
    elif result.market == "US" and Path(us_long).exists():
        lg = pd.read_csv(us_long)
        lg.index = pd.PeriodIndex(lg["date"], freq="M")
        m = result.latest_month
        if m in lg.index:
            out["gauge"] = _f(lg.at[m, "earnings_vs_norm"])
            out["cape"] = _f(lg.at[m, "cape"])
            out["cape_pct_long"] = long_percentile(lg["cape"].loc[:m], out["cape"])
            out["long_since"] = str(lg["cape"].dropna().index[0])
    out["text"] = gauge_text(out["gauge"])
    return out


def checklists(result: MarketResult, rzone=None, lo: float = 40.0, hi: float = 65.0, i: int = -1):
    heat = _f(result.scores["market_heat"].iloc[i])
    val_key = VALUE_KEY.get(result.market)
    val = raw_pct(result, val_key, i) if val_key else None
    mps = market_priced_stress(result, i)
    mom = _f(result.scores["momentum"].iloc[i])
    trend = _f(result.pillars["trend"].iloc[i]) if "trend" in result.pillars else None
    rz_on = None
    if rzone is not None:
        v = rzone.table["any_rzone"].iloc[i]
        rz_on = None if pd.isna(v) else bool(v)
    vname = {"KR": "PBR", "US": "CAPE"}.get(result.market, "가치")
    fmt = lambda x: "—" if x is None else f"{x:.0f}"
    opp = [
        Check(f"과열 < {lo:.0f}", None if heat is None else heat < lo, f"과열 {fmt(heat)}"),
        Check(f"{vname} 원값 백분위 ≤ {OPP_VALUE_MAX:.0f}", None if val is None else val <= OPP_VALUE_MAX, f"{vname} {fmt(val)}백분위"),
        Check(f"시장 신용 가격 스트레스 ≥ {OPP_STRESS_MIN:.0f}", None if mps is None else mps >= OPP_STRESS_MIN,
              f"스프레드 변화 등 {fmt(mps)}점"),
    ]
    combo_parts = [val is not None and val >= CAUTION_VALUE_MIN, mom is not None and mom >= MOMENTUM_HOT,
                   mps is not None and mps < CALM_STRESS_MAX, trend is not None and trend >= TREND_UP]
    combo_known = None not in (val, mom, mps, trend)
    caution = [
        Check(f"과열 ≥ {hi:.0f}", None if heat is None else heat >= hi, f"과열 {fmt(heat)}"),
        Check("R-zone 진입", rz_on, "신용+가격 동반 과열" if rz_on else ("해당 없음" if rz_on is False else "계산 불가")),
        Check("비싼 가격·이익 정점·평온한 신용·오르는 가격 동시", all(combo_parts) if combo_known else None,
              f"{vname} {fmt(val)} · 모멘텀 {fmt(mom)} · 시장 신용 {fmt(mps)} · 추세 {fmt(trend)}"),
    ]
    return opp, caution


def stance(opp: List[Check], caution: List[Check]) -> (str, str):
    on = [c.label for c in caution if c.ok]
    met = sum(1 for c in opp if c.ok)
    if on:
        return "관망·방어", "켜진 방어 조건: " + ", ".join(on) + " — 신규 위험 확대 보류, 레버리지·비중 점검"
    if met == len(opp):
        return "적극 검토(분할)", "적극 조건을 모두 충족 — 종목별 생존 점검(계산기)을 통과한 자산부터 분할 매수 검토"
    missing = [c.label for c in opp if not c.ok]
    return "분할·소액(선별)", f"적극 조건 {met}/{len(opp)} 충족 — 남은 조건: " + ", ".join(missing)


def build(result: MarketResult, quality: Quality, rzone=None, price: Optional[pd.DataFrame] = None,
          lo: float = 40.0, hi: float = 65.0, flash: bool = False) -> Summary:
    """flash=True 는 실데이터(data/real)일 때만 — KRX 일별 속보가 데모·업로드 데이터에 섞이지 않게."""
    lt = result.latest()
    reg = classify(lt["market_heat"], lt["credit_stress"], lo, hi)
    hist = regime_history(result.scores["market_heat"], result.scores["credit_stress"], lo, hi)
    sc = result.scores
    d1 = lambda c: _f(sc[c].iloc[-1] - sc[c].iloc[-2]) if len(sc) > 1 else None
    opp, caution = checklists(result, rzone, lo, hi)
    st, why = stance(opp, caution)
    ec = earnings_cycle(result, price)
    anchors = []
    if ec.get("cape_pct_long") is not None:
        anchors.append(f"장기 기준선: CAPE {ec['cape']:.1f} = {ec['long_since']} 이후 {ec['cape_pct_long']:.0f}백분위 "
                       "(120개월 창과 함께 보세요 — 창 안의 직전 거품이 기준을 끌어올리면 '보통'으로 보일 수 있음, 2007년 사례)")
    flash_txt: List[str] = []
    if flash and result.market == "KR":
        from .flash import flash_kr, flash_lines
        flash_txt = flash_lines(flash_kr(result))
    nxt = [reg.invalidation]
    for c in opp:
        if c.ok is False:
            nxt.append(f"적극 조건 대기: {c.label} (현재 {c.detail})")
    if ec.get("gauge") and ec["gauge"] >= 1.5:
        nxt.append("이익이 꺾여 후행 PER이 오르는지(이익 정점 확인) — 다음 실적 반영 시점")
    nxt.append("다음 월간표 공개 후 python -m cycleos.monthly 로 갱신")
    return Summary(
        market=result.market, month=lt["month"],
        scores={"heat": lt["market_heat"], "stress": lt["credit_stress"], "momentum": lt["momentum"]},
        deltas={"heat_1m": d1("market_heat"), "stress_1m": d1("credit_stress"), "momentum_1m": d1("momentum"),
                "heat_3m": lt["heat_chg_3m"], "stress_3m": lt["stress_chg_3m"]},
        regime=reg.label, dial=reg.dial, persistence=persistence(hist),
        quality=f"{quality.grade}({quality.score:.0f})", quality_reasons=quality.reasons,
        stance=st, stance_reason=why, opportunity=opp, caution=caution, movers=movers(result),
        earnings=ec,
        rzone=None if rzone is None else ({True: "진입", False: "해당 없음", None: "계산 불가"}[rzone.latest()["any"]]),
        rzone_detail=None if rzone is None else rzone.threshold_text(),
        stress_note=stress_composition(result, hi),
        warnings=cycle_warnings(lt["market_heat"], lt["credit_stress"], lt["momentum"], lo, hi),
        flash=flash_txt, next_checks=nxt, anchors=anchors)


def _n(v, nd=0, sign=False) -> str:
    if v is None:
        return "—"
    if round(v, nd) == 0:          # '-0', '+0' 표기 방지
        return "0"
    return f"{v:+.{nd}f}" if sign else f"{v:.{nd}f}"


def to_markdown(s: Summary) -> str:
    mk = MARKET_LABELS.get(s.market, s.market)
    L = [f"## {mk} · 기준월 {s.month} — 한 장 요약", "",
         f"**종합: {s.stance}** — {s.stance_reason}", "",
         "| 점수 | 현재 | 지난달 대비 | 3개월 대비 |", "|---|---|---|---|",
         f"| 시장 과열 | {_n(s.scores['heat'])} | {_n(s.deltas['heat_1m'], 0, True)} | {_n(s.deltas['heat_3m'], 0, True)} |",
         f"| 신용 스트레스 | {_n(s.scores['stress'])} | {_n(s.deltas['stress_1m'], 0, True)} | {_n(s.deltas['stress_3m'], 0, True)} |",
         f"| 경기·이익 모멘텀 | {_n(s.scores['momentum'])} | {_n(s.deltas['momentum_1m'], 0, True)} | |", "",
         f"- 국면(과열×스트레스): **{s.regime}** · 다이얼 {'—' if s.dial is None else ('0' if s.dial == 0 else f'{s.dial:+d}')} · 연속 {s.persistence}개월 · 데이터 신뢰도 {s.quality}",
         f"- 이익 사이클(6장): {s.earnings.get('text')}"]
    if s.earnings.get("pe") is not None and s.earnings.get("cape") is not None:
        L.append(f"  - 후행 PER {s.earnings['pe']:.2f}배 vs 정상화 PER(CAPE) {s.earnings['cape']:.2f}배")
    L += [f"- R-zone: {s.rzone or '—'}" + (f" — {s.rzone_detail}" if s.rzone_detail else "")]
    if s.stress_note:
        L.append(f"- 신용 스트레스 구성: {s.stress_note}")
    for a in s.anchors:
        L.append(f"- {a}")
    L += ["", "**사전 점검표**(개발자 설계, 미검증 — 백테스트 보고서 참고)", "", "| 구분 | 조건 | 충족 | 현재 |", "|---|---|---|---|"]
    mark = {True: "✔", False: "✘", None: "?"}
    for c in s.opportunity:
        L.append(f"| 적극 검토(모두) | {c.label} | {mark[c.ok]} | {c.detail} |")
    for c in s.caution:
        L.append(f"| 관망·방어(하나라도) | {c.label} | {mark[c.ok]} | {c.detail} |")
    if s.movers:
        L += ["", "**지난달 대비 크게 움직인 지표**(방향 반영 점수)"] + [
            f"- {m['지표']}({m['축']}): {m['이전']} → {m['현재']} ({m['변화']:+.1f})" for m in s.movers]
    if s.warnings:
        L += ["", "**경고**"] + [f"- {w}" for w in s.warnings]
    if s.flash:
        L += ["", "**기준월 이후 속보(채점 제외)**"] + s.flash
    L += ["", "**다음 확인**"] + [f"- {x}" for x in s.next_checks]
    L += ["", "_점수는 자기 과거 분포 대비 위치이며 매수·매도 권고가 아닙니다. 국면 규칙은 백테스트에서 같은 평균 비중의 고정 배분을 이기지 못했습니다._"]
    return "\n".join(L) + "\n"
