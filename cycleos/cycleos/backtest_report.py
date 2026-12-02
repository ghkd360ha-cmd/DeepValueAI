"""백테스트 결과 → 마크다운(결론 먼저, 표본 한계 명시)."""
from __future__ import annotations

from typing import Dict

import pandas as pd

from .registry import MARKET_LABELS
from .report import md_table


def _verdict(full: pd.DataFrame) -> str:
    f = full.set_index("구분")
    static = f.index[2]
    ds = f.loc["전략", "샤프"] - f.loc[static, "샤프"]
    dm = f.loc["전략", "MDD(%)"] - f.loc[static, "MDD(%)"]
    if ds > 0.05 and dm >= 0:
        return f"전략이 같은 평균 비중의 고정 배분보다 샤프 +{ds:.2f}, MDD {dm:+.1f}%p로 우수."
    if ds < -0.02:
        return (f"전략이 같은 평균 비중의 고정 배분보다 샤프 {ds:+.2f}(MDD {dm:+.1f}%p)로 **열위**. "
                "100% 보유 대비 낙폭 축소는 노출을 줄인 효과일 뿐 국면 판단의 부가가치로 볼 수 없음.")
    return f"고정 배분과 차이가 작음(샤프 {ds:+.2f}, MDD {dm:+.1f}%p) — 부가가치 입증 실패."


def build_backtest_report(evals: Dict[str, dict], grids: Dict[str, pd.DataFrame], asof: str,
                          extras: Dict[str, dict] = None) -> str:
    L = ["# CycleOS 실데이터 워크포워드 검증 보고서", "",
         f"- 데이터 기준: {asof} · 평가 시작 2005-01 · 개발 ≤2015-12 / 검증 ≥2016-01 · 거래비용 20bp/회전",
         "- 규칙(사전 고정): 국면 다이얼 → 주식 비중 {−2:25%, −1:50%, 0:75%, +1:100%, +2:100%, 보류:75%}, t월 말 신호를 t+1월에 적용",
         "- 수익률: 가격 + 배당수익률/12(총수익 근사), 현금 = 정책금리/12. 세금·환율 미반영",
         ""]
    for m, ev in evals.items():
        L += [f"## {MARKET_LABELS[m]} ({ev['first']} ~ , 12개월 후 결과 확인 가능 마지막 월 {ev['last_with_fwd12']})", "",
              f"**결론:** {_verdict(ev['full'])}", "",
              "### 1) 점수와 향후 성과의 순위상관(블록 부트스트랩 95% CI, 블록 12개월)",
              md_table(ev["correlations"].round(3), ["점수", "결과", "ρ", "95% CI 하단", "95% CI 상단", "n", "판정"]),
              "> fwd_mdd_12m은 음수일수록 큰 낙폭이므로, 위험 경고 지표라면 ρ가 **음수**여야 정상.", "",
              "### 2) 과열 구간별 향후 12개월", md_table(ev["by_heat"].round(1), list(ev["by_heat"].columns)),
              "### 3) 국면별 향후 12개월 (겹치는 표본: 독립 사건 수는 개월 수보다 훨씬 적음)",
              md_table(ev["by_regime"].round(1), list(ev["by_regime"].columns)),
              "### 4) 전략 성과"]
        for k, name in [("full", "전체"), ("dev", "개발(≤2015)"), ("test", "검증(≥2016)"), ("confirm2_full", "전체 · 2개월 확인 규칙(탐색적)")]:
            L += [f"**{name}**", md_table(ev[k].round(2), list(ev[k].columns))]
        g = grids[m]
        if not g.empty:
            rc = g["개발 샤프(전략−고정)"].rank().corr(g["검증 샤프(전략−고정)"].rank())
            best = g.sort_values("개발 샤프(전략−고정)", ascending=False).iloc[0]
            L += ["### 5) 임계값 과적합 점검", f"- 격자 {len(g)}개 중 검증 구간에서 고정 배분을 이긴 비율: {(g['검증 샤프(전략−고정)'] > 0).mean():.0%}",
                  f"- 개발 1위 (lo={best.lo:.0f}, hi={best.hi:.0f}): 개발 {best['개발 샤프(전략−고정)']:+.3f} → 검증 {best['검증 샤프(전략−고정)']:+.3f}",
                  f"- 개발·검증 순위상관 {rc:.2f} (낮거나 음수면 임계값 최적화는 잡음 맞추기)", ""]
    for m, x in (extras or {}).items():
        L += [f"## {MARKET_LABELS[m]} — v0.5 추가 검증", ""]
        vc = x.get("valuation")
        if vc is not None and not vc.empty:
            L += ["### 6) 밸류에이션 정의 비교(값 자체 ↔ 향후 12개월 수익, 같은 기간)",
                  md_table(vc.round(2), list(vc.columns)),
                  "> 음수일수록 '비쌀 때 이후 수익이 낮았다'. 한국 밸류에이션 채점을 후행 PER에서 정상화 PER(CAPE)로 바꾼 근거는 "
                  "미국(Shiller CAPE)과의 정의 일치·6장 이익 사이클이며, 이 표는 그 결정을 내린 뒤 1회 확인한 결과.", ""]
        co = x.get("checklist")
        if co and co.get("n"):
            L += ["### 7) 사전 점검표(한 장 요약의 종합 판단) 과거 성과 — 결과를 보고 규칙을 바꾸지 않음",
                  md_table(co["by_stance"].round(1), list(co["by_stance"].columns)),
                  md_table(co["by_opp"].round(1), list(co["by_opp"].columns))]
            if "strategy" in co:
                L += ["**종합 판단 → 비중(관망 70%·분할 80%·적극 90%, 상한 대비) vs 같은 평균 비중 고정**",
                      md_table(co["strategy"].round(2), list(co["strategy"].columns))]
            L.append("")
        if x.get("note"):
            L += [x["note"], ""]
    L += ["## 한계", "- ECOS·FRED·Shiller 현재 빈티지 사용: 시차는 반영했지만 사후 수정(선행지수·산업생산·실업률)은 소급 반영됨. "
          "v0.5부터 월간 갱신 때 스냅샷을 보관하므로 이후 기간은 '당시 알 수 있던 값'으로 검증 가능.",
          "- 한국 컨센서스 EPS·대출태도·시장 폭, 미국 마진부채·AAII·선행 PER 미보유(미국은 manual_us.csv 로 보완 가능).",
          "- 2005~2025는 독립적인 대형 사이클이 2~4회뿐이라 통계적 검정력이 낮음. '효과 없음'도 '효과 있음'도 강하게 단정할 수 없음.",
          "- Shiller 가격은 월평균 → 월말 기준보다 변동성·낙폭이 작게 측정됨.", ""]
    return "\n".join(L)
