"""마크다운 진단 보고서: 결론 → 근거 → 반대 증거 → 무효화 조건 → 한계."""
from __future__ import annotations

from typing import List, Optional

import pandas as pd

from .book import BOOK, chapter
from .engine import MarketResult, Quality
from .regime import stress_composition, classify, counter_evidence, cycle_warnings, persistence, regime_history
from .registry import MARKET_LABELS

DISCLAIMER = ("이 점수는 각 지표가 자기 과거 분포(비교 창)에서 어느 위치인지 보여주는 상대 순위입니다. "
              "급락 확률·기대수익률·적정 현금 비중이 아니며 매수·매도 권고가 아닙니다. "
              "40/65 임계값과 가중치는 통계적으로 검증되지 않은 초기 운영값입니다.")


def _fmt(v: Optional[float], nd: int = 0) -> str:
    return "미산출" if v is None or pd.isna(v) else f"{v:.{nd}f}"


def md_table(df: pd.DataFrame, cols: List[str]) -> str:
    if df.empty:
        return "_(해당 없음)_\n"
    head = "| " + " | ".join(cols) + " |\n|" + "---|" * len(cols) + "\n"
    body = ""
    for _, r in df[cols].iterrows():
        cells = []
        for c in cols:
            v = r[c]
            if isinstance(v, float):
                cells.append("" if pd.isna(v) else f"{v:.2f}")
            else:
                cells.append("" if v is None else str(v).replace("|", "/"))
        body += "| " + " | ".join(cells) + " |\n"
    return head + body


def build_report(result: MarketResult, quality: Quality, data_report=None, lo: float = 40, hi: float = 65,
                 qual_temp: Optional[float] = None, synthetic: bool = False, rzone=None,
                 flash: bool = False) -> str:
    """flash=True 는 '실데이터(data/real)'로 계산한 보고서에만 쓴다. KRX 일별 속보는 실제 시장 값이므로
    데모·업로드 데이터 보고서에 붙이면 가상 데이터와 실제 데이터가 섞인다(v0.5에서 발견·수정)."""
    from .causal import chain_links, links_frame, summarize
    from .library import memos_for_chapter
    lt = result.latest()
    reg = classify(lt["market_heat"], lt["credit_stress"], lo, hi)
    hist = regime_history(result.scores["market_heat"], result.scores["credit_stress"], lo, hi)
    ev = result.evidence()
    counters = counter_evidence(ev.to_dict("records"), lt["market_heat"], lo, hi)
    mkt = MARKET_LABELS[result.market]
    lines = [f"# CycleOS {mkt} 사이클 진단 보고서", ""]
    if synthetic:
        lines += ["> ⚠️ **합성(가상) 데모 데이터로 계산한 보고서입니다. 실제 시장 진단이 아닙니다.**", ""]
    lines += [
        f"- 기준월(데이터 마지막 월): **{lt['month']}** · 발표 시차 반영: {'예' if result.params['apply_lag'] else '아니오'}",
        f"- 비교 창 {result.params['window']}개월 · 최소 표본 {result.params['min_periods']}개월 · 임계값 {lo:.0f}/{hi:.0f}",
        f"- 데이터 신뢰도: **{quality.grade}** ({quality.score:.0f}/100) — " + "; ".join(quality.reasons),
        "",
        "## 1. 결론",
        f"- 국면: **{reg.label}** (연속 {persistence(hist)}개월) · 기본 자세: **{reg.stance}**"
        + ("" if reg.dial is None else f" · 공격성 다이얼 {reg.dial:+d} (−2 방어 ~ +2 적극)"),
        f"- {reg.caution}",
        f"- 시장 과열 {_fmt(lt['market_heat'])} (3개월 변화 {_fmt(lt['heat_chg_3m'])}) · "
        f"신용 스트레스 {_fmt(lt['credit_stress'])} (3개월 변화 {_fmt(lt['stress_chg_3m'])}) · "
        f"경기·이익 모멘텀 {_fmt(lt['momentum'])}",
        f"- 과열 지수 커버리지 {_fmt(lt['heat_coverage_pct'])}% · 스트레스 커버리지 {_fmt(lt['stress_coverage_pct'])}%",
    ]
    if not quality.usable:
        lines.append("- ⚠️ 신뢰도 C/D: 포지션 조정 근거로 사용하지 마세요.")
    if qual_temp is not None:
        lines.append(f"- 정성 점검(가난한 자의 시장평가 지침, 왼쪽=과열 쪽 비율): {qual_temp:.0f}%")
    if rzone is not None:
        rl = rzone.latest()
        state = {True: "**진입**", False: "해당 없음", None: "계산 불가"}[rl["any"]]
        lines.append(f"- R-zone(신용+가격 동반 과열, Greenwood 외 2022): {state} · 최근 36개월 중 {rl['months_in_rzone_last36']}개월"
                     + (" · 논문 임계값" if rzone.method == "paper" else " · 자기 분포 변형(논문 확률 적용 불가)"))
        lines.append(f"  - 판정 근거: {rzone.threshold_text()}")
    sc = stress_composition(result)
    if sc:
        lines.append(f"- 신용 스트레스 구성: {sc}")
    from .flash import flash_kr, flash_lines
    fl = flash_lines(flash_kr(result)) if (flash and not synthetic) else []
    if fl:
        lines += ["", "### 기준월 이후 속보(KRX 일별, 채점 제외)",
                  "_핵심 월간표(ECOS)가 아직 공개되지 않은 달입니다. 가격 지표만 먼저 보여 주며, 국면·점수에는 넣지 않습니다._"] + fl
    lines += ["", "## 2. 축별 점수", md_table(result.pillar_latest(), ["축", "점수", "커버리지(%)", "과열 가중치(%)", "실효 가중치(%)", "근거 장"]),
              "_실효 가중치 = 설정 가중치 × 축 커버리지를 산출된 축끼리 재정규화한 값. 과열 지수는 실효 가중치로 계산됩니다._", "",
              "## 3. 지표별 근거", md_table(ev, ["축", "지표", "값", "단위", "관측월", "원값 백분위", "점수(방향 반영)", "표본수", "방향", "상태"]),
              "_원값 백분위 = 값 자체의 120개월 순위. 점수(방향 반영) = '낮을수록↑' 지표는 100−백분위로 뒤집은 값이며 축 점수에 들어갑니다._", "",
              "## 3-1. 인과 사슬(2·12장)", md_table(links_frame(chain_links(result, rzone)), ["고리", "대리지표", "점수", "3개월 변화", "상태"]),
              summarize(chain_links(result, rzone)).replace("~", "\\~"), "",   # '①~⑥…⑦~⑧' 취소선 방지
              "## 4. 반대 증거(스틸맨)"]
    for w in cycle_warnings(lt["market_heat"], lt["credit_stress"], lt["momentum"], lo, hi):
        lines.append(f"- ⚠️ {w}")
    if counters:
        lines += [f"- {n}: 점수 {p:.0f} — {why}" for n, p, why in counters]
    else:
        lines.append("- 판정과 반대 방향으로 강하게 치우친 과열 지표는 없습니다. (지표 간 합의는 '정답'의 증거가 아니라 같은 데이터 구조의 결과일 수 있습니다.)")
    lines += ["", "## 5. 무효화 조건과 다음 확인", f"- {reg.invalidation}",
              "- 국면이 바뀌어도 1개월 관측만으로 행동하지 말고 2~3개월 지속성·변화 속도를 확인합니다(15장).",
              "", "## 6. 책 연결"]
    for no in reg.chapters:
        c = chapter(no)
        lines.append(f"- {no}장 {c.title_ko}: {c.question}")
        for mm in memos_for_chapter(no)[:2]:
            lines.append(f"  - 관련 오크트리 메모: [{mm.title}]({mm.url}) ({mm.date})" + (f" · [공식 한국어 번역]({mm.kr_url})" if mm.kr_url else ""))
    lines += ["", "## 7. 한계", f"- {DISCLAIMER}",
              "- 데이터의 정의 변경·수정치(빈티지)·구조 변화는 프로그램이 판별하지 못합니다.",
              f"- 책 관련 문장은 『{BOOK['title_ko']}』의 요약·해석이며 원문 인용이 아닙니다. 메모 링크는 저자의 1차 출처입니다."]
    if data_report is not None:
        lines += ["", "## 부록. 입력 데이터 점검"] + [f"- {s}" for s in data_report.summary_lines()]
    return "\n".join(lines) + "\n"
