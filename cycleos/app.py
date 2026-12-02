"""CycleOS KR·US — Streamlit 대시보드.  실행: streamlit run app.py"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from cycleos import __version__
from cycleos.book import (BOOK, CAUSAL_CHAIN, CHAPTERS, PRINCIPLES, SUMMARY_DISCLAIMER, load_user_quotes)
from cycleos.checklist import (SUCCESS_ITEMS, TEMPERATURE_ITEMS, compare_with_quant, success_warning, temperature)
from cycleos.data_io import load_frame, template_csv
from cycleos.engine import assess_quality, export_frame, redundancy, score_market
from cycleos.fred import FredUnavailable, build_us_frame, combine
from cycleos.regime import classify, counter_evidence, cycle_warnings, persistence, regime_history
from cycleos.registry import DEFAULT_HEAT_WEIGHTS, HEAT_PILLARS, MARKET_LABELS, PILLAR_LABELS
from cycleos.report import DISCLAIMER, build_report
from cycleos import calculators as calc
from cycleos import journal as jr
from cycleos import poor_mans_guide as pmg
from cycleos.casebook import agreement_summary, compare_calls
from cycleos.causal import chain_links, links_frame, summarize
from cycleos.fragility import PAPER, compute_rzone, rzone_outcomes
from cycleos.library import fact_checks_frame, memos_for_chapter, memos_frame, papers_frame
from cycleos import personal as PS
from cycleos import snapshots as SNAP
from cycleos import summary as S

DEMO = {"KR": ROOT / "data" / "demo_kr_SYNTHETIC.csv", "US": ROOT / "data" / "demo_us_SYNTHETIC.csv"}
REAL = {"KR": ROOT / "data" / "real" / "kr_monthly.csv", "US": ROOT / "data" / "real" / "us_monthly.csv"}
PRICE = {"KR": ROOT / "data" / "real" / "kr_price.csv", "US": ROOT / "data" / "real" / "us_price.csv"}
REAL_LABEL = "실데이터(ECOS·FRED·Shiller)"
JOURNAL = ROOT / "data" / "journal.csv"

st.set_page_config(page_title="CycleOS KR·US", page_icon="🧭", layout="wide")
st.title("CycleOS KR·US | 마켓 사이클 위치 진단")
st.caption(f"v{__version__} · 『{BOOK['title_ko']}』({BOOK['author']}) 관점을 데이터로 구조화한 의사결정 보조 도구 · 예측/매매 신호 아님")


def _mtime(*paths) -> tuple:
    return tuple(Path(p).stat().st_mtime_ns if Path(p).exists() else 0 for p in paths)


@st.cache_data(show_spinner=False)
def _load_path(path: str, market: str, mtime: tuple = ()):
    """mtime 을 키에 포함: 데이터 재구축 후 앱을 재시작하지 않아도 새 파일을 읽음(v0.3.2)."""
    return load_frame(path, market)


@st.cache_data(show_spinner=False)
def _load_bytes(data: bytes, market: str):
    return load_frame(data, market)


@st.cache_data(show_spinner="워크포워드 백테스트 계산 중…")
def _backtest(market: str, window: int, minp: int, lag: bool, wts: tuple, lo: int, hi: int, mtime: tuple = ()):
    from cycleos.backtest import evaluate, load_price, threshold_grid
    frame, _ = load_frame(str(REAL[market]), market)
    res = score_market(frame, market, window=window, min_periods=minp, heat_weights=dict(wts), apply_lag=lag)
    price = load_price(PRICE[market])
    return evaluate(res, price, lo, hi), threshold_grid(res, price)


@st.cache_data(show_spinner="FRED에서 미국 지표를 받는 중…", ttl=3600)
def _fred():
    df, prov = build_us_frame()
    return load_frame(df, "US")[0], prov


# ---------------- 사이드바 ----------------
with st.sidebar:
    st.header("1) 시장과 데이터")
    view = st.radio("분석 대상", ["한국", "미국", "한국+미국 비교"], index=0, key="view")
    markets = {"한국": ["KR"], "미국": ["US"], "한국+미국 비교": ["KR", "US"]}[view]
    sources = {}
    for m in markets:
        opts_src = ([REAL_LABEL] if REAL[m].exists() else []) + ["데모(합성)", "CSV 업로드"]
        src = st.radio(f"{MARKET_LABELS[m]} 데이터", opts_src, key=f"src_{m}")
        up = st.file_uploader(f"{MARKET_LABELS[m]} 월별 CSV", type=["csv"], key=f"up_{m}",
                              disabled=src != "CSV 업로드")
        use_fred = False
        if m == "US" and src == "CSV 업로드":   # 실데이터에는 FRED가 이미 포함, 데모에는 섞으면 안 됨
            use_fred = st.checkbox("FRED 공개 데이터로 빈 칸 보완(인터넷 필요)", key="fred", value=False)
        sources[m] = (src, up, use_fred)
        st.download_button(f"{MARKET_LABELS[m]} CSV 양식", template_csv(m).encode("utf-8-sig"),
                           file_name=f"cycleos_template_{m.lower()}.csv", key=f"tpl_{m}")
    st.divider()
    st.header("2) 분석 파라미터")
    window = st.slider("비교 창(개월)", 36, 240, 120, 12, key="window")
    min_periods = st.slider("최소 표본(개월)", 24, window, min(36, window), 6, key="minp")
    apply_lag = st.checkbox("발표 시차 반영(권장: 당시 알 수 없던 값 사용 방지)", value=True, key="lag")
    lo, hi = st.slider("국면 임계값(하단, 상단)", 10, 90, (40, 65), 5, key="thr")
    if lo >= hi:
        st.error("하단 임계값은 상단보다 작아야 합니다.")
        st.stop()
    with st.expander("과열 지수 가중치(합계 자동 정규화)"):
        weights = {p: st.slider(PILLAR_LABELS[p], 0, 50, int(DEFAULT_HEAT_WEIGHTS[p] * 100), key=f"w_{p}")
                   for p in HEAT_PILLARS}
        if sum(weights.values()) == 0:
            st.error("가중치 합계가 0입니다.")
            st.stop()

# ---------------- 데이터 적재·채점 ----------------
results, reports, qualities, synthetic, provenance = {}, {}, {}, {}, {}
prices, rzones, summaries = {}, {}, {}
for m, (src, up, use_fred) in sources.items():
    try:
        if src == "CSV 업로드":
            if up is None:
                st.warning(f"{MARKET_LABELS[m]}: CSV를 업로드하세요(사이드바에서 양식 다운로드 가능).")
                continue
            frame, rep = _load_bytes(up.getvalue(), m)
            synthetic[m] = False
        elif src == REAL_LABEL:
            frame, rep = _load_path(str(REAL[m]), m, _mtime(REAL[m]))
            synthetic[m] = False
        else:
            frame, rep = _load_path(str(DEMO[m]), m, _mtime(DEMO[m]))
            synthetic[m] = True
        if use_fred:
            try:
                fred_frame, prov = _fred()
                frame = combine(frame, fred_frame)
                provenance[m] = prov
            except FredUnavailable as exc:
                st.warning(f"FRED 보완 실패 — CSV 값만 사용합니다. ({exc})")
        res = score_market(frame, m, window=window, min_periods=min_periods, heat_weights=weights, apply_lag=apply_lag)
    except ValueError as exc:
        st.error(f"{MARKET_LABELS[m]} 데이터를 분석할 수 없습니다: {exc}")
        continue
    results[m], reports[m] = res, rep
    qualities[m] = assess_quality(res, rep)
    price_df = pd.read_csv(PRICE[m]) if (src == REAL_LABEL and PRICE[m].exists()) else None
    prices[m] = price_df
    rzones[m] = compute_rzone(res, price_df) if price_df is not None else None
    summaries[m] = S.build(res, qualities[m], rzones[m], price_df, lo, hi, flash=(src == REAL_LABEL))

if not results:
    st.stop()
if any(synthetic.get(m) for m in results):
    st.info("데모는 프로그램 동작 확인용 **합성(가상) 데이터**입니다. 실제 한국·미국 시장 수치가 아니며 투자 판단에 쓰면 안 됩니다.")

TAB_NAMES = ["📋 한 장 요약", "🧭 상세 진단", "🔗 인과 사슬·R-zone", "🌡 체크리스트", "🧮 계산기·내 위험", "📒 기록장",
             "📚 책·원문", "🧪 데이터·검증"]
tabs = st.tabs(TAB_NAMES)
# v0.5: 11개 탭을 8개로 묶음(같은 탭에 여러 블록이 순서대로 붙음)
T = {"summary": tabs[0], "cmp": tabs[0], "report": tabs[0], "diag": tabs[1], "chain": tabs[2], "check": tabs[3],
     "calc": tabs[4], "journal": tabs[5], "book": tabs[6], "lib": tabs[6], "quality": tabs[7], "bt": tabs[7], "snap": tabs[7]}
used_real = [m for m in results if sources[m][0] == REAL_LABEL]
if used_real:
    prov_file = ROOT / "data" / "real" / "provenance.json"
    built = __import__("json").loads(prov_file.read_text(encoding="utf-8")).get("built_at_utc", "?") if prov_file.exists() else "?"
    st.caption(f"실데이터 수집 시각(UTC): {built} · 갱신: update_monthly(또는 `python -m cycleos.monthly`) · ECOS·FRED·Shiller 현재 빈티지(사후 수정 포함), 매달 스냅샷 보관")


def _md(text: str) -> str:
    """'①~⑥ … ⑦~⑧'처럼 물결표가 두 번 나오면 마크다운 취소선이 되므로 이스케이프."""
    return str(text).replace("~", "\\~")


def _fmt(v, nd=0):
    return "미산출" if v is None else f"{v:.{nd}f}"


def coordinate_chart(res, lo, hi, n=36):
    d = res.scores.dropna(subset=["market_heat", "credit_stress"]).tail(n)
    fig = go.Figure()
    for x0, x1, y0, y1, color in [(hi, 100, 0, hi, "rgba(230,140,40,0.10)"), (hi, 100, hi, 100, "rgba(200,40,40,0.12)"),
                                  (0, lo, hi, 100, "rgba(60,90,200,0.10)"), (0, 100, hi, 100, "rgba(200,40,40,0.04)")]:
        fig.add_shape(type="rect", x0=x0, x1=x1, y0=y0, y1=y1, fillcolor=color, line_width=0, layer="below")
    if len(d):
        fig.add_trace(go.Scatter(x=d["market_heat"], y=d["credit_stress"], mode="lines+markers",
                                 text=d.index.astype(str), hovertemplate="%{text}<br>과열 %{x:.0f} · 스트레스 %{y:.0f}",
                                 line=dict(color="rgba(120,120,120,0.6)"), marker=dict(size=6), name="경로"))
        fig.add_trace(go.Scatter(x=[d["market_heat"].iloc[-1]], y=[d["credit_stress"].iloc[-1]], mode="markers+text",
                                 text=[str(d.index[-1])], textposition="top center", marker=dict(size=14, color="crimson"),
                                 name="최신"))
    for v in (lo, hi):
        fig.add_vline(x=v, line_dash="dot", line_color="gray")
        fig.add_hline(y=v, line_dash="dot", line_color="gray")
    fig.update_layout(height=430, xaxis=dict(range=[0, 100], title="시장 과열(0~100)"),
                      yaxis=dict(range=[0, 100], title="신용 스트레스(0~100)"), showlegend=False,
                      title=f"최근 {n}개월 경로(과열 × 신용 스트레스)", margin=dict(t=50, b=40))
    return fig


# ---------------- 한 장 요약 ----------------
STANCE_STYLE = {"관망·방어": st.error, "분할·소액(선별)": st.warning, "적극 검토(분할)": st.success}
with T["summary"]:
    st.caption("이번 달 판단에 필요한 것만 모았습니다. 자세한 근거는 '상세 진단', 데이터 출처·검증은 '데이터·검증' 탭에 있습니다.")
    for m, s_ in summaries.items():
        st.subheader(f"{MARKET_LABELS[m]} · 기준월 {s_.month}" + (" · ⚠️합성 데이터" if synthetic.get(m) else ""))
        STANCE_STYLE.get(s_.stance, st.info)(_md(f"종합: {s_.stance} — {s_.stance_reason}"))
        c = st.columns(5)
        dl = lambda v: None if v is None or round(v) == 0 else f"{v:+.0f} (지난달)"
        c[0].metric("과열", _fmt(s_.scores["heat"]), dl(s_.deltas["heat_1m"]), delta_color="inverse")
        c[1].metric("신용 스트레스", _fmt(s_.scores["stress"]), dl(s_.deltas["stress_1m"]), delta_color="inverse")
        c[2].metric("모멘텀", _fmt(s_.scores["momentum"]), dl(s_.deltas["momentum_1m"]), delta_color="off")
        c[3].metric("국면 다이얼", "—" if s_.dial is None else ("0" if s_.dial == 0 else f"{s_.dial:+d}"),
                    help="−2 최대 방어 ~ +2 적극. 매매 신호가 아니라 숙고의 출발점(14장)")
        c[4].metric("데이터 신뢰도", s_.quality)
        st.markdown(f"- **국면:** {s_.regime} · 연속 {s_.persistence}개월")
        st.markdown(f"- **이익 사이클(6장):** {s_.earnings.get('text')}"
                    + (f" · 후행 PER {s_.earnings['pe']:.2f}배 vs 정상화 PER {s_.earnings['cape']:.2f}배"
                       if s_.earnings.get("pe") and s_.earnings.get("cape") else ""))
        if s_.rzone:
            st.markdown(f"- **R-zone(9·12장):** {s_.rzone} — " + _md(s_.rzone_detail or ""))
        if s_.stress_note:
            st.markdown(f"- **신용 스트레스 구성:** {s_.stress_note}")
        for a_ in s_.anchors:
            st.markdown(f"- **{a_.split(':')[0]}:**{':'.join(a_.split(':')[1:])}")
        mark = {True: "✔", False: "✘", None: "?"}
        tbl = pd.DataFrame([{"구분": "적극 검토(모두 충족)", "조건": c_.label, "충족": mark[c_.ok], "현재": c_.detail} for c_ in s_.opportunity]
                           + [{"구분": "관망·방어(하나라도)", "조건": c_.label, "충족": mark[c_.ok], "현재": c_.detail} for c_ in s_.caution])
        st.markdown("**사전 점검표**(개발자 설계·미검증 — '데이터·검증' 탭의 백테스트 7번 참고)")
        st.dataframe(tbl, hide_index=True)
        a, b = st.columns(2)
        with a:
            if s_.movers:
                st.markdown("**지난달 대비 크게 움직인 지표**")
                st.markdown(_md("\n".join(f"- {x['지표']}: {x['이전']} → {x['현재']} ({x['변화']:+.1f})" for x in s_.movers)))
            for w_ in s_.warnings:
                st.caption(_md("⚠ " + w_))
        with b:
            st.markdown("**다음 확인**")
            st.markdown(_md("\n".join(f"- {x}" for x in s_.next_checks)))
        if s_.flash:
            st.info(_md("기준월 이후 속보(KRX 일별, 채점 제외)\n\n" + "\n".join(s_.flash)))
        st.download_button(f"{MARKET_LABELS[m]} 한 장 요약(.md)", S.to_markdown(s_).encode("utf-8"),
                           file_name=f"cycleos_summary_{m.lower()}_{s_.month}.md", key=f"sum_{m}")
        st.divider()
    st.caption("점수는 자기 과거 분포 대비 위치이며 매수·매도 권고가 아닙니다. 국면 규칙은 백테스트에서 같은 평균 비중의 고정 배분을 이기지 못했습니다.")

# ---------------- 탭 1: 진단 ----------------
with T["diag"]:
    for m, res in results.items():
        lt = res.latest()
        reg = classify(lt["market_heat"], lt["credit_stress"], lo, hi)
        hist = regime_history(res.scores["market_heat"], res.scores["credit_stress"], lo, hi)
        q = qualities[m]
        st.subheader(f"{MARKET_LABELS[m]} · 기준월 {lt['month']}" + (" · ⚠️합성 데이터" if synthetic.get(m) else ""))
        c = st.columns(5)
        c[0].metric("시장 과열", _fmt(lt["market_heat"]), None if lt["heat_chg_3m"] is None else f"{lt['heat_chg_3m']:+.0f} (3개월)", delta_color="inverse")
        c[1].metric("신용 스트레스", _fmt(lt["credit_stress"]), None if lt["stress_chg_3m"] is None else f"{lt['stress_chg_3m']:+.0f} (3개월)", delta_color="inverse")
        c[2].metric("경기·이익 모멘텀", _fmt(lt["momentum"]))
        c[3].metric("공격성 다이얼", "—" if reg.dial is None else f"{reg.dial:+d}", help="−2 최대 방어 ~ +2 적극. 자산 비중 지시가 아니라 숙고의 출발점(14장).")
        c[4].metric("데이터 신뢰도", f"{q.grade} ({q.score:.0f})")
        st.markdown(f"#### 국면: {reg.label}  ·  연속 {persistence(hist)}개월")
        st.markdown(f"**기본 자세: {reg.stance}** — {reg.caution}")
        if m in summaries and summaries[m].earnings.get("gauge") is not None:
            st.caption("이익 사이클(6장): " + summaries[m].earnings["text"])
        from cycleos.regime import stress_composition
        _sc = stress_composition(res)
        if _sc:
            st.warning("신용 스트레스 구성: " + _sc)
        st.caption("무효화 조건: " + reg.invalidation + " · 근거 장: " + ", ".join(f"{x}장" for x in reg.chapters))
        for wmsg in cycle_warnings(lt["market_heat"], lt["credit_stress"], lt["momentum"], lo, hi):
            st.warning(wmsg)
        rz = rzones.get(m)
        if rz is not None:
            rl = rz.latest()
            if rl["any"]:
                st.error(f"R-zone(신용+가격 동반 과열) 진입 중 — {rl['current_streak_start']}부터. 9·12장 '취약성 누적' 고리가 켜져 있습니다(인과 사슬 탭).")
            elif rl["any"] is not None:
                st.caption(f"R-zone(신용+가격 동반 과열): 해당 없음 · 최근 36개월 중 {rl['months_in_rzone_last36']}개월 · 방식: "
                           + ("Greenwood 외(2022) 논문 임계값" if rz.method == "paper" else "자기 과거 분포 변형"))
        st.caption(_md("인과 사슬: " + summarize(chain_links(res, rz))))
        if m == "KR" and sources[m][0] == REAL_LABEL:
            from cycleos.flash import flash_kr
            fdf = flash_kr(res)
            if not fdf.empty:
                st.info("기준월 이후 속보(KRX 일별, 채점 제외) — 핵심 월간표가 나오기 전 가격 지표만 먼저 표시합니다.")
                st.dataframe(fdf, hide_index=True)
        if not q.usable:
            st.error("데이터 신뢰도 C/D — 포지션 조정 근거로 사용하지 마세요. 사유: " + "; ".join(q.reasons))
        elif q.reasons:
            st.caption("신뢰도 메모: " + "; ".join(q.reasons))
        left, right = st.columns([1.05, 1])
        with left:
            if lt["market_heat"] is not None and lt["credit_stress"] is not None:
                st.plotly_chart(coordinate_chart(res, lo, hi), key=f"coord_{m}")
            else:
                st.info(f"최신 월의 과열·스트레스를 모두 산출할 수 없습니다. 마지막 과열 산출 월: {lt['last_heat_month']}")
        with right:
            pl = res.pillar_latest()
            plv = pl.dropna(subset=["점수"])
            if not plv.empty:
                fig = px.bar(plv, x="점수", y="축", orientation="h", range_x=[0, 100], text="점수",
                             hover_data=["커버리지(%)", "근거 장"], title="축별 과거 분포상 위치")
                fig.update_traces(texttemplate="%{text:.0f}")
                fig.update_layout(height=430, yaxis={"categoryorder": "total ascending"}, margin=dict(t=50, b=40))
                st.plotly_chart(fig, key=f"pillar_{m}")
        ev = res.evidence()
        counters = counter_evidence(ev.to_dict("records"), lt["market_heat"], lo, hi)
        st.markdown("**반대 증거(스틸맨)** — 판정과 반대 방향을 가리키는 지표")
        if counters:
            st.markdown("\n".join(f"- {n}: 점수 {p:.0f} · {why}" for n, p, why in counters))
        else:
            st.caption("강한 반대 신호 없음. 지표 간 합의가 정답을 보장하지는 않습니다(같은 요인에 함께 반응할 수 있음).")
        with st.expander("지표별 근거(값·관측월·원값 백분위·방향 반영 점수·표본수)", expanded=False):
            st.caption("원값 백분위 = 값 자체의 순위. 점수(방향 반영) = '낮을수록↑' 지표는 뒤집은 값으로, 축 점수에 들어갑니다.")
            st.dataframe(ev.drop(columns=["key"]), hide_index=True)
        trend = res.scores[["market_heat", "credit_stress", "momentum"]].tail(180).copy()
        trend.index = trend.index.to_timestamp(how="end")
        long = trend.reset_index(names="date").melt(id_vars="date", var_name="축", value_name="점수")
        long["축"] = long["축"].map({"market_heat": "시장 과열", "credit_stress": "신용 스트레스", "momentum": "경기·이익 모멘텀"})
        fig3 = px.line(long, x="date", y="점수", color="축", range_y=[0, 100], title="최근 15년 추이")
        for v in (lo, hi):
            fig3.add_hline(y=v, line_dash="dot", line_color="gray")
        fig3.update_layout(height=320, margin=dict(t=50, b=30))
        st.plotly_chart(fig3, key=f"trend_{m}")
        st.divider()
    st.warning(DISCLAIMER)

# ---------------- 탭 2: 비교 ----------------
with T["cmp"]:
    if len(results) < 2:
        st.caption("한·미 비교는 사이드바에서 '한국+미국 비교'를 고르면 여기에 나옵니다.")
    else:
        st.subheader("한·미 비교")
        rows = []
        for m, res in results.items():
            lt = res.latest()
            reg = classify(lt["market_heat"], lt["credit_stress"], lo, hi)
            rows.append({"시장": MARKET_LABELS[m], "기준월": lt["month"], "과열": lt["market_heat"], "스트레스": lt["credit_stress"],
                         "모멘텀": lt["momentum"], "국면": reg.label, "다이얼": reg.dial, "신뢰도": qualities[m].grade})
        st.dataframe(pd.DataFrame(rows), hide_index=True)
        if len({r["기준월"] for r in rows}) > 1:
            st.warning("두 시장의 기준월이 다릅니다. 같은 시점 비교가 아닙니다.")
        st.caption("점수는 각 시장의 '자기 과거' 대비 위치입니다. 한국 과열 70과 미국 과열 70은 절대 수준이 같다는 뜻이 아닙니다.")
        frames = []
        for m, res in results.items():
            s = res.scores[["market_heat", "credit_stress"]].copy()
            s.index = s.index.to_timestamp(how="end")
            s = s.reset_index(names="date").melt(id_vars="date", var_name="축", value_name="점수")
            s["시리즈"] = MARKET_LABELS[m] + "·" + s["축"].map({"market_heat": "과열", "credit_stress": "스트레스"})
            frames.append(s)
        fig = px.line(pd.concat(frames), x="date", y="점수", color="시리즈", range_y=[0, 100], title="한·미 과열/스트레스 추이")
        fig.update_layout(height=380)
        st.plotly_chart(fig, key="cmp")

# ---------------- 탭 3: 체크리스트 ----------------
with T["check"]:
    st.markdown("#### 가난한 자의 시장평가 지침 (The Poor Man's Guide to Market Assessment)")
    st.caption(f"출처: {pmg.SOURCE} · [원문 PDF]({pmg.SOURCE_URL}) · 영문 항목은 원문 그대로, 한국어는 번역. "
               "원문 지시: 각 쌍에서 오늘을 더 잘 설명하는 쪽에 체크하고, 대부분이 왼쪽이면 '지갑을 꽉 쥐어라'.")
    ref_m = next(iter(results))
    sugg = pmg.data_suggestions(results[ref_m], hi=hi, lo=100 - hi)
    st.caption(f"오른쪽 '데이터 참고'는 {MARKET_LABELS[ref_m]} 정량 지표가 가리키는 쪽입니다(정답이 아님, 판단은 직접).")
    pm_answers = {}
    for row in pmg.ROWS:
        a, b, c = st.columns([2.2, 3.6, 2.2])
        a.markdown(f"**{row.category_ko}** <span style='font-size:0.8em'>({row.category_en} · {row.chapter}장)</span>", unsafe_allow_html=True)
        choice = b.radio(row.key, [f"← {row.left_ko} ({row.left_en})", "모름", f"{row.right_ko} ({row.right_en}) →"],
                         index=1, horizontal=True, key=f"pmg_{row.key}", label_visibility="collapsed")
        pm_answers[row.key] = "L" if choice.startswith("←") else "R" if choice.endswith("→") else None
        sg = sugg.get(row.key)
        if sg:
            side = {"L": "← 왼쪽", "R": "오른쪽 →", None: "중간/불명"}[sg["side"]]
            c.caption(f"데이터 참고: {side} ({sg['basis']})")
    res_pm = pmg.score(pm_answers)
    st.metric("왼쪽(과열 쪽) 비율", "응답 12개 이상 필요" if res_pm["left_pct"] is None else f"{res_pm['left_pct']:.0f}%",
              help="점수화와 2/3·1/3 구분은 개발자가 붙인 요약 장치입니다. 원문은 점수를 매기지 않습니다.")
    st.write(res_pm["reading"])
    st.session_state["qual_temp"] = res_pm["left_pct"]
    for m, res in results.items():
        st.write(f"{MARKET_LABELS[m]}: " + compare_with_quant(res_pm["left_pct"], res.latest()["market_heat"]))
    with st.expander("원문 표의 결론부(올바른 자질·저지를 수 있는 실수)"):
        st.dataframe(pd.DataFrame(pmg.IMPLICATIONS, columns=["구분", "왼쪽이 많을 때(영문)", "오른쪽이 많을 때(영문)", "왼쪽(한국어)", "오른쪽(한국어)"]), hide_index=True)
    with st.expander("한국 시장 보완 문항(자체 작성 12문항, 1~5점)"):
        opts = ["미응답", "1", "2", "3", "4", "5"]
        answers = {}
        for it in TEMPERATURE_ITEMS:
            a, b, cc = st.columns([2.2, 3, 2.2])
            a.markdown(f"**{it.topic}** ({it.chapter}장)<br><span style='font-size:0.85em'>1 = {it.cold}</span>", unsafe_allow_html=True)
            v = b.select_slider(it.topic, options=opts, value="미응답", key=f"t_{it.key}", label_visibility="collapsed")
            cc.markdown(f"<span style='font-size:0.85em'>5 = {it.hot}</span>", unsafe_allow_html=True)
            answers[it.key] = None if v == "미응답" else int(v)
        qt = temperature(answers)
        st.metric("보완 문항 온도", "응답 60% 이상 필요" if qt is None else f"{qt:.0f}/100")
    st.divider()
    st.markdown("**16장 '성공의 사이클' 자가진단**")
    flags = {k: st.checkbox(txt, key=f"s_{k}") for k, txt in SUCCESS_ITEMS}
    n, msg = success_warning(flags)
    st.write(f"해당 {n}/{len(SUCCESS_ITEMS)} — {msg}")

# ---------------- 탭 4: 책 ----------------
with T["book"]:
    st.markdown(f"### 『{BOOK['title_ko']}』 — {BOOK['title_en']} ({BOOK['author']}, {BOOK['year']})")
    st.info(SUMMARY_DISCLAIMER)
    st.markdown("**핵심 원칙(요약)**")
    st.markdown("\n".join(f"- **{a}** — {b}" for a, b in PRINCIPLES))
    st.markdown("**사이클 인과 사슬(요약)**: " + " → ".join(a for a, _ in CAUSAL_CHAIN) + " → (반복)")
    quotes, qprob = load_user_quotes(ROOT / "data" / "book_quotes.csv")
    for p in qprob:
        st.warning("인용 파일: " + p)
    part = None
    for ch in CHAPTERS:
        if ch.part != part:
            part = ch.part
            st.markdown(f"#### {part}")
        with st.expander(f"{ch.no}장. {ch.title_ko} ({ch.title_en})"):
            st.markdown(f"**저자의 핵심 주장(요약)** — {ch.core}")
            st.markdown(f"**논증 구조** — {ch.logic}")
            st.markdown(f"**숨은 전제·한계(해석)** — {ch.limits}")
            st.markdown(f"**프로그램 반영** — {ch.program}")
            st.markdown(f"**점검 질문** — {ch.question}")
            rel = memos_for_chapter(ch.no)
            if rel:
                st.markdown("**같은 주제의 오크트리 메모(무료 1차 출처)**")
                for mm in rel:
                    line = f"- [{mm.title}]({mm.url}) ({mm.date})" + (f" · [공식 한국어 번역]({mm.kr_url})" if mm.kr_url else "") + f" — {mm.gist}"
                    st.markdown(line)
                    if mm.quote:
                        st.markdown(f"  > {mm.quote}  \n  > — Howard Marks, *{mm.title}* ({mm.date}) 원문")
            qq = quotes[quotes["chapter"] == ch.no] if not quotes.empty else quotes
            if len(qq):
                st.markdown("**원문 인용(사용자 입력·출처 표기)**")
                for _, r in qq.iterrows():
                    st.markdown(f"> {r['quote']}\n>\n> — {r['edition']}, p.{r['page']}" + (f" · {r['note']}" if r["note"] else ""))
            else:
                st.caption("원문 인용 없음 — data/book_quotes.csv 에 장·쪽·판본과 함께 직접 확인한 짧은 인용을 추가하면 여기에 표시됩니다.")

# ---------------- 탭 5: 품질 ----------------
with T["quality"]:
    for m, res in results.items():
        st.subheader(f"{MARKET_LABELS[m]} 데이터 품질 — {qualities[m].grade} ({qualities[m].score:.0f}/100)")
        st.markdown("\n".join(f"- {s}" for s in reports[m].summary_lines() + qualities[m].reasons))
        if m in provenance:
            st.caption("FRED 보완 열: " + ", ".join(f"{k}({v})" for k, v in provenance[m].items()))
        if reports[m].cell_issues:
            st.dataframe(pd.DataFrame(reports[m].cell_issues), hide_index=True)
        red = redundancy(res)
        st.markdown("**중복 신호 점검**(|스피어만 ρ| ≥ 0.8): 같은 현상을 여러 번 세고 있을 가능성")
        if red.empty:
            st.caption("해당 없음")
        else:
            st.dataframe(red, hide_index=True)
        st.caption("프로그램이 검증하지 못하는 것: 원천 정의 변경, 수정치(빈티지), 상장폐지·편입 변화, 시장 구조 변화(17장).")

# ---------------- 탭 6: 백테스트 ----------------
with T["bt"]:
    if not used_real:
        st.info("백테스트는 사이드바에서 '실데이터'를 선택했을 때만 실행됩니다(가격·현금수익률 파일 필요).")
    for m in used_real:
        if not PRICE[m].exists():
            st.warning(f"{MARKET_LABELS[m]}: 가격 파일이 없습니다.")
            continue
        ev, grid = _backtest(m, window, min_periods, apply_lag, tuple(sorted(weights.items())), lo, hi, _mtime(REAL[m], PRICE[m]))
        st.subheader(f"{MARKET_LABELS[m]} 워크포워드 검증 ({ev['first']}~, 12M 결과 확인 마지막 월 {ev['last_with_fwd12']})")
        from cycleos.backtest_report import _verdict
        st.markdown("**결론:** " + _verdict(ev["full"]))
        st.caption("규칙(사전 고정): 다이얼 −2:25%, −1:50%, 0:75%, +1·+2:100%, 보류:75% · t월 말 신호 → t+1월 · 비용 20bp/회전 · 비교 기준은 같은 평균 비중의 고정 배분")
        a, b = st.columns(2)
        with a:
            st.markdown("점수 ↔ 향후 성과 순위상관(블록 부트스트랩 95% CI)")
            st.dataframe(ev["correlations"].round(3), hide_index=True)
            st.markdown("과열 구간별 향후 12개월")
            st.dataframe(ev["by_heat"].round(1), hide_index=True)
        with b:
            st.markdown("국면별 향후 12개월(겹치는 표본 — 독립 사건 수는 적음)")
            st.dataframe(ev["by_regime"].round(1), hide_index=True)
        for k, name in [("full", "전체"), ("dev", "개발 ≤2015"), ("test", "검증 ≥2016")]:
            st.markdown(f"**성과 — {name}**")
            st.dataframe(ev[k].round(2), hide_index=True)
        paths = ev["paths"].drop(columns="비중")
        curve = (1 + paths).cumprod()
        curve.index = curve.index.to_timestamp(how="end")
        long = curve.reset_index(names="date").melt(id_vars="date", var_name="구분", value_name="누적")
        figb = px.line(long, x="date", y="누적", color="구분", log_y=True, title="누적 성과(로그)")
        figb.update_layout(height=340)
        st.plotly_chart(figb, key=f"bt_{m}")
        if not grid.empty:
            rc = grid["개발 샤프(전략−고정)"].rank().corr(grid["검증 샤프(전략−고정)"].rank())
            st.markdown(f"**임계값 과적합 점검** — 검증 구간에서 고정 배분을 이긴 격자 비율 "
                        f"{(grid['검증 샤프(전략−고정)'] > 0).mean():.0%}, 개발·검증 순위상관 {rc:.2f}")
            st.dataframe(grid.round(3), hide_index=True)
        st.divider()

# ---------------- 탭 7: 보고서 ----------------
with T["report"]:
    st.subheader("보고서 내려받기")
    for m, res in results.items():
        md = build_report(res, qualities[m], reports[m], lo, hi, st.session_state.get("qual_temp"), synthetic.get(m, False),
                          rzones.get(m), flash=(sources[m][0] == REAL_LABEL))
        st.download_button(f"{MARKET_LABELS[m]} 진단 보고서(.md)", md.encode("utf-8"),
                           file_name=f"cycleos_{m.lower()}_{res.latest()['month']}.md", key=f"md_{m}")
        st.download_button(f"{MARKET_LABELS[m]} 계산 결과(.csv)", export_frame(res).to_csv(index=False).encode("utf-8-sig"),
                           file_name=f"cycleos_{m.lower()}_scores.csv", key=f"csv_{m}")
        with st.expander(f"{MARKET_LABELS[m]} 보고서 미리보기"):
            st.markdown(md)

# ---------------- 인과 사슬·R-zone ----------------
with T["chain"]:
    st.markdown("2·12장의 '과잉과 교정' 사슬을 고리별로 읽습니다. 각 고리는 가장 가까운 대리지표로 측정하고, 대리지표가 없으면 비워 둡니다. "
                "**사슬이 순서대로 진행된다는 보장은 없습니다**(외생 충격·정책 개입).")
    for m, res in results.items():
        st.subheader(f"{MARKET_LABELS[m]} · {res.latest()['month']}")
        rz = rzones.get(m)
        links = chain_links(res, rz)
        lf = links_frame(links)
        fig = px.bar(lf.dropna(subset=["점수"]), x="점수", y="고리", orientation="h", range_x=[0, 100], text="점수",
                     color="상태", color_discrete_map={"강함": "#c0392b", "중간": "#95a5a6", "약함": "#2e86c1"})
        fig.update_layout(height=360, yaxis={"categoryorder": "array", "categoryarray": list(lf["고리"])[::-1]}, margin=dict(t=20, b=30))
        st.plotly_chart(fig, key=f"chain_{m}")
        st.write(_md(summarize(links)))
        st.dataframe(lf, hide_index=True)
        st.markdown("**R-zone — 신용과 자산가격의 동반 과열(취약성 누적)**")
        st.caption(f"근거: {PAPER['citation']} ([NBER]({PAPER['url']})). 기업 R-zone: 3년 (기업부채/GDP) +{PAPER['bus_debt_pp']}%p 초과 & "
                   f"실질 주가 3년 로그상승 +{PAPER['equity_real_log_pct']}% 초과. 가계 R-zone: (가계부채/GDP) +{PAPER['hh_debt_pp']}%p & 실질 주택가격 +{PAPER['house_real_log_pct']}%. "
                   f"논문의 국가 패널에서 기업 R-zone 진입 시 3년 내 위기 확률 {PAPER['p_crisis_3y_bus']:.0%}(무조건부 1년 {PAPER['p_crisis_1y_uncond']:.0%}).")
        if rz is None:
            st.info("R-zone은 실데이터(가격 파일 포함)를 선택했을 때만 계산합니다.")
            continue
        st.caption("판정 근거: " + rz.threshold_text())
        for n in rz.notes:
            st.caption("· " + n)
        rl = rz.latest()
        c = st.columns(4)
        c[0].metric("기업 R-zone", {True: "진입", False: "아님", None: "계산 불가"}[rl["business"]])
        c[1].metric("가계 R-zone", {True: "진입", False: "아님", None: "계산 불가"}[rl["household"]])
        unit = "%p" if rz.method == "paper" else "%"
        c[2].metric("신용 3년 변화", "—" if rl["bus_credit"] is None else f"{rl['bus_credit']:+.1f}{unit}")
        c[3].metric("주가 3년 로그상승" + ("(실질)" if rz.method == "paper" else "(명목)"), "—" if rl["bus_price"] is None else f"{rl['bus_price']:+.1f}%")
        t = rz.table.copy()
        t.index = t.index.to_timestamp(how="end")
        cols = ["bus_credit", "hh_credit", "bus_price", "hh_price"]
        lab = {"bus_credit": "기업 신용 3년", "hh_credit": "가계 신용 3년", "bus_price": "주가 3년", "hh_price": "주택가격 3년"}
        long = t[cols].reset_index(names="date").melt(id_vars="date", var_name="계열", value_name="값")
        long["계열"] = long["계열"].map(lab)
        figr = px.line(long, x="date", y="값", color="계열", title="R-zone 구성요소(3년 변화)")
        for _, ep in rz.episodes().iterrows():
            figr.add_vrect(x0=pd.Period(ep["시작"], "M").to_timestamp(), x1=pd.Period(ep["끝"], "M").to_timestamp(how="end"),
                           fillcolor="rgba(200,40,40,0.12)", line_width=0)
        figr.update_layout(height=340)
        st.plotly_chart(figr, key=f"rz_{m}")
        st.markdown("R-zone 구간(빨간 음영)")
        st.dataframe(rz.episodes(), hide_index=True)
        st.markdown("R-zone 여부별 이후 주가(사례 정리 — 표본이 작아 통계 검정 아님)")
        st.dataframe(rzone_outcomes(rz, prices[m]), hide_index=True)

# ---------------- 계산기 ----------------
with T["calc"]:
    st.markdown("사이클 판단을 **'얼마에, 얼마나'** 로 옮기는 계산기입니다. 입력은 모두 사용자의 가정이며, 결과는 그 가정에서의 산술일 뿐 예측이 아닙니다.")
    ref_m = next(iter(results))
    ref_reg = classify(results[ref_m].latest()["market_heat"], results[ref_m].latest()["credit_stress"], lo, hi)
    with st.expander("⓪ 나의 위험 감내(14장) — 시장이 아니라 '내 위치'에서 주식 비중의 한계 정하기", expanded=True):
        pm = st.selectbox("기준 시장", list(results), format_func=lambda x: MARKET_LABELS[x], key="ps_m")
        wd = PS.worst_drawdown(prices[pm]) if prices.get(pm) is not None else None
        dflt = PS.default_stress(prices[pm]) if prices.get(pm) is not None else PS.MIN_STRESS
        if wd:
            st.caption(_md(f"{MARKET_LABELS[pm]} 데이터의 최악 월말 낙폭 {wd[0]:.1f}% ({wd[1]}→{wd[2]}). 데이터 밖 사례: "
                           + ", ".join(f"{n} 약 {v}%" for n, v in PS.REFERENCE_CRASHES)))
        a, b, c, d = st.columns(4)
        hz = a.number_input("투자 기간(년)", 0.0, 60.0, 10.0, 1.0, key="ps_h")
        need = b.number_input("3년 안에 쓸 돈(%)", 0.0, 100.0, 10.0, 5.0, key="ps_need")
        ml = c.number_input("팔지 않고 버틸 최대 손실(%)", 1.0, 100.0, 20.0, 5.0, key="ps_ml")
        sd = d.number_input("가정 폭락(%)", 1.0, 100.0, float(dflt), 5.0, key="ps_sd")
        a, b, c, d = st.columns(4)
        lev = a.checkbox("레버리지 사용", key="ps_lev")
        em = b.number_input("비상금(개월)", 0.0, 60.0, 6.0, 1.0, key="ps_em")
        inc = c.checkbox("소득이 안정적", value=True, key="ps_inc")
        sold = d.checkbox("과거 급락 때 판 적 있음", key="ps_sold")
        try:
            pr_ = PS.assess(PS.Profile(hz, need, ml, sd, lev, em, inc, sold), summaries[pm].stance if pm in summaries else None)
            st.markdown("\n".join(f"- {x}" for x in PS.text(pr_)))
            for w_ in pr_["warnings"]:
                st.warning(_md(w_))
            st.caption("상한은 산술(감당 손실 ÷ 가정 폭락), 기본 비중·범위는 개발자 설계값입니다. 백테스트에서 국면에 따른 비중 조절은 고정 배분을 이기지 못했으므로, "
                       "확신이 없으면 기본 비중을 유지하세요.")
        except ValueError as e_:
            st.error(str(e_))
    with st.expander("① 기대값 — 승률과 손익 크기(1장)", expanded=True):
        a, b, c, d = st.columns(4)
        pw = a.number_input("이익 확률", 0.0, 1.0, 0.4, 0.05, key="ev_pw")
        g = b.number_input("평균 이익(%)", 0.0, 1000.0, 40.0, 1.0, key="ev_g")
        pl = c.number_input("손실 확률", 0.0, 1.0, 0.6, 0.05, key="ev_pl")
        l_ = d.number_input("평균 손실(%, 양수)", 0.0, 100.0, 10.0, 1.0, key="ev_l")
        try:
            r = calc.expected_value(pw, g, pl, l_)
            st.write(f"기대값 **{r['ev_pct']:+.2f}%** · 손익비 {r['payoff_ratio']:.2f} · 기대값 0이 되는 이익 확률 {r['breakeven_p_win']:.0%}")
            st.caption("승률이 낮아도 손익비가 크면 기대값이 양수일 수 있습니다. 확률·크기는 가정이며, 영구 손실 가능성은 따로 봐야 합니다.")
        except ValueError as e:
            st.error(str(e))
    with st.expander("② 기대수익 분해 — R ≈ 배당수익률 + 이익성장 + 배수 변화(12·18장)", expanded=True):
        res0 = results[ref_m]
        # v0.5: 정상화 PER(CAPE)이 있으면 그것을 기본값으로 — 후행 PER은 이익 정점에서 '싸 보여' 배수 상승 효과를 과대평가함(6장)
        mkey = "cape" if ref_m == "US" else ("kospi_cape" if res0.features.get("kospi_cape", pd.Series(dtype=float)).notna().any() else "kospi_per")
        mname = {"cape": "CAPE", "kospi_cape": "정상화 PER(CAPE)", "kospi_per": "후행 PER"}[mkey]
        cur_mult = res0.features[mkey].dropna()
        dflt_now = float(cur_mult.iloc[-1]) if len(cur_mult) else 20.0
        dflt_end = float(cur_mult.tail(120).median()) if len(cur_mult) else 15.0
        dy0 = 2.0
        if prices.get(ref_m) is not None and "dividend_yield_pct" in prices[ref_m]:
            dys = prices[ref_m]["dividend_yield_pct"].dropna()
            dy0 = float(dys.iloc[-1]) if len(dys) else 2.0
        st.caption(f"기본값: {MARKET_LABELS[ref_m]} 현재 {mname} {dflt_now:.1f}, 종료 배수 = 최근 120개월 중앙값 {dflt_end:.1f}, 배당수익률 = 가격 파일 최신값. "
                   "정상화 PER을 쓸 때 '이익 성장률'은 10년 평균 이익의 성장률로 넣으세요. 모두 바꿀 수 있습니다.")
        a, b, c, d, e = st.columns(5)
        dy = a.number_input("배당수익률(%)", 0.0, 20.0, round(dy0, 2), 0.1, key="rd_dy")
        gg = b.number_input("주당이익 성장률(연 %)", -50.0, 50.0, 5.0, 0.5, key="rd_g")
        mn = c.number_input("현재 배수", 0.1, 200.0, round(dflt_now, 1), 0.5, key="rd_mn")
        me = d.number_input("종료 배수", 0.1, 200.0, round(dflt_end, 1), 0.5, key="rd_me")
        yrs = e.number_input("기간(년)", 1.0, 30.0, 10.0, 1.0, key="rd_y")
        r = calc.return_decomposition(dy, gg, mn, me, yrs)
        st.write(f"배수 변화 효과 **{r['multiple_effect_pct']:+.2f}%/년** → 연 기대수익 **{r['exact_pct']:.2f}%** (단순 합 근사 {r['approx_pct']:.2f}%)")
        sens = pd.DataFrame(calc.return_sensitivity(dy, gg, mn, yrs, [round(me * k, 1) for k in (0.8, 1.0, 1.2)], [gg - 2, gg, gg + 2]))
        st.dataframe(sens.pivot(index="성장률(%)", columns="종료 배수", values="연 기대수익(%)"))
        g_now = summaries[ref_m].earnings.get("gauge") if ref_m in summaries else None
        if mkey != "kospi_per" and g_now:
            keep = (g_now ** (1 / 10) - 1) * 100
            st.caption(f"성장률 입력의 두 극단: 이익이 10년 평균으로 돌아가면 10년 평균 이익의 성장 ≈ 0%(실질), "
                       f"지금 이익(10년 평균의 {g_now:.2f}배)이 10년간 유지되면 ≈ 연 {keep:.1f}%(실질). 그 사이 어디인지가 이 시장의 핵심 질문입니다(6장).")
        else:
            st.caption("후행 PER은 이익 정점에서 낮아 보입니다(6장). '현재 PER'이 이익 급증으로 낮아진 상태인지 함께 보세요.")
    with st.expander("③ 신용 — 기대손실 EL = 부도율 × 손실률, 스프레드 여유(9·10장)"):
        a, b, c = st.columns(3)
        sp = a.number_input("스프레드(bp)", 0.0, 5000.0, 400.0, 10.0, key="cr_sp")
        pdp = b.number_input("연 부도율(%)", 0.0, 100.0, 3.0, 0.5, key="cr_pd")
        lgd = c.number_input("부도 시 손실률 LGD(%)", 0.0, 100.0, 60.0, 5.0, key="cr_lgd")
        r = calc.credit_cushion(sp, pdp, lgd)
        st.write(f"기대손실 **{r['expected_loss_bp']:.0f}bp** · 스프레드 여유 **{r['cushion_bp']:+.0f}bp** · 손익분기 부도율 {r['breakeven_pd_pct']:.1f}%")
        st.caption("스프레드에는 유동성·위험 프리미엄도 섞여 있어 '여유'를 확정 초과수익으로 읽으면 안 됩니다. 선순위·담보 여부에 따라 LGD가 크게 다릅니다.")
    with st.expander("④ 다단계 판단이 모두 맞을 확률(4·15장)"):
        k = st.slider("판단 단계 수(예: 경제→산업→기업→가격)", 2, 6, 4, key="jp_n")
        p1 = st.slider("각 단계가 맞을 확률", 0.3, 0.95, 0.6, 0.05, key="jp_p")
        r = calc.joint_probability([p1] * k)
        st.write(f"독립 가정 **{r['independent']:.1%}** ~ 완전 상관 {r['perfectly_correlated']:.0%} 사이")
    with st.expander("⑤ 매도 점검 — 'Selling Out'(2022) 기준: 심리가 아니라 전망"):
        sel = {q.key: st.checkbox(q.text + (" (전망)" if q.kind == "outlook" else " (심리)"), key=f"sell_{q.key}") for q in calc.SELL_QUESTIONS}
        r = calc.sell_check(sel)
        st.write("**" + r["verdict"] + "**")
        st.caption("원문 취지: 매도 이유는 투자의 전망과 다른 기회와의 상대 비교(“the discipline of relative selection”)로 정해야 합니다.")
    with st.expander("⑥ 3계층 점검 — 시장 국면 × 기업 경제성 × 가격(안전마진)"):
        st.caption(f"현재 {MARKET_LABELS[ref_m]} 국면 다이얼 {ref_reg.dial} → 요구 안전마진 {calc.DEFAULT_REQUIRED_DISCOUNT.get(ref_reg.dial, 30):.0f}% "
                   "(다이얼별 요구치는 책의 수치가 아니라 개발자 설계값)")
        a, b, c, d = st.columns(4)
        roic = a.number_input("ROIC(%)", -100.0, 200.0, 12.0, key="cc_roic")
        wacc = b.number_input("WACC(%)", 0.0, 30.0, 8.0, key="cc_wacc")
        icr = c.number_input("이자보상배율(배)", -50.0, 500.0, 6.0, key="cc_icr")
        nd = d.number_input("순차입금/EBITDA(배)", -20.0, 50.0, 1.5, key="cc_nd")
        a, b, c, d = st.columns(4)
        fcf = a.number_input("FCF/순이익(%)", -200.0, 300.0, 80.0, key="cc_fcf")
        pr = b.number_input("현재 주가", 0.01, 1e9, 70.0, key="cc_pr")
        iv = c.number_input("내재가치 추정(주당)", 0.01, 1e9, 100.0, key="cc_iv")
        dial = d.selectbox("적용 다이얼", [-2, -1, 0, 1, 2], index=[-2, -1, 0, 1, 2].index(ref_reg.dial) if ref_reg.dial is not None else 2, key="cc_dial")
        r = calc.company_check(roic, wacc, icr, nd, fcf, pr, iv, dial)
        st.dataframe(pd.DataFrame(r["checks"], columns=["항목", "통과", "근거"]), hide_index=True)
        st.write("**" + r["verdict"] + "**")
    with st.expander("⑦ 위험 예산으로 비중 정하기(14장)"):
        a, b = st.columns(2)
        rb = a.number_input("틀렸을 때 감당할 포트폴리오 손실(%)", 0.1, 50.0, 2.0, 0.5, key="pb_rb")
        dn = b.number_input("이 종목의 비관 시나리오 하락폭(%)", 1.0, 100.0, 40.0, 5.0, key="pb_dn")
        r = calc.position_from_risk_budget(rb, dn)
        st.write(f"최대 비중 **{r['weight_pct']:.1f}%**" + (" (상한 적용)" if r["capped"] else ""))

# ---------------- 판단 기록장 ----------------
with T["journal"]:
    st.markdown("매달 판단을 기록하고 3·6·12개월 뒤 **결과(방향 적중)와 과정(무효화 조건 기록)** 을 따로 채점합니다(16·18장). "
                f"기록은 이 PC의 `{JOURNAL.relative_to(ROOT)}`에만 저장됩니다.")
    try:
        jdf = jr.load(JOURNAL)
    except ValueError as e:
        st.error(str(e))
        jdf = jr.empty()
    jm = st.selectbox("시장", list(results), format_func=lambda x: MARKET_LABELS[x], key="j_m")
    jlt = results[jm].latest()
    jreg = classify(jlt["market_heat"], jlt["credit_stress"], lo, hi)
    st.caption(f"현재 CycleOS: {jlt['month']} · 과열 {_fmt(jlt['market_heat'])} · 스트레스 {_fmt(jlt['credit_stress'])} · {jreg.label} · 모델 다이얼 {jreg.dial}")
    with st.form("journal_form"):
        a, b, c = st.columns(3)
        my_dial = a.select_slider("내 판단(다이얼)", [-2, -1, 0, 1, 2], value=0)
        w = b.number_input("실제 주식 비중(%)", 0.0, 100.0, 60.0, 5.0)
        rv = c.selectbox("채점 시점(개월 후)", [3, 6, 12], index=1)
        thesis = st.text_area("판단 근거(한 줄 이상)")
        inval = st.text_area("무효화 조건 — 어떤 증거가 나오면 판단을 바꿀 것인가")
        ok = st.form_submit_button("기록 저장")
    if ok:
        try:
            entry = jr.make_entry(str(pd.Timestamp.today().date()), jm, jlt["month"], int(my_dial), thesis, inval, int(rv), float(w),
                                  jlt, jreg.label, jreg.dial)
            jdf = jr.append(JOURNAL, entry)
            st.success("저장했습니다.")
        except ValueError as e:
            st.error(str(e))
    if len(jdf):
        avail = {m: __import__("cycleos.backtest", fromlist=["load_price"]).load_price(PRICE[m]) for m in ("KR", "US") if PRICE[m].exists()}
        sc = jr.score(jdf, avail)
        st.write(jr.summary(sc))
        st.dataframe(sc, hide_index=True)
        st.download_button("기록장 CSV 내려받기", jdf.to_csv(index=False).encode("utf-8-sig"), file_name="cycleos_journal.csv")
    else:
        st.caption("아직 기록이 없습니다.")

# ---------------- 원문·논문 ----------------
with T["lib"]:
    st.markdown("### 1차 출처: Howard Marks의 오크트리 메모")
    st.caption("책 본문은 저작권 보호 대상이라 수록하지 않습니다. 같은 저자가 같은 주제로 무료 공개한 메모(영문 원문 + 오크트리 공식 한국어 번역)를 연결합니다. "
               "요약은 개발자 작성, 인용은 원문 PDF에서 직접 확인한 짧은 문장입니다(2026-12-01 확인).")
    st.dataframe(memos_frame(), hide_index=True, column_config={"원문": st.column_config.LinkColumn(), "공식 한국어 번역": st.column_config.LinkColumn()})
    st.markdown("### 사실 확인표 — 첨부 보고서·이전 답변의 주장 대조")
    for _, f in fact_checks_frame().iterrows():
        with st.expander(f"[{f['판정']}] {f['주장']}"):
            st.markdown(_md(f"{f['근거']}\n\n출처: {f['출처']}"))
    st.markdown("### 막스의 5대 마켓 콜 vs CycleOS(미국 실데이터)")
    if "US" in results and rzones.get("US") is not None:
        cb = compare_calls(results["US"], prices["US"], rzones["US"], lo, hi)
        st.dataframe(cb, hide_index=True)
        st.write(_md(agreement_summary(cb)))
    else:
        st.info("사이드바에서 미국 '실데이터'를 선택하면 막스가 『Taking the Temperature』(2023)에서 회고한 다섯 시점을 CycleOS로 재현합니다.")
    st.markdown("### 관련 학술 연구")
    st.dataframe(papers_frame(), hide_index=True, column_config={"링크": st.column_config.LinkColumn()})
    st.caption("지지 연구(신용·심리 사이클)와 반론 연구(타이밍의 어려움)를 함께 둡니다. CycleOS 백테스트에서 국면 규칙이 고정 배분을 이기지 못한 결과는 Goyal·Welch(2008)와 같은 방향입니다.")


# ---------------- 데이터 스냅샷 ----------------
with T["snap"]:
    st.subheader("데이터 스냅샷(빈티지)과 변경 로그")
    snaps = SNAP.list_snapshots()
    if not snaps:
        st.caption("아직 스냅샷이 없습니다. 월간 갱신(update_monthly)을 실행하면 data/snapshots/날짜/ 에 그때의 데이터가 보관됩니다.")
    else:
        st.caption(f"보관된 스냅샷 {len(snaps)}개: " + ", ".join(p.name for p in snaps[-12:]) +
                   " — 1년치가 쌓이면 '당시 알 수 있던 값'으로 검증할 수 있습니다(지금 백테스트는 사후 수정이 반영된 현재 빈티지).")
        log = SNAP.SNAP / "CHANGELOG.md"
        if log.exists():
            with st.expander("변경 로그(최근)"):
                st.markdown(_md("\n".join(log.read_text(encoding="utf-8").splitlines()[-40:])))
