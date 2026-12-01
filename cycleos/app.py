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

DEMO = {"KR": ROOT / "data" / "demo_kr_SYNTHETIC.csv", "US": ROOT / "data" / "demo_us_SYNTHETIC.csv"}
REAL = {"KR": ROOT / "data" / "real" / "kr_monthly.csv", "US": ROOT / "data" / "real" / "us_monthly.csv"}
PRICE = {"KR": ROOT / "data" / "real" / "kr_price.csv", "US": ROOT / "data" / "real" / "us_price.csv"}
REAL_LABEL = "실데이터(ECOS·FRED·Shiller)"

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

if not results:
    st.stop()
if any(synthetic.get(m) for m in results):
    st.info("데모는 프로그램 동작 확인용 **합성(가상) 데이터**입니다. 실제 한국·미국 시장 수치가 아니며 투자 판단에 쓰면 안 됩니다.")

tabs = st.tabs(["🧭 진단", "🌏 한·미 비교", "🌡 온도 체크리스트", "📖 책 18장", "🧪 데이터 품질", "📈 백테스트", "📝 보고서"])
used_real = [m for m in results if sources[m][0] == REAL_LABEL]
if used_real:
    prov_file = ROOT / "data" / "real" / "provenance.json"
    built = __import__("json").loads(prov_file.read_text(encoding="utf-8")).get("built_at_utc", "?") if prov_file.exists() else "?"
    st.caption(f"실데이터 수집 시각(UTC): {built} · 갱신: `python -m cycleos.sources.build` · ECOS·FRED·Shiller 현재 빈티지(사후 수정 포함)")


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


# ---------------- 탭 1: 진단 ----------------
with tabs[0]:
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
        st.caption("무효화 조건: " + reg.invalidation + " · 근거 장: " + ", ".join(f"{x}장" for x in reg.chapters))
        for wmsg in cycle_warnings(lt["market_heat"], lt["credit_stress"], lt["momentum"], lo, hi):
            st.warning(wmsg)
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
            st.markdown("\n".join(f"- {n}: 백분위 {p:.0f} · {why}" for n, p, why in counters))
        else:
            st.caption("강한 반대 신호 없음. 지표 간 합의가 정답을 보장하지는 않습니다(같은 요인에 함께 반응할 수 있음).")
        with st.expander("지표별 근거(값·관측월·백분위·표본수)", expanded=False):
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
with tabs[1]:
    if len(results) < 2:
        st.info("사이드바에서 '한국+미국 비교'를 선택하고 두 시장 데이터를 모두 준비하세요.")
    else:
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
with tabs[2]:
    st.markdown("13장 '시장 온도' 방식에서 착안한 **정성 점검**입니다. 각 항목에서 지금 관찰되는 쪽을 고르세요(문항은 자체 작성, 책 목록의 복제 아님).")
    opts = ["미응답", "1", "2", "3", "4", "5"]
    answers = {}
    for it in TEMPERATURE_ITEMS:
        a, b, cc = st.columns([2.2, 3, 2.2])
        a.markdown(f"**{it.topic}** ({it.chapter}장)<br><span style='font-size:0.85em'>1 = {it.cold}</span>", unsafe_allow_html=True)
        v = b.select_slider(it.topic, options=opts, value="미응답", key=f"t_{it.key}", label_visibility="collapsed")
        cc.markdown(f"<span style='font-size:0.85em'>5 = {it.hot}</span>", unsafe_allow_html=True)
        answers[it.key] = None if v == "미응답" else int(v)
    qt = temperature(answers)
    st.metric("정성 시장 온도", "응답 60% 이상 필요" if qt is None else f"{qt:.0f}/100")
    st.session_state["qual_temp"] = qt
    for m, res in results.items():
        st.write(f"{MARKET_LABELS[m]}: " + compare_with_quant(qt, res.latest()["market_heat"]))
    st.divider()
    st.markdown("**16장 '성공의 사이클' 자가진단**")
    flags = {k: st.checkbox(txt, key=f"s_{k}") for k, txt in SUCCESS_ITEMS}
    n, msg = success_warning(flags)
    st.write(f"해당 {n}/{len(SUCCESS_ITEMS)} — {msg}")

# ---------------- 탭 4: 책 ----------------
with tabs[3]:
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
            qq = quotes[quotes["chapter"] == ch.no] if not quotes.empty else quotes
            if len(qq):
                st.markdown("**원문 인용(사용자 입력·출처 표기)**")
                for _, r in qq.iterrows():
                    st.markdown(f"> {r['quote']}\n>\n> — {r['edition']}, p.{r['page']}" + (f" · {r['note']}" if r["note"] else ""))
            else:
                st.caption("원문 인용 없음 — data/book_quotes.csv 에 장·쪽·판본과 함께 직접 확인한 짧은 인용을 추가하면 여기에 표시됩니다.")

# ---------------- 탭 5: 품질 ----------------
with tabs[4]:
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
with tabs[5]:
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
with tabs[6]:
    for m, res in results.items():
        md = build_report(res, qualities[m], reports[m], lo, hi, st.session_state.get("qual_temp"), synthetic.get(m, False))
        st.download_button(f"{MARKET_LABELS[m]} 진단 보고서(.md)", md.encode("utf-8"),
                           file_name=f"cycleos_{m.lower()}_{res.latest()['month']}.md", key=f"md_{m}")
        st.download_button(f"{MARKET_LABELS[m]} 계산 결과(.csv)", export_frame(res).to_csv(index=False).encode("utf-8-sig"),
                           file_name=f"cycleos_{m.lower()}_scores.csv", key=f"csv_{m}")
        with st.expander(f"{MARKET_LABELS[m]} 보고서 미리보기"):
            st.markdown(md)
