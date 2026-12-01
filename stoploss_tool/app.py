from __future__ import annotations
import io
import pandas as pd
import streamlit as st

import backtest as bt
import data_feed
import portfolio_plan as pp

from risk_engine import (
    RiskSettings, analyse_bars, choose_stop, calculate_position_size,
    calculate_holding_risk, trailing_stop, simulate_gap_down_loss,
)
import importer
from risk_engine import select_holding_stop
from repository import (
    change_holding_symbol, refresh_holding_prices, upsert_holdings_atomic,
    init_db, upsert_holding, list_holdings, upsert_bars, get_bars,
    list_symbols_with_bars,
)

st.set_page_config(page_title="손절·익절 위험관리", page_icon="📈", layout="wide")
init_db()

st.title("손절·익절 위험관리")
st.caption("개인 투자 의사결정 보조 도구 · 주문 실행 기능 없음 · 가격·일봉 데이터는 사용자가 검증해야 합니다")

with st.sidebar:
    st.header("위험관리 설정")
    cash_balance = st.number_input("현금 (원)", min_value=0, value=0, step=1_000_000,
                                   help="총자산 = 보유종목 평가액(최신 종가) + 현금. 모든 탭이 이 값을 씁니다.")
    _h_all = list_holdings()
    _stock_value = float(sum(h["quantity"] * h["current_price"] for h in _h_all))
    account_equity = _stock_value + cash_balance
    if account_equity <= 0:
        account_equity = st.number_input("보유종목이 없을 때 사용할 총자산 (원)", min_value=1, value=100_000_000, step=1_000_000)
    st.metric("총자산(자동)", f"{account_equity:,.0f}원")
    _dates = sorted({h.get("price_date") or "수동/엑셀값" for h in _h_all})
    if _h_all:
        st.caption("현재가 기준: " + ", ".join(_dates[:3]) + (" …" if len(_dates) > 3 else ""))
    risk_pct = st.slider("종목별 위험예산 (% of account)", 0.1, 3.0, 1.0, 0.1) / 100
    st.divider()
    low_max = st.number_input("저변동 상한", min_value=0.01, max_value=1.0, value=0.30, step=0.01, format="%.2f")
    mid_max = st.number_input("중변동 상한", min_value=0.02, max_value=2.0, value=0.50, step=0.01, format="%.2f")
    min_returns = st.number_input("최소 일간 수익률 관측 수", min_value=20, max_value=250, value=60, step=5)
    atr_period = st.number_input("ATR 기간", min_value=5, max_value=60, value=22, step=1)
    atr_low = st.number_input("저변동 ATR 배수", min_value=0.5, max_value=10.0, value=2.5, step=0.1)
    atr_mid = st.number_input("중변동 ATR 배수", min_value=0.5, max_value=10.0, value=3.0, step=0.1)
    atr_high = st.number_input("고변동 ATR 배수", min_value=0.5, max_value=10.0, value=3.5, step=0.1)
    buy_fee = st.number_input("매수 수수료율 (%)", min_value=0.0, max_value=5.0, value=0.015, step=0.005, format="%.3f") / 100
    sell_fee = st.number_input("매도 수수료율 (%)", min_value=0.0, max_value=5.0, value=0.015, step=0.005, format="%.3f") / 100
    slippage = st.number_input("편도 슬리피지 가정 (%)", min_value=0.0, max_value=5.0, value=0.10, step=0.05, format="%.2f") / 100
    tp_r = st.number_input("부분익절 목표 (R)", min_value=0.5, max_value=10.0, value=2.0, step=0.5)
    partial = st.number_input("부분익절 비율 (%)", min_value=1, max_value=100, value=33, step=1) / 100

settings = RiskSettings(
    low_vol_max=low_max, mid_vol_max=mid_max, min_returns=int(min_returns), atr_period=int(atr_period),
    atr_multiple_low=atr_low, atr_multiple_mid=atr_mid, atr_multiple_high=atr_high,
    account_risk_pct=risk_pct, buy_fee_rate=buy_fee, sell_fee_rate=sell_fee,
    slippage_rate=slippage, take_profit_r=tp_r, partial_sell_fraction=partial,
)
try:
    settings.validate()
except ValueError as exc:
    st.error(str(exc))
    st.stop()

tabs = st.tabs(["① 오늘의 점검", "요약·보유종목", "일봉 데이터", "신규 매수 계산", "시뮬레이션·주의사항", "규칙 검증(백테스트)", "실전 신호"])

with tabs[0]:
    st.subheader("오늘의 점검 — 매일 같은 순서로")
    st.markdown("""
    1. **시세 갱신** → 2. **위험 점검·비중 계획** → 3. (선택) '실전 신호' 탭에서 신호 기록 → 4. 실제 매매는 '매매일지'에 기록
    보유종목은 '요약·보유종목' 탭에서 **6자리 종목코드**로 등록해야 자동 갱신됩니다.
    """)
    hold = list_holdings()
    if not hold:
        st.info("보유종목이 없습니다. '요약·보유종목' 탭에서 등록하거나 엑셀을 가져오세요.")
    else:
        codes = sorted({h["symbol"] for h in hold})
        bad_codes = [c for c in codes if not (len(c) == 6 and c.isdigit())]
        if bad_codes:
            st.warning(f"종목코드가 아닌 식별자 {len(bad_codes)}개 — 이 종목들은 시세·변동성·손절가를 계산할 수 없어 "
                       "'판단 불가'로 표시됩니다: " + ", ".join(bad_codes))
            if st.button("0) 종목코드 자동 찾기 (KRX 종목 목록)"):
                try:
                    found = data_feed.resolve_codes(bad_codes)
                    changed, review = 0, []
                    for h in hold:
                        hit = found.get(h["symbol"])
                        if hit and hit["code"]:
                            change_holding_symbol(h["account"], h["symbol"], hit["code"])
                            changed += 1
                            if hit["how"] != "정확":
                                review.append(f"{h['symbol']}→{hit['code']} {hit['matched']} ({hit['how']})")
                    left = {n: v for n, v in found.items() if not v["code"]}
                    st.success(f"{changed}개 행에 종목코드를 채웠습니다. 이제 '1) 시세 갱신'을 누르세요.")
                    if review:
                        st.info("이름이 정확히 같지 않은 매칭(확인하세요): " + "; ".join(review))
                    if left:
                        st.warning("못 찾은 종목(아래 칸에 직접 입력): " + "; ".join(
                            f"{n} 후보: {', '.join(v['candidates']) or '없음'}" for n, v in left.items()))
                except Exception as exc:
                    st.error(f"KRX 접속 실패: {exc}. 아래 칸에 직접 입력하세요.")
            manual = st.text_area("직접 입력: 한 줄에 '현재 식별자,종목코드'  예) 삼성SDS,018260", "")
            if manual.strip() and st.button("직접 입력한 코드 적용"):
                pairs = [ln.split(",", 1) for ln in manual.splitlines() if "," in ln]
                n_ok = 0
                for old, new in pairs:
                    old, new = old.strip(), new.strip().zfill(6)
                    if not (len(new) == 6 and new.isdigit()):
                        st.error(f"{old}: '{new}'은(는) 6자리 숫자가 아닙니다.")
                        continue
                    for h in hold:
                        if h["symbol"] == old:
                            change_holding_symbol(h["account"], old, new)
                            n_ok += 1
                st.success(f"{n_ok}개 행 변경")
        if st.button("1) 시세 갱신 (네이버 일봉, 약 12년)"):
            bar = st.progress(0.0)
            got, err = data_feed.fetch_many([c for c in codes if c not in bad_codes] + ["KOSPI"],
                                            progress=lambda f, m: bar.progress(min(f, 1.0), text=m))
            for c, df in got.items():
                try:
                    upsert_bars(df.assign(symbol=c))
                except ValueError as exc:
                    err[c] = str(exc)
            n_px = refresh_holding_prices()
            st.success(f"{len(got)}개 시세 갱신, 보유종목 현재가 {n_px}행 최신 종가로 반영"
                       + (f", 실패 {len(err)}개: {err}" if err else ""))

        st.markdown("#### 2) 위험 점검·비중 계획")
        c1, c2, c3, c4 = st.columns(4)
        cash_now = float(cash_balance)
        c1.metric("현금(사이드바)", f"{cash_now:,.0f}원")
        pol = pp.PlanPolicy(
            max_weight=c2.number_input("종목당 최대 비중(%)", 1.0, 100.0, 20.0, 1.0) / 100,
            risk_per_stop=c3.number_input("손절 시 종목당 손실 한도(%)", 0.1, 10.0, 1.0, 0.1) / 100,
            annual_loss_cap=c4.number_input("손절 없이 보유 시 1년 하위5% 손실 한도(%)", 0.5, 50.0, 3.0, 0.5) / 100,
        )
        hdf = pd.DataFrame([{"symbol": h["symbol"], "name": h["name"], "qty": h["quantity"],
                             "price": h["current_price"], "stop": h["logical_stop"]} for h in hold])
        bars_map = {}
        for sym in hdf["symbol"].unique():
            b = get_bars(sym)
            if len(b):
                bars_map[sym] = b           # plan()이 마지막 종가로 평가하고 계좌 간 같은 종목을 합산한다
        try:
            table, summ = pp.plan(hdf, bars_map, cash_now, pol, as_of=data_feed.kst_now().date().isoformat())
            if summ["판단 불가 종목 수"]:
                st.error(f"판단 불가 {summ['판단 불가 종목 수']}개: 시세가 없거나 오래됐습니다. 이 종목들의 위험은 아래 합계에 빠져 있습니다. "
                         "위의 0)·1) 단계를 먼저 하세요.")
            k = st.columns(4)
            k[0].metric("총자산", f"{summ['총자산']:,.0f}원")
            k[1].metric("최대 비중", f"{summ['최대 비중']:.1%}")
            k[2].metric("손절 시 합산 손실", f"{summ['손절 시 합산 손실']:.1%}",
                        help=f"손절가가 계산된 종목(평가액 비중 {summ['손절 손실 산출 종목 비중']:.0%})만 합산")
            k[3].metric("축소 필요 종목", f"{summ['축소 필요 종목 수']}개")
            pct_cols = ["비중", "연변동성", "1년 하위5% 하락률", "손절까지 하락률", "손절 시 손실(총자산 대비)",
                        "하위5% 시나리오 손실(총자산 대비)", "조정 후 비중"]
            st.dataframe(table.sort_values("비중", ascending=False).style.format(
                {**{c: "{:.1%}" for c in pct_cols}, "현재가": "{:,.0f}", "평가액": "{:,.0f}", "손절가": "{:,.0f}"},
                na_rep="-"), use_container_width=True, hide_index=True)
            cut = table[table["조정 수량"] < 0]
            for _, r in cut.iterrows():
                sched = pp.trim_schedule(int(r["보유수량"]), int(r["목표 수량"]), 3)
                st.write(f"- **{r['종목']}**: {int(r['보유수량'])}주 → {int(r['목표 수량'])}주 "
                         f"(구속 한도: {r['구속 한도']}, 조정 후 비중 {r['조정 후 비중']:.1%}), 3회 분할 매도 예: {sched}")
            st.download_button("점검 결과 CSV", table.to_csv(index=False).encode("utf-8-sig"), "portfolio_check.csv", "text/csv")
            st.caption("목표 수량 = 세 한도(손절 위험예산·변동성 위험예산·집중) 중 가장 작은 값. 이 도구는 매수를 권하지 않으며 "
                       "축소만 표시합니다. 세금(대주주 양도세 등)과 투자 가설은 별도로 판단하세요. 수량·현재가가 추정치면 먼저 실제 값으로 고치세요.")
        except ValueError as exc:
            st.error(str(exc))

with tabs[1]:
    st.subheader("보유종목 입력·관리")
    with st.expander("보유종목 추가 또는 수정", expanded=True):
        with st.form("holding_form"):
            c1, c2, c3 = st.columns(3)
            account = c1.text_input("계좌", "기본계좌")
            symbol = c1.text_input("종목코드 / 티커", placeholder="005930")
            name = c2.text_input("종목명", placeholder="삼성전자")
            quantity = c2.number_input("보유수량 (주)", min_value=0, value=0, step=1)
            average_cost = c3.number_input("평균매입가 (원)", min_value=0.0, value=0.0, step=100.0)
            current_price = c3.number_input("현재가 (원)", min_value=0.0, value=0.0, step=100.0)
            logical_stop = st.number_input("논리적 무효화 가격 (없으면 0)", min_value=0.0, value=0.0, step=100.0)
            stop_mode = st.selectbox("손절 모드", ["ATR", "LOGICAL", "CONSERVATIVE", "NO_PRICE_STOP"], format_func=lambda x: {
                "ATR":"ATR 기준", "LOGICAL":"논리적 무효화 가격", "CONSERVATIVE":"둘 중 높은 가격(더 이른 손절)", "NO_PRICE_STOP":"가격손절 미사용(가치보유)"}[x])
            fair_value = st.number_input("펀더멘털 적정가치 (별도 기록, 없으면 0)", min_value=0.0, value=0.0, step=100.0)
            note = st.text_input("메모")
            submitted = st.form_submit_button("저장")
            if submitted:
                if not symbol.strip() or not name.strip() or average_cost <= 0 or current_price <= 0:
                    st.error("종목코드·종목명·평균매입가·현재가를 확인하세요.")
                else:
                    upsert_holding({
                        "account": account.strip() or "기본계좌", "symbol": symbol.strip().upper(), "name": name.strip(),
                        "quantity": int(quantity), "average_cost": average_cost, "current_price": current_price,
                        "logical_stop": logical_stop if logical_stop > 0 else None, "stop_mode": stop_mode,
                        "fair_value": fair_value if fair_value > 0 else None, "note": note,
                    })
                    st.success("저장했습니다.")

    st.markdown("**기존 엑셀 포트폴리오 가져오기**")
    excel_file = st.file_uploader("수정된 손절·익절 엑셀 업로드 (.xlsx)", type=["xlsx"], key="portfolio_xlsx")
    if excel_file is not None and st.button("엑셀의 포트폴리오 시트 가져오기"):
        try:
            sheet = importer.read_portfolio_sheet(excel_file)
            names = [str(n).strip() for n in sheet["종목명"].dropna().unique() if not str(n).startswith("(예시)")]
            try:
                code_map = data_feed.resolve_codes(names)
            except Exception as exc:          # KRX 접속 실패: 종목명 그대로 저장하고 나중에 '오늘의 점검'에서 다시 찾기
                code_map = {}
                st.warning(f"종목코드 자동 찾기 실패({exc}). 종목명으로 저장합니다. '① 오늘의 점검'에서 다시 시도하세요.")
            rows, problems = importer.to_holding_rows(sheet, code_map)
            if problems:
                st.error("아래 문제 때문에 아무것도 저장하지 않았습니다(부분 저장 방지):\n- " + "\n- ".join(problems))
            else:
                upsert_holdings_atomic(rows)
                unresolved = [r["name"] for r in rows if not (len(r["symbol"]) == 6 and r["symbol"].isdigit())]
                st.success(f"{len(rows)}개 행을 저장했습니다. 종목코드 확인 {len(rows) - len(unresolved)}개, 미확인 {len(unresolved)}개.")
                if unresolved:
                    st.warning("종목코드 미확인(직접 입력 필요): " + ", ".join(unresolved))
                fuzzy = {n: v for n, v in code_map.items() if v.get("how") in ("별칭", "부분(유일)")}
                if fuzzy:
                    st.info("이름이 정확히 같지 않아 확인이 필요한 매칭: " +
                            ", ".join(f"{n}→{v['code']} {v['matched']}" for n, v in fuzzy.items()))
        except Exception as exc:
            st.error(f"가져오기 실패: {exc}")

    holdings = list_holdings()
    if not holdings:
        st.info("아직 보유종목이 없습니다. 위 입력란에서 종목을 추가하거나 엑셀을 가져오세요.")
    else:
        results = []
        for h in holdings:
            bars = get_bars(h["symbol"])
            try:
                ind = analyse_bars(h["symbol"], bars, settings) if len(bars) else None
                bucket = ind.volatility_bucket if ind else "데이터 부족/확인 필요"
                atr_stop = ind.atr_stop if ind else None
                mult = ind.atr_multiple if ind else None
                vol = ind.volatility_annual if ind else None
                selected_stop = select_holding_stop(h["stop_mode"], atr_stop, h["logical_stop"])
                risk = calculate_holding_risk(
                    quantity=h["quantity"], current_price=h["current_price"], average_cost=h["average_cost"],
                    stop_price=selected_stop, account_equity=account_equity, risk_pct=risk_pct, settings=settings,
                )
                stop_text = selected_stop
                status = risk["status"] if ind and ind.status == "정상" else (ind.status if ind else "일봉 데이터 없음")
                if ind and ind.status != "정상":
                    status = ind.status
                results.append({
                    "종목": h["name"], "티커": h["symbol"], "수량": h["quantity"],
                    "현재가": h["current_price"], "현재가 기준일": h.get("price_date") or "수동/엑셀값",
                    "60일 변동성(분류용)": vol, "구간": bucket,
                    "ATR": ind.atr if ind else None, "ATR 손절가": atr_stop,
                    "적용 손절가": stop_text, "잔여위험(원)": risk.get("remaining_risk_value"),
                    "최대 허용수량": risk.get("max_quantity_at_current_risk"),
                    "초과수량": risk.get("excess_quantity"), "상태": status,
                    "적정가치(별도)": h["fair_value"],
                })
            except ValueError as exc:
                results.append({"종목": h["name"], "티커": h["symbol"], "수량": h["quantity"], "구간":"확인 필요", "상태":str(exc)})
        view = pd.DataFrame(results)
        st.dataframe(view, use_container_width=True, hide_index=True)
        csv = view.to_csv(index=False).encode("utf-8-sig")
        st.download_button("위험관리 결과 CSV 다운로드", csv, "portfolio_risk_report.csv", "text/csv")
        st.caption("위험예산은 종목별 기준입니다. 여러 종목의 합산 위험과 업종·시장 상관관계는 별도로 관리해야 합니다.")

with tabs[2]:
    st.subheader("일봉 데이터 입력")
    st.write("CSV 또는 Excel을 올리세요. 최소 열: symbol, date, high, low, close. 종목명 대신 종목코드 사용을 권장합니다.")
    st.code("symbol,date,high,low,close\n005930,2026-01-02,56000,55000,55500\n005930,2026-01-05,56500,55200,56300", language="csv")
    price_file = st.file_uploader("일봉 파일 업로드", type=["csv", "xlsx"], key="bars_file")
    if price_file is not None and st.button("일봉 데이터 저장"):
        try:
            if price_file.name.lower().endswith(".csv"):
                raw = pd.read_csv(price_file)
            else:
                raw = pd.read_excel(price_file, sheet_name="일봉데이터")
                raw = raw.rename(columns={
                    "종목명(포트폴리오와 동일)":"symbol", "거래일":"date",
                    "고가(원)":"high", "저가(원)":"low", "종가(원)":"close",
                })
            raw = raw.rename(columns={"티커":"symbol", "종목코드":"symbol", "날짜":"date", "고가":"high", "저가":"low", "종가":"close"})
            count = upsert_bars(raw)
            n_px = refresh_holding_prices()
            st.success(f"{count}개 일봉 행을 저장/갱신했습니다. 보유종목 현재가 {n_px}행을 최신 종가로 맞췄습니다.")
        except Exception as exc:
            st.error(f"일봉 저장 실패: {exc}")

    symbols = list_symbols_with_bars()
    if symbols:
        chosen = st.selectbox("분석할 종목", symbols)
        try:
            bars = get_bars(chosen)
            ind = analyse_bars(chosen, bars, settings)
            a, b, c, d = st.columns(4)
            a.metric("변동성 구간", ind.volatility_bucket)
            b.metric("연환산 변동성", f"{ind.volatility_annual:.1%}" if ind.volatility_annual is not None else "부족")
            c.metric("ATR", f"{ind.atr:,.0f}" if ind.atr is not None else "부족")
            d.metric("ATR 손절가", f"{ind.atr_stop:,.0f}" if ind.atr_stop is not None else "계산 불가")
            st.caption(f"상태: {ind.status} · 기준일: {ind.as_of or '-'} · 유효 수익률: {ind.valid_returns}개")
            st.dataframe(bars.tail(15), use_container_width=True, hide_index=True)
        except Exception as exc:
            st.error(str(exc))
    else:
        st.info("아직 일봉 데이터가 없습니다.")
    st.warning("가격 데이터는 배당·액면분할 등 기업행위를 반영한 일관된 OHLC를 사용해야 합니다. 조정종가만 사용하고 고가·저가가 비조정이면 ATR에 왜곡이 생길 수 있습니다.")

with tabs[3]:
    st.subheader("신규 매수 위험 계산")
    symbols = list_symbols_with_bars()
    default_symbol = symbols[0] if symbols else ""
    with st.form("buy_calc"):
        c1, c2, c3 = st.columns(3)
        buy_symbol = c1.text_input("티커", default_symbol)
        entry = c2.number_input("예정 진입가 (원)", min_value=0.0, value=0.0, step=100.0)
        cash = c3.number_input("사용가능 현금 (원)", min_value=0.0, value=0.0, step=100_000.0)
        logical = c1.number_input("논리적 무효화 가격 (없으면 0)", min_value=0.0, value=0.0, step=100.0)
        mode = c2.selectbox("손절 모드", ["ATR", "LOGICAL", "CONSERVATIVE", "NO_PRICE_STOP"], format_func=lambda x: {
            "ATR":"ATR 기준", "LOGICAL":"논리적 무효화 가격", "CONSERVATIVE":"둘 중 높은 가격", "NO_PRICE_STOP":"가격손절 미사용"}[x])
        planned_qty = c3.number_input("검토 중인 예정 수량 (0=미입력)", min_value=0, value=0, step=1)
        run_calc = st.form_submit_button("계산")
    if run_calc:
        try:
            bars = get_bars(buy_symbol)
            if mode == "NO_PRICE_STOP":
                st.warning("가격손절 미사용 모드에서는 가격 기반 포지션 사이징을 제공하지 않습니다. 수량과 손실 한도를 별도로 결정해야 합니다.")
            else:
                ind = analyse_bars(buy_symbol, bars, settings)
                if ind.status != "정상":
                    raise ValueError(f"자동 지표 계산 불가: {ind.status}")
                stop = choose_stop(mode, entry, ind.atr_stop, logical if logical > 0 else None)
                result = calculate_position_size(
                    entry_price=entry, stop_price=stop, account_equity=account_equity,
                    risk_pct=risk_pct, available_cash=cash, settings=settings,
                    planned_quantity=int(planned_qty) if planned_qty > 0 else None,
                )
                left, right = st.columns(2)
                left.metric("적용 손절가", f"{stop:,.0f}원")
                left.metric("주당 예상 위험(비용 포함)", f"{result['risk_per_share']:,.0f}원")
                right.metric("최대 매수 수량", f"{result['max_quantity']:,}주")
                right.metric("총 예상 투자금액", f"{result['investment_amount_including_buy_cost']:,.0f}원")
                st.json(result)
                if result.get("planned_quantity_exceeds_limit"):
                    st.error("입력한 예정 수량이 위험예산 또는 현금 한도를 초과합니다.")
        except Exception as exc:
            st.error(str(exc))

with tabs[4]:
    st.subheader("추적 손절·갭하락 시뮬레이션")
    c1, c2, c3 = st.columns(3)
    high_water = c1.number_input("추적 고점 (원)", min_value=0.0, value=100_000.0, step=100.0)
    atr_value = c2.number_input("ATR (원)", min_value=0.0, value=3_000.0, step=100.0)
    multiplier = c3.number_input("ATR 배수", min_value=0.1, value=3.0, step=0.1)
    previous = st.number_input("이전 추적손절선 (없으면 0)", min_value=0.0, value=0.0, step=100.0)
    if st.button("추적손절선 계산"):
        stop = trailing_stop(recent_high=high_water, atr=atr_value, multiple=multiplier,
                             previous_trailing_stop=previous if previous > 0 else None)
        st.success(f"새 추적 손절선: {stop:,.0f}원")
        st.caption("롱 포지션 기준으로 추적손절선은 아래로 낮추지 않습니다. 실전 적용 전 종가 기준 등 실행 규칙을 정하세요.")

    st.markdown("#### 갭하락 위험")
    g1, g2, g3 = st.columns(3)
    qty = g1.number_input("수량", min_value=1, value=100, step=1)
    entry_gap = g2.number_input("매수가 (원)", min_value=1.0, value=100_000.0, step=100.0)
    stop_gap = g3.number_input("계획 손절가 (원)", min_value=1.0, value=90_000.0, step=100.0)
    gap_pct = st.slider("손절가보다 추가 하락한 갭 비율 (%)", 0.0, 30.0, 5.0, 0.5) / 100
    if st.button("갭하락 손실 계산"):
        try:
            gap = simulate_gap_down_loss(quantity=int(qty), entry_price=entry_gap, stop_price=stop_gap,
                                         gap_down_pct=gap_pct, settings=settings)
            st.json(gap)
        except Exception as exc:
            st.error(str(exc))

    st.divider()
    st.markdown("#### 사용상 한계")
    st.markdown("""
    - 기본 버전은 **현금 롱 포지션**만 다룹니다. 공매도·레버리지·선물·옵션은 미지원입니다.
    - 변동성 분류 임계값과 ATR 배수는 설정값이지 학술적으로 최적화된 상수가 아닙니다.
    - 손절선은 체결 가격을 보장하지 않습니다. 갭·거래정지·하한가·유동성 부족으로 손실이 더 커질 수 있습니다.
    - 가격손절 미사용은 손실이 없다는 뜻이 아닙니다. 기업가설·가치평가·비중 한도는 별도로 관리해야 합니다.
    - 화면의 수치는 투자 판단 보조용입니다. 자동매매·매수/매도 권유가 아닙니다.
    """)

with tabs[5]:
    st.subheader("손절·익절 규칙 검증: 내 종목에서도 통하는가?")
    st.markdown("""
    **무엇을 검증하나:** 사전 등록한 10개 규칙군(41개 설정: 1차 6개군 27개 + 2차 4개군 14개)을 매수 후 보유와 비교합니다.
    1. **워크포워드:** 과거 3년 성과로만 설정을 고르고, 다음 1년에 적용한 *표본 외* 수익만 평가합니다.
    2. **부트스트랩:** 같은 날짜 블록을 다시 뽑아 Δ샤프·Δ최대낙폭의 95% 신뢰구간을 냅니다.
    3. **디플레이티드 샤프(DSR):** 41개를 시험해 가장 좋아 보이는 것을 고른 '운'을 할인합니다.
    4. **동일비중 기준선:** 손절은 주식을 덜 들고 있어서 낙폭이 저절로 줄어듭니다. 그래서 낙폭은 *같은 평균비중으로 그냥 보유한 경우*와 비교합니다.
    5. **귀무모형:** 일봉 순서를 섞어 추세를 없앤 가상 경로에서도 같은 개선이 나오면 실력이 아닙니다.

    체결은 *신호 다음날 시가*(시가가 없으면 다음날 종가)로 가정해 갭하락 손실과 룩어헤드를 반영합니다.
    """)
    up = st.file_uploader("검증용 일봉 CSV (symbol,date,open,high,low,close · 수정주가 · 최소 5년, 10년 이상 권장)",
                          type=["csv"], key="bt_csv")
    data = {}
    if up is not None:
        try:
            data = bt.load_multi_csv(up)
        except Exception as exc:
            st.error(f"CSV 읽기 실패: {exc}")
    else:
        db_syms = list_symbols_with_bars()
        picks = st.multiselect("또는 저장된 일봉에서 선택 (시가 없음 → 다음날 종가 체결)", db_syms)
        data = {s: get_bars(s) for s in picks}
    mkt_up = st.file_uploader("(선택) 시장지수 일봉 CSV (date,close) — 넣으면 '시장 추세 필터' 규칙도 검증", type=["csv"], key="mkt_csv")
    if mkt_up is not None and data:
        try:
            idx = pd.read_csv(mkt_up)
            idx.columns = [c.lower() for c in idx.columns]
            data = {k: bt.attach_market(v, idx) for k, v in data.items()}
        except Exception as exc:
            st.error(f"지수 CSV 읽기 실패: {exc}")
    c1, c2, c3, c4 = st.columns(4)
    sell_tax = c1.number_input("매도세 (%)", 0.0, 1.0, bt.CostModel.sell_tax * 100, 0.01, format="%.2f") / 100
    slip_bt = c2.number_input("편도 슬리피지 (%)", 0.0, 2.0, bt.CostModel.slippage * 100, 0.05, format="%.2f") / 100
    cash_rate = c3.number_input("현금 연금리 (%)", 0.0, 10.0, bt.CostModel.cash_rate * 100, 0.25) / 100
    train_y = c4.number_input("훈련 기간(년)", 2, 10, 3, 1)
    quick = st.checkbox("빠른 실행(검정 반복 수 축소, 결과 정밀도 낮음)", value=True)
    st.caption("매도세 기본값 0.20%는 2026년 코스피 기준 가정치입니다. 시장·시점별 세율을 확인하세요.")
    if data and st.button("검증 실행", type="primary"):
        cost = bt.CostModel(sell_tax=sell_tax, slippage=slip_bt, cash_rate=cash_rate)
        reps, nulls = (300, 40) if quick else (1000, 200)
        bar = st.progress(0.0)
        all_tables = []
        for sym, df in data.items():
            st.markdown(f"#### {sym}")
            try:
                res = bt.verify_symbol(df, cost, train_years=int(train_y), boot_reps=reps, null_reps=nulls,
                                       progress=lambda f, m: bar.progress(min(f, 1.0), text=f"{sym}: {m}"))
            except ValueError as exc:
                st.warning(f"건너뜀: {exc}")
                continue
            t = res["table"]
            all_tables.append(t.assign(종목=sym))
            st.caption(f"기간 {res['start_date']:%Y-%m-%d} ~ {res['end_date']:%Y-%m-%d} · 시험한 설정 {res['n_trials']}개")
            st.dataframe(t.style.format({
                "CAGR(전략)": "{:.1%}", "CAGR(B&H)": "{:.1%}", "MDD(전략)": "{:.1%}", "MDD(B&H)": "{:.1%}", "평균 주식비중": "{:.0%}", "MDD(동일비중 B&H)": "{:.1%}",
                "Sharpe(전략)": "{:.2f}", "Sharpe(B&H)": "{:.2f}", "p(샤프 개선 아님)": "{:.3f}",
                "p(낙폭 개선 아님, 동일비중 대비)": "{:.3f}", "DSR": "{:.2f}", "p(귀무모형)": "{:.2f}"}),
                use_container_width=True, hide_index=True)
            curves = {}
            for name, d in res["details"].items():
                curves[name] = (1 + pd.Series(d["wf"]["strat"])).cumprod().to_numpy()
            first = next(iter(res["details"].values()))
            curves["매수 후 보유"] = (1 + pd.Series(first["wf"]["base"])).cumprod().to_numpy()
            st.line_chart(pd.DataFrame(curves))
            with st.expander("워크포워드에서 해마다 고른 설정"):
                for name, d in res["details"].items():
                    st.write(name, pd.DataFrame(d["wf"]["picks"]))
        if len(data) >= 2:
            st.markdown("#### 여러 종목 종합 (결론의 1차 근거)")
            st.dataframe(bt.verify_panel(data, cost, train_years=int(train_y)), use_container_width=True, hide_index=True)
        if all_tables:
            st.download_button("검증 결과 CSV", pd.concat(all_tables).to_csv(index=False).encode("utf-8-sig"),
                               "stoploss_verification.csv", "text/csv")
    st.info("""
    **판정 읽는 법** · *수익·위험 개선 입증*: 4개 검정을 모두 통과(드뭅니다) · *보험 효과 입증*: 수익은 희생했을 수 있으나
    최대낙폭과 꼬리손실이 유의하게 줄었습니다 · *효과 미입증*: 이 데이터로는 B&H와 구분되지 않습니다 · *유해*: 유의하게 나빠졌습니다.
    한 종목 결과는 우연에 취약하므로 여러 종목 종합 결과와 본인 매매일지를 함께 보세요. 과거 검증이 미래 수익을 보장하지 않습니다.
    """)

with tabs[6]:
    st.subheader("실전 신호: 오늘 종가 기준, 다음 거래일에 할 일")
    st.markdown("""
    **먼저 읽으세요.** 여기서 고르는 규칙은 '규칙 검증' 탭의 **여러 종목 종합(패널)** 에서
    *샤프 개선 입증* 또는 *보험 효과 입증* 판정을 받은 규칙군만 쓰는 것이 원칙입니다.
    검증을 통과한 규칙이 없다면 가격 규칙 대신 **비중 상한 + 위험예산 사이징**(신규 매수 탭)으로 관리하세요.
    이 화면은 주문을 내지 않습니다.
    """)
    fam_name = st.selectbox("적용할 규칙군", list(bt.FULL_GRID))
    sig_up = st.file_uploader("보유 종목 일봉 CSV (symbol,date,open,high,low,close[,mkt])", type=["csv"], key="sig_csv")
    entry_map_txt = st.text_area("(선택) 종목별 실제 매수일  예) 005930,2024-03-15  한 줄에 하나", "")
    log_it = st.checkbox("계산 결과를 전진검증 기록(data/signal_log.csv)에 남기기", value=True,
                         help="과거 백테스트가 아닌 '미래에 실제로 낸 신호'의 성과를 쌓는 유일한 방법입니다. 6~12개월 뒤 매매일지와 대조하세요.")
    if sig_up is not None and st.button("신호 계산"):
        try:
            sig_data = bt.load_multi_csv(sig_up)
            entries = {}
            for line in entry_map_txt.splitlines():
                if "," in line:
                    k, v = line.split(",", 1)
                    entries[k.strip()] = v.strip()
            out = []
            for sym, df in sig_data.items():
                try:
                    fam = bt.usable_grid(bt.prepare_bars(df), {fam_name: bt.FULL_GRID[fam_name]}).get(fam_name)
                    if not fam:
                        raise ValueError("이 규칙군은 mkt(지수) 열이 필요합니다.")
                    plan = bt.current_plan(df, fam, train_years=3, entry_date=entries.get(sym))
                    if not entries.get(sym):
                        plan["내일 행동"] += " ※매수일 미입력: 가상 시작 기준"
                    out.append({"종목": sym, **plan})
                except ValueError as exc:
                    out.append({"종목": sym, "내일 행동": f"계산 불가: {exc}"})
            st.dataframe(pd.DataFrame(out), use_container_width=True, hide_index=True)
            if log_it:
                from pathlib import Path
                log_path = Path(__file__).with_name("data") / "signal_log.csv"
                log_path.parent.mkdir(exist_ok=True)
                rec = pd.DataFrame(out).assign(규칙군=fam_name, 기록시각=pd.Timestamp.now().isoformat(timespec="seconds"))
                rec.to_csv(log_path, mode="a", header=not log_path.exists(), index=False, encoding="utf-8-sig")
                st.success(f"전진검증 기록 저장: {log_path}")
            st.caption("규칙 설정은 최근 3년 성과로 자동 선택됩니다. 손절선은 종가로 판정하고 다음 날 시가 체결을 가정합니다. 갭하락·하한가에서는 손절선보다 낮게 체결될 수 있습니다.")
        except Exception as exc:
            st.error(str(exc))
