"""명령줄 검증 실행기.

사용법:
    python verify.py prices.csv                   # 종목별 검증 + 패널 검증, 결과는 reports/ 에 저장
    python verify.py prices.csv --boot 1000 --null 200 --train-years 3
    python verify.py --fetch 005930 000660 --from 2010-01-01   # (선택) FinanceDataReader로 내려받아 검증

CSV 형식: symbol,date,open,high,low,close  (open은 선택, 수정주가 권장)
"""
from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

import backtest as bt


def fetch_fdr(symbols: list[str], start: str) -> dict[str, pd.DataFrame]:
    try:
        import FinanceDataReader as fdr  # type: ignore
    except ImportError:
        sys.exit("FinanceDataReader가 없습니다: pip install finance-datareader")
    out = {}
    for s in symbols:
        d = fdr.DataReader(s, start).reset_index()
        d.columns = [str(c).lower() for c in d.columns]
        out[s] = d.rename(columns={"index": "date"})[["date", "open", "high", "low", "close"]]
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="손절·익절 규칙 표본외 통계 검증")
    ap.add_argument("csv", nargs="?")
    ap.add_argument("--fetch", nargs="*")
    ap.add_argument("--from", dest="start", default="2010-01-01")
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--null", type=int, default=200)
    ap.add_argument("--train-years", type=int, default=3)
    ap.add_argument("--sell-tax", type=float, default=bt.CostModel.sell_tax)
    ap.add_argument("--slippage", type=float, default=bt.CostModel.slippage)
    ap.add_argument("--cash-rate", type=float, default=bt.CostModel.cash_rate)
    ap.add_argument("--market", help="시장지수 CSV(date,close) 또는 KS11/KQ11(--fetch와 함께) → 시장 추세 필터 규칙 활성화")
    ap.add_argument("--out", default="reports")
    a = ap.parse_args()

    data = fetch_fdr(a.fetch, a.start) if a.fetch else bt.load_multi_csv(a.csv) if a.csv else None
    if not data:
        ap.error("CSV 경로 또는 --fetch 종목코드를 지정하세요.")
    if a.market:
        if a.market.upper() in ("KS11", "KQ11"):
            idx = fetch_fdr([a.market.upper()], a.start)[a.market.upper()]
        else:
            idx = pd.read_csv(a.market)
            idx.columns = [c.lower() for c in idx.columns]
        data = {k: bt.attach_market(v, idx) for k, v in data.items()}
    cost = bt.CostModel(sell_tax=a.sell_tax, slippage=a.slippage, cash_rate=a.cash_rate)
    out = Path(a.out)
    out.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M")
    lines = [f"# 손절·익절 규칙 검증 보고서 ({stamp})", "",
             f"- 비용 가정: 편도 수수료 {cost.commission:.3%}, 매도세 {cost.sell_tax:.2%}, 편도 슬리피지 {cost.slippage:.2%}, 현금 금리 {cost.cash_rate:.1%}",
             f"- 사전 등록 규칙 수(다중검정 보정 대상): {bt.n_trials(bt.FULL_GRID)}개, 훈련 {a.train_years}년 → 다음 1년 표본외 적용", ""]
    tables = []
    for sym, df in data.items():
        print(f"[{sym}] 검증 중...", flush=True)
        try:
            res = bt.verify_symbol(df, cost, train_years=a.train_years, boot_reps=a.boot, null_reps=a.null)
        except ValueError as e:
            print(f"  건너뜀: {e}")
            lines += [f"## {sym}", f"건너뜀: {e}", ""]
            continue
        t = res["table"].assign(종목=sym)
        tables.append(t)
        lines += [f"## {sym}  ({res['start_date']:%Y-%m-%d} ~ {res['end_date']:%Y-%m-%d})", "",
                  t[["규칙군", "판정", "근거", "CAGR(전략)", "CAGR(B&H)", "MDD(전략)", "MDD(B&H)", "평균 주식비중", "MDD(동일비중 B&H)",
                     "ΔSharpe 95%CI", "DSR", "p(귀무모형)"]].to_markdown(index=False, floatfmt=".3f"), ""]
    if tables:
        pd.concat(tables).to_csv(out / f"verify_{stamp}.csv", index=False, encoding="utf-8-sig")
    if len(data) >= 2:
        print("[패널] 종목 횡단 검증 중...", flush=True)
        panel = bt.verify_panel(data, cost, train_years=a.train_years)
        lines += ["## 여러 종목 종합 (결론의 1차 근거)", "", panel.to_markdown(index=False, floatfmt=".3f"), ""]
        panel.to_csv(out / f"panel_{stamp}.csv", index=False, encoding="utf-8-sig")
    (out / f"report_{stamp}.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"저장: {out / f'report_{stamp}.md'}")


if __name__ == "__main__":
    main()
