"""화면 없이 쓰는 일일 점검 (작업 스케줄러에 등록해 매일 장 마감 후 실행 가능).

    python daily_check.py my_holdings.csv --cash 5000000
    python daily_check.py my_holdings.csv --cash 5000000 --max-weight 0.2 --risk 0.01 --annual-cap 0.03

my_holdings.csv 열: code,name,qty[,stop]   (code는 6자리 종목코드, stop은 직접 정한 손절가·선택)
결과: reports/daily_YYYYMMDD.md 와 .csv. 축소가 필요하거나 판단 불가 종목이 있으면 종료코드 2(스케줄러 알림용).
"""
from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

import data_feed
import portfolio_plan as pp


def main() -> int:
    ap = argparse.ArgumentParser(description="보유 종목 위험 점검과 비중 계획")
    ap.add_argument("holdings")
    ap.add_argument("--cash", type=float, default=0.0)
    ap.add_argument("--max-weight", type=float, default=0.20)
    ap.add_argument("--risk", type=float, default=0.01, help="손절 시 종목당 손실 한도(총자산 대비)")
    ap.add_argument("--annual-cap", type=float, default=0.03, help="손절 없이 보유 시 1년 하위5% 손실 한도")
    ap.add_argument("--out", default="reports")
    a = ap.parse_args()

    h = pd.read_csv(a.holdings, dtype={"code": str})
    h.columns = [c.strip().lower() for c in h.columns]
    if not {"code", "name", "qty"} <= set(h.columns):
        sys.exit("CSV에는 code,name,qty 열이 필요합니다.")
    h["code"] = h["code"].str.zfill(6)
    bars, err = data_feed.fetch_many(h["code"].tolist())
    if err:
        print("시세 실패:", err)
    if "price" not in h:
        h["price"] = float("nan")      # 시세를 못 받은 종목은 가격 미상 → '입력 오류/판단 불가'로 표시(조용히 빠지지 않게)
    h = h.rename(columns={"code": "symbol"})
    pol = pp.PlanPolicy(max_weight=a.max_weight, risk_per_stop=a.risk, annual_loss_cap=a.annual_cap)
    table, summ = pp.plan(h, bars, a.cash, pol, as_of=data_feed.kst_now().date().isoformat())

    out = Path(a.out)
    out.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d")
    table.to_csv(out / f"daily_{stamp}.csv", index=False, encoding="utf-8-sig")
    cut = table[table["조정 수량"] < 0]
    lines = [f"# 일일 위험 점검 {stamp}", "",
             f"- 총자산 {summ['총자산']:,.0f}원, 현금 비중 {summ['현금 비중']:.1%}, 최대 비중 {summ['최대 비중']:.1%}",
             f"- 손절 시 합산 손실 {summ['손절 시 합산 손실']:.1%}, 하위5% 시나리오 합산(상관 1, 최악) {summ['하위5% 시나리오 합산 손실(상관 1 가정, 최악)']:.1%}",
             f"- 정책: 최대 비중 {a.max_weight:.0%}, 손절 위험 {a.risk:.1%}, 1년 하위5% 손실 한도 {a.annual_cap:.1%}", "",
             f"- 기준일 {summ['기준일']}, 판단 불가 {summ['판단 불가 종목 수']}개", ""]
    unknown = table[table["상태"].astype(str).str.startswith("판단 불가")]
    if len(unknown):
        lines += ["## 판단 불가(먼저 해결)", ""] + [f"- {r['종목']}: {r['상태']}" for _, r in unknown.iterrows()] + [""]
    lines += ["## 축소 필요" if len(cut) else "## 축소 필요 종목 없음", ""]
    for _, r in cut.iterrows():
        lines.append(f"- {r['종목']}: {int(r['보유수량'])}주 → {int(r['목표 수량'])}주 ({r['구속 한도']}), "
                     f"3회 분할 {pp.trim_schedule(int(r['보유수량']), int(r['목표 수량']))}")
    stopped = table[table["상태"].astype(str).str.startswith("손절선 이탈")]
    if len(stopped):
        lines += ["", "## 손절선 이탈(가설 점검 필요)", ""] + [f"- {n}" for n in stopped["종목"]]
    lines += ["", "주문 전 확인: 수량·현금 실제값, 세금, 투자 가설. 이 보고서는 매매 권유가 아닙니다."]
    (out / f"daily_{stamp}.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    return 2 if (len(cut) or len(unknown)) else 0


if __name__ == "__main__":
    sys.exit(main())
