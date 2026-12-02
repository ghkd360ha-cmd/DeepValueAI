"""명령행 진단(Streamlit 없이 실행).

예) python cli.py --market KR --csv data/demo_kr_SYNTHETIC.csv --out report_kr.md
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from cycleos.data_io import load_frame  # noqa: E402
from cycleos.engine import assess_quality, export_frame, score_market  # noqa: E402
from cycleos.regime import classify  # noqa: E402
from cycleos.report import build_report  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="CycleOS KR·US 사이클 진단")
    ap.add_argument("--market", required=True, choices=["KR", "US", "kr", "us"])
    ap.add_argument("--csv", required=True, help="월별 CSV 경로")
    ap.add_argument("--window", type=int, default=120)
    ap.add_argument("--min-periods", type=int, default=36)
    ap.add_argument("--no-lag", action="store_true", help="발표 시차 미반영(비권장)")
    ap.add_argument("--lo", type=float, default=40)
    ap.add_argument("--hi", type=float, default=65)
    ap.add_argument("--out", help="마크다운 보고서 저장 경로")
    ap.add_argument("--scores", help="계산 결과 CSV 저장 경로")
    ap.add_argument("--synthetic", action="store_true", help="보고서에 합성 데이터 경고 표시")
    ap.add_argument("--price", help="백테스트용 가격 CSV(date,index_level[,dividend_yield_pct,cash_rate_pct])")
    ap.add_argument("--backtest-out", help="백테스트 보고서 저장 경로(--price 필요)")
    a = ap.parse_args(argv)
    try:
        frame, rep = load_frame(a.csv, a.market)
        res = score_market(frame, a.market, a.window, a.min_periods, apply_lag=not a.no_lag)
    except (ValueError, FileNotFoundError) as exc:
        print(f"오류: {exc}", file=sys.stderr)
        return 2
    q = assess_quality(res, rep)
    lt = res.latest()
    reg = classify(lt["market_heat"], lt["credit_stress"], a.lo, a.hi)
    fmt = lambda v: "미산출" if v is None else f"{v:.1f}"
    print(f"[{res.market}] 기준월 {lt['month']} | 과열 {fmt(lt['market_heat'])} | 스트레스 {fmt(lt['credit_stress'])} | "
          f"모멘텀 {fmt(lt['momentum'])} | 국면 {reg.label} | 신뢰도 {q.grade}({q.score:.0f})")
    synthetic = a.synthetic or "SYNTHETIC" in Path(a.csv).name.upper()
    rz = None
    if a.price:
        import pandas as pd
        from cycleos.fragility import compute_rzone
        rz = compute_rzone(res, pd.read_csv(a.price))
        rl = rz.latest()
        print(f"R-zone({rz.method}): {'진입' if rl['any'] else '해당 없음' if rl['any'] is not None else '계산 불가'} · 최근 36개월 중 {rl['months_in_rzone_last36']}개월")
    if a.out:
        is_real = Path(a.csv).resolve() == (ROOT / "data" / "real" / f"{res.market.lower()}_monthly.csv").resolve()
        Path(a.out).write_text(build_report(res, q, rep, a.lo, a.hi, synthetic=synthetic, rzone=rz, flash=is_real),
                               encoding="utf-8")
        print(f"보고서 저장: {a.out}")
    if a.price:
        from cycleos.backtest import evaluate, load_price, threshold_grid
        from cycleos.backtest_report import build_backtest_report
        pr = load_price(a.price)
        ev = evaluate(res, pr, a.lo, a.hi)
        print(ev["full"].round(2).to_string(index=False))
        if a.backtest_out:
            md = build_backtest_report({res.market: ev}, {res.market: threshold_grid(res, pr)}, lt["month"])
            Path(a.backtest_out).write_text(md, encoding="utf-8")
            print(f"백테스트 보고서 저장: {a.backtest_out}")
    if a.scores:
        export_frame(res).to_csv(a.scores, index=False, encoding="utf-8-sig")
        print(f"점수 저장: {a.scores}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
