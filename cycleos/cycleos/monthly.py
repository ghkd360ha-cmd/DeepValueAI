"""월간 갱신 한 번에 실행: KRX 파일 반영 → 데이터 갱신 → 스냅샷·변경 로그 → 한 장 요약·보고서 저장 → 기록장 채점 알림.

실행: python -m cycleos.monthly            (Windows: update_monthly.bat 더블클릭)
      python -m cycleos.monthly --offline   (네트워크 없이 캐시로)
      python -m cycleos.monthly --skip-build (데이터 갱신 없이 요약·보고서만)

KRX PER/PBR 파일은 data/inbox/ 폴더에 넣어 두면 자동으로 반영되고 data/inbox/processed/날짜/ 로 옮겨진다.
각 단계는 실패해도 다음 단계로 넘어가며, 실패 원인을 화면과 보고서 폴더의 run_log.txt 에 남긴다.
"""
from __future__ import annotations

import shutil
import sys
import traceback
from datetime import date
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REAL = ROOT / "data" / "real"
INBOX = ROOT / "data" / "inbox"
REPORTS = ROOT / "reports"
JOURNAL = ROOT / "data" / "journal.csv"


def process_inbox(inbox: Path = INBOX, today: Optional[str] = None) -> List[str]:
    """inbox 의 KRX 파일 → manual_kr.csv(PBR)·krx_daily.csv. 처리한 파일은 processed/날짜/ 로 이동."""
    files = [p for p in sorted(inbox.glob("*")) if p.is_file() and p.suffix.lower() in (".csv", ".xlsx", ".xls")] if inbox.exists() else []
    if not files:
        return ["inbox 비어 있음(KRX 파일 없음) — PBR 갱신 생략"]
    sys.path.insert(0, str(ROOT / "tools"))
    import krx_to_manual as k   # noqa: E402
    k.DAILY_PARTS.clear()
    pbr, rep = k.combine_files(files, allow_gaps=True)
    out = k.merge(pbr, k.MANUAL)
    out.to_csv(k.MANUAL, index=False)
    n = k.save_daily(k.DAILY_PARTS, k.DAILY)
    dst = inbox / "processed" / (today or date.today().isoformat())
    dst.mkdir(parents=True, exist_ok=True)
    for p in files:
        shutil.move(str(p), str(dst / p.name))
    return rep + [f"PBR {len(pbr)}개월 반영, 일별 {n}일 보관, 원본 {len(files)}개 → {dst}"]


def due_journal(path: Path = JOURNAL, prices: Optional[Dict[str, pd.DataFrame]] = None) -> List[str]:
    if not path.exists():
        return []
    from .journal import load, score, summary
    from .backtest import load_price
    df = load(path)
    if df.empty:
        return []
    prices = prices or {m: load_price(REAL / f"{m.lower()}_price.csv") for m in ("KR", "US") if (REAL / f"{m.lower()}_price.csv").exists()}
    sc = score(df, prices)
    return [summary(sc)]


def run(skip_build: bool = False, offline: bool = False, out_root: Path = REPORTS, today: Optional[str] = None,
        inbox: Path = INBOX, do_snapshot: bool = True) -> Path:
    today = today or date.today().isoformat()
    out = out_root / today
    out.mkdir(parents=True, exist_ok=True)
    log: List[str] = [f"CycleOS 월간 갱신 {today}"]

    def step(name, fn):
        try:
            res = fn()
            log.append(f"[OK] {name}")
            return res
        except Exception as exc:   # 한 단계 실패가 전체를 멈추지 않게
            log.append(f"[실패] {name}: {type(exc).__name__}: {exc}")
            log.append(traceback.format_exc(limit=2))
            return None

    msgs = step("KRX 파일 반영(data/inbox)", lambda: process_inbox(inbox, today))
    for m in msgs or []:
        log.append("    " + m)
    if not skip_build:
        def _build():
            import os
            from .sources import build
            if offline:
                build.REFRESH = False
            if not os.environ.get("ECOS_API_KEY", "").strip():
                # 본인 키 없이 한국을 다시 받으면 공개 시험키(1회 10건)로 느리고, 200일선이 10개월 근사로 바뀐다 → 미국만 갱신
                build.ONLY = "US"
                log.append("    ECOS_API_KEY 없음 → 미국만 갱신(한국은 기존 데이터 유지). setx ECOS_API_KEY \"키\" 후 새 창에서 다시 실행")
            build.main()
        step("데이터 갱신(ECOS·FRED·Shiller·KRX)", _build)
    if do_snapshot:
        def _snap():
            from . import snapshots
            cur = snapshots.save(today)
            return snapshots.record(cur)
        txt = step("스냅샷·변경 로그(data/snapshots)", _snap)
        if txt:
            (out / "data_changes.md").write_text(txt, encoding="utf-8")
            log += ["    " + x for x in txt.splitlines()[:8]]

    def _reports():
        from .data_io import load_frame
        from .engine import assess_quality, export_frame, score_market
        from .fragility import compute_rzone
        from .report import build_report
        from . import summary as S
        parts = []
        for m in ("KR", "US"):
            path = REAL / f"{m.lower()}_monthly.csv"
            if not path.exists():
                continue
            frame, rep = load_frame(path, m)
            res = score_market(frame, m)
            q = assess_quality(res, rep)
            price = pd.read_csv(REAL / f"{m.lower()}_price.csv") if (REAL / f"{m.lower()}_price.csv").exists() else None
            rz = compute_rzone(res, price) if price is not None else None
            s = S.build(res, q, rz, price, flash=True)
            md = S.to_markdown(s)
            parts.append(md)
            (out / f"report_{m.lower()}.md").write_text(build_report(res, q, rep, rzone=rz, flash=True), encoding="utf-8")
            export_frame(res).to_csv(out / f"scores_{m.lower()}.csv", index=False, encoding="utf-8-sig")
            log.append(f"    {m}: 기준월 {s.month} · 과열 {s.scores['heat']:.0f} · 스트레스 {s.scores['stress']:.0f} · "
                       f"모멘텀 {s.scores['momentum']:.0f} · {s.regime} · 종합 {s.stance}")
        (out / "summary.md").write_text(f"# CycleOS 이번 달 한 장 요약 ({today})\n\n" + "\n".join(parts), encoding="utf-8")
    step("한 장 요약·보고서 저장", _reports)
    for m in step("판단 기록장 채점", due_journal) or []:
        log.append("    " + m)
    log.append(f"결과 폴더: {out}")
    (out / "run_log.txt").write_text("\n".join(log) + "\n", encoding="utf-8")
    print("\n".join(l for l in log if not l.startswith("Traceback") and not l.startswith("  File")))
    return out


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    out = run(skip_build="--skip-build" in argv, offline="--offline" in argv)
    return 0 if (out / "summary.md").exists() else 1


if __name__ == "__main__":
    raise SystemExit(main())
