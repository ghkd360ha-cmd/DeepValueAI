"""월별 스냅샷(빈티지) — 갱신할 때마다 '그때 알 수 있던 데이터'를 보관하고, 지난 스냅샷 대비 무엇이 바뀌었는지 기록한다.

왜 필요한가
- ECOS·FRED·Shiller는 과거 값을 수정한다(예: 수출 확정치, 선행지수 개정). 지금 받은 데이터로 과거를 검증하면
  '당시에는 몰랐던 수정치'로 채점하게 된다(빈티지 문제). 매달 원자료를 보관하면 1년 뒤부터 '당시 알 수 있던 값'으로 검증할 수 있다.
- 변경 로그는 '데이터 수정'과 '새로 공개된 달'을 구분해 보여 준다(조용한 수정·계열 혼입을 빨리 발견하기 위함 — v0.4.3 연체율 사례).
"""
from __future__ import annotations

import shutil
from datetime import date
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REAL = ROOT / "data" / "real"
SNAP = ROOT / "data" / "snapshots"
FILES = ["kr_monthly.csv", "us_monthly.csv", "kr_price.csv", "us_price.csv", "manual_kr.csv", "provenance.json"]
COMPARE = ["kr_monthly.csv", "us_monthly.csv", "kr_price.csv", "us_price.csv"]
HEAVY_REVISION = 24        # 한 계열에서 2년치 이상이 한꺼번에 바뀌면 경고


def list_snapshots(snap: Path = SNAP) -> List[Path]:
    if not snap.exists():
        return []
    return sorted(p for p in snap.iterdir() if p.is_dir() and len(p.name) == 10 and p.name[4] == "-")


def save(tag: Optional[str] = None, real: Path = REAL, snap: Path = SNAP) -> Path:
    """data/real 의 현재 파일을 data/snapshots/YYYY-MM-DD/ 에 복사(같은 날 다시 실행하면 덮어씀)."""
    tag = tag or date.today().isoformat()
    dst = snap / tag
    dst.mkdir(parents=True, exist_ok=True)
    for f in FILES:
        src = real / f
        if src.exists():
            if f.endswith(".csv"):
                pd.read_csv(src).to_csv(dst / (f + ".gz"), index=False, compression="gzip")
            else:
                shutil.copy2(src, dst / f)
    return dst


def _read(folder: Path, name: str) -> Optional[pd.DataFrame]:
    for cand in (folder / (name + ".gz"), folder / name):
        if cand.exists():
            df = pd.read_csv(cand)
            return df.set_index("date") if "date" in df else df
    return None


def diff(prev: Path, cur: Path, tol: float = 1e-9) -> pd.DataFrame:
    """두 스냅샷의 차이: 새로 생긴 월(new), 값이 바뀐 칸(revised), 사라진 값(removed), 새 열(new_column)."""
    rows = []
    for name in COMPARE:
        a, b = _read(prev, name), _read(cur, name)
        if a is None or b is None:
            continue
        for col in b.columns:
            if col not in a.columns:
                rows.append({"파일": name, "열": col, "월": "", "종류": "new_column", "이전": None, "현재": None})
                continue
            sa = pd.to_numeric(a[col], errors="coerce")
            sb = pd.to_numeric(b[col], errors="coerce")
            idx = sa.index.union(sb.index)
            sa, sb = sa.reindex(idx), sb.reindex(idx)
            new = sa.isna() & sb.notna()
            gone = sa.notna() & sb.isna()
            both = sa.notna() & sb.notna()
            rel = (sa - sb).abs() / np.maximum(1.0, sa.abs())
            rev = both & (rel > tol)
            for kind, mask in (("new", new), ("removed", gone), ("revised", rev)):
                for m in idx[mask.to_numpy()]:
                    rows.append({"파일": name, "열": col, "월": str(m), "종류": kind,
                                 "이전": None if pd.isna(sa[m]) else float(sa[m]),
                                 "현재": None if pd.isna(sb[m]) else float(sb[m])})
    return pd.DataFrame(rows, columns=["파일", "열", "월", "종류", "이전", "현재"])


def summarize_diff(d: pd.DataFrame, prev_tag: str, cur_tag: str, max_rev: int = 15) -> str:
    if d.empty:
        return f"### {cur_tag} (이전 {prev_tag} 대비)\n- 변경 없음\n"
    L = [f"### {cur_tag} (이전 {prev_tag} 대비)"]
    for kind, label in (("new_column", "새 열"), ("new", "새로 공개된 값"), ("revised", "수정된 값"), ("removed", "사라진 값")):
        sub = d[d["종류"] == kind]
        if sub.empty:
            continue
        if kind == "new":
            g = sub.groupby(["파일", "열"])["월"].agg(lambda s: f"{min(s)}~{max(s)}" if len(s) > 1 else s.iloc[0])
            L.append(f"- {label} {len(sub)}칸: " + "; ".join(f"{f}:{c} {m}" for (f, c), m in g.items()))
        elif kind == "new_column":
            L.append(f"- {label}: " + ", ".join(f"{r['파일']}:{r['열']}" for _, r in sub.iterrows()))
        else:
            L.append(f"- {label} {len(sub)}칸" + (" (예: " + "; ".join(
                f"{r['파일']}:{r['열']} {r['월']} {r['이전']:.4g}→{'—' if r['현재'] is None else format(r['현재'], '.4g')}"
                for _, r in sub.head(max_rev).iterrows()) + ")" if len(sub) else ""))
            if kind == "revised":
                big = sub.assign(_d=(sub["현재"] - sub["이전"]).abs()).sort_values("_d", ascending=False)
                cols = big.groupby(["파일", "열"]).size().sort_values(ascending=False).head(5)
                L.append("  - 수정이 많은 계열: " + ", ".join(f"{f}:{c}({n})" for (f, c), n in cols.items()))
                heavy = [f"{f}:{c}" for (f, c), n in cols.items() if n >= HEAVY_REVISION]
                if heavy:
                    L.append(f"  - ⚠ {HEAVY_REVISION}칸 이상 수정된 계열: {', '.join(heavy)} — 원천의 정상 수정인지, "
                             "계열 정의·세부 항목이 바뀐 것인지(예: v0.4.3 연체율 특수은행→은행전체) 출처를 확인하세요.")
    return "\n".join(L) + "\n"


def record(cur: Path, snap: Path = SNAP) -> str:
    """직전 스냅샷과 비교해 CHANGELOG.md 에 추가하고 요약 문자열을 반환."""
    snaps = [p for p in list_snapshots(snap) if p.name < cur.name]
    if not snaps:
        text = f"### {cur.name}\n- 첫 스냅샷(비교 대상 없음)\n"
    else:
        prev = snaps[-1]
        text = summarize_diff(diff(prev, cur), prev.name, cur.name)
    log = snap / "CHANGELOG.md"
    body = log.read_text(encoding="utf-8") if log.exists() else "# 데이터 스냅샷 변경 로그\n\n"
    # 같은 날 다시 실행하면 그날 항목을 교체(중복 방지)
    parts = body.split("\n### ")
    keep = [parts[0]] + [p for p in parts[1:] if not p.startswith(cur.name)]
    body = "\n### ".join(keep).rstrip("\n") + "\n\n" + text + "\n"
    log.write_text(body, encoding="utf-8")
    return text


def load_vintage(tag: str, market: str, snap: Path = SNAP) -> Optional[pd.DataFrame]:
    """과거 스냅샷의 월별 데이터(그때 알 수 있던 값). data_io.load_frame 에 그대로 넣을 수 있는 DataFrame."""
    df = _read(snap / tag, f"{market.lower()}_monthly.csv")
    return None if df is None else df.reset_index()
