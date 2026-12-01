"""KRX 정보데이터시스템에서 내려받은 'PER/PBR/배당수익률' CSV/XLSX → data/real/manual_kr.csv 병합.

KRX 메뉴: 통계 → 지수 → 주가지수 → [11004] PER/PBR/배당수익률(개별지수) → 코스피 → 기간 선택 → 다운로드
- 일별 파일이면 각 월의 마지막 거래일 값을 사용, 월별 파일이면 그대로 사용.
- 기존 manual_kr.csv 의 다른 열(pf_arrears_pct 등)은 보존, kospi_pbr 만 갱신.
사용: python tools/krx_to_manual.py 다운로드파일.csv
"""
from __future__ import annotations

import io
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cycleos.data_io import parse_month, parse_number  # noqa: E402

MANUAL = ROOT / "data" / "real" / "manual_kr.csv"


def read_any(path: Path) -> pd.DataFrame:
    if path.suffix.lower() in (".xlsx", ".xls"):
        return pd.read_excel(path, dtype=str)
    data = path.read_bytes()
    for enc in ("utf-8-sig", "cp949"):
        try:
            return pd.read_csv(io.StringIO(data.decode(enc)), dtype=str)
        except UnicodeDecodeError:
            continue
    raise ValueError("인코딩을 읽을 수 없습니다(UTF-8/CP949).")


def krx_pbr_monthly(df: pd.DataFrame, date: str = None) -> pd.Series:
    cols = {c.strip(): c for c in df.columns}
    if "지수명" in cols and not any(c in cols for c in ("일자", "날짜", "기준일")):
        # [11003] 전체지수 화면: 하루치 단면 → 날짜를 직접 받아 코스피 한 줄만 사용
        if not date:
            raise ValueError("날짜 열이 없는 단일일자 파일입니다. --date YYYY-MM-DD 를 지정하거나 [11004] 개별지수(기간) 화면에서 받으세요.")
        row = df[df[cols["지수명"]].astype(str).str.strip() == "코스피"]
        if len(row) != 1:
            raise ValueError("'코스피' 행을 찾지 못했습니다.")
        df = pd.DataFrame({"일자": [date], "PBR": [row[cols["PBR"]].iloc[0]]})
        cols = {"일자": "일자", "PBR": "PBR"}
    dcol = next((cols[c] for c in cols if c in ("일자", "날짜", "기준일", "date")), None)
    pcol = next((cols[c] for c in cols if c.upper() == "PBR"), None)
    if dcol is None or pcol is None:
        raise ValueError(f"'일자'와 'PBR' 열이 필요합니다. 현재 열: {list(df.columns)}")
    d = pd.to_datetime(df[dcol].astype(str).str.strip().str.replace(".", "-", regex=False).str.replace("/", "-", regex=False),
                       errors="coerce")
    if d.isna().any():
        bad = df[dcol][d.isna()].head(3).tolist()
        raise ValueError(f"날짜 해석 실패: {bad}")
    v = [parse_number(x)[0] for x in df[pcol]]
    s = pd.Series(v, index=d).dropna().sort_index()
    if s.empty:
        raise ValueError("PBR 값이 없습니다.")
    if ((s <= 0) | (s > 10)).any():
        raise ValueError("PBR 값이 (0, 10] 범위를 벗어납니다 — 다른 열을 읽었는지 확인하세요.")
    return s.groupby(s.index.to_period("M")).last()


def merge(pbr: pd.Series, manual_path: Path = MANUAL) -> pd.DataFrame:
    if manual_path.exists():
        cur = pd.read_csv(manual_path, dtype=str)
        cur.index = pd.PeriodIndex([parse_month(x) for x in cur["date"]], freq="M")
        cur = cur.drop(columns="date")
    else:
        cur = pd.DataFrame(index=pd.PeriodIndex([], freq="M"))
    idx = cur.index.union(pbr.index)
    full = pd.period_range(idx.min(), idx.max(), freq="M")
    out = cur.reindex(full)
    out["kospi_pbr"] = pbr.reindex(full).round(4)
    if "pf_arrears_pct" not in out:
        out["pf_arrears_pct"] = pd.NA
    out.insert(0, "date", full.astype(str))
    return out


def main(argv=None) -> int:
    argv = argv if argv is not None else sys.argv[1:]
    date = None
    if "--date" in argv:
        i = argv.index("--date"); date = argv[i + 1]; argv = argv[:i] + argv[i + 2:]
    if len(argv) != 1:
        print(__doc__)
        return 2
    pbr = krx_pbr_monthly(read_any(Path(argv[0])), date)
    out = merge(pbr)
    MANUAL.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(MANUAL, index=False)
    print(f"kospi_pbr {len(pbr)}개월({pbr.index.min()}~{pbr.index.max()}) → {MANUAL}")
    print("다음: python -m cycleos.sources.build")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
