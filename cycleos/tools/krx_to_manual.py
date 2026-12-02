"""KRX 정보데이터시스템에서 내려받은 'PER/PBR/배당수익률' CSV/XLSX → data/real/manual_kr.csv 병합.

KRX 메뉴: 통계 → 지수 → 주가지수 → [11004] PER/PBR/배당수익률(개별지수) → 코스피 → 기간 선택 → 다운로드
- 일별 파일이면 각 월의 마지막 거래일 값을 사용, 월별 파일이면 그대로 사용.
- 기존 manual_kr.csv 의 다른 열(pf_arrears_pct 등)은 보존, kospi_pbr 만 갱신.
사용: python tools/krx_to_manual.py 다운로드파일.csv [파일2.csv ...]
      python tools/krx_to_manual.py --dir 다운로드폴더      (폴더 안 csv/xlsx 전부)
- 여러 파일(예: 2년 단위 13개)을 한 번에 넣으면 날짜순으로 합칩니다.
  · 같은 날짜가 두 파일에 있고 값이 다르면 오류(어느 파일인지 표시), 값이 같으면 하나만 사용
  · 전체 기간 안에서 빠진 달이 있으면 오류(구간 하나를 빠뜨린 경우). --allow-gaps 로 무시 가능
- 기존 manual_kr.csv의 kospi_pbr 중 이번 파일이 다루지 않는 달은 보존합니다.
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
DAILY = ROOT / "data" / "real" / "krx_daily.csv"
DAILY_PARTS: list = []


def save_daily(parts, path: Path = None) -> int:
    """입력 파일들의 일별 종가·PER·PBR을 기존 krx_daily.csv와 합쳐 저장(같은 날짜는 새 값 우선).
    path 기본값은 '호출 시점'의 DAILY(정의 시점에 고정하면 테스트에서 경로를 바꿔도 실제 파일에 쓰는 결함 — v0.5에서 발견)."""
    path = Path(path) if path is not None else DAILY
    parts = [p for p in parts if p is not None and len(p)]
    if not parts:
        return 0
    new = pd.concat(parts)
    new = new[~new.index.duplicated(keep="last")]
    if path.exists():
        old = pd.read_csv(path, index_col=0, parse_dates=True)
        new = pd.concat([old[~old.index.isin(new.index)], new])
    new = new.sort_index()
    new.index.name = "date"
    path.parent.mkdir(parents=True, exist_ok=True)
    new.to_csv(path)
    return len(new)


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
    s = krx_pbr_daily(df, date)
    return s.groupby(s.index.to_period("M")).last()


def krx_pbr_daily(df: pd.DataFrame, date: str = None) -> pd.Series:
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
    raw = df[dcol].fillna("").astype(str).str.strip()
    # 엑셀로 여러 파일을 이어 붙이면 구간마다 머리글 행·빈 행이 끼어든다 → 제거
    keep = (raw != dcol.strip()) & (raw != "") & (raw.str.lower() != "nan")
    df, raw = df[keep], raw[keep]
    d = pd.to_datetime(raw.str.replace(".", "-", regex=False).str.replace("/", "-", regex=False), errors="coerce")
    # 엑셀 날짜 일련번호(예: 45322 = 2024-01-31)
    serial = d.isna() & raw.str.fullmatch(r"\d{5}(\.0+)?")
    if serial.any():
        n = pd.to_numeric(raw[serial]).astype(float)
        if not n.between(30000, 60000).all():
            raise ValueError(f"날짜 숫자 범위 이상: {raw[serial].head(3).tolist()}")
        d[serial] = pd.to_datetime(n, unit="D", origin="1899-12-30")
    if d.isna().any():
        bad = df[dcol][d.isna()].head(3).tolist()
        raise ValueError(f"날짜 해석 실패: {bad}")
    v = [parse_number(x)[0] for x in df[pcol]]
    s = pd.Series(v, index=d).dropna().sort_index()
    # KRX는 당일 장중(미확정) 행을 PER·PBR = 0 으로 내려준다 → 미확정 값으로 보고 제외(PBR 0은 실제로 불가능)
    zero = s[s == 0]
    if len(zero):
        print(f"참고: PBR=0 인 미확정 행 {len(zero)}개 제외 ({', '.join(str(x.date()) for x in zero.index[:3])})")
        s = s[s != 0]
    if s.empty:
        raise ValueError("PBR 값이 없습니다.")
    if ((s <= 0) | (s > 10)).any():
        raise ValueError("PBR 값이 (0, 10] 범위를 벗어납니다 — 다른 열을 읽었는지 확인하세요.")
    if s.index.duplicated().any():
        raise ValueError(f"한 파일 안에 같은 날짜가 두 번 있습니다: {s.index[s.index.duplicated()][:3].tolist()}")
    # 종가·PER도 함께 보관 → 기준월 이후 '속보'(200일선·PER)를 계산하는 데 사용(data/real/krx_daily.csv)
    extra = {"PBR": pd.Series(v, index=d)}
    for name in ("종가", "PER"):
        c = next((cols[k] for k in cols if k.upper() == name.upper()), None)
        if c is not None:
            extra[name] = pd.Series([parse_number(x)[0] for x in df[c]], index=d)
    daily = pd.DataFrame(extra).sort_index()
    daily = daily[daily["PBR"] > 0]
    s.attrs["daily"] = daily.rename(columns={"종가": "close", "PER": "per", "PBR": "pbr"})
    return s


def combine_files(paths, date: str = None, allow_gaps: bool = False):
    """여러 KRX 파일 → 월별 PBR. 반환: (월별 Series, 점검 보고 줄 목록)."""
    parts, report = [], []
    for p in sorted(paths, key=lambda x: str(x)):
        d = krx_pbr_daily(read_any(Path(p)), date)
        DAILY_PARTS.append(d.attrs.get("daily"))
        report.append(f"{Path(p).name}: {d.index.min().date()} ~ {d.index.max().date()} ({len(d)}일)")
        parts.append((Path(p).name, d))
    if not parts:
        raise ValueError("입력 파일이 없습니다.")
    seen = {}
    for name, d in parts:
        for ts, v in d.items():
            if ts in seen and abs(seen[ts][1] - v) > 1e-9:
                raise ValueError(f"{ts.date()} 값 충돌: {seen[ts][0]}={seen[ts][1]} vs {name}={v}")
            seen.setdefault(ts, (name, v))
    daily = pd.Series({ts: v for ts, (_, v) in seen.items()}).sort_index()
    overlap = sum(len(d) for _, d in parts) - len(daily)
    if overlap:
        report.append(f"구간 경계에서 겹친 날짜 {overlap}일(값 동일 → 하나만 사용)")
    monthly = daily.groupby(daily.index.to_period("M")).last()
    cur = pd.Timestamp.today().to_period("M")
    if len(monthly) and monthly.index[-1] >= cur:      # 진행 중인 달의 '월말 값'은 아직 없음
        report.append(f"진행 중인 달 {monthly.index[-1]} 제외(월이 끝난 뒤 다시 실행하면 반영)")
        monthly = monthly[monthly.index < cur]
    full = pd.period_range(monthly.index.min(), monthly.index.max(), freq="M")
    missing = full.difference(monthly.index)
    if len(missing):
        msg = f"빠진 달 {len(missing)}개: {', '.join(str(m) for m in missing[:12])}" + (" …" if len(missing) > 12 else "")
        if not allow_gaps:
            raise ValueError(msg + " — 해당 구간 파일을 추가하거나 --allow-gaps")
        report.append("경고: " + msg)
    report.append(f"합계 {len(monthly)}개월 ({monthly.index.min()} ~ {monthly.index.max()}), 빠진 달 {len(missing)}개")
    return monthly, report


def merge(pbr: pd.Series, manual_path: Path = None) -> pd.DataFrame:
    manual_path = Path(manual_path) if manual_path is not None else MANUAL
    if manual_path.exists():
        cur = pd.read_csv(manual_path, dtype=str)
        cur.index = pd.PeriodIndex([parse_month(x) for x in cur["date"]], freq="M")
        cur = cur.drop(columns="date")
    else:
        cur = pd.DataFrame(index=pd.PeriodIndex([], freq="M"))
    idx = cur.index.union(pbr.index)
    full = pd.period_range(idx.min(), idx.max(), freq="M")
    out = cur.reindex(full)
    old = pd.to_numeric(out["kospi_pbr"], errors="coerce") if "kospi_pbr" in out else pd.Series(float("nan"), index=full)
    out["kospi_pbr"] = pbr.reindex(full).round(4).combine_first(old)   # 새 파일이 다루지 않는 달은 기존 값 보존
    if "pf_arrears_pct" not in out:
        out["pf_arrears_pct"] = pd.NA
    out.insert(0, "date", full.astype(str))
    return out


def main(argv=None) -> int:
    argv = argv if argv is not None else sys.argv[1:]
    date = None
    if "--date" in argv:
        i = argv.index("--date"); date = argv[i + 1]; argv = argv[:i] + argv[i + 2:]
    allow_gaps = "--allow-gaps" in argv
    argv = [a for a in argv if a != "--allow-gaps"]
    if "--dir" in argv:
        i = argv.index("--dir"); folder = Path(argv[i + 1]); argv = argv[:i] + argv[i + 2:]
        argv += [str(p) for p in sorted(folder.iterdir()) if p.suffix.lower() in (".csv", ".xlsx", ".xls")]
    if not argv:
        print(__doc__)
        return 2
    try:
        pbr, report = combine_files(argv, date, allow_gaps)
    except ValueError as exc:
        print(f"오류: {exc}", file=sys.stderr)
        return 1
    print("\n".join(report))
    out = merge(pbr)
    MANUAL.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(MANUAL, index=False)
    print(f"kospi_pbr {len(pbr)}개월({pbr.index.min()}~{pbr.index.max()}) → {MANUAL}")
    n = save_daily(DAILY_PARTS)
    if n:
        print(f"일별 종가·PER·PBR {n}일 → {DAILY} (기준월 이후 속보 계산용)")
    print("다음: python -m cycleos.sources.build")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
