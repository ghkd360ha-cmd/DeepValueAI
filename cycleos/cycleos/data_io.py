"""CSV 입력·검증. 원본 값이 어떻게 바뀌었는지 전부 DataReport에 기록한다.

v0.1 대비 수정된 결함
- '1,234', '3.2%' 등이 경고 없이 NaN이 되던 문제 → 해석 가능한 형식은 변환, 불가능하면 행·열·원문 기록
- 같은 달의 서로 다른 날짜(2024-01-01, 2024-01-31)가 별개 월로 남던 문제 → 월 단위 정규화 후 충돌 검사
- 중복 행을 경고 없이 마지막 값으로 덮어쓰던 문제 → 값이 같으면 병합, 다르면 오류
- 월 결측(간격)을 연속 월로 취급하던 문제 → 전체 월 달력으로 재색인하고 간격 보고
- 일별 데이터를 월별로 받아들이던 문제 → 같은 달에 상충 값이 여럿이면 오류
- 한국 엑셀 CP949 CSV를 읽지 못하던 문제 → utf-8-sig → cp949 순으로 시도
- 01/02/2024 같은 모호한 날짜를 추측 변환하던 문제 → 거부
"""
from __future__ import annotations

import difflib
import io
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd

from .registry import indicators, raw_columns

MIN_MONTHS = 24
DATE_ALIASES = {"date", "month", "기준월", "날짜", "일자", "기준일"}
MISSING_TOKENS = {"", "-", "na", "n/a", "nan", "null", "none", ".", "#n/a", "—"}

_DATE_PATTERNS = [
    (re.compile(r"^(\d{4})[-/.](\d{1,2})[-/.](\d{1,2})\.?(?:[ T]\d{1,2}:\d{2}(?::\d{2}(?:\.\d+)?)?)?$"), True),
    (re.compile(r"^(\d{4})\s*년\s*(\d{1,2})\s*월(?:\s*(\d{1,2})\s*일)?$"), None),
    (re.compile(r"^(\d{4})[-/.](\d{1,2})\.?$"), False),
    (re.compile(r"^(\d{4})(\d{2})(\d{2})$"), True),
    (re.compile(r"^(\d{4})(\d{2})$"), False),
]
_THOUSANDS = re.compile(r"^[+-]?\d{1,3}(,\d{3})+(\.\d+)?$")


@dataclass
class DataReport:
    market: str
    n_rows_raw: int = 0
    first_month: Optional[str] = None
    last_month: Optional[str] = None
    n_months: int = 0
    gap_months: List[str] = field(default_factory=list)
    merged_duplicate_months: List[str] = field(default_factory=list)
    cell_issues: List[Dict[str, Any]] = field(default_factory=list)
    conversions: Dict[str, int] = field(default_factory=dict)
    unknown_columns: Dict[str, Optional[str]] = field(default_factory=dict)
    missing_columns: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    encoding: str = "n/a"

    def add_warning(self, msg: str) -> None:
        if msg not in self.warnings:
            self.warnings.append(msg)

    @property
    def n_cell_issues(self) -> int:
        return len(self.cell_issues)

    def summary_lines(self) -> List[str]:
        lines = [f"기간: {self.first_month} ~ {self.last_month} ({self.n_months}개월, 원본 {self.n_rows_raw}행, 인코딩 {self.encoding})"]
        if self.gap_months:
            lines.append(f"월 결측(간격) {len(self.gap_months)}개월: {', '.join(self.gap_months[:6])}{' …' if len(self.gap_months) > 6 else ''}")
        if self.merged_duplicate_months:
            lines.append(f"동일 값 중복 월 병합: {', '.join(self.merged_duplicate_months[:6])}")
        if self.conversions:
            lines.append("형식 변환: " + ", ".join(f"{k} {v}건" for k, v in self.conversions.items()))
        if self.cell_issues:
            lines.append(f"해석 불가 셀 {len(self.cell_issues)}개 → 결측 처리(아래 표 참조)")
        if self.unknown_columns:
            parts = [f"{k}{f'(→ {v}?)' if v else ''}" for k, v in self.unknown_columns.items()]
            lines.append("인식하지 못한 열(무시됨): " + ", ".join(parts))
        if self.missing_columns:
            lines.append("없는 지표 열(커버리지 감소): " + ", ".join(self.missing_columns))
        lines.extend(self.warnings)
        return lines


def parse_month(value: Any) -> pd.Period:
    """다양한 날짜 표기를 '월(Period)'로 변환. 모호한 형식은 ValueError."""
    if isinstance(value, pd.Period):
        return value.asfreq("M")
    if isinstance(value, (pd.Timestamp, np.datetime64)) or hasattr(value, "year") and hasattr(value, "month"):
        return pd.Timestamp(value).to_period("M")
    s = str(value).strip()
    for pat, has_day in _DATE_PATTERNS:
        m = pat.match(s)
        if not m:
            continue
        y, mo = int(m.group(1)), int(m.group(2))
        if not 1 <= mo <= 12:
            raise ValueError(f"월이 1~12 범위가 아닙니다: '{s}'")
        if has_day or (has_day is None and m.group(3)):
            d = int(m.group(3))
            try:
                pd.Timestamp(year=y, month=mo, day=d)
            except ValueError:
                raise ValueError(f"존재하지 않는 날짜: '{s}'") from None
        return pd.Period(year=y, month=mo, freq="M")
    raise ValueError(f"날짜 형식을 해석할 수 없습니다(YYYY-MM-DD 또는 YYYY-MM 사용): '{s}'")


def parse_number(raw: Any) -> Tuple[float, Optional[str]]:
    """셀 값을 float로. 반환: (값, 변환 종류 또는 'ERROR:사유')."""
    if raw is None:
        return math.nan, None
    if isinstance(raw, (int, float, np.integer, np.floating)) and not isinstance(raw, bool):
        v = float(raw)
        if math.isinf(v):
            return math.nan, "ERROR:무한대 값"
        return v, None
    s = str(raw).strip().replace("−", "-").replace(" ", "")
    if s.lower() in MISSING_TOKENS:
        return math.nan, None
    kind = None
    if s.startswith("(") and s.endswith(")"):
        s, kind = "-" + s[1:-1].strip(), "회계식 음수 괄호"
    if s.endswith("%"):
        s, kind = s[:-1].strip(), "퍼센트 기호 제거"
    if "," in s:
        if _THOUSANDS.match(s):
            s, kind = s.replace(",", ""), "천 단위 쉼표 제거"
        else:
            return math.nan, "ERROR:쉼표 형식 모호(소수점 쉼표?)"
    try:
        v = float(s)
    except ValueError:
        return math.nan, "ERROR:숫자 아님"
    if math.isinf(v) or math.isnan(v):
        return math.nan, "ERROR:무한대/NaN 문자열"
    return v, kind


def read_csv_any(source: Union[str, Path, bytes, io.IOBase]) -> Tuple[pd.DataFrame, str]:
    """경로·바이트·파일객체 모두 지원. utf-8-sig → cp949 순서로 디코딩."""
    if isinstance(source, (str, Path)):
        data = Path(source).read_bytes()
    elif isinstance(source, bytes):
        data = source
    else:
        data = source.read()
        if isinstance(data, str):
            data = data.encode("utf-8")
    for enc in ("utf-8-sig", "cp949"):
        try:
            text = data.decode(enc)
        except UnicodeDecodeError:
            continue
        df = pd.read_csv(io.StringIO(text), dtype=str, keep_default_na=False, skipinitialspace=True)
        return df, enc
    raise ValueError("CSV 인코딩을 해석할 수 없습니다(UTF-8 또는 CP949로 저장하세요).")


def load_frame(source: Union[pd.DataFrame, str, Path, bytes, io.IOBase], market: str,
               today: Optional[pd.Timestamp] = None) -> Tuple[pd.DataFrame, DataReport]:
    """원본 → 월 단위 연속 프레임(date=월말, 원천 열 float)과 검증 보고서."""
    market = market.upper()
    report = DataReport(market=market)
    if isinstance(source, pd.DataFrame):
        raw = source.copy()
        report.encoding = "DataFrame"
    else:
        raw, report.encoding = read_csv_any(source)
    raw.columns = [str(c).strip() for c in raw.columns]
    raw = raw.reset_index(drop=True)          # 오류 행번호(= 인덱스 + 2, 헤더 포함)가 입력 인덱스에 좌우되지 않도록
    report.n_rows_raw = len(raw)

    date_cols = [c for c in raw.columns if c.lower() in DATE_ALIASES]
    if not date_cols:
        raise ValueError("날짜 열(date)이 없습니다.")
    if len(date_cols) > 1:
        raise ValueError(f"날짜 열이 여러 개입니다: {date_cols}")
    raw = raw.rename(columns={date_cols[0]: "date"})
    if raw.columns.duplicated().any():
        dup = raw.columns[raw.columns.duplicated()].tolist()
        raise ValueError(f"열 이름이 중복됩니다: {dup}")

    expected = raw_columns(market)
    for c in raw.columns:
        if c == "date" or c in expected:
            continue
        guess = difflib.get_close_matches(c, expected, n=1, cutoff=0.75)
        report.unknown_columns[c] = guess[0] if guess else None
    report.missing_columns = [c for c in expected if c not in raw.columns]
    if len(report.missing_columns) == len(expected):
        raise ValueError(f"{market} 시장에 해당하는 지표 열이 하나도 없습니다. 시장 선택 또는 열 이름을 확인하세요.")
    # 시장 오인 방지: 공통 열(신용융자/시총, EPS 수정률, 정책금리)만 겹치는 다른 시장 파일을 거부
    others = {m for m in ("KR", "US") if m != market}
    for other in others:
        other_cols = set(raw_columns(other))
        own_only = [c for c in raw.columns if c in expected and c not in other_cols]
        other_only = [c for c in raw.columns if c in other_cols and c not in expected]
        if len(other_only) > len(own_only):
            raise ValueError(f"{other} 시장 파일로 보입니다({other} 전용 열 {len(other_only)}개, {market} 전용 열 "
                             f"{len(own_only)}개). 시장 선택을 확인하세요.")

    # 날짜 → 월
    months = []
    blank_rows = []
    for idx, v in raw["date"].items():
        if str(v).strip() == "":
            blank_rows.append(idx)
            months.append(None)
            continue
        try:
            months.append(parse_month(v))
        except ValueError as exc:
            raise ValueError(f"{idx + 2}행: {exc}") from None
    if blank_rows:
        report.add_warning(f"날짜가 빈 행 {len(blank_rows)}개를 제외했습니다.")
    raw = raw.assign(_month=months).drop(index=blank_rows)
    if raw.empty:
        raise ValueError("유효한 날짜 행이 없습니다.")

    # 숫자 변환(행·열·원문 기록)
    present = [c for c in expected if c in raw.columns]
    num = pd.DataFrame(index=raw.index)
    for col in present:
        vals = []
        for idx, cell in raw[col].items():
            v, kind = parse_number(cell)
            if kind and kind.startswith("ERROR:"):
                report.cell_issues.append({"행": idx + 2, "열": col, "원문": str(cell), "문제": kind[6:]})
            elif kind:
                report.conversions[kind] = report.conversions.get(kind, 0) + 1
            vals.append(v)
        num[col] = vals
    num["_month"] = raw["_month"].values

    # 중복 월: 값이 일치하면 병합, 다르면 오류
    conflicts: List[str] = []
    rows = []
    max_rows = int(num.groupby("_month").size().max())
    for month, grp in num.groupby("_month", sort=True):
        if len(grp) == 1:
            rows.append(grp.iloc[0])
            continue
        merged = {}
        clash = False
        for col in present:
            vals = grp[col].dropna().to_numpy()
            if len(vals) and not np.allclose(vals, vals[0], rtol=0, atol=1e-9):
                clash = True
            merged[col] = vals[0] if len(vals) else math.nan
        merged["_month"] = month
        if clash:
            conflicts.append(str(month))
        else:
            report.merged_duplicate_months.append(str(month))
        rows.append(pd.Series(merged))
    if conflicts:
        hint = (f" 한 달에 최대 {max_rows}행 — 일별·주별 데이터로 보입니다. 월말(또는 월평균) 값으로 집계한 뒤 올리세요."
                if max_rows >= 4 else "")
        raise ValueError(f"같은 달에 서로 다른 값이 있습니다: {', '.join(conflicts[:5])}"
                         f"{' …' if len(conflicts) > 5 else ''}.{hint}")
    clean = pd.DataFrame(rows).set_index("_month").sort_index()

    full = pd.period_range(clean.index.min(), clean.index.max(), freq="M")
    report.gap_months = [str(p) for p in full.difference(clean.index)]
    clean = clean.reindex(full)
    for col in expected:
        if col not in clean.columns:
            clean[col] = np.nan
    clean = clean[expected].astype(float)

    report.first_month, report.last_month, report.n_months = str(full[0]), str(full[-1]), len(full)
    if len(full) < MIN_MONTHS:
        raise ValueError(f"최소 {MIN_MONTHS}개월이 필요합니다(현재 {len(full)}개월). 60~120개월 이상 권장.")
    if report.gap_months:
        report.add_warning(f"{len(report.gap_months)}개월이 비어 있어 결측으로 처리했습니다(연속 월로 간주하지 않음).")

    # 단위·범위 점검
    for ind in indicators(market):
        if ind.derive is not None or ind.raw_column not in present or ind.sanity is None:
            continue
        s = clean[ind.raw_column].dropna()
        if s.empty:
            continue
        lo, hi = ind.sanity
        bad = int(((s < lo) | (s > hi)).sum())
        if bad:
            report.add_warning(f"{ind.raw_column}: 허용 범위 [{lo}, {hi}] 밖 값 {bad}개 — 단위·입력 오류 확인")
        if ind.unit == "bp" and len(s) >= 12 and s.abs().median() < 5:
            report.add_warning(f"{ind.raw_column}: 중앙값 {s.abs().median():.2f} — bp가 아니라 % 단위로 입력된 것으로 보입니다(×100 필요).")
        if len(s) >= 24 and s.nunique() == 1:
            report.add_warning(f"{ind.raw_column}: 모든 값이 같습니다(상수 열). 입력 오류 가능성.")

    today = pd.Timestamp.today() if today is None else pd.Timestamp(today)
    if full[-1] > today.to_period("M"):
        report.add_warning(f"마지막 월 {full[-1]}이 오늘({today.date()})보다 미래입니다.")

    out = clean.copy()
    out.insert(0, "date", full.to_timestamp(how="end").normalize())
    out.index = full
    out.index.name = "month"
    return out, report


def template_csv(market: str) -> str:
    return ",".join(["date"] + raw_columns(market)) + "\n"
