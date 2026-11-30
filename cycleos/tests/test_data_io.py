import io
import numpy as np
import pandas as pd
import pytest
from cycleos.data_io import load_frame, parse_month, parse_number, template_csv
from conftest import ROOT, TODAY, kr_frame


def to_csv_bytes(df, enc="utf-8"):
    return df.to_csv(index=False).encode(enc)


@pytest.mark.parametrize("s,exp", [("2024-01-31", "2024-01"), ("2024-01", "2024-01"), ("2024.3", "2024-03"),
                                   ("2024/03/05", "2024-03"), ("202403", "2024-03"), ("20240331", "2024-03"),
                                   ("2024.03.", "2024-03"), ("2024-01-31 00:00:00", "2024-01"),
                                   ("2024-01-31T00:00", "2024-01"), ("2024년 1월", "2024-01"), ("2024년 03월 31일", "2024-03")])
def test_parse_month_ok(s, exp):
    assert str(parse_month(s)) == exp


@pytest.mark.parametrize("s", ["01/02/2024", "Jan 2024", "2024-13", "2024-02-30", "abc", "2024년 2월 30일", "2024-01-31 25"])
def test_parse_month_rejects_ambiguous_or_invalid(s):
    with pytest.raises(ValueError):
        parse_month(s)


@pytest.mark.parametrize("raw,val,kind", [("1,234", 1234.0, "천 단위 쉼표 제거"), ("3.2%", 3.2, "퍼센트 기호 제거"),
                                          ("(1.5)", -1.5, "회계식 음수 괄호"), ("−2.5", -2.5, None),
                                          ("", np.nan, None), ("N/A", np.nan, None), (" 7 ", 7.0, None)])
def test_parse_number(raw, val, kind):
    v, k = parse_number(raw)
    assert (np.isnan(v) and np.isnan(val)) or v == pytest.approx(val)
    assert k == kind


@pytest.mark.parametrize("raw", ["3,5", "abc", "inf", "1e999"])
def test_parse_number_errors(raw):
    v, k = parse_number(raw)
    assert np.isnan(v) and k.startswith("ERROR:")


def test_cell_issues_are_reported_not_silent(kr_df):
    df = kr_df.astype(str)
    df.loc[3, "kospi_per"] = "12,3"     # 모호
    df.loc[4, "kospi_per"] = "1,234"    # 천 단위 → 변환
    df.loc[5, "erp_pct"] = "3.2%"
    frame, rep = load_frame(to_csv_bytes(df), "KR", today=TODAY)
    assert rep.n_cell_issues == 1 and rep.cell_issues[0]["행"] == 5 and rep.cell_issues[0]["열"] == "kospi_per"
    assert rep.conversions["천 단위 쉼표 제거"] == 1 and rep.conversions["퍼센트 기호 제거"] == 1
    assert frame["kospi_per"].iloc[4] == 1234.0 and np.isnan(frame["kospi_per"].iloc[3])


def test_cp949_korean_excel_csv(kr_df):
    df = kr_df.rename(columns={"date": "기준월"})
    frame, rep = load_frame(to_csv_bytes(df, "cp949"), "KR", today=TODAY)
    assert rep.encoding == "cp949" and len(frame) == 72


def test_same_month_different_day_identical_values_merged(kr_df):
    dup = kr_df.iloc[[10]].copy()
    dup["date"] = "2018-11-03"   # kr_df[10] = 2018-11
    frame, rep = load_frame(pd.concat([kr_df, dup]), "KR", today=TODAY)
    assert len(frame) == 72 and rep.merged_duplicate_months == ["2018-11"]


def test_same_month_conflicting_values_rejected(kr_df):
    dup = kr_df.iloc[[10]].copy()
    dup["kospi_per"] += 1
    with pytest.raises(ValueError, match="같은 달"):
        load_frame(pd.concat([kr_df, dup]), "KR", today=TODAY)


def test_daily_data_rejected():
    df = kr_frame(n=90)
    df["date"] = [str(d.date()) for d in pd.date_range("2024-01-01", periods=90, freq="D")]
    with pytest.raises(ValueError, match="일별"):
        load_frame(df, "KR", today=TODAY)


def test_gaps_are_reindexed_not_collapsed(kr_df):
    df = kr_df.drop(index=range(20, 26))
    frame, rep = load_frame(df, "KR", today=TODAY)
    assert len(frame) == 72 and len(rep.gap_months) == 6
    assert frame.iloc[20:26].drop(columns="date").isna().all().all()
    assert isinstance(frame.index, pd.PeriodIndex) and frame.index.is_monotonic_increasing


def test_unsorted_input_sorted(kr_df):
    frame, _ = load_frame(kr_df.iloc[::-1], "KR", today=TODAY)
    assert frame.index.is_monotonic_increasing


def test_minimum_months():
    with pytest.raises(ValueError, match="최소"):
        load_frame(kr_frame(n=23), "KR", today=TODAY)


def test_wrong_market_and_typo_hints(kr_df):
    with pytest.raises(ValueError, match="KR 시장 파일로 보입니다"):
        load_frame(kr_df, "US", today=TODAY)           # 공통 열만 겹치는 경우(v0.2 개발 중 발견)
    with pytest.raises(ValueError, match="하나도 없습니다"):
        load_frame(kr_df[["date", "kospi_per"]].rename(columns={"kospi_per": "zzz"}), "KR", today=TODAY)
    df = kr_df.rename(columns={"kospi_pbr": "kospi_pbrr"})
    _, rep = load_frame(df, "KR", today=TODAY)
    assert rep.unknown_columns["kospi_pbrr"] == "kospi_pbr" and "kospi_pbr" in rep.missing_columns


def test_unit_and_range_warnings(kr_df):
    df = kr_df.copy()
    df["aa_spread_bp"] = df["aa_spread_bp"] / 100   # % 로 잘못 입력
    df.loc[0, "kospi_per"] = -5
    _, rep = load_frame(df, "KR", today=TODAY)
    assert any("% 단위" in w for w in rep.warnings)
    assert any("kospi_per" in w and "범위" in w for w in rep.warnings)


def test_future_date_warning(kr_df):
    _, rep = load_frame(kr_df, "KR", today=pd.Timestamp("2019-01-01"))
    assert any("미래" in w for w in rep.warnings)


def test_missing_date_column_and_duplicate_columns(kr_df):
    with pytest.raises(ValueError, match="날짜"):
        load_frame(kr_df.drop(columns="date"), "KR")
    raw = "date,kospi_per,kospi_per\n" + "\n".join(f"2020-{i:02d},1,2" for i in range(1, 13))
    with pytest.raises(ValueError):
        load_frame(raw.encode(), "KR")


def test_legacy_v01_csv_loads():
    frame, rep = load_frame(ROOT / "tests" / "fixtures" / "legacy_v01_demo.csv", "KR", today=TODAY)
    assert len(frame) == 96 and "lending_attitude_idx" in rep.missing_columns


def test_template_header_roundtrip():
    for m in ("KR", "US"):
        cols = template_csv(m).strip().split(",")
        assert cols[0] == "date" and len(cols) == len(set(cols))


def test_dataframe_with_custom_index_reports_csv_row(kr_df):
    df = kr_df.astype(str)
    df.index = df.index + 1000
    df.iloc[3, df.columns.get_loc("kospi_per")] = "abc"
    _, rep = load_frame(df, "KR", today=TODAY)
    assert rep.cell_issues[0]["행"] == 5
