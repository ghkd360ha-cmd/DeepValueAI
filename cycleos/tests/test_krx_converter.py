import sys
import pandas as pd
import pytest
from conftest import ROOT
sys.path.insert(0, str(ROOT / "tools"))
import krx_to_manual as k


def write(tmp_path, text, enc="cp949"):
    f = tmp_path / "krx.csv"
    f.write_bytes(text.encode(enc))
    return f


def test_daily_cp949_takes_month_last(tmp_path):
    f = write(tmp_path, "일자,종가,PER,PBR,배당수익률\n2024/01/30,2500,12,0.90,2.0\n2024/01/31,2510,12,0.91,2.0\n2024/02/29,2600,13,0.95,1.9\n")
    s = k.krx_pbr_monthly(k.read_any(f))
    assert s.to_dict() == {pd.Period("2024-01", "M"): 0.91, pd.Period("2024-02", "M"): 0.95}


def test_merge_preserves_pf_and_fills_gaps(tmp_path):
    m = tmp_path / "manual_kr.csv"
    m.write_text("date,kospi_pbr,pf_arrears_pct\n2023-12,,3.5\n", encoding="utf-8")
    pbr = pd.Series([0.9, 1.0], index=pd.PeriodIndex(["2024-01", "2024-03"], freq="M"))
    out = k.merge(pbr, m)
    assert list(out["date"]) == ["2023-12", "2024-01", "2024-02", "2024-03"]
    assert out["pf_arrears_pct"].iloc[0] == "3.5" and pd.isna(out["kospi_pbr"].iloc[2])


@pytest.mark.parametrize("text", ["일자,PER\n2024/01/31,12\n", "일자,PBR\nabc,1\n", "일자,PBR\n2024/01/31,25\n"])
def test_rejects_bad_files(tmp_path, text):
    with pytest.raises(ValueError):
        k.krx_pbr_monthly(k.read_any(write(tmp_path, text)))


def test_cross_section_file_needs_date(tmp_path):
    f = write(tmp_path, "지수명,종가,PER,PBR\n코스피,5221.17,8.64,1.29\n코스피 200,810,8.07,1.44\n")
    with pytest.raises(ValueError, match="--date"):
        k.krx_pbr_monthly(k.read_any(f))
    s = k.krx_pbr_monthly(k.read_any(f), "2026-11-30")
    assert s.to_dict() == {pd.Period("2026-11", "M"): 1.29}


def _w(tmp_path, name, text):
    f = tmp_path / name
    f.write_bytes(text.encode("cp949"))
    return f


def test_combine_two_year_chunks_with_overlap(tmp_path):
    a = _w(tmp_path, "a.csv", "일자,PBR\n2024/01/31,0.90\n2024/02/29,0.95\n2024/03/29,1.00\n")
    b = _w(tmp_path, "b.csv", "일자,PBR\n2024/03/29,1.00\n2024/04/30,1.05\n")   # 경계 하루 겹침(값 동일)
    m, rep = k.combine_files([b, a])
    assert list(m.index.astype(str)) == ["2024-01", "2024-02", "2024-03", "2024-04"]
    assert any("겹친 날짜 1일" in r for r in rep)


def test_combine_conflict_and_gap_detected(tmp_path):
    a = _w(tmp_path, "a.csv", "일자,PBR\n2024/01/31,0.90\n")
    c = _w(tmp_path, "c.csv", "일자,PBR\n2024/01/31,0.99\n")
    with pytest.raises(ValueError, match="충돌"):
        k.combine_files([a, c])
    g = _w(tmp_path, "g.csv", "일자,PBR\n2024/05/31,1.1\n")
    with pytest.raises(ValueError, match="빠진 달 3개"):
        k.combine_files([a, g])
    m, rep = k.combine_files([a, g], allow_gaps=True)
    assert len(m) == 2 and any("경고" in r for r in rep)


def test_merge_keeps_old_pbr_outside_new_range(tmp_path):
    mpath = tmp_path / "manual_kr.csv"
    mpath.write_text("date,kospi_pbr,pf_arrears_pct\n2026-11,1.29,\n", encoding="utf-8")
    pbr = pd.Series([0.9], index=pd.PeriodIndex(["2024-01"], freq="M"))
    out = k.merge(pbr, mpath).set_index("date")
    assert float(out.loc["2026-11", "kospi_pbr"]) == 1.29 and float(out.loc["2024-01", "kospi_pbr"]) == 0.9


def test_excel_merged_file_header_rows_and_serial_dates(tmp_path):
    f = _w(tmp_path, "merged.csv", "일자,종가,PER,PBR,배당수익률\n2024/01/31,2500,12,0.90,2.0\n일자,종가,PER,PBR,배당수익률\n,,,,\n45351,2600,13,0.95,1.9\n")
    m, _ = k.combine_files([f])
    assert m.to_dict() == {pd.Period("2024-01", "M"): 0.90, pd.Period("2024-02", "M"): 0.95}   # 45351 = 2024-02-29


def test_unconfirmed_zero_row_is_dropped(tmp_path):
    f = _w(tmp_path, "z.csv", "일자,종가,PER,PBR\n2020-11-30,2591,20,1.1\n2020-12-30,2873,24,1.2\n2020-12-31,0,0,0\n")
    m, _ = k.combine_files([f])
    assert m.to_dict() == {pd.Period("2020-11", "M"): 1.1, pd.Period("2020-12", "M"): 1.2}


def test_current_month_is_excluded(tmp_path):
    today = pd.Timestamp.today()
    prev = (today.to_period("M") - 1).to_timestamp(how="end").normalize()
    f = _w(tmp_path, "c.csv", f"일자,PBR\n{prev.date()},1.1\n{today.date()},1.2\n")
    m, rep = k.combine_files([f])
    assert list(m.index) == [prev.to_period("M")] and any("진행 중" in r for r in rep)
