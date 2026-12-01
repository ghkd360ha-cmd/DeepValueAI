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
