import numpy as np
import pandas as pd
import pytest
from cycleos import fred
from cycleos.data_io import load_frame
from cycleos.engine import assess_quality, score_market
from cycleos.report import DISCLAIMER, build_report
from conftest import ROOT, TODAY
import cli


def fake_csv(dates, values, col="X"):
    return "observation_date," + col + "\n" + "\n".join(f"{d},{v}" for d, v in zip(dates, values)) + "\n"


def test_parse_fred_missing_dot():
    s = fred.parse_fred_csv(fake_csv(["2024-01-01", "2024-02-01", "2024-03-01"], ["1.5", ".", "2.0"]))
    assert list(s.values) == [1.5, 2.0]


def test_quarterly_anchor_end_and_yoy():
    q = fred.to_monthly(pd.Series([1.0, 2.0], index=pd.to_datetime(["2024-01-01", "2024-04-01"])), "none", "last", "end")
    assert [str(p) for p in q.index] == ["2024-03", "2024-06"]
    idx = pd.date_range("2023-01-01", periods=13, freq="MS")
    y = fred.to_monthly(pd.Series(np.r_[np.full(12, 100.0), 110.0], index=idx), "yoy", "last", None)
    assert y.iloc[-1] == pytest.approx(10.0) and len(y) == 1


def test_dma200_daily_to_monthly():
    idx = pd.bdate_range("2023-01-02", periods=260)
    m = fred.to_monthly(pd.Series(np.full(260, 50.0), index=idx), "dma200", "last", None)
    assert (m == 0).all() and len(m) >= 2


def test_build_us_frame_with_fake_fetch_and_combine():
    months = pd.date_range("2020-01-01", periods=40, freq="MS")
    def fetch(url):
        sid = url.split("id=")[1]
        if sid == "SP500":
            d = pd.bdate_range("2019-01-01", "2023-04-30")
            return fake_csv([x.date() for x in d], np.linspace(3000, 4000, len(d)))
        if sid in ("DRBLACBS", "DRTSCILM"):
            q = pd.date_range("2020-01-01", periods=13, freq="QS")
            return fake_csv([x.date() for x in q], np.linspace(1, 2, 13))
        return fake_csv([x.date() for x in months], np.linspace(1, 3, 40))
    df, prov = fred.build_us_frame(fetch)
    assert prov["baa_spread_bp"] == "FRED BAA10Y"
    frame, rep = load_frame(df, "US", today=TODAY)
    assert frame["baa_spread_bp"].dropna().iloc[0] == pytest.approx(100.0)       # 1% → 100bp
    user = frame.copy()
    user["baa_spread_bp"] = 999.0
    comb = fred.combine(user, frame)
    assert (comb["baa_spread_bp"].dropna() == 999.0).all()        # 사용자 값 우선
    assert comb["nfci"].notna().sum() == frame["nfci"].notna().sum()


def test_fred_unavailable_raises():
    def boom(url):
        raise fred.FredUnavailable("blocked")
    with pytest.raises(fred.FredUnavailable):
        fred.build_us_frame(boom)


def test_report_contents():
    frame, rep = load_frame(ROOT / "data" / "demo_us_SYNTHETIC.csv", "US", today=TODAY)
    res = score_market(frame, "US")
    md = build_report(res, assess_quality(res, rep, today=TODAY), rep, synthetic=True)
    for s in ["합성(가상)", "## 1. 결론", "## 4. 반대 증거", "## 5. 무효화 조건", DISCLAIMER, "원문 인용이 아닙니다"]:
        assert s in md


def test_cli(tmp_path, capsys):
    out, sc = tmp_path / "r.md", tmp_path / "s.csv"
    rc = cli.main(["--market", "KR", "--csv", str(ROOT / "data" / "demo_kr_SYNTHETIC.csv"), "--out", str(out), "--scores", str(sc)])
    assert rc == 0 and "합성(가상)" in out.read_text(encoding="utf-8") and sc.stat().st_size > 1000
    assert cli.main(["--market", "US", "--csv", str(ROOT / "data" / "demo_kr_SYNTHETIC.csv")]) == 2
    assert cli.main(["--market", "KR", "--csv", str(tmp_path / "nope.csv")]) == 2


def test_combine_does_not_extend_asof_beyond_primary():
    idx_a = pd.period_range("2020-01", "2022-10", freq="M")
    idx_b = pd.period_range("2015-01", "2022-11", freq="M")
    a = pd.DataFrame({"date": idx_a.to_timestamp(how="end"), "x": 1.0}, index=idx_a)
    b = pd.DataFrame({"date": idx_b.to_timestamp(how="end"), "x": 2.0, "y": 3.0}, index=idx_b)
    out = fred.combine(a, b)
    assert str(out.index[-1]) == "2022-10" and str(out.index[0]) == "2015-01"
    assert (out.loc[pd.Period("2020-01", "M"):, "x"] == 1.0).all()
