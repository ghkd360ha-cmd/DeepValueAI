"""무작위 입력(속성 기반) 테스트 — 결측·무한대·동률·쓰레기 문자열·빠진 열을 섞어도 불변 성질이 지켜지는지.

외부 라이브러리(hypothesis) 없이 numpy 난수로 시드를 바꿔 가며 반복한다(재현 가능).
"""
import io
import string

import numpy as np
import pandas as pd
import pytest

from cycleos import earnings as E
from cycleos import summary as S
from cycleos.data_io import load_frame
from cycleos.engine import assess_quality, rolling_percentile, score_market
from cycleos.fragility import compute_rzone
from cycleos.registry import raw_columns

SEEDS = range(25)


def _noisy_series(rng, n):
    x = rng.normal(0, 1, n)
    kind = rng.integers(0, 4)
    if kind == 1:
        x = np.round(x, 1)                      # 동률 많음
    elif kind == 2:
        x[:] = 3.0                              # 상수
    mask = rng.random(n) < rng.uniform(0, 0.4)
    x[mask] = np.nan
    if rng.random() < 0.3:
        x[rng.integers(0, n)] = np.inf
    return x


@pytest.mark.parametrize("seed", SEEDS)
def test_percentile_invariants(seed):
    rng = np.random.default_rng(seed)
    n = int(rng.integers(5, 200))
    x = _noisy_series(rng, n)
    w = int(rng.integers(2, 60))
    mp = int(rng.integers(2, w + 1))
    p, nobs = rolling_percentile(x, w, mp)
    fin = np.isfinite(x)
    assert np.all(np.isnan(p[~fin]))                                   # 현재 값이 없으면 점수도 없음
    ok = ~np.isnan(p)
    assert np.all((p[ok] > 0) & (p[ok] < 100))                         # 0·100에 닿지 않음(midrank)
    q, _ = rolling_percentile(-x, w, mp)
    np.testing.assert_allclose(p[ok] + q[ok], 100.0)                   # 방향 대칭
    k = int(rng.integers(1, n + 1))
    p2, _ = rolling_percentile(x[:k], w, mp)
    np.testing.assert_allclose(p[:k], p2, equal_nan=True)              # 룩어헤드 없음
    assert np.all(nobs <= w)


def _random_frame(rng, market, n):
    months = pd.period_range("2008-01", periods=n, freq="M")
    cols = raw_columns(market)
    keep = [c for c in cols if rng.random() < 0.75] or cols[:3]
    data = {"date": [str(m) for m in months]}
    for c in keep:
        base = rng.normal(0, 1, n).cumsum() + rng.uniform(1, 20)
        base[rng.random(n) < rng.uniform(0, 0.3)] = np.nan
        if c.endswith(("_pct", "_bp")) and rng.random() < 0.5:
            base = base * 3
        data[c] = base
    if market == "KR" and "kospi_per" in data:
        data["kospi_per"] = np.abs(data["kospi_per"]) + 1
    return pd.DataFrame(data)


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("market", ["KR", "US"])
def test_scoring_pipeline_never_breaks_bounds(seed, market):
    rng = np.random.default_rng(1000 + seed)
    df = _random_frame(rng, market, int(rng.integers(30, 120)))
    try:
        frame, rep = load_frame(df, market)
    except ValueError:
        return                                                            # 거부는 정상 동작(명시적 오류)
    res = score_market(frame, market, window=int(rng.integers(24, 90)), min_periods=int(rng.integers(12, 24)))
    for c in ("market_heat", "credit_stress", "momentum"):
        s = res.scores[c].dropna()
        assert s.between(0, 100).all()
    cov = res.scores["heat_coverage_pct"]
    assert res.scores["market_heat"][cov < 60 - 1e-9].isna().all()      # 커버리지 미달이면 과열 미산출
    q = assess_quality(res, rep)
    assert q.grade in "ABCD"
    s = S.build(res, q, None, None)                                      # 요약은 데이터가 비어도 멈추지 않아야
    assert s.stance in ("관망·방어", "분할·소액(선별)", "적극 검토(분할)")
    S.to_markdown(s)


@pytest.mark.parametrize("seed", SEEDS)
def test_csv_garbage_cells_are_reported_not_crashing(seed):
    rng = np.random.default_rng(2000 + seed)
    df = _random_frame(rng, "KR", 40).astype(object)
    junk = ["", "N/A", "-", "1,234", "3.2%", "abc", "∞", "  ", "1e309", "(5)"]
    for _ in range(int(rng.integers(1, 30))):
        r, c = int(rng.integers(0, len(df))), int(rng.integers(1, df.shape[1]))
        df.iat[r, c] = junk[int(rng.integers(0, len(junk)))]
    buf = io.BytesIO(df.to_csv(index=False).encode(rng.choice(["utf-8", "cp949"])))
    try:
        frame, rep = load_frame(buf.getvalue(), "KR")
    except ValueError:
        return
    assert isinstance(rep.n_cell_issues, int)
    num = frame.drop(columns="date")
    assert np.isfinite(num.to_numpy(float)[~np.isnan(num.to_numpy(float))]).all()   # 무한대가 남지 않음


@pytest.mark.parametrize("seed", range(10))
def test_cape_bruteforce_random(seed):
    rng = np.random.default_rng(3000 + seed)
    n = int(rng.integers(125, 200))
    idx = pd.period_range("2001-01", periods=n, freq="M")
    price = pd.Series(np.exp(np.cumsum(rng.normal(0, 0.05, n))) * 1000, index=idx)
    pe = pd.Series(rng.uniform(3, 40, n), index=idx)
    pe[rng.random(n) < 0.05] = -1                                         # 적자(음수 PER)는 무시
    cpi = pd.Series(np.cumprod(1 + rng.normal(0.002, 0.003, n)) * 100, index=idx)
    c = E.cape(price, pe, cpi)
    t = int(rng.integers(121, n))
    e_real = (price / pe.where(pe > 0)) / cpi.shift(1)
    win = e_real.iloc[t - 119:t + 1]
    exp = np.nan if win.isna().any() else (price.iloc[t] / cpi.iloc[t - 1]) / win.mean()
    if np.isnan(exp):
        assert np.isnan(c.iloc[t])
    else:
        assert c.iloc[t] == pytest.approx(exp)


@pytest.mark.parametrize("seed", range(8))
def test_rzone_on_random_paper_inputs(seed):
    from types import SimpleNamespace
    rng = np.random.default_rng(4000 + seed)
    n = 80
    idx = pd.period_range("2010-01", periods=n, freq="M")
    feats = pd.DataFrame({"bus_debt_gdp_pct": 80 + rng.normal(0, 1, n).cumsum(),
                          "hh_debt_gdp_pct": 60 + rng.normal(0, 1, n).cumsum(),
                          "home_price_yoy_pct": rng.normal(3, 5, n)}, index=idx)
    price = pd.DataFrame({"date": idx.astype(str), "index_level": np.exp(np.cumsum(rng.normal(0.01, 0.05, n))) * 100,
                          "cpi": np.linspace(100, 110, n)})
    rz = compute_rzone(SimpleNamespace(market="US", frame=feats, features=feats), price)
    t = rz.table
    b = (t["bus_credit"] > 8.99) & (t["bus_price"] > 26.56)
    known = t["bus_credit"].notna() & t["bus_price"].notna()
    assert (t.loc[known, "bus_rzone"].astype(bool) == b[known]).all()   # 정의 그대로
    assert t.loc[~known, "bus_rzone"].isna().all()
