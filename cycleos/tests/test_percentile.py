import numpy as np
import pandas as pd
import pytest
from cycleos.engine import rolling_percentile


def reference(values, window, min_periods):
    """독립 기준: pandas 평균순위(rank average)로 계산한 midrank 백분위."""
    out = []
    for t in range(len(values)):
        cur = values[t]
        w = pd.Series(values[max(0, t - window + 1): t + 1]).dropna()
        w = w[np.isfinite(w)]
        if not np.isfinite(cur) or len(w) < min_periods:
            out.append(np.nan)
            continue
        r = w.rank(method="average").iloc[-1]
        # 현재값은 창의 마지막 원소 → 평균순위 r, midrank 백분위 = (r - 0.5) / n
        out.append((r - 0.5) / len(w) * 100)
    return np.array(out)


def test_hand_computed_values():
    p, n = rolling_percentile([1, 2, 3, 4], window=4, min_periods=2)
    assert np.isnan(p[0])
    assert p[1] == pytest.approx(75.0)      # w=[1,2], cur=2 → (1+0.5)/2
    assert p[3] == pytest.approx(87.5)      # (3+0.5)/4
    p, _ = rolling_percentile([4, 3, 2, 1], 4, 2)
    assert p[3] == pytest.approx(12.5)


@pytest.mark.parametrize("seed", range(8))
def test_matches_independent_reference_with_ties_and_nans(seed):
    rng = np.random.default_rng(seed)
    x = rng.integers(0, 6, 150).astype(float)       # 동률 다수
    x[rng.random(150) < 0.15] = np.nan
    x[5] = np.inf
    got, _ = rolling_percentile(x, window=24, min_periods=6)
    exp = reference(x, 24, 6)
    np.testing.assert_allclose(got, exp, equal_nan=True, atol=1e-9)


def test_current_missing_is_missing_not_stale():
    # v0.1 회귀: [1..6, NaN] 에서 마지막 값이 100(직전 6의 순위)으로 나왔음
    p, _ = rolling_percentile([1, 2, 3, 4, 5, 6, np.nan], 10, 3)
    assert np.isnan(p[-1])


def test_inf_current_is_missing():
    p, _ = rolling_percentile([1, 2, 3, 4, np.inf], 10, 3)
    assert np.isnan(p[-1])


def test_constant_series_is_neutral():
    p, _ = rolling_percentile([5.0] * 30, 12, 6)
    assert np.nanmax(p) == pytest.approx(50.0) and np.nanmin(p) == pytest.approx(50.0)


def test_low_direction_is_exact_complement():
    rng = np.random.default_rng(1)
    x = rng.integers(0, 10, 100).astype(float)
    hi, _ = rolling_percentile(x, 30, 10)
    lo, _ = rolling_percentile(-x, 30, 10)
    m = ~np.isnan(hi)
    np.testing.assert_allclose(hi[m] + lo[m], 100.0)


def test_bounds_and_window():
    x = np.arange(200, dtype=float)
    p, n = rolling_percentile(x, 50, 10)
    assert n.max() == 50
    assert np.nanmax(p) < 100 and np.nanmin(p) > 0
    assert p[-1] == pytest.approx((49 + 0.5) / 50 * 100)


def test_no_lookahead_truncation_invariance():
    rng = np.random.default_rng(3)
    x = rng.normal(size=120)
    full, _ = rolling_percentile(x, 36, 12)
    part, _ = rolling_percentile(x[:80], 36, 12)
    np.testing.assert_allclose(full[:80], part, equal_nan=True)


@pytest.mark.parametrize("w,mp", [(1, 1), (10, 1), (10, 11)])
def test_invalid_params(w, mp):
    with pytest.raises(ValueError):
        rolling_percentile([1, 2, 3], w, mp)
