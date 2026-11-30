from pathlib import Path
import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
TODAY = pd.Timestamp("2026-11-30")


def kr_frame(n=72, seed=7, start="2018-01"):
    rng = np.random.default_rng(seed)
    months = pd.period_range(start, periods=n, freq="M")
    return pd.DataFrame({
        "date": [str(m) for m in months],
        "kospi_per": 9 + np.linspace(0, 5, n) + rng.normal(0, .4, n),
        "kospi_pbr": .7 + np.linspace(0, .5, n) + rng.normal(0, .04, n),
        "erp_pct": 6 - np.linspace(0, 2, n) + rng.normal(0, .2, n),
        "aa_spread_bp": 120 - np.linspace(0, 50, n) + rng.normal(0, 5, n),
        "credit_growth_yoy_pct": 3 + np.linspace(0, 5, n) + rng.normal(0, .5, n),
        "margin_debt_mcap_pct": 1 + np.linspace(0, 2, n) + rng.normal(0, .1, n),
        "kospi_vs_200dma_pct": rng.normal(3, 8, n),
        "adv_decl_ratio": rng.uniform(.5, 2.0, n),
        "realestate_price_yoy_pct": rng.normal(2, 2, n),
        "pf_arrears_pct": rng.uniform(.5, 3.0, n),
        "export_growth_yoy_pct": rng.normal(4, 8, n),
        "eps_revision_3m_pct": rng.normal(0, 5, n),
    })


@pytest.fixture
def kr_df():
    return kr_frame()
