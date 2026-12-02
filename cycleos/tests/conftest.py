from pathlib import Path
import numpy as np
import pandas as pd
import pytest
import hashlib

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


@pytest.fixture(scope="session", autouse=True)
def _real_data_untouched():
    """테스트가 실제 데이터(data/real, data/snapshots)를 바꾸면 실패(v0.5: 월간 갱신 테스트가 krx_daily.csv를 오염시킨 사례)."""
    targets = sorted(p for d in (ROOT / "data" / "real", ROOT / "data" / "snapshots") if d.exists()
                     for p in d.rglob("*") if p.is_file())
    before = {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in targets}
    yield
    changed = [str(p.relative_to(ROOT)) for p, h in before.items() if p.exists() and hashlib.sha256(p.read_bytes()).hexdigest() != h]
    created = [str(p.relative_to(ROOT)) for d in (ROOT / "data" / "real", ROOT / "data" / "snapshots") if d.exists()
               for p in d.rglob("*") if p.is_file() and p not in before]
    assert not changed and not created, f"테스트가 실제 데이터를 바꿨습니다: 변경 {changed}, 생성 {created}"
