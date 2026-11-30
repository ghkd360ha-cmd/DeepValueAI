"""합성(가상) 데모 데이터 생성기. 실제 KOSPI·S&P 500·금리·신용 수치가 아니다.

잠재 '과열' 요인과 '스트레스' 사건(가상)을 만들고 각 지표를 그 함수 + 잡음으로 생성한다.
발표 시차가 있는 지표는 마지막 몇 개월을 비워 '아직 미공개' 상태를 재현한다.
"""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
months = pd.period_range("2006-01", "2026-09", freq="M")
n = len(months)
t = np.arange(n)


def factors(seed, shocks):
    rng = np.random.default_rng(seed)
    heat = 0.9 * np.sin(2 * np.pi * t / 84 + 0.6) + 0.35 * np.sin(2 * np.pi * t / 29) + rng.normal(0, 0.12, n)
    stress = np.zeros(n)
    for start, peak, dur in shocks:
        i = months.get_loc(pd.Period(start, "M"))
        for k in range(dur):
            if i + k < n:
                stress[i + k] += peak * np.exp(-k / (dur / 3))
    heat = heat - 0.8 * np.convolve(stress, np.ones(6) / 6, mode="same")
    return rng, heat, stress


def blank_tail(df, col, k):
    if k:
        df.loc[df.index[-k:], col] = np.nan


def kr():
    rng, h, s = factors(11, [("2008-09", 2.6, 14), ("2011-08", 0.9, 6), ("2020-03", 1.6, 6), ("2022-10", 1.4, 10)])
    df = pd.DataFrame({"date": [str(m.to_timestamp(how="end").date()) for m in months]})
    e = lambda sd: rng.normal(0, sd, n)
    df["kospi_per"] = 11 + 2.2 * h + e(0.5)
    df["kospi_pbr"] = 1.0 + 0.18 * h + e(0.03)
    df["erp_pct"] = 5.5 - 1.0 * h + 0.8 * s + e(0.25)
    spread = 55 - 12 * h + 90 * s + e(5)
    df["aa_spread_bp"] = spread
    df["credit_growth_yoy_pct"] = 7 + 2.0 * h - 2.5 * s + e(0.5)
    df["lending_attitude_idx"] = np.where(months.month % 3 == 0, 5 + 12 * h - 25 * s + e(4), np.nan)
    df["margin_debt_mcap_pct"] = 0.9 + 0.25 * h + e(0.05)
    df["adv_decl_ratio"] = np.clip(1.0 + 0.35 * h - 0.4 * s + e(0.25), 0.2, None)
    df["turnover_vs_12m_pct"] = 100 + 22 * h + 15 * s + e(10)
    df["kospi_vs_200dma_pct"] = 4 + 7 * h - 9 * s + e(3)
    df["realestate_price_yoy_pct"] = 3 + 2.5 * np.sin(2 * np.pi * t / 120) + 1.0 * h + e(0.6)
    df["pf_arrears_pct"] = np.where(months.month % 3 == 0, np.clip(2.0 + 2.5 * s - 0.4 * h + e(0.3), 0.1, None), np.nan)
    df["corp_loan_delinq_pct"] = np.clip(0.5 + 0.5 * s - 0.05 * h + e(0.04), 0.05, None)
    df["export_growth_yoy_pct"] = 6 + 7 * np.gradient(h) * 10 - 14 * s + e(4)
    df["eps_revision_3m_pct"] = 1 + 4 * np.gradient(h) * 10 - 6 * s + e(2)
    df["policy_rate_pct"] = np.round(np.clip(2.5 + 0.9 * np.convolve(h, np.ones(9) / 9, mode="same") - 1.2 * s, 0.5, None) * 4) / 4
    blank_tail(df, "credit_growth_yoy_pct", 2)
    blank_tail(df, "realestate_price_yoy_pct", 1)
    blank_tail(df, "corp_loan_delinq_pct", 2)
    blank_tail(df, "export_growth_yoy_pct", 0)
    return df


def us():
    rng, h, s = factors(23, [("2008-09", 2.8, 16), ("2011-08", 0.7, 5), ("2015-12", 0.6, 6), ("2020-03", 1.8, 5), ("2023-03", 0.6, 4)])
    df = pd.DataFrame({"date": [str(m.to_timestamp(how="end").date()) for m in months]})
    e = lambda sd: rng.normal(0, sd, n)
    df["cape"] = 26 + 5 * h + 0.03 * t + e(1.0)
    df["fwd_pe"] = 16.5 + 2.2 * h + e(0.6)
    df["yield_gap_pct"] = 3.0 - 1.1 * h + 0.6 * s + e(0.25)
    df["baa_spread_bp"] = 230 - 30 * h + 160 * s + e(10)
    df["sloos_net_tightening_pct"] = np.where(months.month % 3 == 1, np.clip(-5 - 12 * h + 55 * s + e(5), -100, 100), np.nan)
    df["margin_debt_mcap_pct"] = 1.8 + 0.35 * h + e(0.06)
    df["aaii_bull_bear_pct"] = 6 + 12 * h - 15 * s + e(8)
    df["spx_vs_200dma_pct"] = 5 + 6 * h - 12 * s + e(2.5)
    df["home_price_yoy_pct"] = 4 + 4 * np.sin(2 * np.pi * t / 150 + 1) + 1.2 * h - 3 * s + e(0.7)
    df["bus_loan_delinq_pct"] = np.where(months.month % 3 == 0, np.clip(1.2 + 1.6 * s - 0.1 * h + e(0.08), 0.3, None), np.nan)
    df["nfci"] = -0.45 - 0.15 * h + 1.6 * s + e(0.06)
    df["indpro_yoy_pct"] = 1.8 + 3 * np.gradient(h) * 10 - 9 * s + e(1.0)
    df["unrate_pct"] = np.clip(4.8 - 1.0 * h + 3.5 * np.convolve(s, np.ones(12) / 12, mode="full")[:n] + e(0.15), 3.2, None)
    df["eps_revision_3m_pct"] = 1 + 3 * np.gradient(h) * 10 - 7 * s + e(1.6)
    df["policy_rate_pct"] = np.round(np.clip(2.0 + 1.4 * np.convolve(h, np.ones(9) / 9, mode="same") - 2 * s, 0.1, None) * 4) / 4
    blank_tail(df, "home_price_yoy_pct", 2)
    blank_tail(df, "margin_debt_mcap_pct", 1)
    blank_tail(df, "indpro_yoy_pct", 1)
    blank_tail(df, "unrate_pct", 1)
    return df


if __name__ == "__main__":
    for name, f in (("demo_kr_SYNTHETIC.csv", kr), ("demo_us_SYNTHETIC.csv", us)):
        d = f()
        num = d.columns.drop("date")
        d[num] = d[num].round(4)
        d.to_csv(ROOT / "data" / name, index=False)
        print(name, d.shape)
