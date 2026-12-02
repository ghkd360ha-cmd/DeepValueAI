"""신용 과열 'R-zone' — 취약성 누적(책 9·12장 인과 사슬의 6단계)을 측정하는 실증 지표.

근거 논문(1차 출처에서 정의·수치 확인, 2026-12-01)
  Greenwood, Hanson, Shleifer, Sørensen (2022), "Predictable Financial Crises",
  Journal of Finance 77(2): 863–921. NBER WP 27396.
  - 기업 R-zone: 3년간 (비금융기업 부채/GDP) 변화가 상위 5분위(Q80) 이상이고 같은 기간 실질 주가 로그상승률이 상위 3분위(Q66.7) 이상.
  - 가계 R-zone: 3년간 (가계부채/GDP) 변화가 상위 5분위 이상이고 실질 주택가격 로그상승률이 상위 3분위 이상.
  - 논문 Table 1(42개국, 1950~2016 연간 패널) 임계값: 기업부채/GDP +8.99%p, 가계부채/GDP +7.60%p,
    실질 주가 +26.56%, 실질 주택가격 +12.67%(모두 3년 변화).
  - 기업 R-zone 진입 시 1년 내 위기 확률 13%(무조건부 약 4%), 3년 내 45%. 가계 R-zone 3년 내 37%.

이 프로그램의 적용 방식(해석·가정)
  - paper 방식(미국·한국, v0.5부터 한국도): 부채/GDP 3년 변화와 CPI로 실질화한 가격 3년 로그상승률에 논문 임계값을 그대로 적용.
    미국 부채 = 연준 Z.1(발표 시차 3개월), 한국 부채 = BIS 총신용/GDP(FRED 재배포, 발표 시차 6개월). 월간 근사.
  - own_history 방식(대체): 부채/GDP나 CPI가 없을 때(예: 사용자 업로드 CSV)만 '은행 총대출 3년 로그증가율'과 명목 가격,
    자기 과거 분포(확장 창)의 Q80/Q66.7을 쓴다. 논문 정의와 다르므로 확률 수치를 옮겨 쓰면 안 된다.
  - 논문 확률은 국가 패널의 평균이다. 특정 국가의 위기 확률 예측이 아니다. '위기 시점'도 알려주지 않는다(논문도 진입 후 위기가 천천히 온다고 보고).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from .engine import MarketResult

PAPER = {
    "citation": "Greenwood, Hanson, Shleifer & Sørensen (2022), Predictable Financial Crises, Journal of Finance 77(2):863-921",
    "url": "https://www.nber.org/papers/w27396",
    "bus_debt_pp": 8.99, "hh_debt_pp": 7.60, "equity_real_log_pct": 26.56, "house_real_log_pct": 12.67,
    "p_crisis_1y_uncond": 0.04, "p_crisis_1y_bus": 0.13, "p_crisis_3y_bus": 0.45, "p_crisis_3y_hh": 0.37,
}
HOUSE_KEY = {"US": "home_price_yoy_pct", "KR": "realestate_price_yoy_pct"}
CPI_LAG = {"US": 0, "KR": 1}   # 한국 CPI는 다음 달 초 공표 → 1개월 시차. 미국(Shiller CPI)은 v0.4 검증(2001-12~2007-05 재현) 그대로 유지
OWN_MIN_OBS = 60      # 자기 분포 임계값을 쓰기 위한 최소 표본(월) — 부채/GDP가 없을 때의 대체 방식


def expanding_percentile(x: pd.Series, min_obs: int = OWN_MIN_OBS) -> pd.Series:
    """t 시점까지의 값만으로 계산한 midrank 백분위(룩어헤드 없음)."""
    v = x.to_numpy(float)
    out = np.full(len(v), np.nan)
    hist: List[float] = []
    for t, cur in enumerate(v):
        if np.isfinite(cur):
            hist.append(cur)
            if len(hist) >= min_obs:
                h = np.asarray(hist)
                out[t] = 100.0 * ((h < cur).sum() + 0.5 * (h == cur).sum()) / len(h)
    return pd.Series(out, index=x.index)


def _log3y_from_yoy(yoy_pct: pd.Series) -> pd.Series:
    """전년동월비 3개(t, t−12, t−24)를 곱해 36개월 로그 변화(%)를 복원. 수준 = 연쇄 곱이므로 정확."""
    g = np.log1p(yoy_pct / 100.0)
    return (g + g.shift(12) + g.shift(24)) * 100.0


def _align_price(price: Optional[pd.DataFrame], idx: pd.PeriodIndex) -> pd.DataFrame:
    if price is None:
        return pd.DataFrame(index=idx)
    p = price.copy()
    if not isinstance(p.index, pd.PeriodIndex):
        p.index = pd.PeriodIndex(p.pop("date"), freq="M")
    return p.reindex(idx)


@dataclass
class RZoneResult:
    market: str
    method: str                    # "paper" | "own_history"
    table: pd.DataFrame            # 월별: 신용·가격 측정값, 임계/백분위, 플래그
    notes: List[str]

    def latest(self) -> Dict[str, object]:
        t = self.table
        row = t.iloc[-1]
        any_flag = t["any_rzone"]
        last36 = any_flag.iloc[-36:]
        streak_start = None
        if bool(row["any_rzone"]):
            i = len(t) - 1
            while i > 0 and bool(any_flag.iloc[i - 1]):
                i -= 1
            streak_start = str(t.index[i])
        return {
            "month": str(t.index[-1]), "method": self.method,
            "business": _b(row["bus_rzone"]), "household": _b(row["hh_rzone"]),
            "any": _b(row["any_rzone"]),
            "months_in_rzone_last36": int(last36.fillna(False).astype(bool).sum()),
            "current_streak_start": streak_start,
            "bus_credit": _n(row["bus_credit"]), "bus_price": _n(row["bus_price"]),
            "hh_credit": _n(row["hh_credit"]), "hh_price": _n(row["hh_price"]),
            "bus_credit_thr": _n(row.get("bus_credit_thr")), "bus_price_thr": _n(row.get("bus_price_thr")),
            "hh_credit_thr": _n(row.get("hh_credit_thr")), "hh_price_thr": _n(row.get("hh_price_thr")),
        }

    def threshold_text(self) -> str:
        """판정에 쓴 실제 값과 임계값(레드팀 지적: '아님'의 근거가 보이지 않음)."""
        lt = self.latest()
        unit = "%p" if self.method == "paper" else "%"
        f = lambda v, u="%": "—" if v is None else f"{v:+.1f}{u}"
        t = lambda v, u="%": "—" if v is None else f"{v:.1f}{u}"
        credit_name = "기업부채/GDP 3년 변화" if self.method == "paper" else "은행대출 3년 로그증가"
        txt = (f"기업: {credit_name} {f(lt['bus_credit'], unit)} (임계 {t(lt['bus_credit_thr'], unit)} 초과 필요) · "
               f"주가 3년 {f(lt['bus_price'])} (임계 {t(lt['bus_price_thr'])}) / "
               f"가계: 신용 {f(lt['hh_credit'], unit)} (임계 {t(lt['hh_credit_thr'], unit)}) · "
               f"주택 3년 {f(lt['hh_price'])} (임계 {t(lt['hh_price_thr'])})")
        if self.method != "paper":
            txt += " — 임계값은 한국 자기 과거 분포(신용 Q80, 가격 Q66.7). 논문 임계값(부채/GDP·실질가격 기준)과 단위가 달라 직접 비교 불가"
        return txt

    def episodes(self) -> pd.DataFrame:
        """연속된 R-zone 구간(시작·끝·개월 수·종류)."""
        rows = []
        for kind, col in (("기업", "bus_rzone"), ("가계", "hh_rzone")):
            f = self.table[col].fillna(False).astype(bool)
            start = None
            for i, (m, v) in enumerate(f.items()):
                if v and start is None:
                    start = m
                if (not v or i == len(f) - 1) and start is not None:
                    end = m if v else f.index[i - 1]
                    rows.append({"종류": kind, "시작": str(start), "끝": str(end), "개월": (end - start).n + 1})
                    start = None
        return pd.DataFrame(rows, columns=["종류", "시작", "끝", "개월"])


def _b(v) -> Optional[bool]:
    return None if v is None or (isinstance(v, float) and np.isnan(v)) or pd.isna(v) else bool(v)


def _n(v) -> Optional[float]:
    return None if v is None or pd.isna(v) else float(v)


def _flag(credit_ok: pd.Series, price_ok: pd.Series, credit: pd.Series, price: pd.Series) -> pd.Series:
    f = (credit_ok & price_ok).astype(object)
    f[credit.isna() | price.isna()] = np.nan
    return f


def compute_rzone(result: MarketResult, price: Optional[pd.DataFrame]) -> RZoneResult:
    idx = result.frame.index
    px = _align_price(price, idx)
    feats = result.features
    notes: List[str] = []
    house_key = HOUSE_KEY.get(result.market)
    has_debt = all(c in result.frame and result.frame[c].notna().any() for c in ("bus_debt_gdp_pct", "hh_debt_gdp_pct"))
    has_cpi = "cpi" in px and px["cpi"].notna().any()
    if has_debt and has_cpi:
        method = "paper"
        lcpi = np.log(px["cpi"])
        # 부채/GDP: 원천(관측월 기준) → 분기 이월 → 발표 시차(레지스트리 lag). engine.features와 같은 처리.
        bus_c = feats["bus_debt_gdp_pct"] - feats["bus_debt_gdp_pct"].shift(36)
        hh_c = feats["hh_debt_gdp_pct"] - feats["hh_debt_gdp_pct"].shift(36)
        eq = px["index_level"] if "index_level" in px else pd.Series(np.nan, index=idx)
        eq_cpi = lcpi.shift(CPI_LAG.get(result.market, 0))   # 그 달 말에 알 수 있던 CPI로 실질화
        real_eq = np.log(eq) - eq_cpi
        bus_p = (real_eq - real_eq.shift(36)) * 100.0
        if house_key and house_key in feats:
            h_lag = next((i.lag_months for i in getattr(result, "specs", []) if i.key == house_key), 0)
            house_nom = _log3y_from_yoy(feats[house_key])
            cpi_h = lcpi.shift(h_lag)                            # 주택가격과 같은 관측월의 CPI
            hh_p = house_nom - (cpi_h - cpi_h.shift(36)) * 100.0
        else:
            hh_p = pd.Series(np.nan, index=idx)
        bus_c_thr, hh_c_thr = PAPER["bus_debt_pp"], PAPER["hh_debt_pp"]
        bus_flag = _flag(bus_c > bus_c_thr, bus_p > PAPER["equity_real_log_pct"], bus_c, bus_p)
        hh_flag = _flag(hh_c > hh_c_thr, hh_p > PAPER["house_real_log_pct"], hh_c, hh_p)
        table = pd.DataFrame({"bus_credit": bus_c, "bus_price": bus_p, "hh_credit": hh_c, "hh_price": hh_p,
                              "bus_credit_thr": bus_c_thr, "bus_price_thr": PAPER["equity_real_log_pct"],
                              "hh_credit_thr": hh_c_thr, "hh_price_thr": PAPER["house_real_log_pct"],
                              "bus_rzone": bus_flag, "hh_rzone": hh_flag}, index=idx)
        src = {"US": "연준 Z.1 부채/GDP", "KR": "BIS 총신용/GDP"}.get(result.market, "부채/GDP")
        notes.append(f"{src} 3년 변화 × CPI로 실질화한 가격 3년 로그상승률에 논문 임계값을 그대로 적용(월간 근사, 발표 시차 반영).")
        if result.market == "KR":
            notes.append("한국 데이터가 2000년부터라 3년 변화는 2003년 이후만 계산됩니다(2002년 카드 대란 직전 구간은 판정 불가).")
    elif result.market == "US":
        method = "paper"
        notes.append("부채/GDP 또는 CPI가 없어 계산할 수 없습니다(us_monthly·us_price 확인).")
        table = pd.DataFrame({c: np.nan for c in ("bus_credit", "bus_price", "hh_credit", "hh_price",
                                                   "bus_credit_thr", "bus_price_thr", "hh_credit_thr", "hh_price_thr")},
                             index=idx)
        table["bus_rzone"] = np.nan
        table["hh_rzone"] = np.nan
        table = table.astype({"bus_rzone": object, "hh_rzone": object})
    else:
        method = "own_history"
        credit = _log3y_from_yoy(feats["credit_growth_yoy_pct"]) if "credit_growth_yoy_pct" in feats else pd.Series(np.nan, index=idx)
        eq = px["index_level"] if "index_level" in px else pd.Series(np.nan, index=idx)
        bus_p = (np.log(eq) - np.log(eq).shift(36)) * 100.0
        hh_p = _log3y_from_yoy(feats["realestate_price_yoy_pct"]) if "realestate_price_yoy_pct" in feats else pd.Series(np.nan, index=idx)
        c_pct, bp_pct, hp_pct = expanding_percentile(credit), expanding_percentile(bus_p), expanding_percentile(hh_p)
        bus_flag = _flag(c_pct >= 80, bp_pct >= 200 / 3, c_pct, bp_pct)
        hh_flag = _flag(c_pct >= 80, hp_pct >= 200 / 3, c_pct, hp_pct)
        # 화면·보고서에 보여 줄 '그 시점까지의' 임계값(확장 창 분위수). 백분위 판정과 같은 표본을 쓴다.
        q = lambda x, a: x.expanding(min_periods=OWN_MIN_OBS).quantile(a)
        table = pd.DataFrame({"bus_credit": credit, "bus_price": bus_p, "hh_credit": credit, "hh_price": hh_p,
                              "bus_credit_thr": q(credit, 0.8), "bus_price_thr": q(bus_p, 2 / 3),
                              "hh_credit_thr": q(credit, 0.8), "hh_price_thr": q(hh_p, 2 / 3),
                              "bus_credit_pct": c_pct, "bus_price_pct": bp_pct, "hh_credit_pct": c_pct, "hh_price_pct": hp_pct,
                              "bus_rzone": bus_flag, "hh_rzone": hh_flag}, index=idx)
        notes += ["한국: 부채/GDP 대신 은행 총대출 3년 로그증가율(명목), 가격도 명목. 임계값은 자기 과거 분포(확장 창)의 Q80·Q66.7.",
                  "기업·가계 구분 없이 같은 총대출을 쓰므로 두 R-zone의 신용 측정이 같습니다(가계부채/GDP 확보 시 교체 권장).",
                  "논문의 위기 확률(13%·45% 등)은 이 한국 변형 지표에 옮겨 쓸 수 없습니다."]
    a, b = table["bus_rzone"], table["hh_rzone"]
    any_ = (a.fillna(False).astype(bool) | b.fillna(False).astype(bool)).astype(object)
    any_[a.isna() & b.isna()] = np.nan
    table["any_rzone"] = any_
    return RZoneResult(result.market, method, table, notes)


def rzone_outcomes(rz: RZoneResult, price: pd.DataFrame, horizons=(12, 36)) -> pd.DataFrame:
    """R-zone 여부별 이후 주가 수익(배당 제외, 명목). 표본이 작아 '사례 정리'일 뿐 통계적 검정이 아니다."""
    px = _align_price(price, rz.table.index)["index_level"].astype(float)
    rows = []
    for h in horizons:
        fwd = px.shift(-h) / px - 1
        dd = pd.Series(np.nan, index=px.index)
        v = px.to_numpy()
        for t in range(len(v) - h):
            path = v[t:t + h + 1]
            dd.iloc[t] = np.min(path / np.maximum.accumulate(path)) - 1
        for state, mask in (("R-zone", rz.table["any_rzone"] == True),   # noqa: E712
                            ("비R-zone", rz.table["any_rzone"] == False)):  # noqa: E712
            f = fwd[mask].dropna()
            d = dd[mask].dropna()
            rows.append({"구분": state, "기간(개월)": h, "표본(월)": len(f),
                         "평균 수익(%)": round(f.mean() * 100, 1) if len(f) else None,
                         "평균 최대낙폭(%)": round(d.mean() * 100, 1) if len(d) else None})
    return pd.DataFrame(rows)
