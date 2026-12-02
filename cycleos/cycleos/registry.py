"""지표 레지스트리: 한국(KR)·미국(US) 지표 정의, 방향, 발표 시차, 책 장(章) 연결.

설계 원칙
- direction: "high" = 값이 높을수록 해당 축(과열/스트레스/모멘텀) 점수 상승, "low" = 반대.
- 하나의 원천 열(raw column)은 최대 하나의 '채점' 지표에만 쓴다.
  (v0.1은 AA- 스프레드 수준을 '신용 공급'과 '신용 스트레스'에 동시에 써서 두 점수가
   기계적으로 r = -1.0 이 되는 결함이 있었다. 스트레스 축은 스프레드의 '6개월 변화'를 쓴다.)
- lag_months: 관측월 말 기준으로 값이 공개되기까지 걸리는 개월 수(보수적 근사치).
  apply_lag=True 이면 기준월 t의 진단에는 t-lag 관측값만 사용한다.
- freq "Q": 분기 지표. 공개 이후 최대 2개월까지만 이월(ffill)하고 그 이상은 결측 처리.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

HEAT_PILLARS = ("valuation", "credit_supply", "leverage_sentiment", "trend", "real_estate")
SCORED_PILLARS = HEAT_PILLARS + ("credit_stress", "momentum")

PILLAR_LABELS: Dict[str, str] = {
    "valuation": "밸류에이션(가격 vs 가치)",
    "credit_supply": "신용 공급 완화",
    "leverage_sentiment": "레버리지·투자심리",
    "trend": "가격 추세 과열",
    "real_estate": "부동산 사이클",
    "credit_stress": "신용 스트레스(부실)",
    "momentum": "경기·이익 모멘텀",
    "context": "정책·거시 맥락(채점 제외)",
}

# 각 축이 책의 어느 장에 근거하는지 (장 번호는 원서 Mastering the Market Cycle 기준)
PILLAR_CHAPTERS: Dict[str, Tuple[int, ...]] = {
    "valuation": (12, 7),
    "credit_supply": (9, 8),
    "leverage_sentiment": (7, 8),
    "trend": (12, 7),
    "real_estate": (11,),
    "credit_stress": (9, 10),
    "momentum": (4, 6),
    "context": (5,),
}

DEFAULT_HEAT_WEIGHTS: Dict[str, float] = {
    "valuation": 0.30,
    "credit_supply": 0.20,
    "leverage_sentiment": 0.20,
    "trend": 0.15,
    "real_estate": 0.15,
}


@dataclass(frozen=True)
class Indicator:
    key: str                      # 결과 열 이름(파생 지표면 파생 이름)
    label: str
    pillar: str
    direction: str                # "high" | "low" | "none"(context)
    unit: str
    definition: str
    source: str
    freq: str = "M"               # "M" | "Q"
    lag_months: int = 0
    weight: float = 1.0
    source_column: Optional[str] = None   # 파생 지표의 원천 열
    derive: Optional[Tuple[str, int]] = None  # ("diff", n) n개월 차분 / ("pct", n) n개월 변화율
    sanity: Optional[Tuple[float, float]] = None  # 단위 오류 탐지용 허용 범위(경고)
    note: str = ""
    # 이 지표의 백분위가 없는 달(이력 부족)에 대신 쓸 지표 key. 수준이 아니라 '각자 자기 이력 안의 순위'를 잇는다.
    fallback: Optional[str] = None

    @property
    def raw_column(self) -> str:
        return self.source_column or self.key

    @property
    def scored(self) -> bool:
        return self.pillar in SCORED_PILLARS


def _kr() -> List[Indicator]:
    return [
        # --- 밸류에이션 (12장 시장 사이클, 7장 심리) ---
        # v0.5: 밸류에이션 채점은 정상화 PER(CAPE). 미국(Shiller CAPE)과 정의를 맞춤(6장 '이익 정점 착시' 대응).
        Indicator("kospi_cape", "KOSPI 정상화 PER(CAPE)", "valuation", "high", "배",
                  "지수 ÷ 10년 평균 실질 이익(이익 = 지수 ÷ 후행 PER, CPI 1개월 시차). Shiller 방식 자체 계산",
                  "ECOS 901Y014·901Y009 계산", sanity=(2, 200), fallback="kospi_per",
                  note="CAPE 순위 이력이 부족한 달(2016-10 이전)은 후행 PER 순위로 대체"),
        Indicator("kospi_pbr", "KOSPI PBR", "valuation", "high", "배", "KOSPI 지수 PBR(월말)",
                  "KRX 정보데이터시스템", sanity=(0, 10)),
        Indicator("erp_pct", "주식-채권 일드갭", "valuation", "low", "%p",
                  "E/P(실데이터는 후행 PER 기준) − 국고채 3년 금리. 정식 ERP 아님(proxy). 낮을수록 주식 보상 축소",
                  "컨센서스 EPS + KOFIA", sanity=(-20, 30)),
        # --- 신용 공급 (9장 신용 사이클, 8장 위험 태도) ---
        Indicator("aa_spread_bp", "AA- 3년 회사채 스프레드", "credit_supply", "low", "bp",
                  "AA- 3년 회사채 − 국고채 3년. 낮을수록 위험 보상 요구가 약함", "KOFIA 채권정보센터",
                  sanity=(-50, 1500)),
        Indicator("credit_growth_yoy_pct", "민간신용 증가율", "credit_supply", "high", "%",
                  "신용 전년동월비(실데이터: 예금은행 총대출금 말잔)", "한국은행 ECOS 104Y016", lag_months=2, sanity=(-30, 60)),
        Indicator("lending_attitude_idx", "은행 대출태도지수(기업)", "credit_supply", "high", "지수",
                  "한국은행 대출행태서베이 대출태도지수. +는 완화", "한국은행", freq="Q", lag_months=1,
                  sanity=(-100, 100), note="선택 열"),
        # --- 레버리지·심리 (7장 진자, 8장 위험 태도) ---
        Indicator("margin_debt_mcap_pct", "신용융자/시가총액", "leverage_sentiment", "high", "%",
                  "월말 신용융자 잔고 ÷ KOSPI+KOSDAQ 시가총액 × 100", "KOFIA FreeSIS + KRX",
                  sanity=(0, 20)),
        Indicator("adv_decl_ratio", "상승/하락 종목 비율", "leverage_sentiment", "high", "배",
                  "월중 일별 상승 종목 수 ÷ 하락 종목 수의 평균(집계 규칙 고정 필요)", "KRX",
                  weight=0.7, sanity=(0, 20)),
        Indicator("turnover_vs_12m_pct", "거래대금/12개월 평균", "leverage_sentiment", "high", "%",
                  "월평균 일거래대금 ÷ 직전 12개월 평균 × 100", "KRX", weight=0.7, sanity=(0, 1000),
                  note="선택 열"),
        # --- 추세 ---
        Indicator("kospi_vs_200dma_pct", "KOSPI 200일선 괴리율", "trend", "high", "%",
                  "월말 KOSPI ÷ 200거래일 이동평균 − 1 (ECOS 본인 키: 일별 정확값 / sample 키: 10개월 근사)", "KRX / ECOS 901Y014", sanity=(-80, 200)),
        # --- 부동산 (11장) ---
        Indicator("realestate_price_yoy_pct", "주택가격 상승률(전년동월비)", "real_estate", "high", "%",
                  "KB 주택매매가격지수(전국 총지수) 전년동월비", "KB국민은행(ECOS 901Y062 P63A)", lag_months=1,
                  sanity=(-50, 100)),
        # --- 신용 스트레스 (9장, 10장 부실채권) ---
        Indicator("pf_arrears_pct", "부동산 PF 연체율", "credit_stress", "high", "%",
                  "금융권 부동산 PF 대출 연체율(분모·범위 변경 이력 기록 필요)", "금융위·금감원 / 한국은행",
                  freq="Q", lag_months=4, sanity=(0, 100)),  # 26.6말 수치 26.10.14 보도(1차 출처)
        Indicator("corp_loan_delinq_pct", "은행 기업대출 연체율(1일 이상)", "credit_stress", "high", "%",
                  "은행전체 기업대출 연체율, 한국은행 기준(1일 이상 연체, 소수 1자리). 금감원 발표치(1개월 이상)와 정의가 다름",
                  "한국은행 ECOS 901Y054 MO3AA/AB", lag_months=2, sanity=(0, 50),
                  note="선택 열"),
        Indicator("bill_default_rate_pct", "어음부도율(금액)", "credit_stress", "high", "%",
                  "어음부도율(금액기준, 전자결제분 제외). 2022년 이후 어음 사용 감소로 정보력 약화", "ECOS 801Y002",
                  lag_months=1, weight=0.5, sanity=(0, 5), note="선택 열"),
        Indicator("aa_spread_chg_6m_bp", "AA- 스프레드 6개월 변화", "credit_stress", "high", "bp",
                  "AA- 스프레드의 6개월 차분. 급확대 = 신용 창(窓)이 닫히는 신호", "aa_spread_bp에서 파생",
                  source_column="aa_spread_bp", derive=("diff", 6)),
        # --- 경기·이익 모멘텀 (4장 경제, 6장 이익) ---
        Indicator("export_growth_yoy_pct", "수출 증가율", "momentum", "high", "%",
                  "수출금액(천달러) 전년동월비(조업일 미조정, 한국은행 수출입총괄 — 산업부 잠정 발표와 소폭 다를 수 있음)", "ECOS 901Y118 T002", lag_months=1,
                  sanity=(-80, 200)),
        Indicator("eps_revision_3m_pct", "12M 선행 EPS 3개월 수정률", "momentum", "high", "%",
                  "KOSPI 12개월 선행 EPS 컨센서스의 3개월 변화율", "FnGuide 등(라이선스)",
                  sanity=(-80, 200)),
        Indicator("cli_cycle_idx", "선행지수 순환변동치", "momentum", "high", "지수",
                  "통계청 경기선행지수 순환변동치(100 기준). 과거 값이 개정됨(빈티지 주의)", "ECOS 901Y067",
                  lag_months=1, sanity=(80, 120), note="선택 열"),
        # --- 맥락(채점 제외) ---
        Indicator("kospi_per", "KOSPI PER(후행)", "context", "none", "배",
                  "KOSPI 지수 후행 PER(월말). 이익 정점에서 싸 보이는 경향 → v0.5부터 채점 제외, 정상화 PER과 비교용",
                  "KRX 정보데이터시스템(ECOS 재배포)", sanity=(0, 200)),
        Indicator("bus_debt_gdp_pct", "비금융기업 신용/GDP", "context", "none", "%",
                  "BIS 총신용(대출+채무증권) 비금융기업, % of GDP, 단절 조정. R-zone 판정에 사용",
                  "BIS(FRED QKRNAM770A)", freq="Q", lag_months=6, sanity=(10, 400), note="선택 열"),
        Indicator("hh_debt_gdp_pct", "가계 신용/GDP", "context", "none", "%",
                  "BIS 총신용 가계·비영리, % of GDP, 단절 조정. R-zone 판정에 사용",
                  "BIS(FRED QKRHAM770A)", freq="Q", lag_months=6, sanity=(5, 300), note="선택 열"),
        # --- 정책 맥락 (5장 정부 개입) ---
        Indicator("policy_rate_pct", "한국은행 기준금리", "context", "none", "%",
                  "월말 기준금리", "한국은행 ECOS", sanity=(-1, 25), note="선택 열"),
        Indicator("policy_rate_chg_12m_pp", "기준금리 12개월 변화", "context", "none", "%p",
                  "기준금리 12개월 차분(+는 긴축)", "policy_rate_pct에서 파생",
                  source_column="policy_rate_pct", derive=("diff", 12)),
    ]


def _us() -> List[Indicator]:
    return [
        Indicator("cape", "S&P 500 CAPE(Shiller)", "valuation", "high", "배",
                  "실질가격 ÷ 10년 평균 실질이익", "Shiller 데이터(Yale) 직접 입력", sanity=(3, 80)),
        Indicator("fwd_pe", "S&P 500 12M 선행 PER", "valuation", "high", "배",
                  "12개월 선행 EPS 기준 PER", "컨센서스(라이선스) 직접 입력", sanity=(3, 60), note="선택 열"),
        Indicator("yield_gap_pct", "주식-채권 일드갭", "valuation", "low", "%p",
                  "E/P − 미국 10년 국채(실데이터: Shiller 후행 이익 E(t−3)/P(t) − GS10). proxy", "Shiller ie_data / 직접 입력", sanity=(-20, 30)),
        Indicator("baa_spread_bp", "Moody's Baa − 10년 국채", "credit_supply", "low", "bp",
                  "Baa 회사채 수익률 − 10년 국채 수익률 (FRED: BAA10Y ×100)", "FRED BAA10Y",
                  sanity=(-50, 1500)),
        Indicator("sloos_net_tightening_pct", "C&I 대출기준 강화 순응답", "credit_supply", "low", "%",
                  "대·중견기업 C&I 대출기준을 강화한 은행 순비율. 낮을수록(음수) 완화",
                  "FRED DRTSCILM(연준 SLOOS)", freq="Q", lag_months=1, sanity=(-100, 100)),
        Indicator("margin_debt_mcap_pct", "마진부채/시가총액", "leverage_sentiment", "high", "%",
                  "FINRA 마진 부채 ÷ 미국 주식 시가총액 × 100", "FINRA + 직접 입력", lag_months=1,
                  sanity=(0, 20)),
        Indicator("aaii_bull_bear_pct", "AAII 강세-약세 응답 차", "leverage_sentiment", "high", "%p",
                  "AAII 주간 설문 강세% − 약세%의 월평균", "AAII(직접 입력)", weight=0.7,
                  sanity=(-100, 100), note="선택 열"),
        Indicator("spx_vs_200dma_pct", "S&P 500 200일선 괴리율", "trend", "high", "%",
                  "S&P 500 ÷ 200거래일 이동평균 − 1 (실데이터: Shiller 월평균가 ÷ 10개월 평균 근사)", "Shiller / 직접 입력", sanity=(-80, 200)),
        Indicator("home_price_yoy_pct", "Case-Shiller 주택가격 상승률", "real_estate", "high", "%",
                  "S&P CoreLogic Case-Shiller 전국지수 전년동월비", "FRED CSUSHPINSA", lag_months=2,
                  sanity=(-50, 100)),
        Indicator("bus_loan_delinq_pct", "상업·산업 대출 연체율", "credit_stress", "high", "%",
                  "미국 상업은행 기업대출 연체율(분기)", "FRED DRBLACBS", freq="Q", lag_months=2,
                  sanity=(0, 50)),
        Indicator("nfci", "시카고연준 금융여건지수(NFCI)", "credit_stress", "high", "지수",
                  "0보다 크면 평균보다 긴축적인 금융여건", "FRED NFCI", sanity=(-5, 15)),
        Indicator("baa_spread_chg_6m_bp", "Baa 스프레드 6개월 변화", "credit_stress", "high", "bp",
                  "Baa−10Y 스프레드 6개월 차분", "baa_spread_bp에서 파생",
                  source_column="baa_spread_bp", derive=("diff", 6)),
        Indicator("indpro_yoy_pct", "산업생산 증가율", "momentum", "high", "%",
                  "산업생산지수 전년동월비", "FRED INDPRO", lag_months=1, sanity=(-50, 50)),
        Indicator("unrate_chg_12m_pp", "실업률 12개월 변화", "momentum", "low", "%p",
                  "실업률 12개월 차분. 낮을수록(하락) 경기 개선", "unrate_pct에서 파생",
                  source_column="unrate_pct", derive=("diff", 12), lag_months=1),
        Indicator("eps_revision_3m_pct", "12M 선행 EPS 3개월 수정률", "momentum", "high", "%",
                  "S&P 500 12개월 선행 EPS 3개월 변화율", "컨센서스(라이선스)", sanity=(-80, 200),
                  note="선택 열"),
        Indicator("bus_debt_gdp_pct", "비금융기업 부채/GDP", "context", "none", "%",
                  "비금융 법인 부채(증권+대출) ÷ 명목 GDP. R-zone(신용 과열) 판정에 사용(채점 제외)",
                  "FRED BCNSDODNS / GDP (연준 Z.1)", freq="Q", lag_months=3, sanity=(10, 200), note="선택 열"),
        Indicator("hh_debt_gdp_pct", "가계 부채/GDP", "context", "none", "%",
                  "가계·비영리 신용시장 부채 ÷ 명목 GDP. 가계 R-zone 판정에 사용(채점 제외)",
                  "FRED CMDEBT / GDP (연준 Z.1)", freq="Q", lag_months=3, sanity=(10, 200), note="선택 열"),
        Indicator("unrate_pct", "실업률", "context", "none", "%", "미국 실업률(U-3)", "FRED UNRATE",
                  lag_months=1, sanity=(0, 30)),
        Indicator("policy_rate_pct", "연방기금금리(실효)", "context", "none", "%", "월평균 EFFR",
                  "FRED FEDFUNDS", sanity=(-1, 25)),
        Indicator("policy_rate_chg_12m_pp", "정책금리 12개월 변화", "context", "none", "%p",
                  "정책금리 12개월 차분(+는 긴축)", "policy_rate_pct에서 파생",
                  source_column="policy_rate_pct", derive=("diff", 12)),
    ]


REGISTRY: Dict[str, List[Indicator]] = {"KR": _kr(), "US": _us()}
MARKET_LABELS = {"KR": "한국", "US": "미국"}


def indicators(market: str) -> List[Indicator]:
    m = market.upper()
    if m not in REGISTRY:
        raise ValueError(f"지원하지 않는 시장: {market} (KR 또는 US)")
    return REGISTRY[m]


def raw_columns(market: str) -> List[str]:
    """CSV에서 읽어야 할 원천 열(중복 제거, 순서 유지)."""
    seen: List[str] = []
    for ind in indicators(market):
        if ind.raw_column not in seen:
            seen.append(ind.raw_column)
    return seen


def validate_registry() -> List[str]:
    """레지스트리 무결성 점검. 문제 목록을 반환(빈 목록이면 정상)."""
    problems: List[str] = []
    for market, inds in REGISTRY.items():
        keys = [i.key for i in inds]
        if len(keys) != len(set(keys)):
            problems.append(f"{market}: 지표 key 중복")
        used: Dict[str, str] = {}
        for i in inds:
            if i.pillar not in PILLAR_LABELS:
                problems.append(f"{market}:{i.key} 알 수 없는 pillar {i.pillar}")
            if i.scored and i.direction not in ("high", "low"):
                problems.append(f"{market}:{i.key} 채점 지표의 direction 오류")
            if i.weight <= 0:
                problems.append(f"{market}:{i.key} weight<=0")
            if i.freq not in ("M", "Q"):
                problems.append(f"{market}:{i.key} freq 오류")
            if i.derive is not None and i.source_column is None:
                problems.append(f"{market}:{i.key} 파생 지표에 source_column 없음")
            if i.scored and i.derive is None:
                if i.raw_column in used:
                    problems.append(f"{market}: 원천 열 {i.raw_column} 이 {used[i.raw_column]}·{i.key}에 중복 채점")
                used[i.raw_column] = i.key
        for i in inds:
            if i.fallback and i.fallback not in keys:
                problems.append(f"{market}:{i.key} fallback {i.fallback} 이(가) 레지스트리에 없음")
        for p in SCORED_PILLARS:
            if not any(i.pillar == p for i in inds):
                problems.append(f"{market}: {p} 축에 지표 없음")
    return problems
