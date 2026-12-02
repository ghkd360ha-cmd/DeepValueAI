"""1차 출처 라이브러리: Howard Marks의 Oaktree 메모, 관련 학술 논문, 사실 확인표.

검증 원칙 (2026-12-01)
- 책 『투자와 마켓 사이클의 법칙』 본문은 저작권 보호 대상이라 전문을 구하거나 수록하지 않는다.
  대신 같은 저자가 같은 주제로 무료 공개한 Oaktree 메모(영문 원문 + 오크트리 공식 한국어 번역)를 1차 출처로 쓴다.
- 'quote'는 개발자가 PDF 원문에서 직접 확인한 짧은 문장만 넣었다(40단어 이하). 그 밖의 'gist'는 개발자의 요약이다.
- 날짜는 메모 PDF 본문(서명 날짜·머리글)에서 확인했다. 웹 페이지의 날짜 표시는 관련 글 날짜가 섞여 있어 쓰지 않았다.
- 논문은 저널 서지와 핵심 결과를 NBER/저자 페이지·초록에서 확인했다. 'finding'에 확인하지 못한 수치는 넣지 않았다.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import pandas as pd

MEMO_PAGE = "https://www.oaktreecapital.com/insights/memo/{slug}"
MEMO_PDF = "https://www.oaktreecapital.com/docs/default-source/memos/{file}.pdf"
MEMO_KR = "https://www.oaktreecapital.com/docs/default-source/memos/translated-memos/{slug}_krn.pdf"


@dataclass(frozen=True)
class Memo:
    title: str
    date: str                      # YYYY-MM-DD (PDF 본문 기준)
    chapters: Tuple[int, ...]      # 책에서 관련 깊은 장(개발자 판단)
    gist: str                      # 개발자 요약(원문 아님)
    url: str
    kr_url: Optional[str] = None   # 오크트리 공식 한국어 번역(존재 확인한 것만)
    quote: Optional[str] = None    # 원문에서 직접 확인한 짧은 문장
    program: str = ""              # 프로그램 반영 위치


def _old(file: str) -> str:
    return MEMO_PDF.format(file=file)


MEMOS: List[Memo] = [
    Memo("bubble.com", "2000-01-02", (2, 3, 7, 17),
         "남해회사 거품 등 역사적 투기와 1999년 기술주 열풍의 닮은 점을 짚었다. 매출조차 없는 기업이 개념과 희망만으로 값이 매겨지고 있다고 경고.",
         _old("2000-01-02-bubble"), program="5대 마켓 콜 ①, 국면 사례 비교"),
    Memo("You Can't Predict. You Can Prepare.", "2001-11-20", (1, 2, 3, 13),
         "경제 예측은 부가가치가 없다고 보면서도 사이클은 확실히 믿는다. 예측할 수 없다고 대비할 수 없는 것은 아니며, 사이클의 위치를 알면 대비할 수 있다는 '사이클 입문'.",
         _old("2001-11-20-you-cant-predict-you-can-prepare"), program="진단 화면의 원칙 '예측보다 위치'"),
    Memo("The Happy Medium", "2004-07-21", (7,),
         "1991년 메모의 시계추 비유를 다시 소개한다. 심리는 중간에 거의 머물지 않고 늘 극단을 향하거나 극단에서 돌아온다.",
         _old("2004-07-21-the-happy-medium"),
         quote="Although the midpoint of its arc best describes the location of the pendulum “on average,” it actually spends very little of its time there.",
         program="레버리지·심리 축, 인과 사슬 2단계"),
    Memo("Risk", "2006-01-19", (8,),
         "투자 위험의 본질(변동성이 아니라 손실 가능성)과 위험 관리의 역할을 정리했다.", _old("2006-01-19-risk"),
         program="계산기: 기대값·손실 크기"),
    Memo("It Is What It Is", "2006-03-27", (12, 13),
         "'가난한 자의 시장평가 지침(The Poor Man's Guide to Market Assessment)'을 처음 제시했다. 쌍으로 된 시장 특성 중 지금에 맞는 쪽을 고르게 하는 정성 도구.",
         _old("2006-03-27-it-is-what-it-is"),
         quote="And if you find that most of your checkmarks are in the left-hand column, as I do, hold on to your wallet.",
         program="온도 체크리스트 탭(원문 항목 그대로)"),
    Memo("The Race to the Bottom", "2007-02-14", (8, 9),
         "자본 공급자가 경쟁적으로 신중함을 낮춰(낮은 금리·느슨한 조건) 돈을 '싸게' 만드는 과정을 해부했다. 9장 신용 사이클의 원형.",
         _old("2007-02-14-the-race-to-the-bottom"),
         quote="This memo can be summed up simply: there’s a race to the bottom going on, reflecting a widespread reduction in the level of prudence on the part of investors and capital providers.",
         program="신용 공급 축, 인과 사슬 3~4단계"),
    Memo("It's All Good", "2007-07-16", (3, 12, 17),
         "몇 년간 누적된 과잉을 사람들이 외면하고 '이번엔 다르다'고 믿는 상황을 경고했다(서브프라임 붕괴 직전).",
         _old("2007-07-16-its-all-good"), program="5대 마켓 콜 ②"),
    Memo("No Different This Time: The Lessons of '07", "2007-12-17", (3, 17),
         "7월 메모 이후 실제로 진행된 교정을 돌아보며, 과거 고점을 교정한 과정이 이번에도 작동했다고 정리.",
         _old("2007-12-17-no-different-this-time-the-lessons-of-07")),
    Memo("Nobody Knows", "2008-09-19", (1, 15),
         "리먼 파산 직후. 누구도 사건의 의미와 미래를 알지 못하며, 의견과 지식은 다르다는 점을 강조.",
         _old("2008-09-19-nobody-knows"),
         quote="Nobody knows the real significance of the recent events in the financial world, or what the future holds.",
         program="불확실성 표기(신뢰도 등급·무효화 조건)"),
    Memo("The Limits to Negativism", "2008-10-15", (7, 8, 13),
         "회의주의는 낙관을 의심하는 것만이 아니라 극단적 비관을 의심하는 것이기도 하다. 군중을 따르면 극단에서 크게 다친다.",
         _old("2008-10-15-the-limits-to-negativism"),
         quote="In general, following the beliefs of the herd – and swinging with the pendulum – will give you average performance in the long run and can get you killed at the extremes.",
         program="공포·디레버리징 국면 해석"),
    Memo("Volatility + Leverage = Dynamite", "2008-12-17", (9, 10),
         "변동성 큰 자산에 레버리지를 결합하면 강제 매각·마진콜로 파국이 온다는 1994년 공식을 2008년 사례로 재확인.",
         _old("2008-12-17-volatility-leverage-dynamite"), program="레버리지 지표, R-zone"),
    Memo("Dare to Be Great II", "2014-04-08", (14, 15),
         "탁월한 성과를 내려면 남과 달라야 하고, 한동안 틀려 보이는 것을 견뎌야 한다. 기관의 커리어 위험 문제.",
         _old("2014-04-08-dare-to-be-great-ii"), program="15장 '대응의 한계' 경고"),
    Memo("Risk Revisited Again", "2015-06-08", (8,),
         "2014년 'Risk Revisited'를 보강한 위험론 종합판(위험 = 영구 손실 가능성, 위험은 관측되지 않음 등).",
         _old("2015-06-08-risk-revisited-again")),
    Memo("On the Couch", "2016-01-14", (7, 8),
         "2015년 말 급락 직후. 투자자 심리가 '모두 좋음'과 '모두 나쁨' 사이를 오가며 사실을 과장되게 해석하는 현상을 다뤘다.",
         MEMO_PAGE.format(slug="on-the-couch")),
    Memo("Selling Out", "2022-01-13", (13, 14),
         "'오르면 판다'·'떨어지면 판다'는 습관을 비판한다. 매도는 투자의 전망과 다른 기회와의 상대 비교로 결정해야 한다.",
         MEMO_PAGE.format(slug="selling-out"), MEMO_KR.format(slug="selling-out"),
         quote="these reasons should be based on the outlook for the investment – not the psyche of the investor – and they have to be identified through hardheaded financial analysis, rigor and discipline.",
         program="계산기: 매도 점검"),
    Memo("Sea Change", "2022-12-13", (5, 9, 17),
         "40년 가까운 금리 하락·초저금리 시대가 끝났다고 진단했다. 앞으로는 크레딧(대출·채권)이 과거보다 경쟁력 있는 수익을 낼 수 있는 환경.",
         MEMO_PAGE.format(slug="sea-change"), MEMO_KR.format(slug="sea-change"), program="정책 맥락 해석"),
    Memo("Further Thoughts on Sea Change", "2023-05-30", (5, 9),
         "'Sea Change'에 대한 반론과 후속 생각을 정리했다(금리 체제 변화, 자산배분 시사점).",
         MEMO_PAGE.format(slug="further-thoughts-on-sea-change"), MEMO_KR.format(slug="further-thoughts-on-sea-change")),
    Memo("Taking the Temperature", "2023-07-10", (12, 13, 14, 15),
         "50년간 다섯 번의 마켓 콜(2000-01, 2004말~2007중반, 2008말, 2012-03, 2020-03)을 되돌아본다. 근거는 전문 지식이 아니라 투자자 행동을 관찰해 '온도를 재는 것'.",
         MEMO_PAGE.format(slug="taking-the-temperature"), MEMO_KR.format(slug="taking-the-temperature"),
         quote="I define a bubble as an irrationally elevated opinion of an asset or sector",
         program="'막스의 5대 마켓 콜 vs CycleOS' 비교, 사실 확인표"),
    Memo("Easy Money", "2024-01-09", (5, 9),
         "장기간의 저금리가 위험 가격을 왜곡하고 차입·위험 감수를 부추긴 과정을 정리했다.",
         MEMO_PAGE.format(slug="easy-money"), MEMO_KR.format(slug="easy-money")),
    Memo("The Impact of Debt", "2024-05-08", (6, 9),
         "부채(레버리지)가 기업·투자 결과를 어떻게 증폭하는지에 관한 메모.",
         MEMO_PAGE.format(slug="the-impact-of-debt"), MEMO_KR.format(slug="the-impact-of-debt")),
    Memo("On Bubble Watch", "2025-01-02", (7, 16, 17),
         "'bubble.com' 25주년. 거품의 심리(FOMO, 새 기술에 대한 열광)와 당시 시장을 점검했다.",
         MEMO_PAGE.format(slug="on-bubble-watch"), MEMO_KR.format(slug="on-bubble-watch")),
    Memo("Is It a Bubble?", "2025-12-09", (7, 17),
         "AI 관련 투자에 거품이 있는지를 다뤘다. 판단의 어려움과 신중한 태도를 강조.",
         MEMO_PAGE.format(slug="is-it-a-bubble"), MEMO_KR.format(slug="is-it-a-bubble")),
    Memo("AI Hurtles Ahead", "2026-02-26", (17,),
         "AI의 빠른 진전과 경제적 파급을 다룬 메모.",
         MEMO_PAGE.format(slug="ai-hurtles-ahead"), MEMO_KR.format(slug="ai-hurtles-ahead")),
    Memo("What's Going on in Private Credit?", "2026-04-09", (9, 10),
         "사모신용 시장의 확대와 위험(가격이 자주 관측되지 않는 자산의 '낮아 보이는' 변동성 등).",
         MEMO_PAGE.format(slug="whats-going-on-in-private-credit"), MEMO_KR.format(slug="whats-going-on-in-private-credit")),
    Memo("Shall We Repeal the Laws of Economics – Part III", "2026-09-22", (5,),
         "정부 개입(재정·통화)으로 경제 법칙을 피할 수 있다는 생각에 대한 세 번째 비판.",
         MEMO_PAGE.format(slug="shall-we-repeal-the-laws-of-economics---part-iii"),
         MEMO_KR.format(slug="shall-we-repeal-the-laws-of-economics-part-iii")),
    Memo("A Layman Thinks About AI", "2026-11-11", (17,),
         "비전문가 관점에서 AI 투자와 가치평가의 불확실성을 다룬 최신 메모.",
         MEMO_PAGE.format(slug="a-layman-thinks-about-ai"), MEMO_KR.format(slug="a-layman-thinks-about-ai")),
]


@dataclass(frozen=True)
class Paper:
    citation: str
    url: str
    finding: str            # 확인한 핵심 결과(요약)
    relation: str           # 막스 이론과의 관계: 지지 / 반론 / 보완
    program: str            # 프로그램 반영


PAPERS: List[Paper] = [
    Paper("Greenwood, Hanson, Shleifer & Sørensen (2022). Predictable Financial Crises. Journal of Finance 77(2): 863–921.",
          "https://www.nber.org/papers/w27396",
          "3년간 신용(부채/GDP) 급증과 자산가격 급등이 함께 나타나는 'R-zone'에서는 위기 확률이 크게 높아진다. 기업 R-zone은 1년 내 13%(무조건부 약 4%), 3년 내 45%이고, 가계 R-zone은 3년 내 37%다. 진입 후 위기는 천천히 온다.",
          "지지(9·12장: 신용과 가격의 동반 과잉이 취약성을 만든다)",
          "인과 사슬 6단계 '취약성 누적' = R-zone (fragility.py). 미국은 연준 Z.1, 한국은 BIS 총신용/GDP로 논문 임계값을 그대로 적용. "
          "미국 2001-12~2007-05 가계 R-zone 재현, 한국은 2003~04(카드 대란기)·2008-06·2021~22 구간이 잡힘."),
    Paper("Greenwood & Hanson (2013). Issuer Quality and Corporate Bond Returns. Review of Financial Studies 26(6): 1483–1525.",
          "https://www.nber.org/papers/w17197",
          "발행에서 저신용(하이일드) 비중이 높아지면 이후 회사채 초과수익이 낮고 자주 음(−)이다. 이 효과는 신용 스프레드 등과 별도의 예측력을 가진다.",
          "지지(9장 '돈이 너무 많아 거래를 쫓는다' → 질 낮은 발행 증가 → 낮은 미래 수익)",
          "신용 공급 축의 근거. 하이일드 발행 비중 데이터는 미확보(향후 과제)."),
    Paper("López-Salido, Stein & Zakrajšek (2017). Credit-Market Sentiment and the Business Cycle. Quarterly Journal of Economics 132(3): 1373–1426.",
          "https://www.nber.org/papers/w21879",
          "미국 1929~2013년 자료에서 t−2년의 높은 신용시장 심리(좁은 스프레드 등)가 t~t+1년의 경기 둔화와 연결된다.",
          "지지(8·9장: 위험 회피가 사라진 신용시장이 다음 하락을 준비한다)",
          "신용 공급 축은 '스프레드 수준', 신용 스트레스 축은 '변화'로 분리(엔진)."),
    Paper("Krishnamurthy & Muir (2025). How Credit Cycles across a Financial Crisis. Journal of Finance 80(3): 1339–1378.",
          "https://www.nber.org/papers/w23850",
          "위기 이전에는 스프레드가 낮아지고 신용이 가속한다(신용 공급 확대). 위기의 심각도는 스프레드 확대와 위기 전 신용 증가로 예측된다.",
          "지지(9장 신용의 창: 열렸다가 닫힌다)",
          "신용 공급(수준)·신용 스트레스(변화) 2축 구조, R-zone의 신용 성장."),
    Paper("Schularick & Taylor (2012). Credit Booms Gone Bust. American Economic Review 102(2): 1029–1061.",
          "https://www.nber.org/papers/w15512",
          "1870~2008년 장기 자료에서 신용의 빠른 증가가 금융위기를 예고한다.",
          "지지(9장)", "R-zone 신용 조건의 역사적 근거."),
    Paper("Goyal & Welch (2008). A Comprehensive Look at the Empirical Performance of Equity Premium Prediction. Review of Financial Studies 21(4): 1455–1508.",
          "https://www.nber.org/papers/w10483",
          "널리 알려진 주식 프리미엄 예측 변수들은 표본 외에서 역사적 평균보다 나은 예측을 거의 하지 못했다.",
          "반론(시장 타이밍의 어려움) — 15장 '대응의 한계'와 같은 방향",
          "CycleOS 백테스트에서 국면 규칙이 고정 배분을 이기지 못한 결과와 일치. 다이얼을 '매매 신호'로 쓰지 않는 근거."),
    Paper("Asness, Ilmanen & Maloney (2017). Market Timing: Sin a Little — Resolving the Valuation Timing Puzzle. Journal of Investment Management 15(3): 23–40.",
          "https://www.aqr.com/Insights/Research/Journal-Article/Market-Timing-Sin-a-Little",
          "밸류에이션은 장기 기대수익과 관련이 있지만 이를 이용한 전술적 타이밍의 실제 성과는 약하다. 쓰더라도 '조금만' 기울이라는 결론.",
          "부분 반론·보완(14장 다이얼을 크게 돌리지 말 것)",
          "공격성 다이얼을 연속·소폭 조정으로 해석. 기대수익 분해 계산기."),
    Paper("Campbell & Shiller (1988). Stock Prices, Earnings, and Expected Dividends. Journal of Finance 43(3): 661–676.",
          "https://www.nber.org/papers/w2511",
          "1871~1986년 미국 자료에서 장기 평균 실질 이익(평활 이익)이 미래 배당의 현재가치를 예측하는 데 도움이 된다. 정상화 이익 기반 밸류에이션(CAPE)의 출발점.",
          "지지(6·12장: 이익 사이클을 평활해 가격과 비교)",
          "정상화 PER(earnings.py): 한국 KOSPI도 10년 실질 이익 평균으로 계산해 밸류에이션 채점."),
    Paper("Campbell & Shiller (2001). Valuation Ratios and the Long-Run Stock Market Outlook: An Update. NBER WP 8221 (1998년 논문의 2000년까지 확장판).",
          "https://www.nber.org/papers/w8221",
          "배당수익률·PER 같은 밸류에이션 비율이 극단에 있을 때 장기 주식 수익 전망이 약하다(비율의 평균 회귀).",
          "지지(12·18장: 가격이 기대수익을 정한다)",
          "기대수익 분해 계산기의 배수 변화 항, 장기 기준선(1881~) 백분위."),
    Paper("Campbell & Thompson (2008). Predicting Excess Stock Returns Out of Sample: Can Anything Beat the Historical Average? Review of Financial Studies 21(4). (NBER WP 11468: Predicting the Equity Premium Out of Sample)",
          "https://www.nber.org/papers/w11468",
          "회귀계수 부호 제약 같은 단순하고 경제적으로 타당한 제약을 두면 예측 변수의 표본 외 성과가 작지만 의미 있게 개선된다.",
          "보완(Goyal-Welch에 대한 반박)", "백분위 점수에 방향(부호)을 미리 고정한 설계의 근거."),
]


@dataclass(frozen=True)
class FactCheck:
    claim: str
    verdict: str        # 확인 / 정정 / 부분 확인 / 미확인 / 출처 구분 필요
    evidence: str
    source: str


FACT_CHECKS: List[FactCheck] = [
    FactCheck("2008년 위기에 오크트리는 주당 5억 달러씩 15주간 총 75억 달러를 투입했다(첨부 보고서 초안).",
              "정정",
              "원문에는 2008-09-18부터 연말까지 브루스 카시 팀이 주당 평균 약 4억 달러, 합계 약 60억 달러를 투자했고, 오크트리의 다른 투자까지 더해 같은 기간 총 75억 달러라고 되어 있다. 위기 대비 부실채권 '예비 펀드' 110억 달러는 2007-01~2008-03에 조성됐다.",
              "Taking the Temperature (2023-07-10)"),
    FactCheck("막스는 50년간 다섯 번의 마켓 콜을 했다.", "확인",
              "2000-01, 2004말~2007중반, 2008말, 2012-03, 2020-03. 아들 앤드류가 '50년 동안 마켓 콜을 고작 다섯 번 했기 때문'이라고 말한 일화가 원문에 있다. 자기 회고이며 독립적으로 검증된 적중률은 아니다.",
              "Taking the Temperature (2023-07-10), 공식 한국어 번역 '온도를 재다'"),
    FactCheck("'가난한 자의 시장평가 지침'은 21개 항목이다.", "정정",
              "2006년 원문 표를 세면 평가 행이 23개다(투자자 3행, 펀드 3행, 인기 있는 자질 2행 포함). 이어서 '올바른 자질' 2행과 '저지를 수 있는 실수' 3행이 결론으로 붙는다. 21이라는 수는 원문에서 확인되지 않는다.",
              "It Is What It Is (2006-03-27)"),
    FactCheck("Selling Out 메모는 '지금 이 자산이 없다면 현재 가격에 새로 사겠는가?'라는 질문을 중심으로 한다.", "미확인(취지는 부분 일치)",
              "원문에서 해당 문장을 찾지 못했다. 원문의 기준은 매도는 '투자자의 심리가 아니라 투자의 전망'에 근거해야 하고, 다른 기회와의 '상대적 선택'이어야 한다는 것이다.",
              "Selling Out (2022-01-13)"),
    FactCheck("'Further Thoughts on Sea Change'는 2023년 10월 메모다.", "정정",
              "PDF 본문 날짜는 2023-05-30이다.", "Further Thoughts on Sea Change PDF"),
    FactCheck("시장 저점에서는 '최대 잠재수익과 최소 위험'이 맞물린다.", "해석 주의",
              "막스는 가격이 낮을수록 투자 위험이 낮다고 본다(가격 대비 위험). 그러나 저점에서는 개별 기업의 부도·유동성·영업 위험이 오히려 클 수 있다. 프로그램은 '가격 대비 위험'과 '사업·재무 위험'을 구분해 표시한다.",
              "개발자 해석 + Risk Revisited Again (2015)"),
    FactCheck("시장 온도 81.8점(2026-09-29, Liquidity Llama)", "출처 구분 필요",
              "막스의 공식 지표가 아니라 제3자 대시보드의 가중치로 산출한 값이다. 이 프로그램에서는 재현하지 않았다.", "제3자 자료"),
    FactCheck("상승장에서 전량 매도하면 장기 보유 대비 61~87% 적게 남는다.", "출처 구분 필요",
              "막스의 분석이 아니라 제3자(slowrich.org) 백테스트의 특정 가정에서 나온 수치다. 원 메모(Selling Out)에는 이 수치가 없다.", "제3자 자료"),
    FactCheck("미국은 2002~2006년 가계 R-zone에 있었고 2007년 위기가 왔다(Greenwood 외 2022).", "독립 재현",
              "이 프로그램이 FRED Z.1 + Case-Shiller + CPI로 논문 임계값을 적용하자 가계 R-zone이 2001-12~2007-05(66개월)로 나왔다. 논문은 연간 자료이고 이 프로그램은 월간 근사다.",
              "fragility.py 실행 결과(2026-12-01)"),
    FactCheck("한국 R-zone: 은행대출 증가율 자기 분포 방식이 적절하다(v0.4).", "정정(v0.5)",
              "BIS 총신용/GDP(가계·비금융기업, FRED 재배포)가 있어 논문과 같은 정의로 바꿨다. 결과 구간: 가계 2003-09~2004-09, 기업 2008-06, "
              "기업 2021-06~12, 가계 2021-06~2022-11. 현재(2026-10)는 신용/GDP가 3년간 줄어(기업 −7.8%p, 가계 −8.9%p) 해당 없음.",
              "fragility.py 실행 결과(2026-12-02)"),
    FactCheck("한국 후행 PER 9.5배는 싸다.", "정정(이익 정점 착시)",
              "정상화 PER(10년 실질 이익 평균)은 27.2배로 최근 10년 93백분위. 현재 이익이 10년 평균의 2.85배라 후행 PER이 낮아 보였다. "
              "2016-11 이후 값과 향후 12개월 수익의 순위상관: 후행 PER +0.12(불확실) vs 정상화 PER −0.59(유의).",
              "earnings.py·BACKTEST_REPORT 6번(2026-12-02)"),
    FactCheck("오크트리는 메모 공식 한국어 번역을 제공한다.", "확인",
              "Taking the Temperature, Sea Change, Selling Out 등 13편의 한국어 PDF를 내려받아 확인했다. 번역본은 책을 <투자와 마켓 사이클의 법칙>으로 표기한다.",
              "oaktreecapital.com translated-memos"),
]


# 『Taking the Temperature』가 정리한 다섯 번의 마켓 콜. as_of = CycleOS로 재현해 볼 기준월(개발자 선택).
MARKS_CALLS: List[dict] = [
    {"call": "① 기술주 거품 경고", "period": "2000-01", "as_of": "1999-12", "stance": "방어",
     "memo": "bubble.com (2000-01-02)", "what": "TMT 열풍을 역사적 거품과 비교해 경고"},
    {"call": "② 위험 감수 과잉 경고", "period": "2004말~2007중반", "as_of": "2007-06", "range": ("2004-10", "2007-06"), "stance": "방어",
     "memo": "Risk and Return Today(2004), There They Go Again(2005), It's All Good (2007-07-16)",
     "what": "기대수익이 낮은데 위험 감수가 늘고 신용 조건이 느슨하다고 경고"},
    {"call": "③ 금융위기 중 매수", "period": "2008말", "as_of": "2008-11", "stance": "공격",
     "memo": "The Limits to Negativism (2008-10-15) 등",
     "what": "'세상이 끝나느냐 아니냐'의 이분법에서 '아니다'에 걸고 대규모 매수"},
    {"call": "④ 비관론 반대", "period": "2012-03", "as_of": "2012-03", "stance": "공격",
     "memo": "Déjà Vu All Over Again (2012-03)", "what": "위기 이후 과도한 비관·주식 기피에 반대"},
    {"call": "⑤ 코로나 급락 중 매수", "period": "2020-03", "as_of": "2020-03", "stance": "공격",
     "memo": "Nobody Knows II (2020-03) 등", "what": "공포 매도가 만든 헐값을 활용"},
]


def memos_frame() -> pd.DataFrame:
    return pd.DataFrame([{"날짜": m.date, "제목": m.title, "관련 장": ", ".join(f"{c}장" for c in m.chapters),
                          "요약(개발자)": m.gist, "원문": m.url, "공식 한국어 번역": m.kr_url or "",
                          "프로그램 반영": m.program} for m in sorted(MEMOS, key=lambda x: x.date)])


def memos_for_chapter(no: int) -> List[Memo]:
    return [m for m in MEMOS if no in m.chapters]


def papers_frame() -> pd.DataFrame:
    return pd.DataFrame([{"논문": p.citation, "핵심 결과": p.finding, "막스 이론과의 관계": p.relation,
                          "프로그램 반영": p.program, "링크": p.url} for p in PAPERS])


def fact_checks_frame() -> pd.DataFrame:
    return pd.DataFrame([{"주장": f.claim, "판정": f.verdict, "근거": f.evidence, "출처": f.source} for f in FACT_CHECKS])


def validate_library() -> List[str]:
    problems = []
    for m in MEMOS:
        if not (len(m.date) == 10 and m.date[4] == "-" and m.date[7] == "-"):
            problems.append(f"{m.title}: 날짜 형식")
        if not m.url.startswith("https://www.oaktreecapital.com/"):
            problems.append(f"{m.title}: 오크트리 1차 출처가 아님")
        if any(not 1 <= c <= 18 for c in m.chapters):
            problems.append(f"{m.title}: 장 번호 범위")
        if m.quote and len(m.quote.split()) > 40:
            problems.append(f"{m.title}: 인용이 40단어 초과")
    return problems
