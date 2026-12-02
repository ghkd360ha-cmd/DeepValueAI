# 미국 수동 입력(manual_us.csv) 안내

자동 수집(FRED·Shiller)에 없는 미국 지표를 보완합니다. `manual_us_TEMPLATE.csv`를 `manual_us.csv`로 복사해 1차 출처 값을 입력한 뒤 `python -m cycleos.sources.build`(또는 `update_monthly`)를 실행하세요.

| 열 | 뜻 | 1차 출처 | 주의 |
|---|---|---|---|
| `fwd_pe` | S&P 500 12개월 선행 PER(월말) | FactSet Earnings Insight 등 | 라이선스 자료. 직접 확인한 값만 |
| `margin_debt_mcap_pct` | 마진부채 ÷ 미국 주식 시가총액 × 100 | FINRA Margin Statistics(Debit Balances) ÷ 시가총액 | 분모 정의(전체 시장 시총)를 계속 같게 유지 |
| `aaii_bull_bear_pct` | AAII 주간 설문 강세% − 약세%의 월평균 | AAII Sentiment Survey | 주간 값을 월평균으로 |

- 날짜는 `YYYY-MM` 형식으로 씁니다. 이 파일은 모든 검증을 거치므로 **24개월 이상**이어야 합니다. 이 조건은 데이터 오류를 막기 위한 공통 규칙입니다.
- 자동 수집 값이 있는 칸은 덮어쓰지 않습니다.
- 백분위를 내려면 지표마다 최소 36개월 이력이 필요합니다.
