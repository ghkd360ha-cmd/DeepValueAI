# CycleOS KR·US 0.4 — 하워드 막스 마켓 사이클 위치 진단

『투자와 마켓 사이클의 법칙』(Howard Marks, *Mastering the Market Cycle*, 2018)의 관점을 **한국·미국** 시장 데이터에 적용하는 설명 가능한 의사결정 보조 도구입니다.

> 예측기·매매 신호기가 아닙니다. 점수는 각 지표가 **자기 과거 분포(비교 창)** 에서 어느 위치인지 나타내는 상대 순위이며, 확률·기대수익률·현금 비중이 아닙니다.

## 1. 실행
```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pytest -q                                               # 190개 테스트
python -m cycleos.sources.build                         # 실데이터 갱신(ECOS·FRED·Shiller)
streamlit run app.py                                    # 어느 폴더에서 실행해도 됨
python cli.py --market KR --csv data/demo_kr_SYNTHETIC.csv --out report.md   # Streamlit 없이
```

## 2. 화면 구성
| 탭 | 내용 | 책 근거 |
|---|---|---|
| 진단 | 과열·신용 스트레스·모멘텀, 국면, 공격성 다이얼(−2~+2), R-zone 경보, 인과 사슬 요약, 반대 증거, 무효화 조건, 지표별 근거 | 1·12·14·15장 |
| 인과 사슬·R-zone (v0.4) | 8개 고리(경제→낙관→위험회피 약화→신용→가격→취약성→경색→비관)를 고리별 대리지표로 측정. R-zone(Greenwood 외 2022) 구간·구성요소·이후 성과 | 2·9·10·12장 |
| 한·미 비교 | 두 시장의 국면·추이 비교(기준월 불일치 경고) | 12장 |
| 온도 체크리스트 | **원문 '가난한 자의 시장평가 지침'(2006) 23행** + 정량 지표의 '데이터 참고' 방향, 한국 보완 12문항, '성공의 사이클' 자가진단 | 12·13·16장 |
| 계산기 (v0.4) | 기대값, 기대수익 분해(배당+성장+배수 변화), 신용 기대손실·스프레드 여유, 다단계 판단 결합확률, 매도 점검(Selling Out), 3계층 점검(국면×기업×안전마진), 위험 예산 비중 | 1·9·10·12·14장 |
| 판단 기록장 (v0.4) | 월별 판단·무효화 조건 기록 → 3·6·12개월 뒤 결과(방향)와 과정(규율) 분리 채점, 모델과의 비교 | 16·18장 |
| 책 18장 | 장별 요약·논증·한계·점검 질문 + **같은 주제의 오크트리 메모 원문/공식 한국어 번역 링크와 원문 짧은 인용** | 전 장 |
| 원문·논문 (v0.4) | 메모 26편, 사실 확인표, 막스의 5대 마켓 콜 vs CycleOS, 관련 논문 8편(지지·반론) | — |
| 데이터 품질 | 형식 변환·해석 불가 셀·월 결측·단위 경고·중복 신호(ρ≥0.8) | 레드팀 |
| 보고서 | 마크다운 진단 보고서, 전체 계산 CSV | 18장 |

## 3. 책 원문 처리 원칙
- 프로그램 안의 책 관련 문장은 모두 **요약·해석**이며 원문 인용이 아닙니다(화면에 명시).
- 기억에 의존해 '원문처럼 보이는 문장'을 만들면 저자의 말을 훼손하게 되므로 넣지 않았습니다.
- 원문을 보고 싶으면 소장 도서에서 확인한 **짧은 인용**을 `data/book_quotes.csv`에 `chapter,page,edition,quote,note` 형식으로 넣으세요. 장·쪽·판본이 없는 행은 표시하지 않습니다.

## 4. 점수 정의
- 지표 백분위 `P(t) = 100 × [#(w < x_t) + 0.5 × #(w = x_t)] / n`. 여기서 w는 현재를 포함한 최근 `window`개월의 유효값이고 n ≥ `min_periods`입니다. 현재 값이 비어 있으면 점수도 비워 둡니다.
- **발표 시차**: 지표별 `lag_months`만큼 시점을 옮겨, 기준월에 실제로 공개돼 있던 값만 씁니다(기본 켜짐). 분기 지표는 공개 후 최대 2개월까지만 이월합니다.
- 축 점수는 가용 지표의 가중평균이며, 커버리지 50% 미만이면 산출하지 않습니다. 과열 지수는 5개 축의 가중평균이며, 유효 가중치 60% 미만이면 산출하지 않습니다.
- 신용 공급은 스프레드 **수준**으로, 신용 스트레스는 스프레드 **6개월 변화**·연체율·NFCI로 측정합니다. 하나의 원천 열을 두 축에서 동시에 채점하지 않습니다.
- 국면: 스트레스 ≥ 상단 임계값이면 과열 수준과 관계없이 스트레스 계열 국면으로 판정합니다. 임계값 40/65는 **검증되지 않은 운영값**입니다.

## 5. CSV
`date` 열(YYYY-MM, YYYY-MM-DD, 2024년 1월, 엑셀 날짜+시간 허용, 01/02/2024 같은 모호한 형식은 거부)과 지표 열로 구성합니다. 양식은 `data/template_kr.csv`, `data/template_us.csv`에 있습니다. 지표 정의·출처는 `cycleos/registry.py`에 있습니다. UTF-8·CP949를 모두 지원합니다. v0.1 CSV는 그대로 KR로 읽힙니다.
`data/demo_*_SYNTHETIC.csv`는 **합성 데이터**이며 실제 시장 수치가 아닙니다.

## 6. 미국 FRED 보완(선택)
`cycleos/fred.py`는 BAA10Y·NFCI·DRBLACBS·DRTSCILM·INDPRO·UNRATE·FEDFUNDS·CSUSHPINSA·SP500을 키 없이 받아옵니다. CAPE·선행 PER·일드갭·마진부채·AAII는 FRED에 없으므로 CSV로 입력해야 합니다. FRED 값은 수정이 반영된 현재 빈티지라 백테스트용으로는 부적합합니다(ALFRED 필요). 개발 환경에서는 FRED 접속이 차단돼 있어 **실제 접속은 검증하지 못했고**, 고정 샘플로만 테스트했습니다.

## 7. 실데이터(v0.3)
`python -m cycleos.sources.build`를 실행하면 항상 원천에서 다시 받고(네트워크 실패 시 이전 캐시로 진행하며 provenance.json의 cache_fallbacks에 기록, `--offline`이면 캐시만 사용) `data/real/`에 월별 데이터셋, 가격·현금수익률, 출처(provenance.json)가 생성됩니다.

| 시장 | 원천 | 확보한 지표 | 미확보(커버리지 감소) |
|---|---|---|---|
| 한국 | ECOS (901Y014·901Y056·721Y001·104Y016·901Y062·901Y118·901Y067·901Y054·801Y002·722Y001) | PER, 후행 일드갭, AA- 스프레드, 은행대출 증가율, 신용융자/시총, 거래대금 비율, 10개월선 괴리, KB 주택가격, 기업대출 연체율, 어음부도율, 수출, 선행지수 순환변동치, 기준금리 | PBR(KRX 로그인 필요), PF 연체율, 컨센서스 EPS, 대출태도지수, 시장 폭 |
| 미국 | FRED + Shiller ie_data.xls | CAPE, 후행 일드갭(E(t−3)/P − GS10), Baa 스프레드, SLOOS, 10개월선 괴리, Case-Shiller, C&I 연체율, NFCI, 산업생산, 실업률, FFR | 선행 PER, 마진부채(FINRA), AAII |

- ECOS 키: 환경변수 `ECOS_API_KEY`에 본인 키를 넣으면 1회 1000건씩 받습니다. 키가 없으면 공개 `sample` 키(1회 10건)로 페이지를 나눠 받습니다. 운영 시에는 본인 키를 발급받아 쓰세요. 캐시 파일 이름과 내용에는 키가 들어가지 않습니다.
- **PBR·PF 연체율 수동 보완:** `data/real/manual_kr_TEMPLATE.csv`를 `manual_kr.csv`로 복사하고, 1차 출처 값을 입력한 뒤 build를 다시 실행하세요. ECOS 값이 있는 칸은 덮어쓰지 않습니다.
- **ECOS 키를 넣는 위치:** ECOS 키는 HTTP 헤더가 아니라 **URL 경로**에 들어갑니다. 그래서 클라우드 환경의 'Network secrets'(헤더 자동 주입)로는 작동하지 않습니다. 환경 설정의 **환경변수**에 `ECOS_API_KEY`를 추가하세요(새 세션부터 적용).
- **백테스트:** `python cli.py --market KR --csv data/real/kr_monthly.csv --price data/real/kr_price.csv --backtest-out BT.md`. 결과는 `BACKTEST_REPORT.md`와 앱의 '백테스트' 탭에서 볼 수 있습니다.

## 8. v0.4 추가(원문·논문 반영)
자세한 조사 기록은 `RESEARCH_SOURCES.md`에 있습니다.
- `cycleos/library.py`: 오크트리 메모 26편(날짜는 PDF 본문 기준, 인용은 원문에서 직접 확인), 논문 8편, 사실 확인표, 5대 마켓 콜.
- `cycleos/poor_mans_guide.py`: 2006년 원문 표 23행 + 결론 5행. 점수화는 개발자가 붙인 요약 장치입니다.
- `cycleos/fragility.py`: R-zone. 미국은 논문 임계값(기업부채/GDP +8.99%p & 실질 주가 +26.56%, 가계부채/GDP +7.60%p & 실질 주택 +12.67%, 3년 변화)을 그대로 씁니다. 한국은 자기 분포 변형이라 논문 확률을 쓸 수 없습니다.
- `cycleos/causal.py`, `casebook.py`, `calculators.py`, `journal.py`(기록은 `data/journal.csv`, 저장소 제외).
- 미국 데이터에 `bus_debt_gdp_pct`, `hh_debt_gdp_pct`(FRED Z.1 ÷ GDP, 맥락 지표·채점 제외)와 `us_price.csv`의 `cpi`를 추가했습니다. 기존 점수는 변하지 않습니다(검증함).
- `python -m cycleos.sources.build --us-only`: ECOS 키 없이 미국만 갱신합니다.

## 9. 한계
한국 데이터 자동 수집(ECOS·KRX·KOFIA)은 아직 없습니다. 백테스트·빈티지 저장도 없고, 가중치·임계값은 최적화하지 않았습니다. 구조 변화(밸류업·산업 구성 변화)는 판별하지 못합니다. 자세한 내용은 `AUDIT_REPORT.md`를 참고하세요.

## 10. KRX Open API 자동 수집(v0.4.1)
공식 명세(openapi.krx.co.kr, 2026-12-02 확인)를 직접 읽은 결과는 다음과 같습니다.
- **지수·주식 API 어디에도 PER·PBR 항목이 없습니다.** 따라서 KOSPI PBR 이력은 Open API로 받을 수 없습니다.
- 제공 기간은 2010-01-04 이후이고, 1회 호출에 하루치를 줍니다. 키 하나당 하루 10,000회까지이고, 키 유효기간은 1년(연장 가능)입니다.
- 그래서 Open API는 v0.3까지 비어 있던 **시장 폭(상승/하락 종목 비율, `adv_decl_ratio`)**에 씁니다(`cycleos/sources/krx_openapi.py`).

사용 방법:
1. openapi.krx.co.kr에서 인증키를 발급받고, 'API 이용신청'에서 **유가증권 일별매매정보**를 신청합니다(승인 필요).
2. `setx KRX_API_KEY "발급키"`(Windows) 또는 `export KRX_API_KEY=...`를 설정합니다. 키는 환경변수에서만 읽고, 파일에는 저장하지 않습니다.
3. `python -m cycleos.sources.krx_openapi --check`: 키 없이 공식 샘플 URL로 응답 형식을 확인합니다.
4. `python -m cycleos.sources.build`: 키가 있으면 시장 폭을 자동으로 채웁니다.
   - 첫 실행은 약 4,300일치를 받으며, 한 번에 9,000회를 넘으면 멈추고 다음 날 이어서 받습니다.
   - 이후에는 캐시 덕분에 매월 20여 회 호출이면 끝납니다.

**PBR 이력(2004~)**은 정보데이터시스템 [11004] 화면에서 2년 단위로 받은 파일들을 한 번에 합칩니다.
- 명령: `python tools/krx_to_manual.py --dir 다운로드폴더`
- 같은 날짜의 값이 충돌하거나 빠진 달이 있으면 오류로 알려 줍니다.
- 기존 PBR 중 이번 파일이 다루지 않는 달은 보존합니다.
