"""실데이터 월별 데이터셋 구축(KR: ECOS, US: FRED + Shiller).

산출물(data/real/)
- kr_monthly.csv / us_monthly.csv : registry 스키마(관측월 기준 원천값). 발표 시차는 엔진이 적용.
- kr_price.csv / us_price.csv     : 백테스트용 지수(가격지수)와 현금수익률(연%)
- provenance.json                 : 열별 출처·단위·기간·수집 시각
주의: ECOS·FRED·Shiller 모두 '현재 빈티지'(수정 반영본)이다. 시차는 반영하지만 수정 이력(빈티지)은 재현하지 못한다.
실행: python -m cycleos.sources.build
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd

from . import ecos, shiller
from .. import fred

OUT = Path(__file__).resolve().parents[2] / "data" / "real"
START = "200001"
END = f"{pd.Timestamp.now().year}12"   # v0.3.2: 하드코딩(202612) 제거 — 해가 바뀌어도 새 데이터 수집
REFRESH = True                          # 갱신 명령은 항상 원천에서 다시 받음(캐시는 오프라인 폴백용)
WARN_EXTRA: list = []                  # ECOS·Shiller 외 보조 원천의 실패 기록
ONLY = None                             # "--us-only" → 미국만 재구축


def yoy(s: pd.Series) -> pd.Series:
    full = s.reindex(pd.period_range(s.index.min(), s.index.max(), freq="M"))
    return (full / full.shift(12) - 1) * 100


def _meta(s: pd.Series, note: str = "") -> Dict[str, str]:
    s2 = s.dropna()
    return {"source": s.attrs.get("source", ""), "unit": s.attrs.get("unit", ""),
            "first": str(s2.index.min()) if len(s2) else None, "last": str(s2.index.max()) if len(s2) else None,
            "note": note}


def build_kr() -> Tuple[pd.DataFrame, pd.DataFrame, Dict]:
    E = lambda code, item, item2="": ecos.series(code, "M", START, END, item, item2, refresh=REFRESH)
    per = E("901Y014", "1110000")
    close = E("901Y014", "1070000")
    divy = E("901Y014", "1100000")
    mcap_kospi = E("901Y014", "1040000")
    mcap_kosdaq = E("901Y014", "2040000")
    turnover = E("901Y014", "1060200")
    margin = E("901Y056", "S23E")
    aa = E("721Y001", "7020000")
    ktb3 = E("721Y001", "5020000")
    loans = E("104Y016", "BDCA1")
    house = E("901Y062", "P63A")
    exports = E("901Y118", "T002")
    cli = E("901Y067", "I16E")
    delinq = E("901Y054", "MO3AA", "AB")   # 기업대출 × 은행전체(AB). 항목2 미지정 시 특수은행 값이 섞이던 결함 수정(v0.4.3)
    bill = E("801Y002", "1090000")
    base = E("722Y001", "0101000")
    cpi = E("901Y009", "0")          # 소비자물가지수(2020=100) — 실질 이익·실질 가격(정상화 PER, R-zone)에 사용

    cols, prov = {}, {}
    def put(name, s, note=""):
        cols[name] = s
        prov[name] = _meta(s, note)
        return s

    put("kospi_per", per, "KRX 후행 PER(ECOS 재배포). 이익 기준기간 교체 시 단절 가능")
    ey = 100.0 / per.where(per > 0)
    gap = (ey - ktb3).dropna(); gap.attrs.update(source="ECOS 901Y014 PER + 721Y001 국고3년", unit="%p")
    put("erp_pct", gap, "후행 E/P − 국고채 3년(선행 컨센서스 미보유로 후행 사용)")
    sp = ((aa - ktb3) * 100).dropna(); sp.attrs.update(source="ECOS 721Y001 7020000−5020000", unit="bp")
    put("aa_spread_bp", sp)
    cg = yoy(loans).dropna(); cg.attrs.update(source="ECOS 104Y016 BDCA1 전년동월비", unit="%")
    put("credit_growth_yoy_pct", cg, "예금은행 총대출금(말잔) 증가율 — 민간신용 전체가 아님")
    mc = (mcap_kospi.add(mcap_kosdaq, fill_value=np.nan) * 1000)  # 천원 → 원
    mm = (margin / mc * 100).dropna(); mm.attrs.update(source="ECOS 901Y056 S23E ÷ (901Y014 1040000+2040000)", unit="%")
    put("margin_debt_mcap_pct", mm)
    tv = (turnover / turnover.shift(1).rolling(12, min_periods=12).mean() * 100).dropna()
    tv.attrs.update(source="ECOS 901Y014 1060200", unit="%")
    put("turnover_vs_12m_pct", tv, "당월 일평균 거래대금 ÷ 직전 12개월 평균")
    if ecos._key() != "sample":   # 본인 키: 일별 KOSPI로 정확한 200거래일 이동평균
        daily = ecos.series("802Y001", "D", "19990101", END + "31", "0001000", refresh=REFRESH)
        ratio = (daily / daily.rolling(200, min_periods=200).mean() - 1) * 100
        ma = ratio.dropna().groupby(ratio.dropna().index.to_period("M")).last()
        ma.attrs.update(source="ECOS 802Y001 0001000(일별) 200거래일 이동평균", unit="%")
        put("kospi_vs_200dma_pct", ma, "월 마지막 거래일 종가 ÷ 200거래일 이동평균 − 1 (정확값)")
    else:                         # sample 키: 일별 수집이 수백 회 호출이라 10개월 근사
        ma = (close / close.rolling(10, min_periods=10).mean() - 1) * 100
        ma = ma.dropna(); ma.attrs.update(source="ECOS 901Y014 1070000", unit="%")
        put("kospi_vs_200dma_pct", ma, "월말 종가 ÷ 10개월 이동평균 − 1 (200거래일선 근사, sample 키)")
    hp = yoy(house).dropna(); hp.attrs.update(source="ECOS 901Y062 P63A(KB 총지수) 전년동월비", unit="%")
    put("realestate_price_yoy_pct", hp)
    put("corp_loan_delinq_pct", delinq, "한국은행 기준 1일 이상 연체, 은행전체. 금감원 발표(1개월 이상)와 정의가 달라 값이 다름")
    put("bill_default_rate_pct", bill, "어음부도율(금액, 전자결제분 제외). 2022년 이후 어음 사용 감소로 정보력 약화")
    ex = yoy(exports).dropna(); ex.attrs.update(source="ECOS 901Y118 T002 전년동월비", unit="%")
    put("export_growth_yoy_pct", ex)
    put("cli_cycle_idx", cli, "통계청 선행지수 순환변동치(현재 빈티지 — 과거 값이 개정됨)")
    put("policy_rate_pct", base)
    from ..earnings import cape as _cape
    kc = _cape(close, per, cpi.reindex(close.index)).dropna()
    kc.attrs.update(source="ECOS 901Y014 종가÷PER(역산 이익) + 901Y009 CPI", unit="배")
    put("kospi_cape", kc, "10년 실질 역산이익 평균 기준 PER(Shiller 방식, 자체 계산). PER 이력이 2004-01부터라 2013-12부터 산출")
    try:   # BIS 총신용/GDP(FRED) — R-zone을 논문 정의(부채/GDP 3년 변화)로 계산
        bis, bprov = fred.bis_credit_gdp("KR")
        bis.index = pd.PeriodIndex(bis["date"], freq="M")
        for c in ("bus_debt_gdp_pct", "hh_debt_gdp_pct"):
            s_ = bis[c].dropna(); s_.attrs.update(source=bprov[c], unit="% of GDP")
            put(c, s_, "분기말 월에 기록. BIS 공표는 분기말 후 약 6개월")
    except Exception as exc:   # FRED 접속 실패 시 R-zone은 자기 분포 방식으로 대체(원인 기록)
        WARN_EXTRA.append(f"BIS 신용/GDP(FRED) 수집 실패 → 한국 R-zone 자기 분포 방식: {type(exc).__name__}")

    df = pd.DataFrame(cols).sort_index()
    df = df[df.index >= pd.Period("2000-01", "M")]
    df = df[df.index <= per.index.max()]   # 기준월 = 핵심 월간표(PER·종가)의 마지막 공개 월(일별 지표가 앞서가도 맞춤)
    df.insert(0, "date", df.index.astype(str))
    price = pd.DataFrame({"date": close.index.astype(str), "index_level": close.values})
    price["dividend_yield_pct"] = divy.reindex(close.index).values
    price["cash_rate_pct"] = base.reindex(close.index).ffill().values
    price["cpi"] = cpi.reindex(close.index).values
    return df.reset_index(drop=True), price, prov


def write_us_long(sh: pd.DataFrame, path: Path = None) -> Path:
    """Shiller 1871~ 장기 자료 → us_long.csv (CAPE 장기 백분위, 이익 사이클 위치). 120개월 창의 '기준선 이동' 보완용 참고값."""
    from ..earnings import us_cycle_position
    path = path or (OUT / "us_long.csv")
    today = pd.Timestamp.now(tz="UTC").tz_localize(None).to_period("M")
    df = pd.DataFrame({"cape": sh["cape"], "earnings_vs_norm": us_cycle_position(sh)})
    df = df[df.index < today].dropna(how="all")
    df.insert(0, "date", df.index.astype(str))
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return path


def build_us() -> Tuple[pd.DataFrame, pd.DataFrame, Dict]:
    sh = shiller.parse(shiller.download(refresh=REFRESH))
    if sh.attrs.get("partial_last"):
        sh = sh.iloc[:-1]          # 월중 값으로 채워진 미완성 마지막 월 제외
    write_us_long(sh)
    fr, fprov = fred.build_us_frame(columns=["baa_spread_bp", "nfci", "bus_loan_delinq_pct", "sloos_net_tightening_pct",
                                             "indpro_yoy_pct", "unrate_pct", "policy_rate_pct", "home_price_yoy_pct"])
    fr.index = pd.PeriodIndex(fr["date"], freq="M")
    fr = fr.drop(columns="date")
    dg, dprov = fred.debt_to_gdp()
    dg.index = pd.PeriodIndex(dg["date"], freq="M")
    fr = fr.join(dg.drop(columns="date"), how="outer")
    fprov.update(dprov)
    sh = sh[sh.index >= pd.Period("1990-01", "M")]
    prov = {k: {"source": v, "note": "FRED 현재 빈티지"} for k, v in fprov.items()}
    cols = {}
    cols["cape"] = sh["cape"]
    prov["cape"] = {"source": "Shiller ie_data.xls CAPE", "note": "최근 월은 Shiller 추정 이익 포함 가능"}
    e_avail = sh["earnings"].shift(3)   # 이익은 약 3개월 뒤 공개 → 3개월 전 이익만 사용
    cols["yield_gap_pct"] = (e_avail / sh["price"] * 100 - sh["gs10"])
    prov["yield_gap_pct"] = {"source": "Shiller E(t−3)/P(t) − GS10(t)", "note": "후행 이익(3개월 공개 지연 반영), 선행 아님"}
    cols["spx_vs_200dma_pct"] = (sh["price"] / sh["price"].rolling(10, min_periods=10).mean() - 1) * 100
    prov["spx_vs_200dma_pct"] = {"source": "Shiller P", "note": "월평균 가격 ÷ 10개월 평균 − 1 (200일선 근사)"}
    df = pd.concat([pd.DataFrame(cols), fr], axis=1).sort_index()
    df = df[df.index >= pd.Period("1990-01", "M")]
    # 미공개 미래 월 제거: Shiller 최신 월은 월중 값(예: 11월 12일 종가)이므로 진행 중인 달은 제외
    today = pd.Timestamp.now(tz="UTC").tz_localize(None).to_period("M")
    df = df[df.index < today]
    df = df[df.index <= sh.index.max()]   # 기준월을 밸류에이션(Shiller) 마지막 완성 월에 맞춤
    df.insert(0, "date", df.index.astype(str))
    price = pd.DataFrame({"date": sh.index.astype(str), "index_level": sh["price"].values,
                          "dividend_yield_pct": (sh["dividend"] / sh["price"] * 100).values,
                          "cpi": sh["cpi"].values})       # 실질 주가·주택가격 계산용(R-zone)
    price = price[pd.PeriodIndex(price["date"], freq="M") < today]   # sh 는 이미 미완성 월 제외
    ff = fr["policy_rate_pct"]
    price["cash_rate_pct"] = ff.reindex(pd.PeriodIndex(price["date"], freq="M")).ffill().values
    return df.reset_index(drop=True), price.reset_index(drop=True), prov


MANUAL_KR = OUT / "manual_kr.csv"
MANUAL_US = OUT / "manual_us.csv"     # 미국: FINRA 마진부채/시총, AAII, 선행 PER 등 수동 보완(v0.5)


def merge_manual(kr: pd.DataFrame, manual_path: Path, market: str = "KR") -> Tuple[pd.DataFrame, list]:
    """사용자가 1차 출처(KRX 정보데이터시스템 PBR, 금감원 보도자료 PF 연체율, FINRA·AAII 등)에서 옮겨 적은 값을 병합.

    규칙: 자동 수집 값이 있는 칸은 덮어쓰지 않는다(원천 우선). 수동 파일도 data_io 검증을 그대로 통과해야 한다.
    """
    from ..data_io import load_frame
    from ..fred import combine
    base, _ = load_frame(kr, market)
    man, rep = load_frame(manual_path, market)
    man = man[(man.index >= base.index.min()) & (man.index <= base.index.max())]   # 기준월(ECOS) 밖 값은 보류
    filled = [c for c in man.columns if c != "date" and man[c].notna().any()]
    merged = combine(base, man) if len(man) else base
    out = merged.drop(columns="date")
    out.insert(0, "date", out.index.astype(str))
    return out.reset_index(drop=True), filled


def merge_krx_breadth(kr: pd.DataFrame, collector=None) -> Tuple[pd.DataFrame, Dict]:
    """KRX Open API(키가 있을 때만) → adv_decl_ratio 열 채우기. 기준월(ECOS) 밖 달은 버린다."""
    from . import krx_openapi as kx
    if collector is None:
        if not kx._key():
            return kr, {"status": "생략(KRX_API_KEY 없음)"}
        collector = kx.Collector(max_calls=kx.MAX_CALLS if REFRESH else 0)
    daily, complete = collector.daily_breadth()
    m = kx.monthly_breadth(daily)
    idx = pd.PeriodIndex(kr["date"], freq="M")
    vals = m["adv_decl_ratio"].reindex(idx)
    out = kr.copy()
    cur = pd.to_numeric(out["adv_decl_ratio"], errors="coerce") if "adv_decl_ratio" in out else pd.Series(np.nan, index=out.index)
    out["adv_decl_ratio"] = cur.where(cur.notna(), vals.to_numpy())
    info = {"source": "KRX Open API sto/stk_bydd_trd(유가증권 일별매매정보)", "note": "월중 일별 상승/하락 종목 수 비율의 평균, 거래정지 제외",
            "calls": collector.calls, "months": int(out["adv_decl_ratio"].notna().sum()), "complete": complete}
    return out, info


def _merge_us_manual(us: pd.DataFrame, uprov: Dict) -> pd.DataFrame:
    if not MANUAL_US.exists():
        return us
    try:
        us, filled = merge_manual(us, MANUAL_US, "US")
        for c in filled:
            uprov[c] = {"source": "사용자 수동 입력(data/real/manual_us.csv)", "note": "1차 출처 확인 책임은 입력자"}
        print("미국 수동 입력 병합:", filled)
    except ValueError as exc:
        print("미국 수동 입력 파일 무시(검증 실패):", exc)
    return us


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    allprov = {"built_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
               "ecos_key": "sample(공개 시험키)" if ecos._key() == "sample" else "user key",
               "refresh": REFRESH}
    if ONLY == "US":                  # ECOS 키 없이 미국만 갱신(한국 파일·출처는 유지)
        old = json.loads((OUT / "provenance.json").read_text(encoding="utf-8")) if (OUT / "provenance.json").exists() else {}
        allprov["KR"] = old.get("KR", {})
        allprov["note"] = "US만 재구축(--us-only). KR 파일은 이전 빌드 그대로."
        us, usp, uprov = build_us()
        us = _merge_us_manual(us, uprov)
        us.to_csv(OUT / "us_monthly.csv", index=False)
        usp.to_csv(OUT / "us_price.csv", index=False)
        allprov["US"] = uprov
        allprov["cache_fallbacks"] = shiller.WARNINGS
        print("US", us.shape, us["date"].iloc[0], us["date"].iloc[-1])
        (OUT / "provenance.json").write_text(json.dumps(allprov, ensure_ascii=False, indent=2), encoding="utf-8")
        return
    kr, krp, kprov = build_kr()
    if MANUAL_KR.exists():
        try:
            kr, filled = merge_manual(kr, MANUAL_KR)
            for c in filled:
                kprov[c] = {"source": "사용자 수동 입력(data/real/manual_kr.csv)", "note": "1차 출처 확인 책임은 입력자"}
            print("수동 입력 병합:", filled)
        except ValueError as exc:
            print("수동 입력 파일 무시(검증 실패):", exc)
    try:
        kr, kinfo = merge_krx_breadth(kr)
    except Exception as exc:   # 키 오류·네트워크 실패 시 시장 폭 없이 진행(원인 기록)
        kinfo = {"status": f"실패: {type(exc).__name__}: {exc}"}
    if "source" in kinfo:
        kprov["adv_decl_ratio"] = kinfo
    print("KRX 시장 폭:", kinfo.get("status") or f"{kinfo['months']}개월(호출 {kinfo['calls']}회" + ("" if kinfo["complete"] else ", 한도로 중단 — 내일 재실행") + ")")
    allprov["krx_breadth"] = {k: v for k, v in kinfo.items()}
    kr.to_csv(OUT / "kr_monthly.csv", index=False)
    krp.to_csv(OUT / "kr_price.csv", index=False)
    allprov["KR"] = kprov
    print("KR", kr.shape, kr["date"].iloc[0], kr["date"].iloc[-1])
    us, usp, uprov = build_us()
    us = _merge_us_manual(us, uprov)
    us.to_csv(OUT / "us_monthly.csv", index=False)
    usp.to_csv(OUT / "us_price.csv", index=False)
    allprov["US"] = uprov
    print("US", us.shape, us["date"].iloc[0], us["date"].iloc[-1])
    allprov["cache_fallbacks"] = ecos.WARNINGS + shiller.WARNINGS + WARN_EXTRA
    if allprov["cache_fallbacks"]:
        print("경고: 일부 원천 갱신 실패로 이전 캐시를 사용했습니다:", len(allprov["cache_fallbacks"]), "건")
    (OUT / "provenance.json").write_text(json.dumps(allprov, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    import sys as _sys
    if "--us-only" in _sys.argv:
        ONLY = "US"
    if "--offline" in _sys.argv:   # 네트워크 없이 캐시만으로 재구성
        REFRESH = False
    main()
