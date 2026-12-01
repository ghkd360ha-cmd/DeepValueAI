"""엑셀 '포트폴리오' 시트 → 보유종목 행 변환(순수 함수, 화면·DB와 분리해 테스트 가능).

원본 서식에는 종목코드 열이 없다. 종목명으로 KRX 종목코드를 찾아 채우고,
찾지 못한 종목은 '코드 미확인'으로 남겨 사용자가 확인하게 한다(추측으로 채우지 않는다).
"""
from __future__ import annotations

import re

import pandas as pd


def read_portfolio_sheet(file) -> pd.DataFrame:
    """헤더 행을 '종목명'이 있는 행으로 자동 탐지(서식 위쪽 줄 수가 바뀌어도 동작)."""
    raw = pd.read_excel(file, sheet_name="포트폴리오", header=None)
    hdr = next((i for i in range(min(len(raw), 20)) if "종목명" in raw.iloc[i].astype(str).tolist()), None)
    if hdr is None:
        raise ValueError("'포트폴리오' 시트에서 '종목명' 머리글을 찾지 못했습니다.")
    df = raw.iloc[hdr + 1:].copy()
    df.columns = [str(c).strip() for c in raw.iloc[hdr]]
    return df.reset_index(drop=True)


def to_holding_rows(df: pd.DataFrame, code_map: dict[str, dict] | None = None) -> tuple[list[dict], list[str]]:
    """반환: (저장할 행 목록, 문제 목록). 문제가 하나라도 있으면 호출부는 저장하지 않는 것이 원칙."""
    rows, problems = [], []
    for i, r in df.iterrows():
        name = r.get("종목명")
        if pd.isna(name) or str(name).strip() == "" or str(name).startswith("(예시)"):
            continue
        name = str(name).strip()
        excel_row = i + 1
        try:
            qty = float(r.get("보유수량"))
            avg = float(r.get("평균매입가"))
            cur = float(r.get("현재가"))
        except (TypeError, ValueError):
            problems.append(f"{name}: 보유수량·평균매입가·현재가 중 숫자가 아닌 값")
            continue
        if not (qty >= 0 and qty == int(qty)) or not (avg > 0) or not (cur > 0):
            problems.append(f"{name}: 수량은 0 이상 정수, 평균매입가·현재가는 양수여야 합니다 (데이터 {excel_row}번째 행)")
            continue
        code = r.get("종목코드")
        code = str(code).strip().split(".")[0].zfill(6) if code is not None and not pd.isna(code) else None
        if not (code and re.fullmatch(r"\d{6}", code)):
            hit = (code_map or {}).get(name, {})
            code = hit.get("code")
        account = r.get("계좌")
        rows.append({
            "account": "기본계좌" if account is None or pd.isna(account) else str(account).strip(),
            "symbol": code if code else name, "name": name, "quantity": int(qty), "average_cost": avg,
            "current_price": cur, "logical_stop": _num(r.get("직접 지정 손절가")),
            "stop_mode": "LOGICAL" if _num(r.get("직접 지정 손절가")) else "ATR",
            "fair_value": None, "note": "엑셀 가져오기" + ("" if code else " · 종목코드 미확인"),
            "price_date": None,
        })
    return rows, problems


def _num(v):
    try:
        f = float(v)
        return f if f > 0 else None
    except (TypeError, ValueError):
        return None
