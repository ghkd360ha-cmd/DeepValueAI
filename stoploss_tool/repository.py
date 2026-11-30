"""Small SQLite persistence layer. No secrets or brokerage credentials are stored."""
from __future__ import annotations
import sqlite3
from pathlib import Path
from typing import Any
import pandas as pd

DB_PATH = Path(__file__).with_name("data") / "risk_manager.sqlite3"


def connect(db_path: Path | str = DB_PATH) -> sqlite3.Connection:
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    return conn


def init_db(db_path: Path | str = DB_PATH) -> None:
    with connect(db_path) as con:
        con.executescript("""
        PRAGMA foreign_keys = ON;
        CREATE TABLE IF NOT EXISTS holdings (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            account TEXT NOT NULL DEFAULT '기본계좌',
            symbol TEXT NOT NULL,
            name TEXT NOT NULL,
            quantity INTEGER NOT NULL CHECK(quantity >= 0),
            average_cost REAL NOT NULL CHECK(average_cost > 0),
            current_price REAL NOT NULL CHECK(current_price > 0),
            logical_stop REAL,
            stop_mode TEXT NOT NULL DEFAULT 'ATR',
            fair_value REAL,
            note TEXT,
            updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
            UNIQUE(account, symbol)
        );
        CREATE TABLE IF NOT EXISTS daily_bars (
            symbol TEXT NOT NULL,
            date TEXT NOT NULL,
            high REAL NOT NULL CHECK(high > 0),
            low REAL NOT NULL CHECK(low > 0),
            close REAL NOT NULL CHECK(close > 0),
            PRIMARY KEY(symbol, date)
        );
        CREATE INDEX IF NOT EXISTS idx_daily_bars_symbol_date ON daily_bars(symbol, date);
        """)
        cols = {r[1] for r in con.execute("PRAGMA table_info(daily_bars)").fetchall()}
        for col in ("open", "volume"):      # v0.4 이전 DB 자동 이전: 시가·거래량 열 추가(없으면 NULL)
            if col not in cols:
                con.execute(f"ALTER TABLE daily_bars ADD COLUMN {col} REAL")


def upsert_holding(data: dict[str, Any], db_path: Path | str = DB_PATH) -> None:
    with connect(db_path) as con:
        con.execute("""
        INSERT INTO holdings(account,symbol,name,quantity,average_cost,current_price,logical_stop,stop_mode,fair_value,note,updated_at)
        VALUES(:account,:symbol,:name,:quantity,:average_cost,:current_price,:logical_stop,:stop_mode,:fair_value,:note,CURRENT_TIMESTAMP)
        ON CONFLICT(account,symbol) DO UPDATE SET
          name=excluded.name, quantity=excluded.quantity, average_cost=excluded.average_cost,
          current_price=excluded.current_price, logical_stop=excluded.logical_stop,
          stop_mode=excluded.stop_mode, fair_value=excluded.fair_value,
          note=excluded.note, updated_at=CURRENT_TIMESTAMP
        """, data)


def list_holdings(db_path: Path | str = DB_PATH) -> list[dict[str, Any]]:
    with connect(db_path) as con:
        rows = con.execute("SELECT * FROM holdings ORDER BY account, name").fetchall()
    return [dict(r) for r in rows]


def upsert_bars(bars: pd.DataFrame, db_path: Path | str = DB_PATH) -> int:
    needed = {"symbol", "date", "high", "low", "close"}
    if needed - set(bars.columns):
        raise ValueError(f"필수 열 누락: {', '.join(sorted(needed - set(bars.columns)))}")
    frame = bars.loc[:, ["symbol", "date", "high", "low", "close"]].copy()
    frame["open"] = pd.to_numeric(bars["open"], errors="coerce") if "open" in bars else None
    frame["volume"] = pd.to_numeric(bars["volume"], errors="coerce") if "volume" in bars else None
    # 거래정지일(시가·고가·저가 0): 가격은 종가로 채우고 거래량 0으로 남겨 정지일임을 보존
    stop_day = (frame[["high", "low"]] <= 0).any(axis=1) & (pd.to_numeric(frame["close"], errors="coerce") > 0)
    for c in ("high", "low"):
        frame.loc[stop_day, c] = frame.loc[stop_day, "close"]
    if "open" in bars:
        frame.loc[stop_day | (frame["open"] <= 0), "open"] = frame.loc[stop_day | (frame["open"] <= 0), "close"]
        frame.loc[stop_day, "volume"] = 0
    frame["symbol"] = frame["symbol"].astype(str).str.strip().str.upper()
    frame["date"] = pd.to_datetime(frame["date"], errors="raise").dt.strftime("%Y-%m-%d")
    for c in ("high", "low", "close"):
        frame[c] = pd.to_numeric(frame[c], errors="raise")
    if (frame["symbol"] == "").any() or frame.duplicated(["symbol", "date"]).any():
        raise ValueError("종목코드 공란 또는 같은 종목·거래일 중복 데이터가 있습니다.")
    if (frame[["high", "low", "close"]] <= 0).any().any() or (frame["high"] < frame["low"]).any():
        raise ValueError("가격은 양수이고 고가는 저가 이상이어야 합니다.")
    rows = list(frame.itertuples(index=False, name=None))
    with connect(db_path) as con:
        con.executemany("""
        INSERT INTO daily_bars(symbol,date,high,low,close,open,volume) VALUES(?,?,?,?,?,?,?)
        ON CONFLICT(symbol,date) DO UPDATE SET high=excluded.high,low=excluded.low,close=excluded.close,
          open=excluded.open,volume=excluded.volume
        """, rows)
    return len(rows)


def get_bars(symbol: str, db_path: Path | str = DB_PATH) -> pd.DataFrame:
    with connect(db_path) as con:
        rows = con.execute(
            "SELECT date,open,high,low,close,volume FROM daily_bars WHERE symbol=? ORDER BY date",
            (symbol.strip().upper(),),
        ).fetchall()
    df = pd.DataFrame([dict(r) for r in rows], columns=["date", "open", "high", "low", "close", "volume"])
    if df["open"].isna().any():          # 시가가 없는 행이 하나라도 있으면 시가 없이(다음날 종가 체결) 계산
        df = df.drop(columns="open")
    if df["volume"].isna().any():
        df = df.drop(columns="volume")
    return df


def list_symbols_with_bars(db_path: Path | str = DB_PATH) -> list[str]:
    with connect(db_path) as con:
        rows = con.execute("SELECT DISTINCT symbol FROM daily_bars ORDER BY symbol").fetchall()
    return [r[0] for r in rows]
