"""Optional REST API exposing the same pure calculation engine."""
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
import pandas as pd
from risk_engine import RiskSettings, analyse_bars, choose_stop, calculate_position_size

app = FastAPI(title="Stock Risk Manager API", version="0.1.0")

class Bar(BaseModel):
    date: str
    high: float = Field(gt=0)
    low: float = Field(gt=0)
    close: float = Field(gt=0)

class AnalyseRequest(BaseModel):
    symbol: str
    bars: list[Bar]
    min_returns: int = Field(default=60, ge=2, le=250)
    atr_period: int = Field(default=22, ge=2, le=60)

class SizeRequest(BaseModel):
    entry_price: float = Field(gt=0)
    stop_price: float = Field(gt=0)
    account_equity: float = Field(gt=0)
    risk_pct: float = Field(gt=0, le=0.1)
    available_cash: float = Field(ge=0)

@app.get("/health")
def health():
    return {"status": "ok", "version": "0.1.0"}

@app.post("/analyse")
def analyse(payload: AnalyseRequest):
    try:
        cfg = RiskSettings(min_returns=payload.min_returns, atr_period=payload.atr_period)
        df = pd.DataFrame([b.model_dump() for b in payload.bars])
        return analyse_bars(payload.symbol, df, cfg).to_dict()
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

@app.post("/position-size")
def position_size(payload: SizeRequest):
    try:
        cfg = RiskSettings()
        return calculate_position_size(
            entry_price=payload.entry_price, stop_price=payload.stop_price,
            account_equity=payload.account_equity, risk_pct=payload.risk_pct,
            available_cash=payload.available_cash, settings=cfg,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
