"""KRX Open API 시장 폭 수집기: 실제 샘플 응답 형식, 캐시·한도, 월 집계, 빌드 병합, 키 비저장."""
import json
from datetime import date

import numpy as np
import pandas as pd
import pytest
from conftest import ROOT

from cycleos.sources import krx_openapi as kx
from cycleos.sources.build import merge_krx_breadth

SAMPLE = json.loads((ROOT / "tests" / "fixtures" / "krx_stk_bydd_trd_sample.json").read_text(encoding="utf-8"))
FAKE_KEY = "TESTKEY_DO_NOT_STORE_123"


def test_breadth_on_real_sample_format():
    up, down, ratio = kx.breadth_of_day(SAMPLE["OutBlock_1"])     # 공식 샘플 URL 응답(2020-04-14, 10행)
    assert (up, down) == (8, 2) and ratio == 4.0


def test_breadth_excludes_halted_and_flat():
    rows = [{"FLUC_RT": "1.0", "ACC_TRDVOL": "10"}, {"FLUC_RT": "-2.0", "ACC_TRDVOL": "5"},
            {"FLUC_RT": "0.00", "ACC_TRDVOL": "5"}, {"FLUC_RT": "-3.0", "ACC_TRDVOL": "0"}]
    assert kx.breadth_of_day(rows) == (1, 1, 1.0)
    assert kx.breadth_of_day([]) is None


def _fake_fetch(calls):
    def f(url, key):
        assert key == FAKE_KEY
        calls.append(url)
        d = url.split("basDd=")[1]
        if pd.Timestamp(d).day == 1:          # 매월 1일은 휴일로 가정(빈 응답)
            return {"OutBlock_1": []}
        up = 6 if pd.Timestamp(d).month % 2 else 3
        return {"OutBlock_1": [{"FLUC_RT": "1", "ACC_TRDVOL": "1"}] * up + [{"FLUC_RT": "-1", "ACC_TRDVOL": "1"}] * 3}
    return f


def test_collector_caches_and_respects_call_limit(tmp_path):
    calls = []
    c = kx.Collector(FAKE_KEY, _fake_fetch(calls), cache=tmp_path, max_calls=10, pause=0)
    daily, complete = c.daily_breadth(date(2020, 1, 1), date(2020, 1, 31))
    assert not complete and c.calls == 10
    c2 = kx.Collector(FAKE_KEY, _fake_fetch(calls), cache=tmp_path, max_calls=1000, pause=0)
    daily, complete = c2.daily_breadth(date(2020, 1, 1), date(2020, 1, 31))
    assert complete and c2.calls == 23 - 10                 # 캐시된 10일은 다시 부르지 않음(1월 평일 23일)
    blob = " ".join(p.read_text() + p.name for p in tmp_path.rglob("*") if p.is_file())
    assert FAKE_KEY not in blob                              # 캐시에 키 없음


def test_monthly_breadth_requires_min_days():
    days = pd.bdate_range("2020-01-01", "2020-02-05")
    daily = pd.DataFrame({"day": days, "up": 1, "down": 1, "ratio": np.where(days.month == 1, 2.0, 1.0)})
    m = kx.monthly_breadth(daily)
    assert m.loc[pd.Period("2020-01", "M"), "adv_decl_ratio"] == 2.0
    assert np.isnan(m.loc[pd.Period("2020-02", "M"), "adv_decl_ratio"])   # 4일뿐 → 비움


def test_build_merge_fills_only_within_asof(tmp_path):
    calls = []
    c = kx.Collector(FAKE_KEY, _fake_fetch(calls), cache=tmp_path, max_calls=1000, pause=0)
    c.daily_breadth = lambda: (pd.DataFrame({"day": pd.bdate_range("2020-01-01", "2020-03-31"), "up": 1, "down": 1, "ratio": 1.5}), True)
    kr = pd.DataFrame({"date": ["2020-01", "2020-02"], "adv_decl_ratio": [np.nan, 9.9]})
    out, info = merge_krx_breadth(kr, c)
    assert list(out["adv_decl_ratio"]) == [1.5, 9.9]        # 기존 값 보존, 기준월 밖(2020-03) 미사용
    assert info["complete"] and info["months"] == 2


def test_no_key_is_skipped(monkeypatch):
    monkeypatch.delenv("KRX_API_KEY", raising=False)
    kr = pd.DataFrame({"date": ["2020-01"], "adv_decl_ratio": [np.nan]})
    out, info = merge_krx_breadth(kr)
    assert "생략" in info["status"]
    with pytest.raises(kx.KrxError, match="KRX_API_KEY"):
        kx.Collector()


def test_unauthorized_response_raises():
    def bad(url, key):
        raise kx.KrxError('HTTP 401: {"respMsg":"Unauthorized Key","respCode":"401"}')
    c = kx.Collector(FAKE_KEY, bad, cache=ROOT / "nonexistent_cache_dir", pause=0)
    with pytest.raises(kx.KrxError, match="401"):
        c.daily_breadth(date(2020, 1, 2), date(2020, 1, 2))
