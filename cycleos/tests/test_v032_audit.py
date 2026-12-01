"""v0.3.2 감사에서 확정된 결함의 회귀 테스트."""
import json
import numpy as np
import pandas as pd
import pytest
from conftest import ROOT
from cycleos.registry import indicators
from cycleos.sources import build, ecos


def test_requirements_and_bat_are_ascii():
    for f in ("requirements.txt", "run_windows.bat"):
        data = (ROOT / f).read_bytes()
        assert all(b < 128 for b in data), f
    assert (ROOT / "run_windows.bat").read_bytes().count(b"\r\n") >= 10   # CRLF


def test_build_end_is_dynamic_and_refresh_forced(monkeypatch):
    assert build.END == f"{pd.Timestamp.now().year}12" and build.REFRESH is True
    calls = []
    def fake_series(code, cycle, start, end, item1, item2="", item3="", refresh=False):
        calls.append((code, end, refresh))
        idx = pd.period_range("2000-01", "2026-10", freq="M")
        s = pd.Series(np.linspace(1, 2, len(idx)) + 100, index=idx)
        s.attrs.update(source=code, unit="x")
        return s
    monkeypatch.setattr(ecos, "series", fake_series)
    monkeypatch.setattr(ecos, "_key", lambda: "sample")
    df, price, prov = build.build_kr()
    assert calls and all(r is True for _, _, r in calls)
    assert all(e >= f"{pd.Timestamp.now().year}12" for _, e, _ in calls)
    assert df["date"].iloc[-1] == "2026-10"


def test_ecos_refresh_failure_falls_back_to_cache_with_warning(monkeypatch, tmp_path):
    monkeypatch.setattr(ecos, "CACHE", tmp_path)
    monkeypatch.setattr(ecos, "WARNINGS", [])
    monkeypatch.setattr(ecos.time, "sleep", lambda s: None)
    tail = "StatisticSearch/json/kr/1/10/X/M/200001/202612/I"
    import hashlib
    (tmp_path / (hashlib.sha1(tail.encode()).hexdigest()[:20] + ".json")).write_text(json.dumps({"old": 1}), encoding="utf-8")
    def boom(*a, **k):
        raise OSError("offline")
    monkeypatch.setattr(ecos.urllib.request, "urlopen", boom)
    assert ecos._get(tail, refresh=True) == {"old": 1}
    assert len(ecos.WARNINGS) == 1
    with pytest.raises(ecos.EcosError):
        ecos._get("StatisticSearch/json/kr/1/10/NOCACHE", refresh=True)


def test_pf_lag_respects_observed_release_delay():
    pf = [i for i in indicators("KR") if i.key == "pf_arrears_pct"][0]
    assert pf.lag_months >= 4     # 2026-06말 수치가 2026-10-14 보도


def test_app_cache_keys_include_file_mtime():
    src = (ROOT / "app.py").read_text(encoding="utf-8")
    assert "def _load_path(path: str, market: str, mtime: tuple" in src
    assert "_mtime(REAL[m], PRICE[m])" in src
