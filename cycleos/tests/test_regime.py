import pytest
from cycleos.regime import REGIMES, classify, counter_evidence, cycle_warnings, persistence, regime_history


@pytest.mark.parametrize("h,s,code", [
    (80, 20, "OPTIMISM"), (65, 64.99, "OPTIMISM"), (65, 65, "OVERHEAT_CRACK"),
    (50, 99, "STRESS_RISING"), (64.9, 99, "STRESS_RISING"), (40, 65, "STRESS_RISING"),
    (39.9, 65, "FEAR_DELEVERAGING"), (20, 80, "FEAR_DELEVERAGING"),
    (20, 20, "COLD_CALM"), (39.9, 39.9, "COLD_CALM"), (20, 40, "PESSIMISM_WATCH"), (20, 64.9, "PESSIMISM_WATCH"),
    (40, 39.9, "NEUTRAL"), (64.9, 64.9, "NEUTRAL"), (0, 0, "COLD_CALM"), (100, 100, "OVERHEAT_CRACK"),
])
def test_all_regions_and_boundaries(h, s, code):
    assert classify(h, s).code == code


def test_v01_regression_high_stress_is_not_neutral():
    assert classify(50, 99).code != "NEUTRAL"


@pytest.mark.parametrize("h,s", [(None, 50), (50, None), (None, None), (float("nan"), 50), (50, float("nan"))])
def test_insufficient(h, s):
    assert classify(h, s).code == "INSUFFICIENT"


def test_custom_thresholds_and_validation():
    assert classify(55, 10, lo=30, hi=50).code == "OPTIMISM"
    with pytest.raises(ValueError):
        classify(50, 50, lo=60, hi=50)


def test_every_regime_has_text_and_dial_range():
    for r in REGIMES.values():
        assert r.label and r.stance and r.caution and r.invalidation and r.chapters
        assert r.dial is None or -2 <= r.dial <= 2


def test_history_and_persistence():
    codes = regime_history([80, 80, float("nan"), 80, 80, 80], [10, 10, 10, 10, 10, 10])
    assert codes[2] == "INSUFFICIENT" and persistence(codes) == 3
    assert persistence([]) == 0


def test_counter_evidence():
    rows = [{"지표": "A", "백분위": 20.0, "축": "밸류에이션"}, {"지표": "B", "백분위": 90.0, "축": "밸류에이션"},
            {"지표": "C", "백분위": 10.0, "축": "신용 스트레스(부실)"}, {"지표": "D", "백분위": None, "축": "추세"}]
    assert [x[0] for x in counter_evidence(rows, 80)] == ["A"]
    assert [x[0] for x in counter_evidence(rows, 20)] == ["B"]
    assert counter_evidence(rows, None) == []


def test_cycle_warnings():
    w = cycle_warnings(25, 67, 99)
    assert any("이익 정점" in x and "과소평가" in x for x in w)
    assert any("임계값 65" in x for x in w)          # 스트레스 67
    assert any("임계값 65" in x for x in cycle_warnings(64.5, 58, 60))
    assert cycle_warnings(50, 50, 50) == []
    assert cycle_warnings(None, None, None) == []
