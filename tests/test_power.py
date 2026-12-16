import pytest

from s2a.power import kwh_per_million_tokens, rack_kw, racks_supported, tokens_per_joule


def test_nvl72_class_rack():
    # 72 GPUs at ~1.2 kW plus ~40% overhead lands near the published 120 kW.
    assert rack_kw(72, 1200) == pytest.approx(120.96)


def test_facility_racks():
    assert racks_supported(100, 120, pue=1.2) == 694
    assert racks_supported(100, 20, pue=1.2) == 4166  # old 20 kW racks


def test_tokens_per_joule_and_energy():
    assert tokens_per_joule(10_000, 1000) == 10
    assert kwh_per_million_tokens(10_000, 1000) == pytest.approx(1e6 / 10 / 3.6e6)


def test_pue_must_be_at_least_one():
    with pytest.raises(ValueError):
        racks_supported(1, 1, pue=0.9)
