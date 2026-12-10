import pytest

from s2a.hbm import bandwidth_bytes_per_s, hbm_bandwidth, pins_needed, symbol_rate_gbaud


def test_h200_six_hbm3e_stacks():
    # Six 1,024-bit stacks at ~6.25 Gb/s per pin is ~4.8 TB/s.
    assert hbm_bandwidth(6, 1024, 6.25) == pytest.approx(4.8e12)


def test_hbm4_stack():
    # JEDEC HBM4: 2,048-bit interface at up to 8 Gb/s per pin is ~2 TB/s per stack.
    assert hbm_bandwidth(1, 2048, 8) == pytest.approx(2.048e12)


def test_gddr7_device():
    # A 32-bit GDDR7 device at 48 Gb/s per pin is 192 GB/s.
    assert bandwidth_bytes_per_s(32, 48) == pytest.approx(192e9)


def test_wide_beats_fast():
    # Reaching H200-class bandwidth at GDDR7-class pin speeds still needs ~800 pins;
    # at HBM speeds it needs ~6,000. HBM accepts more pins to keep each one slower.
    assert pins_needed(4.8e12, 48) == 800
    assert pins_needed(4.8e12, 6.25) == 6144


def test_pam_lowers_symbol_rate():
    assert symbol_rate_gbaud(24, "pam4") == 12
    assert symbol_rate_gbaud(48, "pam3") == 32
    with pytest.raises(ValueError):
        symbol_rate_gbaud(10, "pam8")
