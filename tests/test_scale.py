import numpy as np
import pytest
from PIL import Image

from cross3r.io import centre_square, load_view
from cross3r.scale import input_m_per_px, metres_per_unit, metres_per_unit_for, original_m_per_px

SAT_MPP_PRED = 0.0042  # a predicted satellite scale, model units per input pixel


def landscape_satellite(width, height):
    """A landscape test image with structure (so that resizing is not trivial)."""
    rng = np.random.default_rng(1111)
    small = rng.integers(0, 256, size=(8, 12, 3), dtype=np.uint8)
    return Image.fromarray(small).resize((width, height), Image.Resampling.BILINEAR)


def test_crop_factor_landscape():
    # 1200 x 800 px at 0.25 m/px: the centred 800 px square covers 200 m and becomes the 504 px input
    box = centre_square(1200, 800)
    assert box == (200, 0, 1000, 800)
    assert input_m_per_px((1200, 800), box, 504, sat_m_per_px=0.25) == pytest.approx(200.0 / 504)


def test_input_size():
    box = centre_square(1200, 800)
    assert input_m_per_px((1200, 800), box, 518, sat_m_per_px=0.25) == pytest.approx(200.0 / 518)


def test_same_metres_at_two_resolutions(tmp_path):
    big, small = tmp_path / "sat_big.png", tmp_path / "sat_small.png"
    image = landscape_satellite(1200, 800)
    image.save(big)
    image.resize((600, 400), Image.Resampling.LANCZOS).save(small)
    _, info_big = load_view(big, "satellite")
    _, info_small = load_view(small, "satellite")
    a = metres_per_unit_for(info_big, SAT_MPP_PRED, sat_m_per_px=0.25)
    b = metres_per_unit_for(info_small, SAT_MPP_PRED, sat_m_per_px=0.5)
    assert a == pytest.approx(b, rel=1e-12)
    assert a == pytest.approx(200.0 / 504 / SAT_MPP_PRED, rel=1e-12)


def test_width_form_equals_m_per_px_form():
    box = centre_square(1200, 800)
    by_px = input_m_per_px((1200, 800), box, 504, sat_m_per_px=0.25)
    by_width = input_m_per_px((1200, 800), box, 504, sat_width_m=300.0)  # 1200 px x 0.25 m
    assert by_width == pytest.approx(by_px, rel=1e-12)
    assert original_m_per_px((1200, 800), sat_width_m=300.0) == pytest.approx(0.25)


def test_metres_per_unit():
    assert metres_per_unit(0.005, 0.3) == pytest.approx(60.0)
    with pytest.raises(ValueError):
        metres_per_unit(0.0, 0.3)


def test_exactly_one_resolution():
    with pytest.raises(ValueError):
        original_m_per_px((100, 100))
    with pytest.raises(ValueError):
        original_m_per_px((100, 100), sat_m_per_px=0.3, sat_width_m=30.0)
