"""GPU smoke test of the released weights (manual): set CROSS3R_WEIGHTS to the weights folder and run
    CROSS3R_WEIGHTS=/path/to/weights python -m pytest tests/parity -q
Skipped without CROSS3R_WEIGHTS or CUDA."""
import os

import numpy as np
import pytest
import torch

from cross3r import Cross3R

WEIGHTS = os.environ.get("CROSS3R_WEIGHTS")
pytestmark = pytest.mark.skipif(not WEIGHTS or not torch.cuda.is_available(), reason="needs CROSS3R_WEIGHTS and CUDA")


def synthetic_views(size=504):
    rng = np.random.default_rng(1111)
    views = []
    for i, kind in enumerate(["ground", "satellite", "uav"]):
        small = torch.from_numpy(rng.random((1, 3, 9, 9), dtype=np.float32))
        image = torch.nn.functional.interpolate(small, size=(size, size), mode="bilinear", align_corners=False)[0]
        views.append((image.clamp(0, 1), {"kind": kind, "file": f"{i}.png", "size": size}))
    return views


@pytest.fixture(scope="module")
def model():
    return Cross3R.from_pretrained(WEIGHTS, "cuda")


def test_predict_shapes_and_determinism(model):
    views = synthetic_views()
    a = model.predict(views)
    b = model.predict(views)
    assert a["kinds"] == ["ground", "satellite", "uav"]
    assert a["points"].shape == (3, 504, 504, 3) and a["camera_poses"].shape == (3, 4, 4)
    for key in ("points", "local_points", "camera_poses", "sat_mpp"):
        assert np.isfinite(a[key]).all()
        assert np.array_equal(a[key], b[key]), key
    assert 1e-4 <= a["sat_mpp"][1] <= 0.05
    R = a["camera_poses"][:, :3, :3]
    assert np.allclose(R @ R.transpose(0, 2, 1), np.eye(3), atol=1e-4)
    assert (a["local_points"][[0, 2]][..., 2] > 0).all()


def test_order_follows_input(model):
    views = synthetic_views()
    a = model.predict(views)
    b = model.predict([views[1], views[0], views[2]])  # satellite first already: the same network input
    assert np.array_equal(a["points"][[1, 0, 2]], b["points"])
