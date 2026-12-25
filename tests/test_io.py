import numpy as np
import pytest
from PIL import Image

from cross3r.io import load_view


def test_centre_crop_and_resize(tmp_path):
    array = np.zeros((200, 300, 3), np.uint8)
    array[:, :50] = 255   # left strip: cropped away
    array[:, 250:] = 255  # right strip: cropped away
    array[:, 50:250] = 100
    path = tmp_path / "wide.png"
    Image.fromarray(array).save(path)
    tensor, info = load_view(path, "ground", size=28)
    assert tuple(tensor.shape) == (3, 28, 28)
    assert tensor.dtype.is_floating_point and float(tensor.min()) >= 0.0 and float(tensor.max()) <= 1.0
    assert info["orig_size"] == [300, 200]
    assert info["crop_box"] == [50, 0, 250, 200]
    assert info["scale"] == pytest.approx(28 / 200)
    assert np.allclose(tensor.numpy(), 100 / 255.0, atol=1.0 / 255.0 + 1e-6)
    assert info["file"] == "wide.png" and info["kind"] == "ground"


def test_exif_orientation(tmp_path):
    image = Image.fromarray(np.zeros((200, 300, 3), np.uint8))
    exif = Image.Exif()
    exif[0x0112] = 6  # rotate 90 degrees clockwise to display
    path = tmp_path / "rotated.jpg"
    image.save(path, exif=exif)
    _, info = load_view(path, "uav", size=14)
    assert info["orig_size"] == [200, 300]
    assert info["crop_box"] == [0, 50, 200, 250]


def test_arguments(tmp_path):
    path = tmp_path / "a.png"
    Image.fromarray(np.zeros((20, 20, 3), np.uint8)).save(path)
    with pytest.raises(ValueError):
        load_view(path, "aerial")
    with pytest.raises(ValueError):
        load_view(path, "ground", size=500)
