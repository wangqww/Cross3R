"""Loading input views: EXIF orientation applied, centre square crop, resize to the network input size."""
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps

SATELLITE = "satellite"
VIEW_KINDS = (SATELLITE, "ground", "uav")
DEFAULT_SIZE = 504
PATCH_SIZE = 14


def centre_square(width, height):
    """(left, top, right, bottom) of the largest centred square of a width x height image."""
    side = min(width, height)
    left, top = (width - side) // 2, (height - side) // 2
    return left, top, left + side, top + side


def load_view(path, kind, size=DEFAULT_SIZE):
    """One input view: (image tensor [3, size, size] float32 in [0, 1], info).

    path: an image file (or a PIL image); kind: "satellite", "ground" or "uav". The image is turned upright by its
    EXIF orientation, cropped to its centred square and resized (Lanczos) to size x size (a multiple of 14).
    info: {"kind", "file", "path", "orig_size": [w, h] (after EXIF orientation), "crop_box": [left, top, right,
    bottom] in original pixels, "scale": size / crop side, "size"}.
    """
    if kind not in VIEW_KINDS:
        raise ValueError(f"kind must be one of {VIEW_KINDS}, got {kind!r}")
    if size % PATCH_SIZE or size <= 0:
        raise ValueError(f"size must be a positive multiple of {PATCH_SIZE}, got {size}")
    if isinstance(path, Image.Image):
        image, name, full = path, None, None
        image = ImageOps.exif_transpose(image).convert("RGB")
    else:
        with Image.open(path) as opened:
            image = ImageOps.exif_transpose(opened).convert("RGB")
        name, full = Path(path).name, str(path)
    width, height = image.size
    box = centre_square(width, height)
    image = image.crop(box).resize((size, size), Image.Resampling.LANCZOS)
    array = np.asarray(image, dtype=np.float32) / 255.0
    tensor = torch.from_numpy(array).permute(2, 0, 1).contiguous()
    info = {"kind": kind, "file": name, "path": full, "orig_size": [width, height], "crop_box": list(box),
            "scale": size / (box[2] - box[0]), "size": size}
    return tensor, info
