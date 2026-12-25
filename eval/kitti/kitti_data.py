"""KITTI test pairs for cross-view localisation: a left colour camera image and the satellite image around it.

The pairs are those of the KITTI cross-view benchmark of Shi and Li, "Beyond Cross-view Image Retrieval: Highly Accurate
Vehicle Localization Using Satellite Image" (2022, https://github.com/YujiaoShi/HighlyAccurate). Each line of its
split files (dataLoader/test1_files.txt, dataLoader/test2_files.txt) names one frame and three numbers in [-1, 1]:

    <date>/<drive>/<frame>.png <ahead> <left> <theta>

The satellite tile of the frame (centred on its GPS position) is turned so that the vehicle heading points to the image
right and moved so that the left colour camera sits at the image centre; it is then moved so that the camera lies
(ahead * 20) m in front of and (left * 20) m to the left of the centre, turned counter-clockwise by (theta * 180)
degrees and centre-cropped. The heading is therefore unknown to the model, and the camera lies up to 20 m from the
satellite centre along and across the heading. The geometry and its constants (the satellite ground sampling at KITTI's
latitude, the offset of the left colour camera from the GPS antenna, the camera height) follow that benchmark; this file
is an independent implementation of it. The split files and the satellite tiles are not part of this repository.

Expected layout (KITTI raw data, synced and rectified, stored by date, plus the benchmark's satellite tiles):

    KITTI_ROOT/raw_data/<date>/calib_cam_to_cam.txt
    KITTI_ROOT/raw_data/<date>/<drive>/image_02/data/<frame>.png
    KITTI_ROOT/raw_data/<date>/<drive>/oxts/data/<frame>.txt
    KITTI_ROOT/satmap/<date>/<drive>/<frame>.png

World frame of the ground-truth poses: the satellite camera at the origin, x = image right of the satellite input, y =
image up, z = up from the ground; camera-to-world matrices with OpenCV camera axes (x right, y down, z forward).
"""
import hashlib
from pathlib import Path

import numpy as np
import torch
from PIL import Image

# Known split files of the benchmark (dataLoader/ of HighlyAccurate): sha256 -> (name, number of pairs).
KNOWN_SPLITS = {
    "3bb6920747144ecc41bfa73f5c4964bc4efedc53f136dc9cf3df4a9b24b9a7a5": ("test1", 3773),
    "424304901beb11071d88050718eb06d7947757dc798f9a0f79b5bb8f45ce2472": ("test2", 7542),
}

# Input forms: (height, width) of both views (the network takes views of one size, satellite included).
FORMS = {
    "paper": (252, 504),
    "square": (504, 504),
    "pad55": (504, 504),
    "pad81": (504, 504),
}
FORM_HELP = {
    "paper": "both views 252 x 504: ground resized to height 252 (aspect kept), centre 504 columns (about 55 deg "
             "horizontal field of view); satellite the centre 252 x 504 of the 512 window",
    "square": "both views 504 x 504: ground resized to height 504 (aspect kept), centre 504 x 504 (the centre square "
              "of the image, about 29 deg); satellite the centre 504 x 504 of the 512 window",
    "pad55": "both views 504 x 504: the 252 x 504 ground of 'paper' (about 55 deg) padded above and below; satellite "
             "as 'square'",
    "pad81": "both views 504 x 504: the whole ground image resized to width 504 (aspect kept, about 81 deg) and padded "
             "above and below; satellite as 'square'",
}
# Padding of the pad forms, in image space (0 = black). The training images were cropped, never padded, so padded
# ground views lie outside the training distribution.
PAD_VALUE = 0

GROUND_SUBDIR = "image_02/data"     # official left colour images (rectified)
SAT_WINDOW = 512                    # satellite window of the benchmark, cut from the centre of the turned tile
SHIFT_RANGE_M = 20.0                # largest offset of the camera from the satellite centre, along and across heading
ROTATION_RANGE_DEG = 180.0          # largest turn of the satellite image
CAMERA_GPS_OFFSET_M = (1.08, 0.26)  # left colour camera relative to the GPS antenna (KITTI sensor setup), in metres
CAMERA_HEIGHT_M = 1.65              # height of the cameras above the road (KITTI sensor setup)
SAT_CAMERA_HEIGHT_M = 100.0         # height of the synthetic satellite camera; does not enter any metric
KITTI_LATITUDE = 49.015             # reference latitude of KITTI (Karlsruhe)
SAT_ZOOM = 18                       # Web-Mercator zoom level of the tiles, fetched at scale 2


def satellite_m_per_px():
    """Ground metres per pixel of the satellite tiles: the Web-Mercator resolution at zoom 0 (156543.03392 m/px at the
    equator) times cos(latitude), over 2^zoom, halved for scale-2 tiles (about 0.196 m/px)."""
    m_per_px = 156543.03392 * np.cos(KITTI_LATITUDE * np.pi / 180.0) / (2 ** SAT_ZOOM)
    return float(m_per_px / 2)


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def check_split(path, allow_mismatch=False):
    """{"name", "sha256", "pairs"} of a split file. A file whose sha256 is not one of KNOWN_SPLITS is refused
    (ValueError) unless allow_mismatch; its name is then "unknown"."""
    sha = file_sha256(path)
    if sha in KNOWN_SPLITS:
        name, pairs = KNOWN_SPLITS[sha]
        return {"name": name, "sha256": sha, "pairs": pairs}
    if not allow_mismatch:
        known = ", ".join(f"{n} {s[:16]}..." for s, (n, _) in KNOWN_SPLITS.items())
        raise ValueError(f"{path}: sha256 {sha} is not a known split file ({known}); use test1_files.txt or "
                         "test2_files.txt of HighlyAccurate's dataLoader/, or pass --allow-split-mismatch")
    return {"name": "unknown", "sha256": sha, "pairs": None}


def read_split(path):
    """[(file_name, ahead, left, theta)] of a split file."""
    pairs = []
    for number, line in enumerate(Path(path).read_text().splitlines(), 1):
        fields = line.split()
        if not fields:
            continue
        if len(fields) != 4:
            raise ValueError(f"{path}:{number}: expected '<frame> <ahead> <left> <theta>', got {line!r}")
        pairs.append((fields[0], float(fields[1]), float(fields[2]), float(fields[3])))
    return pairs


def read_intrinsics(calib_path):
    """(fx, fy, cx, cy) of the rectified left colour camera (P_rect_02 of calib_cam_to_cam.txt)."""
    with open(calib_path) as fh:
        for line in fh:
            if line.startswith("P_rect_02:"):
                p = [float(v) for v in line.split(":", 1)[1].split()]
                return p[0], p[5], p[2], p[6]
    raise ValueError(f"no P_rect_02 in {calib_path}")


def read_heading(oxts_path):
    """Vehicle yaw in radians (field 6 of the OXTS record: 0 = east, counter-clockwise positive)."""
    with open(oxts_path) as fh:
        return float(fh.readline().split()[5])


def centre_crop(image, width, height):
    """(the centred width x height window of a PIL image, its (left, top)). Offsets are rounded half to even (Python's
    round), as torchvision's center_crop does."""
    w, h = image.size
    if width > w or height > h:
        raise ValueError(f"cannot crop {width} x {height} from a {w} x {h} image")
    left, top = int(round((w - width) / 2.0)), int(round((h - height) / 2.0))
    return image.crop((left, top, left + width, top + height)), (left, top)


def satellite_view(tile, heading, ahead, left, theta, m_per_px, height, width):
    """The satellite input (PIL, width x height) for one pair. Each step resamples once, in this order, as the
    benchmark does: the turns use nearest-neighbour sampling, the shifts bilinear sampling, the empty corners are black.

    tile: the satellite tile (RGB); heading: vehicle yaw (radians); ahead, left, theta: the split file's numbers.
    """
    # turn so that the vehicle heading points to the image right
    image = tile.rotate(-heading / np.pi * 180, resample=Image.Resampling.NEAREST)
    # move the left colour camera to the centre (an affine map samples the source at (x + dx, y + dy))
    dx, dy = CAMERA_GPS_OFFSET_M[0] / m_per_px, CAMERA_GPS_OFFSET_M[1] / m_per_px
    image = image.transform(image.size, Image.Transform.AFFINE, (1, 0, dx, 0, 1, dy),
                            resample=Image.Resampling.BILINEAR)
    # move the camera (ahead * 20) m forward (image right) and (left * 20) m to the left (image up)
    shift_px = SHIFT_RANGE_M / m_per_px
    image = image.transform(image.size, Image.Transform.AFFINE, (1, 0, -ahead * shift_px, 0, 1, left * shift_px),
                            resample=Image.Resampling.BILINEAR)
    # turn counter-clockwise by (theta * 180) degrees
    image = image.rotate(theta * ROTATION_RANGE_DEG, resample=Image.Resampling.NEAREST)
    image, _ = centre_crop(image, SAT_WINDOW, SAT_WINDOW)
    image, _ = centre_crop(image, width, height)
    return image


def fit_height(image, intrinsics, height, width):
    """Resize to the given height keeping the aspect (bilinear), then keep the centre width columns (the resized image
    must be at least width wide, as KITTI's are; centre_crop refuses a narrower one). Returns (image, (fx, fy, cx, cy)
    in output pixels, content box)."""
    fx, fy, cx, cy = intrinsics
    w, h = image.size
    scale = float(height) / float(h)
    new_w = int(round(w * scale))
    resized = image.resize((new_w, height), Image.Resampling.BILINEAR)
    out, (x0, _) = centre_crop(resized, width, height)
    return out, (fx * scale, fy * scale, cx * scale - x0, cy * scale), (0, 0, width, height)


def fit_width(image, intrinsics, height, width):
    """Resize to the given width keeping the aspect (bilinear) and pad above and below to height (centred).
    Returns (image, (fx, fy, cx, cy) in output pixels, content box)."""
    fx, fy, cx, cy = intrinsics
    w, h = image.size
    scale = float(width) / float(w)
    new_h = int(round(h * scale))
    if new_h > height:
        raise ValueError(f"a {w} x {h} image resized to width {width} is taller than {height}")
    resized = image.resize((width, new_h), Image.Resampling.BILINEAR)
    out = Image.new("RGB", (width, height), (PAD_VALUE,) * 3)
    top = (height - new_h) // 2
    out.paste(resized, (0, top))
    return out, (fx * scale, fy * scale, cx * scale, cy * scale + top), (0, top, width, top + new_h)


def pad_vertically(image, intrinsics, box, height):
    """Pad a ground view above and below to height (centred). Returns (image, intrinsics, content box)."""
    fx, fy, cx, cy = intrinsics
    w, h = image.size
    top = (height - h) // 2
    out = Image.new("RGB", (w, height), (PAD_VALUE,) * 3)
    out.paste(image, (0, top))
    return out, (fx, fy, cx, cy + top), (box[0], box[1] + top, box[2], box[3] + top)


def ground_view(image, intrinsics, form):
    """The ground input of a form (see FORM_HELP): (PIL image, (fx, fy, cx, cy) in output pixels, content box
    (left, top, right, bottom) of the image pixels, the rest being padding)."""
    height, width = FORMS[form]
    if form in ("paper", "square"):
        return fit_height(image, intrinsics, height, width)
    if form == "pad55":
        narrow, k, box = fit_height(image, intrinsics, *FORMS["paper"])
        return pad_vertically(narrow, k, box, height)
    if form == "pad81":
        return fit_width(image, intrinsics, height, width)
    raise ValueError(f"unknown form {form!r}; use one of {sorted(FORMS)}")


def field_of_view(intrinsics, box):
    """(horizontal, vertical) field of view in degrees of the image pixels inside box, from the focal lengths
    (eval_kitti.py records the horizontal one of each date in the run's settings)."""
    fx, fy = intrinsics[0], intrinsics[1]
    w, h = box[2] - box[0], box[3] - box[1]
    return float(np.degrees(2 * np.arctan(w / 2.0 / fx))), float(np.degrees(2 * np.arctan(h / 2.0 / fy)))


def ground_truth_poses(ahead, left, theta_deg):
    """Camera-to-world matrices [2, 4, 4] float32 of the satellite and the ground camera (see the module docstring)."""
    x0, y0 = ahead * SHIFT_RANGE_M, left * SHIFT_RANGE_M        # camera before the turn: x forward, y left
    theta = float(np.deg2rad(theta_deg))
    c, s = np.cos(theta), np.sin(theta)
    x, y = c * x0 - s * y0, s * x0 + c * y0                      # turned counter-clockwise with the image
    sat = np.eye(4, dtype=np.float32)
    sat[:3, :3] = np.diag([1.0, -1.0, -1.0])                     # looking down, image y = world -y
    sat[:3, 3] = (0.0, 0.0, SAT_CAMERA_HEIGHT_M)
    forward = np.array([c, s, 0.0], dtype=np.float32)
    down = np.array([0.0, 0.0, -1.0], dtype=np.float32)
    right = np.array([s, -c, 0.0], dtype=np.float32)            # down x forward
    grd = np.eye(4, dtype=np.float32)
    grd[:3, :3] = np.stack([right, down, forward], axis=1)
    grd[:3, 3] = (x, y, CAMERA_HEIGHT_M)
    return torch.from_numpy(np.stack([sat, grd]))


def to_tensor(image):
    """[3, H, W] float32 in [0, 1] of a PIL RGB image."""
    return torch.from_numpy(np.asarray(image, dtype=np.float32) / 255.0).permute(2, 0, 1).contiguous()


class KittiPairs:
    """The pairs of one split file in one input form.

    kitti_root: folder holding raw_data/ and satmap/; split_file: test1_files.txt or test2_files.txt (sha256 checked,
    see check_split); form: a key of FORMS; ground_root, ground_subdir: the ground images are read from
    ground_root/<date>/<drive>/<ground_subdir>/<frame>.png (default kitti_root/raw_data and image_02/data, the official
    images). Calibration and OXTS are always read from kitti_root/raw_data.

    pairs[i] is a dict: images [2, 3, H, W] float32 in [0, 1] (satellite, ground), camera2world [2, 4, 4] float32,
    sat_m_per_px (metres per pixel of the satellite input), ground_intrinsics (fx, fy, cx, cy), ground_box (content box
    of the ground input), file_name, idx, ahead, left, theta_deg, heading.
    """

    def __init__(self, kitti_root, split_file, form="paper", ground_root=None, ground_subdir=GROUND_SUBDIR,
                 allow_split_mismatch=False):
        if form not in FORMS:
            raise ValueError(f"unknown form {form!r}; use one of {sorted(FORMS)}")
        self.root = Path(kitti_root)
        self.raw = self.root / "raw_data"
        self.ground_root = Path(ground_root) if ground_root else self.raw
        self.ground_subdir = ground_subdir
        self.form = form
        self.size = FORMS[form]
        self.split = check_split(split_file, allow_split_mismatch)
        self.pairs = read_split(split_file)
        if self.split["pairs"] is not None and len(self.pairs) != self.split["pairs"]:
            raise ValueError(f"{split_file}: {len(self.pairs)} pairs, expected {self.split['pairs']}")
        # metres per satellite pixel: rounded to float32 for the scoring (the item's sat_m_per_px), float64 for the
        # image shifts of satellite_view
        self.score_m_per_px = float(np.float32(satellite_m_per_px()))
        self.shift_m_per_px = satellite_m_per_px()
        self._intrinsics = {}

    def __len__(self):
        return len(self.pairs)

    def paths(self, idx):
        file_name = self.pairs[idx][0]
        date, drive, frame = file_name.split("/")
        return {
            "satellite": self.root / "satmap" / file_name,
            "ground": self.ground_root / date / drive / self.ground_subdir / frame,
            "oxts": self.raw / date / drive / "oxts" / "data" / (Path(frame).stem + ".txt"),
            "calib": self.raw / date / "calib_cam_to_cam.txt",
        }

    def intrinsics(self, idx):
        calib = self.paths(idx)["calib"]
        if calib not in self._intrinsics:
            self._intrinsics[calib] = read_intrinsics(calib)
        return self._intrinsics[calib]

    def __getitem__(self, idx):
        file_name, ahead, left, theta = self.pairs[idx]
        paths = self.paths(idx)
        with Image.open(paths["satellite"]) as opened:
            tile = opened.convert("RGB")
        with Image.open(paths["ground"]) as opened:
            ground = opened.convert("RGB")
        heading = read_heading(paths["oxts"])
        height, width = self.size
        sat = satellite_view(tile, heading, ahead, left, theta, self.shift_m_per_px, height, width)
        grd, k, box = ground_view(ground, self.intrinsics(idx), self.form)
        theta_deg = theta * ROTATION_RANGE_DEG
        return {
            "images": torch.stack([to_tensor(sat), to_tensor(grd)]),
            "camera2world": ground_truth_poses(ahead, left, theta_deg),
            "sat_m_per_px": self.score_m_per_px,
            "ground_intrinsics": tuple(float(v) for v in k),
            "ground_box": tuple(int(v) for v in box),
            "file_name": file_name,
            "idx": int(idx),
            "ahead": ahead,
            "left": left,
            "theta_deg": theta_deg,
            "heading": heading,
        }
