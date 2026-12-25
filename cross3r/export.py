"""Outputs: the point cloud (PLY), the cameras (cameras.json) and an overview picture.

Output frame. With a satellite view: origin at the centre of the satellite input image, on the local ground level
(the 90th percentile of the satellite view's depth: streets and open ground are its far end); x towards the
satellite image's right, y towards its top, z up; metres when the satellite's ground resolution is given, model units
otherwise. Without a satellite view: the camera frame of the first view (OpenCV axes: x right, y down, z forward),
model units. Camera poses are camera-to-world in that frame, camera axes OpenCV (x right, y down, z forward).
"""
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .io import SATELLITE

FLIP_SATELLITE = np.diag([1.0, -1.0, -1.0])  # satellite camera axes (x right, y down, z down) -> x right, y up, z up
GROUND_PERCENTILE = 90
GROUND_WINDOW = 21
VIEW_COLOURS = [(230, 57, 70), (29, 120, 230), (245, 180, 0), (155, 80, 210), (40, 170, 90), (240, 120, 30)]
SATELLITE_COLOUR = (255, 255, 255)


# ----------------------------------------------------------------------------------------------------------------
# PLY
# ----------------------------------------------------------------------------------------------------------------

PLY_DTYPE = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("red", "u1"), ("green", "u1"), ("blue", "u1")])


def write_ply(path, xyz, rgb):
    """Binary little-endian PLY: one vertex per point, float32 x y z and uint8 red green blue."""
    xyz = np.asarray(xyz, dtype=np.float32).reshape(-1, 3)
    rgb = np.asarray(rgb, dtype=np.uint8).reshape(-1, 3)
    if len(xyz) != len(rgb):
        raise ValueError(f"{len(xyz)} points but {len(rgb)} colours")
    vertices = np.empty(len(xyz), dtype=PLY_DTYPE)
    vertices["x"], vertices["y"], vertices["z"] = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    vertices["red"], vertices["green"], vertices["blue"] = rgb[:, 0], rgb[:, 1], rgb[:, 2]
    header = ("ply\nformat binary_little_endian 1.0\n"
              f"element vertex {len(xyz)}\n"
              "property float x\nproperty float y\nproperty float z\n"
              "property uchar red\nproperty uchar green\nproperty uchar blue\n"
              "end_header\n")
    with open(path, "wb") as handle:
        handle.write(header.encode("ascii"))
        handle.write(vertices.tobytes())


def read_ply(path):
    """(xyz float32 [M, 3], rgb uint8 [M, 3]) of a PLY written by write_ply."""
    data = Path(path).read_bytes()
    end = data.index(b"end_header\n") + len(b"end_header\n")
    header = data[:end].decode("ascii").splitlines()
    if header[1] != "format binary_little_endian 1.0":
        raise ValueError(f"{path}: not a binary little-endian PLY")
    count = next(int(line.split()[2]) for line in header if line.startswith("element vertex"))
    vertices = np.frombuffer(data[end:], dtype=PLY_DTYPE, count=count)
    xyz = np.stack([vertices["x"], vertices["y"], vertices["z"]], axis=1)
    rgb = np.stack([vertices["red"], vertices["green"], vertices["blue"]], axis=1)
    return xyz, rgb


# ----------------------------------------------------------------------------------------------------------------
# Frames and cameras
# ----------------------------------------------------------------------------------------------------------------

def ground_depth(sat_depth):
    """Ground level of a satellite depth map (model units): its GROUND_PERCENTILE-th percentile."""
    return float(np.nanpercentile(sat_depth, GROUND_PERCENTILE))


def local_ground_depth(sat_depth, u, v, fallback):
    """Ground level under satellite pixel (u, v): the GROUND_PERCENTILE-th percentile of the satellite depth in a
    GROUND_WINDOW x GROUND_WINDOW window there; fallback when (u, v) is outside the image."""
    H, W = sat_depth.shape
    if not (0 <= u < W and 0 <= v < H):
        return float(fallback)
    ui, vi, r = int(u), int(v), GROUND_WINDOW // 2
    return float(np.nanpercentile(sat_depth[max(vi - r, 0):vi + r + 1, max(ui - r, 0):ui + r + 1], GROUND_PERCENTILE))


def output_frame(camera_poses, kinds, local_points, metres_per_unit=None):
    """The similarity of the output frame (module docstring): (R [3, 3], t [3], s) with
    p_out = s * R @ (p - t) + offset, returned as a dict {"R", "t", "scale", "offset"}."""
    scale = 1.0 if metres_per_unit is None else float(metres_per_unit)
    if SATELLITE in kinds:
        k = kinds.index(SATELLITE)
        R = FLIP_SATELLITE @ camera_poses[k, :3, :3].T
        offset = np.array([0.0, 0.0, scale * ground_depth(local_points[k][..., 2])])
        return {"R": R, "t": camera_poses[k, :3, 3].astype(np.float64), "scale": scale, "offset": offset}
    return {"R": camera_poses[0, :3, :3].T.astype(np.float64), "t": camera_poses[0, :3, 3].astype(np.float64),
            "scale": scale, "offset": np.zeros(3)}


def apply_frame(frame, points):
    """Points [..., 3] of the network's world frame in the output frame."""
    points = np.asarray(points, dtype=np.float64)
    return frame["scale"] * (points - frame["t"]) @ frame["R"].T + frame["offset"]


def pose_in_frame(frame, c2w):
    """A camera-to-world pose [4, 4] of the network's world frame in the output frame (rotation unscaled)."""
    out = np.eye(4)
    out[:3, :3] = frame["R"] @ c2w[:3, :3]
    out[:3, 3] = apply_frame(frame, c2w[:3, 3])
    return out


def heading_deg(R_rel):
    """Compass-style heading of a camera on the satellite image, degrees clockwise from the image's up direction:
    its optical axis projected on the image plane (R_rel = R_sat^T R_cam, satellite axes x right, y down), or its
    up direction when it looks almost straight down or up."""
    direction = R_rel[:2, 2]
    if np.linalg.norm(direction) < 0.1:
        direction = -R_rel[:2, 1]
    return float((math.degrees(math.atan2(direction[0], -direction[1])) + 360.0) % 360.0)


def camera_on_satellite(sat_c2w, cam_c2w, sat_mpp, size, sat_depth, metres_per_unit=None):
    """Where a ground or UAV camera stands on the satellite input image.

    u, v: its pixel position (P = R_sat^T (t_cam - t_sat); u = P_x / sat_mpp + size / 2, v = P_y / sat_mpp + size / 2);
    heading_deg (heading_deg); tilt_down_deg (angle of the optical axis below the horizontal); height above the
    local ground (local_ground_depth at (u, v) minus P_z; the whole image's ground level when the camera is outside
    the image); x_m, y_m (x right, y up from the image centre) and height_m in metres when metres_per_unit is given."""
    R_sat, t_sat = sat_c2w[:3, :3].astype(np.float64), sat_c2w[:3, 3].astype(np.float64)
    R_rel = R_sat.T @ cam_c2w[:3, :3]
    P = R_sat.T @ (cam_c2w[:3, 3] - t_sat)
    u = float(P[0] / sat_mpp + size / 2.0)
    v = float(P[1] / sat_mpp + size / 2.0)
    ground = local_ground_depth(sat_depth, u, v, ground_depth(sat_depth))
    height_units = ground - float(P[2])
    rec = {
        "u": u,
        "v": v,
        "heading_deg": heading_deg(R_rel),
        "tilt_down_deg": float(math.degrees(math.asin(float(np.clip(R_rel[2, 2], -1.0, 1.0))))),
        "inside_satellite": bool(0 <= u < size and 0 <= v < size),
        "height_units": float(height_units),
    }
    if metres_per_unit is not None:
        rec.update(x_m=float(P[0] * metres_per_unit), y_m=float(-P[1] * metres_per_unit),
                   height_m=float(height_units * metres_per_unit))
    else:
        rec.update(x_m=None, y_m=None, height_m=None)
    return rec


def camera_records(pred, frame, metres_per_unit=None):
    """Per view: index, kind, file, c2w (output frame), and for ground / UAV views with a satellite view the fields of
    camera_on_satellite (plus u_original, v_original: the position in the original satellite image's pixels)."""
    kinds, infos, poses = pred["kinds"], pred["infos"], pred["camera_poses"]
    k = kinds.index(SATELLITE) if SATELLITE in kinds else None
    records = []
    for i, kind in enumerate(kinds):
        rec = {"index": i, "kind": kind, "file": infos[i].get("file"),
               "c2w": (np.round(pose_in_frame(frame, poses[i]), 6) + 0.0).tolist()}
        if kind != SATELLITE:
            if k is not None:
                sat_info = infos[k]
                on_sat = camera_on_satellite(poses[k], poses[i], float(pred["sat_mpp"][k]), sat_info["size"],
                                             pred["local_points"][k][..., 2], metres_per_unit)
                left, top = sat_info["crop_box"][:2]
                on_sat["u_original"] = float(left + on_sat["u"] / sat_info["scale"])
                on_sat["v_original"] = float(top + on_sat["v"] / sat_info["scale"])
            else:
                on_sat = {key: None for key in ("x_m", "y_m", "u", "v", "heading_deg", "height_m")}
            rec.update(on_sat)
        records.append(rec)
    return records


def cameras_json(pred, frame, metres_per_unit=None, m_per_px_input=None, sat_m_per_px_original=None):
    """The content of cameras.json."""
    kinds, infos = pred["kinds"], pred["infos"]
    has_sat = SATELLITE in kinds
    metric = metres_per_unit is not None
    if has_sat:
        k = kinds.index(SATELLITE)
        frame_text = ("origin: centre of the satellite input image on the local ground level; x: satellite image "
                      "right, y: satellite image up, z: up")
        sat = {"file": infos[k].get("file"), "input_size": infos[k]["size"], "original_size": infos[k]["orig_size"],
               "crop_box": infos[k]["crop_box"], "sat_mpp_pred": float(pred["sat_mpp"][k]),
               "m_per_px_original": sat_m_per_px_original, "m_per_px_input": m_per_px_input,
               "ground_depth": float(ground_depth(pred["local_points"][k][..., 2]) * (metres_per_unit or 1.0))}
    else:
        frame_text = "camera frame of view 0 (x right, y down, z forward)"
        sat = None
    return {
        "units": "metres" if metric else "model units",
        "metres_per_unit": metres_per_unit,
        "frame": frame_text,
        "camera_axes": "OpenCV: x right, y down, z forward; c2w is camera-to-world",
        "heading": "degrees clockwise from the satellite image's up direction",
        "satellite": sat,
        "views": camera_records(pred, frame, metres_per_unit),
    }


def write_json(path, content):
    Path(path).write_text(json.dumps(content, indent=1) + "\n", encoding="utf-8")


# ----------------------------------------------------------------------------------------------------------------
# Overview picture
# ----------------------------------------------------------------------------------------------------------------

def _font(size):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # Pillow < 10.1
        return ImageFont.load_default()


def _view_colour(kinds, i):
    if kinds[i] == SATELLITE:
        return SATELLITE_COLOUR
    rank = sum(1 for j in range(i) if kinds[j] != SATELLITE)
    return VIEW_COLOURS[rank % len(VIEW_COLOURS)]


def _arrow(draw, x, y, dx, dy, length, colour, width=4):
    n = math.hypot(dx, dy) or 1.0
    dx, dy = dx / n, dy / n
    x2, y2 = x + dx * length, y + dy * length
    draw.line([(x, y), (x2, y2)], fill=colour, width=width)
    for side in (1, -1):
        a = math.atan2(dy, dx) + math.pi + side * math.radians(28)
        draw.line([(x2, y2), (x2 + 12 * math.cos(a), y2 + 12 * math.sin(a))], fill=colour, width=width)


def _dot(draw, x, y, r, colour):
    draw.ellipse([x - r, y - r, x + r, y + r], outline=(0, 0, 0), fill=colour, width=2)


def _nice_length(target):
    for value in (1, 2, 5, 10, 20, 25, 50, 100, 200, 250, 500, 1000, 2000, 5000):
        if value >= target:
            return value
    return 10000


def satellite_panel(pred, records, panel, metres_per_unit=None, m_per_px_input=None):
    """The satellite input image with every ground / UAV camera (dot and heading arrow), a scale bar in metres."""
    kinds = pred["kinds"]
    k = kinds.index(SATELLITE)
    size = pred["images"].shape[1]
    f = panel / size
    img = Image.fromarray(pred["images"][k]).resize((panel, panel), Image.Resampling.LANCZOS)
    draw = ImageDraw.Draw(img)
    font = _font(18)
    for rec in records:
        if rec["kind"] == SATELLITE or rec.get("u") is None:
            continue
        colour = _view_colour(kinds, rec["index"])
        x, y = rec["u"] * f, rec["v"] * f
        b = math.radians(rec["heading_deg"])
        hx, hy = math.sin(b), -math.cos(b)
        if not (0 <= x < panel and 0 <= y < panel):  # outside: on the border, on the ray from the centre
            c = panel / 2.0
            t = min((c - 24) / max(abs(x - c), 1e-6), (c - 24) / max(abs(y - c), 1e-6))
            x, y = c + (x - c) * t, c + (y - c) * t
            note = f"#{rec['index']} outside"
            if rec.get("x_m") is not None:
                note += f" ({math.hypot(rec['x_m'], rec['y_m']):.0f} m)"
            draw.text((min(max(x - 60, 4), panel - 200), y + 14 if y < c else y - 36), note, font=font, fill=colour,
                      stroke_width=2, stroke_fill=(0, 0, 0))
        _arrow(draw, x, y, hx, hy, 0.09 * panel, colour, 4)
        _dot(draw, x, y, 9, colour)
        draw.text((x + 10, y + 6), f"{rec['index']}", font=font, fill=colour, stroke_width=2, stroke_fill=(0, 0, 0))
    if m_per_px_input is not None:
        width_m = m_per_px_input * size
        bar_m = _nice_length(width_m / 6.0)
        bar_px = bar_m / width_m * panel
        draw.rectangle([16, panel - 30, 16 + bar_px, panel - 22], fill=(255, 255, 255), outline=(0, 0, 0))
        draw.text((16, panel - 56), f"{bar_m} m", font=font, fill=(255, 255, 255), stroke_width=2, stroke_fill=(0, 0, 0))
    return img


def top_view_panel(xyz, rgb, poses, kinds, panel, has_sat, half_width=None):
    """The point cloud seen from above (with a satellite: x right, y up; without: x right, z up), higher points
    drawn last, with the cameras."""
    img = np.full((panel, panel, 3), 36, np.uint8)
    xyz = np.asarray(xyz, dtype=np.float64)
    if has_sat:
        a, b, height = xyz[:, 0], xyz[:, 1], xyz[:, 2]
        cams = [(p[0, 3], p[1, 3], p[0, 2], p[1, 2], -p[0, 1], -p[1, 1]) for p in poses]
    else:
        a, b, height = xyz[:, 0], xyz[:, 2], -xyz[:, 1]
        cams = [(p[0, 3], p[2, 3], p[0, 2], p[2, 2], -p[0, 1], -p[2, 1]) for p in poses]
    if len(xyz):
        ca, cb = (0.0, 0.0) if has_sat and half_width else (float(np.median(a)), float(np.median(b)))
        if not half_width:
            half_width = float(np.percentile(np.maximum(np.abs(a - ca), np.abs(b - cb)), 97)) * 1.1 + 1e-9
        f = panel / (2.0 * half_width)
        px = np.round((a - ca) * f + panel / 2.0).astype(np.int64)
        py = np.round(-(b - cb) * f + panel / 2.0).astype(np.int64)
        order = np.argsort(height, kind="stable")
        px, py, colours = px[order], py[order], np.asarray(rgb)[order]
        ok = (px >= 0) & (px < panel) & (py >= 0) & (py < panel)
        img[py[ok], px[ok]] = colours[ok]
    else:
        ca = cb = 0.0
        f = 1.0
    out = Image.fromarray(img)
    draw = ImageDraw.Draw(out)
    font = _font(18)
    for i, (ta, tb, fa, fb, ua, ub) in enumerate(cams):
        if kinds[i] == SATELLITE:
            continue
        colour = _view_colour(kinds, i)
        x, y = (ta - ca) * f + panel / 2.0, -(tb - cb) * f + panel / 2.0
        da, db = (fa, fb) if math.hypot(fa, fb) >= 0.1 else (ua, ub)
        if 0 <= x < panel and 0 <= y < panel:
            _arrow(draw, x, y, da, -db, 0.08 * panel, colour, 4)
            _dot(draw, x, y, 8, colour)
            draw.text((x + 10, y + 6), f"{i}", font=font, fill=colour, stroke_width=2, stroke_fill=(0, 0, 0))
    return out


def draw_overview(path, pred, records, xyz, rgb, poses_out, metres_per_unit=None, m_per_px_input=None,
                  half_width=None):
    """overview.png: the input views (numbered, coloured frames), the cameras on the satellite image and the
    filtered point cloud seen from above."""
    kinds, infos = pred["kinds"], pred["infos"]
    has_sat = SATELLITE in kinds
    n = len(kinds)
    thumb, panel, pad = 220, 560, 16
    width = max(n * (thumb + pad) + pad, (2 if has_sat else 1) * (panel + pad) + pad)
    height = 70 + thumb + 40 + 34 + panel + pad
    canvas = Image.new("RGB", (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    title, small = _font(28), _font(18)
    draw.text((pad, 14), "Cross3R", font=title, fill=(0, 0, 0))
    if metres_per_unit is not None:
        sub = f"units: metres (satellite input {m_per_px_input:.3f} m/px)"
    else:
        sub = "units: relative (no satellite ground resolution)"
    draw.text((pad + 140, 22), sub, font=small, fill=(70, 70, 70))
    for i in range(n):
        x0 = pad + i * (thumb + pad)
        canvas.paste(Image.fromarray(pred["images"][i]).resize((thumb, thumb), Image.Resampling.LANCZOS), (x0, 70))
        colour = (0, 0, 0) if kinds[i] == SATELLITE else _view_colour(kinds, i)
        draw.rectangle([x0 - 3, 67, x0 + thumb + 2, 70 + thumb + 2], outline=colour, width=5)
        label = f"{i} {kinds[i]}" + (f": {infos[i]['file']}" if infos[i].get("file") else "")
        draw.text((x0, 70 + thumb + 8), label[:30], font=small, fill=(0, 0, 0))
    y1 = 70 + thumb + 40 + 34
    x1 = pad
    if has_sat:
        draw.text((x1, y1 - 28), "cameras on the satellite image", font=small, fill=(0, 0, 0))
        canvas.paste(satellite_panel(pred, records, panel, metres_per_unit, m_per_px_input), (x1, y1))
        x1 += panel + pad
    draw.text((x1, y1 - 28), "point cloud, top view", font=small, fill=(0, 0, 0))
    canvas.paste(top_view_panel(xyz, rgb, poses_out, kinds, panel, has_sat, half_width), (x1, y1))
    canvas.save(path)
    return canvas
