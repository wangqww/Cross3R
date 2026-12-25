#!/usr/bin/env python3
"""Cross3R inference on one set of images of a place.

    python infer.py --weights WEIGHTS_DIR --sat SAT.jpg --sat-m-per-px 0.3 --ground G1.jpg --uav U1.jpg --out OUT_DIR

2-6 views in total: at most one satellite (or aerial orthophoto) view, any number of ground and UAV photos. Each image
is turned upright by its EXIF orientation, cropped to its centred square and resized to --size. The satellite's
ground resolution (--sat-m-per-px of the original image, or --sat-width-m, its ground width) makes the output metric;
without a satellite view the units are relative.

OUT_DIR receives
  points.ply    coloured point cloud (sky, depth edges, far and isolated points removed)
  cameras.json  every camera: c2w; for ground / UAV views, position (x_m, y_m), pixel (u, v), heading and height
                above the ground on the satellite image
  overview.png  the inputs, the cameras drawn on the satellite image, the point cloud from above
  pred.npz      raw network outputs (model units) and the input images
See cross3r/export.py for the output frame.
"""
import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

from cross3r import Cross3R, load_view
from cross3r.export import (apply_frame, cameras_json, draw_overview, output_frame, pose_in_frame, write_json,
                            write_ply)
from cross3r.filtering import crop_to_satellite, depth_edge, remove_outliers, sky_mask
from cross3r.io import SATELLITE
from cross3r.scale import input_m_per_px, metres_per_unit, original_m_per_px

SEED = 1111
CROP_FACTOR = 0.6         # keep |x|, |y| <= CROP_FACTOR * satellite ground width (1.2 x the satellite footprint)
Z_RANGE_M = (-30.0, 200.0)  # and heights in this range around the ground level (metric outputs only)
EDGE_RTOL = 0.03
OUTLIER_K, OUTLIER_STD = 16, 2.0


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="Cross3R: 3D reconstruction from satellite, UAV and ground images.")
    ap.add_argument("--weights", required=True, help="folder with cross3r.safetensors and config.json")
    ap.add_argument("--sat", help="satellite / aerial orthophoto image (north-up is not required)")
    scale = ap.add_mutually_exclusive_group()
    scale.add_argument("--sat-m-per-px", type=float, help="ground metres per pixel of the original satellite image")
    scale.add_argument("--sat-width-m", type=float, help="ground width in metres of the original satellite image")
    ap.add_argument("--ground", nargs="+", default=[], help="ground-level photos")
    ap.add_argument("--uav", nargs="+", default=[], help="UAV / drone photos")
    ap.add_argument("--out", required=True, help="output folder")
    ap.add_argument("--size", type=int, default=504, help="network input size (multiple of 14; default 504)")
    ap.add_argument("--device", default=None, help="cuda, cuda:1, cpu ... (default: cuda when available)")
    ap.add_argument("--no-sky-filter", action="store_true", help="keep sky pixels of ground and UAV views")
    ap.add_argument("--max-points", type=int, default=None, help="randomly keep at most this many points")
    args = ap.parse_args(argv)
    n = (1 if args.sat else 0) + len(args.ground) + len(args.uav)
    if not 2 <= n <= 6:
        ap.error(f"give 2-6 views in total (--sat, --ground, --uav), got {n}")
    if args.sat and args.sat_m_per_px is None and args.sat_width_m is None:
        ap.error("--sat needs its ground resolution: --sat-m-per-px or --sat-width-m")
    if not args.sat and (args.sat_m_per_px is not None or args.sat_width_m is not None):
        ap.error("--sat-m-per-px / --sat-width-m need --sat")
    for flag, value in (("--sat-m-per-px", args.sat_m_per_px), ("--sat-width-m", args.sat_width_m)):
        if value is not None and not (math.isfinite(value) and value > 0):
            ap.error(f"{flag} must be a finite positive number, got {value:g}")
    if args.size % 14 or args.size <= 0:
        ap.error(f"--size must be a positive multiple of 14, got {args.size}")
    if args.max_points is not None and args.max_points <= 0:
        ap.error("--max-points must be positive")
    for path in ([args.sat] if args.sat else []) + args.ground + args.uav:
        if not Path(path).is_file():
            ap.error(f"no such image: {path}")
    return args


def filter_points(pred, frame, sky, half_width_m):
    """(xyz, rgb, view index) of the kept pixels in the output frame: finite, not sky, not on a depth edge, inside
    the crop (when half_width_m is given: metric outputs with a satellite view), not a statistical outlier."""
    xyz, rgb, view = [], [], []
    for i in range(len(pred["kinds"])):
        keep = np.isfinite(pred["points"][i]).all(axis=-1)
        keep &= ~depth_edge(pred["local_points"][i][..., 2], rtol=EDGE_RTOL)
        keep &= ~sky[i]
        xyz.append(apply_frame(frame, pred["points"][i][keep]))
        rgb.append(pred["images"][i][keep])
        view.append(np.full(int(keep.sum()), i, dtype=np.uint8))
    xyz, rgb, view = np.concatenate(xyz), np.concatenate(rgb), np.concatenate(view)
    if half_width_m is not None:
        keep = crop_to_satellite(xyz, half_width_m, Z_RANGE_M)
        xyz, rgb, view = xyz[keep], rgb[keep], view[keep]
    keep = remove_outliers(xyz, k=OUTLIER_K, std=OUTLIER_STD)
    return xyz[keep], rgb[keep], view[keep]


def main(argv=None):
    args = parse_args(argv)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))

    views = []
    if args.sat:
        views.append(load_view(args.sat, "satellite", args.size))
    views += [load_view(p, "ground", args.size) for p in args.ground]
    views += [load_view(p, "uav", args.size) for p in args.uav]

    t0 = time.time()
    model = Cross3R.from_pretrained(args.weights, device)
    pred = model.predict(views)
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    t1 = time.time()

    kinds = pred["kinds"]
    m_unit = m_px_in = m_px_orig = None
    if args.sat:
        info = pred["infos"][0]
        m_px_orig = original_m_per_px(info["orig_size"], args.sat_m_per_px, args.sat_width_m)
        m_px_in = input_m_per_px(info["orig_size"], info["crop_box"], info["size"], args.sat_m_per_px,
                                 args.sat_width_m)
        m_unit = metres_per_unit(pred["sat_mpp"][0], m_px_in)
    metric = m_unit is not None
    frame = output_frame(pred["camera_poses"], kinds, pred["local_points"], m_unit)

    if args.no_sky_filter:
        sky = np.zeros(pred["images"].shape[:3], dtype=bool)
    else:
        sky = sky_mask(pred["images"], kinds, device=device)
    half_width = CROP_FACTOR * m_px_in * args.size if metric else None
    xyz, rgb, view = filter_points(pred, frame, sky, half_width)
    if args.max_points is not None and len(xyz) > args.max_points:
        pick = np.sort(np.random.default_rng(SEED).choice(len(xyz), args.max_points, replace=False))
        xyz, rgb, view = xyz[pick], rgb[pick], view[pick]

    write_ply(out_dir / "points.ply", xyz, rgb)
    cams = cameras_json(pred, frame, m_unit, m_px_in, m_px_orig)
    write_json(out_dir / "cameras.json", cams)
    poses_out = np.stack([pose_in_frame(frame, p) for p in pred["camera_poses"]])
    draw_overview(out_dir / "overview.png", pred, cams["views"], xyz, rgb, poses_out, m_unit, m_px_in, half_width)
    np.savez_compressed(
        out_dir / "pred.npz",
        points=pred["points"].astype(np.float32), local_points=pred["local_points"].astype(np.float32),
        camera_poses=pred["camera_poses"].astype(np.float32), sat_mpp=pred["sat_mpp"].astype(np.float32),
        images=pred["images"], sky=sky, kinds=np.array(kinds), files=np.array([i.get("file") or "" for i in pred["infos"]]),
        metres_per_unit=np.float64(m_unit if metric else np.nan))

    print(f"Cross3R: {len(kinds)} views ({', '.join(kinds)}), network {t1 - t0:.1f} s, {len(xyz)} points "
          f"({'metres' if metric else 'relative units'}) -> {out_dir}")
    for rec in cams["views"]:
        if rec["kind"] != SATELLITE and rec.get("u") is not None:
            where = (f"x {rec['x_m']:.1f} m, y {rec['y_m']:.1f} m, height {rec['height_m']:.1f} m" if metric
                     else f"u {rec['u']:.0f}, v {rec['v']:.0f}")
            print(f"  view {rec['index']} ({rec['kind']}, {rec['file']}): {where}, heading {rec['heading_deg']:.0f} deg")
    return 0


if __name__ == "__main__":
    sys.exit(main())
