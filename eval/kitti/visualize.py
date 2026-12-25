#!/usr/bin/env python3
"""Figures of KITTI localisation results of eval_kitti.py.

    python eval/kitti/visualize.py --results OUT --outdir FIGURES [--k 2]

The pairs are sorted by position error and k pairs are drawn at random (random.Random(1111)) from each of three bands:
the best quarter, the middle quarter (37.5-62.5 %) and the worst quarter. Each figure shows, left, the ground input as
the network received it and, right, the satellite input with the true camera position and heading (green) and the
predicted ones (red), and a grey box of +-20 m around the satellite centre. The numbers are the evaluation's own (the
rows of OUT); the images are rebuilt from the data with the run's settings (OUT/run_info.json).
"""
import argparse
import json
import math
import random
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from kitti_data import SHIFT_RANGE_M, KittiPairs  # noqa: E402
from merge import load_run  # noqa: E402

SEED = 1111
BANDS = (("best", 0.0, 0.25), ("middle", 0.375, 0.625), ("worst", 0.75, 1.0))
GREEN, RED, GREY = (0, 230, 60), (255, 40, 40), (200, 200, 200)


def font(size):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # Pillow < 10.1: fixed-size bitmap font
        return ImageFont.load_default()


def to_image(tensor):
    return Image.fromarray((tensor.permute(1, 2, 0).numpy() * 255.0).round().clip(0, 255).astype(np.uint8))


def arrow(draw, x, y, dx, dy, length, colour, width=4):
    norm = math.hypot(dx, dy) or 1.0
    dx, dy = dx / norm, dy / norm
    x2, y2 = x + dx * length, y + dy * length
    draw.line([(x, y), (x2, y2)], fill=colour, width=width)
    for side in (1, -1):
        a = math.atan2(dy, dx) + math.pi + side * math.radians(28)
        draw.line([(x2, y2), (x2 + 14 * math.cos(a), y2 + 14 * math.sin(a))], fill=colour, width=width)


def dot(draw, x, y, r, colour):
    draw.ellipse([x - r, y - r, x + r, y + r], outline=(0, 0, 0), fill=colour, width=2)


def ring(draw, x, y, r, colour):
    """A hollow ring, drawn last so that it stays visible over the prediction dot."""
    draw.ellipse([x - r - 2, y - r - 2, x + r + 2, y + r + 2], outline=(0, 0, 0), width=2)
    draw.ellipse([x - r, y - r, x + r, y + r], outline=colour, width=4)


def pick(rows, k, seed=SEED):
    """[(band, row)]: k rows drawn at random from each band of the rows sorted by position error."""
    rows = sorted(rows, key=lambda r: (r["dist_m"], r["idx"]))
    n, rng, picks = len(rows), random.Random(seed), []
    for name, lo, hi in BANDS:
        band = rows[int(lo * n):max(int(hi * n), int(lo * n) + 1)]
        picks += [(name, r) for r in sorted(rng.sample(band, min(k, len(band))), key=lambda r: r["dist_m"])]
    return picks


def figure(item, row, band, number):
    grd, sat = to_image(item["images"][1]), to_image(item["images"][0])
    W, H = sat.size
    half = SHIFT_RANGE_M / item["sat_m_per_px"]
    d = ImageDraw.Draw(sat)
    d.rectangle([W / 2 - half, H / 2 - half, W / 2 + half, H / 2 + half], outline=GREY, width=2)
    arrow(d, row["u_gt"], row["v_gt"], *row["dir_gt"], 46, GREEN)
    arrow(d, row["u_pd"], row["v_pd"], *row["dir_pd"], 46, RED)
    dot(d, row["u_pd"], row["v_pd"], 8, RED)
    ring(d, row["u_gt"], row["v_gt"], 12, GREEN)
    pad, top, bottom = 12, 120, 40
    canvas = Image.new("RGB", (2 * W + 3 * pad, H + top + bottom), (255, 255, 255))
    canvas.paste(grd, (pad, top))
    canvas.paste(sat, (2 * pad + W, top))
    c = ImageDraw.Draw(canvas)
    big, small = font(24), font(18)
    drive = row["file_name"].split("/")[1].replace("_sync", "")
    frame = int(Path(row["file_name"]).stem)
    c.text((pad, 10), f"{band} quarter, example {number}: {drive}, frame {frame} (pair {row['idx']})", font=big,
           fill=(0, 0, 0))
    c.text((pad, 46), f"position error {row['dist_m']:.1f} m (lateral {abs(row['lat_m']):.1f} m, longitudinal "
                      f"{abs(row['lon_m']):.1f} m)    heading error {row['yaw_err']:.1f} deg", font=big, fill=(0, 0, 0))
    outside = not (0 <= row["u_gt"] < W and 0 <= row["v_gt"] < H)
    c.text((pad, 86), "green ring: ground truth, red: prediction (position and heading), grey box: +-20 m around the "
                      "satellite centre" + (" (true position outside the image)" if outside else ""), font=small,
           fill=(60, 60, 60))
    c.text((pad, top + H + 10), f"ground input, {H} x {W} px, as given to the network", font=small, fill=(60, 60, 60))
    c.text((2 * pad + W, top + H + 10), f"satellite input, {H} x {W} px", font=small, fill=(60, 60, 60))
    return canvas


def ground_root(args, info):
    """Folder of the ground images: --ground-root, else KITTI_ROOT/raw_data of a given --kitti-root (None: the
    KittiPairs default), else the run's."""
    if args.ground_root:
        return args.ground_root
    if args.kitti_root:
        return None
    return info["ground_root"]


def main(argv=None):
    ap = argparse.ArgumentParser(description="Figures of KITTI localisation results.")
    ap.add_argument("--results", required=True, help="output folder of eval_kitti.py (all shards present)")
    ap.add_argument("--outdir", required=True, help="new folder for the figures")
    ap.add_argument("--k", type=int, default=2, help="figures per band (default 2: six figures)")
    ap.add_argument("--kitti-root", default=None,
                    help="override the run's KITTI root; the ground images are then read from KITTI_ROOT/raw_data "
                         "unless --ground-root is given")
    ap.add_argument("--split-file", default=None, help="override the run's split file")
    ap.add_argument("--ground-root", default=None, help="override the run's ground image folder")
    args = ap.parse_args(argv)
    rows, info = load_run(args.results)
    if any("dir_gt" not in r for r in rows):
        raise SystemExit("the rows have no heading directions (dir_gt, dir_pd); rerun eval_kitti.py")
    data = KittiPairs(args.kitti_root or info["kitti_root"], args.split_file or info["split_file"], form=info["form"],
                      ground_root=ground_root(args, info), ground_subdir=info["ground_subdir"],
                      allow_split_mismatch=info["split_name"] == "unknown")
    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=False)
    lines = []
    for number, (band, row) in enumerate(pick(rows, args.k), 1):
        item = data[row["idx"]]
        if item["file_name"] != row["file_name"]:
            raise SystemExit(f"pair {row['idx']}: {item['file_name']} in the split file, {row['file_name']} in the "
                             "rows")
        name = f"{number:02d}_{band}_pair{row['idx']:04d}.png"
        figure(item, row, band, number).save(out / name)
        lines.append(f"{name}  {row['file_name']}  position error {row['dist_m']:.2f} m, heading error "
                     f"{row['yaw_err']:.2f} deg")
    errors = sorted(r["dist_m"] for r in rows)
    q = [errors[int(p * (len(errors) - 1))] for p in (0.25, 0.5, 0.75)]
    (out / "figures.txt").write_text(
        f"KITTI {info['split_name']}, form {info['form']}, {len(rows)} pairs; position error quartiles "
        f"{q[0]:.2f} / {q[1]:.2f} / {q[2]:.2f} m.\nPicked with random.Random({SEED}): {args.k} per band (best quarter, "
        "middle quarter 37.5-62.5 %, worst quarter).\n" + "\n".join(lines) + "\n")
    print(f"{len(lines)} figures in {out}")


if __name__ == "__main__":
    main()
