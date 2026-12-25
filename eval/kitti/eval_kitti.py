#!/usr/bin/env python3
"""KITTI cross-view localisation with the released Cross3R weights (zero-shot): for every pair of a split file, the
network gets the satellite input and the ground image, and the ground camera's predicted position and heading on the
satellite input are compared with the ground truth.

    python eval/kitti/eval_kitti.py --weights WEIGHTS_DIR --kitti-root KITTI --split-file test2_files.txt --out OUT
    # or in shards, one GPU each, then merge:
    python eval/kitti/eval_kitti.py ... --shard 0/4 --gpu 0      (and 1/4 on GPU 1, ...)
    python eval/kitti/merge.py --out OUT

Every shard writes OUT/shard_<i>_of_<n>.jsonl (one row per pair) and then OUT/shard_<i>_of_<n>.json (its settings); a
run in one shard merges by itself into OUT/metrics.json and OUT/run_info.json. Use a fresh OUT for each run: a shard
refuses to start when OUT holds shard settings of another shard count. Data, layout and input forms:
kitti_data.py and README.md beside this file.

Scoring (score below), with the satellite input of W x H pixels and m the true metres per satellite pixel:
- position: the ground camera's position in the satellite camera's frame, P = R_sat^T (t_cam - t_sat), in pixels of
  the satellite input (P_x / mpp + W / 2, P_y / mpp + H / 2), with the true mpp = m for the ground truth and the
  network's sat_mpp for the prediction; position error = pixel distance x m;
- heading: the camera's forward axis projected on the satellite image plane; heading error = angle between the true
  and the predicted direction (0-180 degrees);
- lateral / longitudinal: the position error across / along the true heading (signed, metres).
The prediction is clamped to +-20 per axis in model units before the conversion to pixels; a model unit spans tens of
metres on KITTI, so the clamp does not bind in practice.
"""
import argparse
import json
import os
import platform
import random
import sys
import time
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for _path in (str(ROOT), str(HERE)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from cross3r import Cross3R, __version__  # noqa: E402
from kitti_data import FORM_HELP, FORMS, GROUND_SUBDIR, KittiPairs, field_of_view  # noqa: E402
from merge import merge, shard_name  # noqa: E402

SEED = 1111
PRED_CLIP_UNITS = 20.0


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)


def score(gt_poses, pred_poses, pred_sat_mpp, gt_sat_mpp, height, width, pred_clip=PRED_CLIP_UNITS, s_idx=0):
    """Errors of one pair. gt_poses, pred_poses: [2, 4, 4] float32 camera-to-world tensors (satellite at s_idx, the
    ground camera at the other index); pred_sat_mpp: the network's sat_mpp of the satellite view (model units per
    pixel); gt_sat_mpp: true metres per pixel of the satellite input; height, width: size of the satellite input.

    Returns dist_m, yaw_err (degrees), lat_m, lon_m, the true and predicted pixel (u_gt, v_gt, u_pd, v_pd) on the
    satellite input, mpp_pd, and the true and predicted heading directions (dir_gt, dir_pd; satellite pixel axes)."""
    c_idx = 1 - s_idx
    R_sat_gt, T_sat_gt = gt_poses[s_idx, :3, :3], gt_poses[s_idx, :3, 3]
    R_sat_pd, T_sat_pd = pred_poses[s_idx, :3, :3], pred_poses[s_idx, :3, 3]

    P_local_gt = R_sat_gt.T @ (gt_poses[c_idx, :3, 3] - T_sat_gt)
    u_gt = (P_local_gt[0].item() / gt_sat_mpp) + (width / 2.0)
    v_gt = (P_local_gt[1].item() / gt_sat_mpp) + (height / 2.0)

    P_local_pd = R_sat_pd.T @ (pred_poses[c_idx, :3, 3] - T_sat_pd)
    if pred_clip > 0.0:
        P_local_pd = P_local_pd.clone()
        P_local_pd[0] = torch.clamp(P_local_pd[0], -pred_clip, pred_clip)
        P_local_pd[1] = torch.clamp(P_local_pd[1], -pred_clip, pred_clip)
    mpp_pd = float(pred_sat_mpp)
    u_pd = (P_local_pd[0].item() / mpp_pd) + (width / 2.0)
    v_pd = (P_local_pd[1].item() / mpp_pd) + (height / 2.0)

    dist_px = float(np.sqrt((u_pd - u_gt) ** 2 + (v_pd - v_gt) ** 2))
    dist_m = dist_px * gt_sat_mpp

    # heading: the forward axis (or, for a camera looking straight down, the up axis) in the satellite frame
    R_rel_gt = R_sat_gt.T @ gt_poses[c_idx, :3, :3]
    R_rel_pd = R_sat_pd.T @ pred_poses[c_idx, :3, :3]
    fwd_xy_gt = R_rel_gt[:2, 2]
    if float(torch.norm(fwd_xy_gt).item()) < 0.1:
        dir_gt_raw, dir_pd_raw = -R_rel_gt[:2, 1], -R_rel_pd[:2, 1]
    else:
        dir_gt_raw, dir_pd_raw = fwd_xy_gt, R_rel_pd[:2, 2]
    dir_gt = dir_gt_raw / (torch.norm(dir_gt_raw) + 1e-8)
    dir_pd = dir_pd_raw / (torch.norm(dir_pd_raw) + 1e-8)
    cos_theta = torch.clamp(torch.dot(dir_gt, dir_pd), -1.0, 1.0)
    yaw_err = float(torch.acos(cos_theta).item() * (180.0 / np.pi))

    fwd_x, fwd_y = float(dir_gt[0].item()), float(dir_gt[1].item())
    rgt_x, rgt_y = fwd_y, -fwd_x
    d_u, d_v = u_pd - u_gt, v_pd - v_gt
    lon_m = (d_u * fwd_x + d_v * fwd_y) * gt_sat_mpp
    lat_m = (d_u * rgt_x + d_v * rgt_y) * gt_sat_mpp
    return {"dist_m": dist_m, "yaw_err": yaw_err, "lat_m": float(lat_m), "lon_m": float(lon_m),
            "u_gt": float(u_gt), "v_gt": float(v_gt), "u_pd": float(u_pd), "v_pd": float(v_pd), "mpp_pd": mpp_pd,
            "dir_gt": [fwd_x, fwd_y], "dir_pd": [float(dir_pd[0].item()), float(dir_pd[1].item())]}


def parse_shard(text):
    try:
        i, n = (int(v) for v in text.split("/"))
    except ValueError:
        raise argparse.ArgumentTypeError(f"--shard takes i/n, got {text!r}") from None
    if not (n >= 1 and 0 <= i < n):
        raise argparse.ArgumentTypeError(f"--shard i/n needs 0 <= i < n, got {text!r}")
    return i, n


def parse_args(argv=None):
    forms = "; ".join(f"{k}: {v}" for k, v in FORM_HELP.items())
    ap = argparse.ArgumentParser(description="KITTI cross-view localisation with the released Cross3R weights.")
    ap.add_argument("--weights", required=True, help="folder with cross3r.safetensors and config.json")
    ap.add_argument("--kitti-root", required=True, help="folder holding raw_data/ and satmap/")
    ap.add_argument("--split-file", required=True,
                    help="test1_files.txt or test2_files.txt from HighlyAccurate's dataLoader/ (sha256 checked)")
    ap.add_argument("--allow-split-mismatch", action="store_true",
                    help="run on a split file whose sha256 is not the known test1 / test2 one")
    ap.add_argument("--out", required=True, help="output folder")
    ap.add_argument("--form", choices=sorted(FORMS), default="pad81",
                    help=f"input form (default: pad81, the form of the published numbers in README.md beside this "
                         f"file). {forms}. Padding is black (0); the training images were cropped, never padded, so "
                         "padded inputs are outside the training distribution")
    ap.add_argument("--ground-root", default=None,
                    help="folder of the ground images by <date>/<drive> (default: KITTI_ROOT/raw_data)")
    ap.add_argument("--ground-subdir", default=GROUND_SUBDIR,
                    help=f"ground image folder inside each drive (default: {GROUND_SUBDIR}, the official images)")
    ap.add_argument("--shard", type=parse_shard, default=(0, 1), help="i/n: evaluate pairs i, i + n, ... (default 0/1)")
    ap.add_argument("--gpu", type=int, default=None,
                    help="GPU index (sets CUDA_VISIBLE_DEVICES for this process; default: the first visible GPU)")
    ap.add_argument("--limit", type=int, default=None, help="evaluate only the first LIMIT pairs (quick checks)")
    ap.add_argument("--overwrite", action="store_true", help="replace an existing shard file")
    args = ap.parse_args(argv)
    if args.limit is not None and args.limit <= 0:
        ap.error("--limit must be positive")
    return args


def run(args):
    shard, nshards = args.shard
    if args.gpu is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)  # before CUDA is first used
    set_seed(SEED)
    data = KittiPairs(args.kitti_root, args.split_file, form=args.form, ground_root=args.ground_root,
                      ground_subdir=args.ground_subdir, allow_split_mismatch=args.allow_split_mismatch)
    n_pairs = len(data) if args.limit is None else min(args.limit, len(data))
    idxs = list(range(shard, n_pairs, nshards))
    out = Path(args.out)
    # merge.py reads every shard_*_of_*.json of OUT: settings of shards of another shard count would break it
    ours = {shard_name(i, nshards) + ".json" for i in range(nshards)}
    stale = sorted(p.name for p in out.glob("shard_*_of_*.json") if p.name not in ours) if out.is_dir() else []
    if stale:
        raise SystemExit(f"{out} holds shard settings of another shard count ({', '.join(stale)}); use a fresh --out "
                         "folder for each run")
    out.mkdir(parents=True, exist_ok=True)
    rows_path = out / (shard_name(shard, nshards) + ".jsonl")
    if rows_path.exists() and not args.overwrite:
        raise SystemExit(f"{rows_path} exists; pass --overwrite to replace it")
    if torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
        print("WARNING: no CUDA device; running in float32 on the CPU (slow)", flush=True)
    model = Cross3R.from_pretrained(args.weights, device)
    height, width = data.size
    meta = {
        "form": args.form, "size_hw": [height, width], "split_file": str(Path(args.split_file).resolve()),
        "split_name": data.split["name"], "split_sha256": data.split["sha256"], "split_pairs": len(data),
        "n_pairs": n_pairs, "limit": args.limit, "kitti_root": str(Path(args.kitti_root).resolve()),
        "ground_root": str(data.ground_root.resolve()), "ground_subdir": args.ground_subdir,
        "weights": str(Path(args.weights).resolve()), "shard": shard, "nshards": nshards, "seed": SEED,
        "pred_clip_units": PRED_CLIP_UNITS, "cross3r_version": __version__, "torch": torch.__version__,
        "python": platform.python_version(),
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
    }
    tmp = rows_path.with_suffix(".jsonl.tmp")
    hfov = {}  # horizontal field of view of the ground input (degrees) by date: intrinsics and image size are per date
    t_start = time.time()
    with tmp.open("w") as fh:
        for k, idx in enumerate(idxs):
            item = data[idx]
            date = item["file_name"].split("/")[0]
            if date not in hfov:
                hfov[date] = round(field_of_view(item["ground_intrinsics"], item["ground_box"])[0], 3)
            views = [(item["images"][0], {"kind": "satellite"}), (item["images"][1], {"kind": "ground"})]
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            pred = model.predict(views)
            if device.type == "cuda":
                torch.cuda.synchronize()
            infer_s = time.perf_counter() - t0
            res = score(item["camera2world"], torch.from_numpy(pred["camera_poses"]), pred["sat_mpp"][0],
                        item["sat_m_per_px"], height, width)
            res.update({"idx": idx, "file_name": item["file_name"], "form": args.form, "infer_s": infer_s})
            fh.write(json.dumps(res) + "\n")
            if k % 100 == 0 or k == len(idxs) - 1:
                print(f"[shard {shard}/{nshards}] {k + 1}/{len(idxs)} pair {idx}: {res['dist_m']:.2f} m, "
                      f"{res['yaw_err']:.2f} deg, {time.time() - t_start:.0f} s", flush=True)
    meta["ground_hfov_deg"] = dict(sorted(hfov.items()))
    meta["seconds"] = time.time() - t_start
    if device.type == "cuda":
        meta["peak_gpu_mib"] = round(torch.cuda.max_memory_allocated(device) / 2 ** 20)
    # the rows first, then the settings, each through a temporary file: a shard's settings exist only beside its rows
    os.replace(tmp, rows_path)
    meta_path = out / (shard_name(shard, nshards) + ".json")
    meta_tmp = meta_path.with_suffix(".json.tmp")
    meta_tmp.write_text(json.dumps(meta, indent=1) + "\n")
    os.replace(meta_tmp, meta_path)
    print(f"shard {shard}/{nshards} done: {len(idxs)} pairs, {rows_path}", flush=True)
    if nshards == 1:
        merge(out)


def main(argv=None):
    run(parse_args(argv))


if __name__ == "__main__":
    main()
