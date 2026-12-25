#!/usr/bin/env python3
"""Merge the shards of a KITTI evaluation (eval_kitti.py) into OUT/metrics.json and OUT/run_info.json.

    python eval/kitti/merge.py --out OUT

The shards must come from one run: the same input form, split file, KITTI root, ground images, number of pairs, number
of shards, seed and versions (Cross3R, torch), and together they must cover every pair exactly once. run_info.json
holds the shared settings and the horizontal field of view of the ground input by date (ground_hfov_deg).

metrics.json:
  MeterError-Ground-Mean / -Med     position error (metres), mean / median over the pairs
  YawError-Ground-Mean / -Med       heading error (degrees), mean / median
  Lateral-R@{1,3,5}m-Ground         % of pairs with |lateral error| < 1 / 3 / 5 m (across the true heading)
  Longitudinal-R@{1,3,5}m-Ground    % of pairs with |longitudinal error| < 1 / 3 / 5 m (along the true heading)
  Orientation-R@{1,3,5}deg-Ground   % of pairs with heading error < 1 / 3 / 5 degrees
  infer_time_sec_mean               mean network time per pair (seconds)
  n_pairs_evaluated, n_pairs_skipped
"""
import argparse
import json
from pathlib import Path

import numpy as np

# settings that must agree between the shards of one run
SAME_IN_ALL_SHARDS = ("form", "size_hw", "split_sha256", "split_pairs", "n_pairs", "ground_root", "ground_subdir",
                      "weights", "nshards", "pred_clip_units", "seed", "kitti_root", "limit", "cross3r_version",
                      "torch")


def shard_name(shard, nshards):
    return f"shard_{shard:02d}_of_{nshards:02d}"


def metrics(all_meter, all_yaw, all_lat, all_lon):
    """The KITTI metrics of per-pair position errors (m), heading errors (deg), lateral and longitudinal errors (m)."""
    metric_dict = {}
    if all_meter:
        metric_dict["MeterError-Ground-Mean"] = float(np.mean(all_meter))
        metric_dict["MeterError-Ground-Med"] = float(np.median(all_meter))
        metric_dict["YawError-Ground-Mean"] = float(np.mean(all_yaw))
        metric_dict["YawError-Ground-Med"] = float(np.median(all_yaw))
    else:
        for key in ("MeterError-Ground-Mean", "MeterError-Ground-Med", "YawError-Ground-Mean", "YawError-Ground-Med"):
            metric_dict[key] = float("nan")

    def recall(values, thr):
        if not values:
            return float("nan")
        return 100.0 * float(np.mean(np.abs(np.asarray(values)) < thr))

    for thr in (1.0, 3.0, 5.0):
        metric_dict[f"Lateral-R@{thr:g}m-Ground"] = recall(all_lat, thr)
        metric_dict[f"Longitudinal-R@{thr:g}m-Ground"] = recall(all_lon, thr)
    for thr_deg in (1.0, 3.0, 5.0):
        metric_dict[f"Orientation-R@{thr_deg:g}deg-Ground"] = recall(all_yaw, thr_deg)
    return metric_dict


def load_run(out):
    """(rows sorted by pair index, the settings of the run) of the shards in out; SystemExit when they do not form
    one complete run."""
    out = Path(out)
    metas = sorted(out.glob("shard_*_of_*.json"))
    if not metas:
        raise SystemExit(f"no shard_*_of_*.json in {out}")
    settings = [json.loads(p.read_text()) for p in metas]
    first = settings[0]
    for p, s in zip(metas, settings):
        for key in SAME_IN_ALL_SHARDS:
            if s.get(key) != first.get(key):
                raise SystemExit(f"{p.name}: {key} = {s.get(key)!r}, but {metas[0].name} has {first.get(key)!r}")
    nshards = first["nshards"]
    found = sorted(s["shard"] for s in settings)
    if found != list(range(nshards)):
        raise SystemExit(f"shards {found} in {out}, expected 0..{nshards - 1} of {nshards}")
    rows = []
    for shard in range(nshards):
        path = out / (shard_name(shard, nshards) + ".jsonl")
        if not path.exists():
            raise SystemExit(f"missing {path}")
        rows += [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    rows.sort(key=lambda r: r["idx"])
    if [r["idx"] for r in rows] != list(range(first["n_pairs"])):
        raise SystemExit(f"{len(rows)} rows in {out}, expected each of the pairs 0..{first['n_pairs'] - 1} once")
    if any(r.get("form", first["form"]) != first["form"] for r in rows):
        raise SystemExit("rows of another input form in the shard files")
    info = {key: first[key] for key in first if key not in ("shard", "seconds", "peak_gpu_mib", "device")}
    # the ground field of view by date, over the dates of all shards
    hfov = {}
    for p, s in zip(metas, settings):
        for date, deg in (s.get("ground_hfov_deg") or {}).items():
            if hfov.setdefault(date, deg) != deg:
                raise SystemExit(f"{p.name}: ground field of view {deg!r} deg for {date}, another shard has "
                                 f"{hfov[date]!r}")
    if hfov:
        info["ground_hfov_deg"] = dict(sorted(hfov.items()))
    info["devices"] = sorted({s.get("device", "") for s in settings})
    info["shard_seconds"] = [s.get("seconds") for s in sorted(settings, key=lambda s: s["shard"])]
    return rows, info


def merge(out):
    """Write out/metrics.json and out/run_info.json from the shards in out; returns the metrics."""
    out = Path(out)
    rows, info = load_run(out)
    m = metrics([r["dist_m"] for r in rows], [r["yaw_err"] for r in rows], [r["lat_m"] for r in rows],
                [r["lon_m"] for r in rows])
    m["infer_time_sec_mean"] = float(np.mean([r["infer_s"] for r in rows]))
    m["n_pairs_evaluated"] = float(len(rows))
    m["n_pairs_skipped"] = 0.0
    (out / "metrics.json").write_text(json.dumps(m, indent=1) + "\n")
    (out / "run_info.json").write_text(json.dumps(info, indent=1) + "\n")
    print(f"KITTI {info['split_name']}, form {info['form']}, {len(rows)} pairs:")
    for key, value in m.items():
        print(f"  {key}: {value:.4f}")
    print(f"wrote {out / 'metrics.json'}")
    return m


def main(argv=None):
    ap = argparse.ArgumentParser(description="Merge the shards of a KITTI evaluation into metrics.json.")
    ap.add_argument("--out", required=True, help="output folder of eval_kitti.py")
    merge(ap.parse_args(argv).out)


if __name__ == "__main__":
    main()
