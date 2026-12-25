"""The KITTI evaluation of eval/kitti on synthetic data: no KITTI data, no weights, CPU only. Covers score() on
hand-computed poses, metrics() and the merge of shards, the split-file check, the input forms and a whole run of
eval_kitti.run() with a stand-in for the network."""
import argparse
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

EVAL_DIR = Path(__file__).resolve().parents[1] / "eval" / "kitti"
if str(EVAL_DIR) not in sys.path:
    sys.path.insert(0, str(EVAL_DIR))

import eval_kitti  # noqa: E402
import kitti_data  # noqa: E402
import merge  # noqa: E402
import visualize  # noqa: E402

DATE, DRIVE = "2011_09_26", "2011_09_26_drive_0001_sync"
FX, GROUND_W, GROUND_H = 700.0, 1240, 370      # synthetic camera: focal length and image size (pixels)


@pytest.fixture(autouse=True)
def restore_torch_flags():
    """eval_kitti.run() turns on deterministic algorithms for the process; restore the flags after each test."""
    flags = (torch.are_deterministic_algorithms_enabled(), torch.backends.cudnn.deterministic,
             torch.backends.cudnn.benchmark)
    yield
    torch.use_deterministic_algorithms(flags[0])
    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = flags[1], flags[2]


def deg(width_px, focal_px):
    return math.degrees(2 * math.atan(width_px / 2.0 / focal_px))


# ---------------------------------------------------------------- score()

def test_score_perfect():
    gt = kitti_data.ground_truth_poses(0.3, -0.7, 42.0)
    res = eval_kitti.score(gt, gt.clone(), 0.2, 0.2, 252, 504)
    assert res["dist_m"] == pytest.approx(0.0, abs=1e-6) and res["yaw_err"] == pytest.approx(0.0, abs=0.05)
    # 0.3 x 20 m ahead and 0.7 x 20 m to the right of the heading, turned by 42 deg; x = image right, y = image up
    x = 6.0 * math.cos(math.radians(42)) + 14.0 * math.sin(math.radians(42))
    y = 6.0 * math.sin(math.radians(42)) - 14.0 * math.cos(math.radians(42))
    assert res["u_gt"] == pytest.approx(252 + x / 0.2, abs=1e-3) and res["v_gt"] == pytest.approx(126 - y / 0.2, abs=1e-3)


@pytest.mark.parametrize("theta", [0.0, 90.0, -135.0])
def test_score_offsets(theta):
    """The prediction 3 m ahead of and 4 m to the left of the true camera: 5 m off, longitudinal +3, lateral +4."""
    gt = kitti_data.ground_truth_poses(0.0, 0.0, theta)
    c, s = math.cos(math.radians(theta)), math.sin(math.radians(theta))
    pred = gt.clone()
    pred[1, 0, 3] += 3.0 * c - 4.0 * s
    pred[1, 1, 3] += 3.0 * s + 4.0 * c
    res = eval_kitti.score(gt, pred, 0.25, 0.25, 504, 504)
    assert res["dist_m"] == pytest.approx(5.0, abs=1e-5)
    assert res["lon_m"] == pytest.approx(3.0, abs=1e-5) and res["lat_m"] == pytest.approx(4.0, abs=1e-5)
    assert res["dir_gt"] == pytest.approx([c, -s], abs=1e-6)


def test_score_heading_and_scale():
    gt = kitti_data.ground_truth_poses(0.0, 0.0, 0.0)
    pred = gt.clone()
    a = math.radians(30.0)
    turn = torch.tensor([[math.cos(a), -math.sin(a), 0.0], [math.sin(a), math.cos(a), 0.0], [0.0, 0.0, 1.0]])
    pred[1, :3, :3] = turn @ gt[1, :3, :3]
    pred[1, 0, 3] = 2.0                                  # 2 model units ahead, 0.01 units per pixel: 200 px
    res = eval_kitti.score(gt, pred, 0.01, 0.2, 504, 504)
    assert res["yaw_err"] == pytest.approx(30.0, abs=1e-3)
    assert res["u_pd"] == pytest.approx(252 + 200.0, abs=1e-3) and res["dist_m"] == pytest.approx(40.0, abs=1e-3)


def test_score_clamp():
    gt = kitti_data.ground_truth_poses(0.0, 0.0, 0.0)
    pred = gt.clone()
    pred[1, 0, 3] = 50.0                                 # beyond the clamp of 20 model units
    res = eval_kitti.score(gt, pred, 0.01, 0.2, 504, 504)
    assert res["u_pd"] == pytest.approx(20.0 / 0.01 + 252)


# ---------------------------------------------------------------- metrics() and the merge

def test_metrics_strict_thresholds():
    m = merge.metrics([2.0, 4.0], [1.0, 3.0], [1.0, -0.5], [3.0, -5.0])
    assert m["MeterError-Ground-Mean"] == 3.0 and m["MeterError-Ground-Med"] == 3.0 and m["YawError-Ground-Med"] == 2.0
    assert m["Lateral-R@1m-Ground"] == 50.0 and m["Lateral-R@3m-Ground"] == 100.0       # 1.0 is not below 1 m
    assert m["Longitudinal-R@3m-Ground"] == 0.0 and m["Longitudinal-R@5m-Ground"] == 50.0
    assert m["Orientation-R@1deg-Ground"] == 0.0 and m["Orientation-R@3deg-Ground"] == 50.0
    assert m["Orientation-R@5deg-Ground"] == 100.0
    assert all(np.isnan(v) for v in merge.metrics([], [], [], []).values())


METRIC_KEYS = ["MeterError-Ground-Mean", "MeterError-Ground-Med", "YawError-Ground-Mean", "YawError-Ground-Med",
               "Lateral-R@1m-Ground", "Longitudinal-R@1m-Ground", "Lateral-R@3m-Ground", "Longitudinal-R@3m-Ground",
               "Lateral-R@5m-Ground", "Longitudinal-R@5m-Ground", "Orientation-R@1deg-Ground",
               "Orientation-R@3deg-Ground", "Orientation-R@5deg-Ground"]


def test_metrics_keys():
    assert list(merge.metrics([1.0], [1.0], [1.0], [1.0])) == METRIC_KEYS
    assert list(merge.metrics([], [], [], [])) == METRIC_KEYS


def test_metrics_orientation_5deg():
    # heading errors 0.5 and 4.6 deg are below 5 deg; 5.0 (exactly at the threshold: strict <) and 5.4 are not
    m = merge.metrics([1.0] * 4, [0.5, 4.6, 5.0, 5.4], [0.0] * 4, [0.0] * 4)
    assert m["Orientation-R@5deg-Ground"] == 50.0
    assert m["Orientation-R@1deg-Ground"] == 25.0 and m["Orientation-R@3deg-Ground"] == 25.0


SETTINGS = {"form": "paper", "size_hw": [252, 504], "split_sha256": "ab", "split_pairs": 4, "n_pairs": 4,
            "ground_root": "/g", "ground_subdir": "image_02/data", "weights": "/w", "pred_clip_units": 20.0,
            "seed": 1111, "kitti_root": "/k", "limit": None, "cross3r_version": "1.0.0", "torch": "2.5.1",
            "split_name": "test2"}
OTHER = {"form": "square", "size_hw": [504, 504], "split_sha256": "cd", "split_pairs": 5, "n_pairs": 5,
         "ground_root": "/g2", "ground_subdir": "image_02/x", "weights": "/w2", "pred_clip_units": 10.0, "seed": 1,
         "kitti_root": "/k2", "limit": 4, "cross3r_version": "0.9", "torch": "2.7.1", "nshards": 3}


def write_shards(out, rows_per_shard=((0, 2), (1, 3)), change=None, hfov=None):
    n = len(rows_per_shard)
    for s, idxs in enumerate(rows_per_shard):
        rows = [{"idx": i, "dist_m": 1.0 + i, "yaw_err": 2.0, "lat_m": 0.5, "lon_m": -0.5, "infer_s": 0.1,
                 "form": "paper"} for i in idxs]
        (out / f"shard_{s:02d}_of_{n:02d}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        meta = dict(SETTINGS, shard=s, nshards=n, device="cpu", seconds=1.0)
        if hfov is not None:
            meta["ground_hfov_deg"] = hfov[s]
        if s == n - 1 and change:
            meta.update(change)
        (out / f"shard_{s:02d}_of_{n:02d}.json").write_text(json.dumps(meta))


def test_merge_ok(tmp_path):
    write_shards(tmp_path, hfov=({"2011_09_26": 55.7}, {"2011_09_26": 55.7, "2011_09_28": 54.1}))
    m = merge.merge(tmp_path)
    assert m["n_pairs_evaluated"] == 4.0 and m["MeterError-Ground-Mean"] == 2.5
    info = json.loads((tmp_path / "run_info.json").read_text())
    assert info["nshards"] == 2 and info["seed"] == 1111 and info["torch"] == "2.5.1"
    assert info["ground_hfov_deg"] == {"2011_09_26": 55.7, "2011_09_28": 54.1}
    assert json.loads((tmp_path / "metrics.json").read_text()) == m


@pytest.mark.parametrize("key", sorted(OTHER))
def test_merge_refuses_mixed_settings(tmp_path, key):
    write_shards(tmp_path, change={key: OTHER[key]})
    with pytest.raises(SystemExit, match=f": {key} = "):
        merge.merge(tmp_path)


def test_merge_refuses_other_field_of_view(tmp_path):
    write_shards(tmp_path, hfov=({"2011_09_26": 55.7}, {"2011_09_26": 54.0}))
    with pytest.raises(SystemExit, match="field of view"):
        merge.merge(tmp_path)


@pytest.mark.parametrize("rows", [((0, 2), (1,)), ((0, 2), (1, 2, 3))])
def test_merge_refuses_missing_or_duplicate_pairs(tmp_path, rows):
    write_shards(tmp_path, rows_per_shard=rows)
    with pytest.raises(SystemExit, match="expected each of the pairs"):
        merge.merge(tmp_path)


# ---------------------------------------------------------------- split files, satellite scale, input forms

def test_split_check(tmp_path):
    split = tmp_path / "split.txt"
    split.write_text(f"{DATE}/{DRIVE}/0000000000.png 0.1 -0.2 0.3\n")
    with pytest.raises(ValueError, match="allow-split-mismatch"):
        kitti_data.check_split(split)
    assert kitti_data.check_split(split, allow_mismatch=True)["name"] == "unknown"
    assert sorted(kitti_data.KNOWN_SPLITS.values()) == [("test1", 3773), ("test2", 7542)]
    assert kitti_data.read_split(split) == [(f"{DATE}/{DRIVE}/0000000000.png", 0.1, -0.2, 0.3)]


def test_satellite_scale(tmp_path):
    m = 156543.03392 * math.cos(math.radians(49.015)) / 2 ** 18 / 2
    assert kitti_data.satellite_m_per_px() == pytest.approx(m, rel=1e-12)
    split = make_kitti(tmp_path, frames=1)
    data = kitti_data.KittiPairs(tmp_path, split, allow_split_mismatch=True)
    assert data.shift_m_per_px == kitti_data.satellite_m_per_px()                 # float64, for the image shifts
    assert data.score_m_per_px == float(np.float32(kitti_data.satellite_m_per_px()))  # float32, for the scoring
    assert data[0]["sat_m_per_px"] == data.score_m_per_px


def ground_image():
    x = np.broadcast_to(np.linspace(10, 250, GROUND_W)[None, :, None], (GROUND_H, GROUND_W, 1))
    y = np.broadcast_to(np.linspace(10, 250, GROUND_H)[:, None, None], (GROUND_H, GROUND_W, 1))
    return Image.fromarray(np.concatenate([x, y, np.full((GROUND_H, GROUND_W, 1), 128.0)], axis=2).astype(np.uint8))


K = (FX, FX, GROUND_W / 2.0, GROUND_H / 2.0)
HFOV = {"paper": deg(504 * GROUND_H / 252.0, FX), "square": deg(GROUND_H, FX),
        "pad55": deg(504 * GROUND_H / 252.0, FX), "pad81": deg(GROUND_W, FX)}


@pytest.mark.parametrize("form", sorted(kitti_data.FORMS))
def test_ground_forms(form):
    image, k, box = kitti_data.ground_view(ground_image(), K, form)
    h, w = kitti_data.FORMS[form]
    assert image.size == (w, h) and h % 14 == 0 and w % 14 == 0
    expected_box = {"paper": (0, 0, 504, 252), "square": (0, 0, 504, 504), "pad55": (0, 126, 504, 378),
                    "pad81": (0, 177, 504, 327)}[form]          # pad81: 370 x 504 / 1240 = 150 rows, centred
    assert box == expected_box
    pixels = np.asarray(image)
    inside = np.zeros((h, w), bool)
    inside[box[1]:box[3], box[0]:box[2]] = True
    assert (pixels[~inside] == kitti_data.PAD_VALUE).all() and pixels[inside].min() > 0
    assert kitti_data.field_of_view(k, box)[0] == pytest.approx(HFOV[form], abs=0.05)


def test_ground_too_narrow():
    narrow = Image.new("RGB", (400, 370))
    with pytest.raises(ValueError, match="cannot crop"):
        kitti_data.ground_view(narrow, K, "paper")


# ---------------------------------------------------------------- eval_kitti.run() on a synthetic KITTI folder

def make_kitti(root, frames=3):
    """A KITTI-like folder of one date and drive (ground images, OXTS, calibration, satellite tiles) and a split file."""
    raw = root / "raw_data" / DATE
    for sub in (raw / DRIVE / "image_02" / "data", raw / DRIVE / "oxts" / "data", root / "satmap" / DATE / DRIVE):
        sub.mkdir(parents=True, exist_ok=True)
    p_rect = [FX, 0, GROUND_W / 2.0, 0, 0, FX, GROUND_H / 2.0, 0, 0, 0, 1, 0]
    (raw / "calib_cam_to_cam.txt").write_text("P_rect_02: " + " ".join(f"{v:e}" for v in p_rect) + "\n")
    lines = []
    for i in range(frames):
        name = f"{i:010d}"
        ground_image().save(raw / DRIVE / "image_02" / "data" / f"{name}.png")
        tile = np.zeros((640, 640, 3), np.uint8)
        tile[:, :, 0] = np.linspace(0, 255, 640)[None, :]
        tile[:, :, 1] = np.linspace(0, 255, 640)[:, None]
        Image.fromarray(tile).save(root / "satmap" / DATE / DRIVE / f"{name}.png")
        (raw / DRIVE / "oxts" / "data" / f"{name}.txt").write_text(" ".join(["49.0", "8.4", "110.0", "0.0", "0.0",
                                                                            f"{0.3 * i:.3f}"] + ["0"] * 24) + "\n")
        lines.append(f"{DATE}/{DRIVE}/{name}.png {0.1 * i:.4f} {-0.2 * i:.4f} {0.05 * i:.4f}")
    split = root / "split.txt"
    split.write_text("\n".join(lines) + "\n")
    return split


class StubModel:
    """Stands in for the network: the satellite camera looking down, the ground camera 1 unit ahead of it."""

    def predict(self, views):
        assert [v[1]["kind"] for v in views] == ["satellite", "ground"]
        poses = np.tile(np.eye(4, dtype=np.float32), (2, 1, 1))
        poses[0, :3, :3] = np.diag([1.0, -1.0, -1.0])
        poses[0, :3, 3] = (0.0, 0.0, 5.0)
        poses[1, :3, :3] = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])
        poses[1, :3, 3] = (1.0, 0.0, 0.0)
        return {"camera_poses": poses, "sat_mpp": np.array([0.02, 0.0], np.float32)}


@pytest.fixture
def stub(monkeypatch):
    calls = []

    class StubCross3R:
        @staticmethod
        def from_pretrained(weights, device):
            calls.append((weights, device.type))
            return StubModel()

    monkeypatch.setattr(eval_kitti, "Cross3R", StubCross3R)
    monkeypatch.setattr(eval_kitti.torch.cuda, "is_available", lambda: False)
    return calls


def run_args(tmp_path, split, out, *extra):
    return eval_kitti.parse_args(["--weights", str(tmp_path / "weights"), "--kitti-root", str(tmp_path),
                                  "--split-file", str(split), "--out", str(out), "--allow-split-mismatch", *extra])


def test_run_one_shard(tmp_path, stub):
    """A run with no --form: the default form pad81 (the form of the published numbers), both views 504 x 504."""
    split = make_kitti(tmp_path)
    out = tmp_path / "out"
    eval_kitti.run(run_args(tmp_path, split, out))
    assert stub == [(str(tmp_path / "weights"), "cpu")]
    rows = [json.loads(line) for line in (out / "shard_00_of_01.jsonl").read_text().splitlines()]
    assert [r["idx"] for r in rows] == [0, 1, 2] and all(r["form"] == "pad81" for r in rows)
    # the stand-in puts the camera 1 unit ahead at 0.02 units per pixel: 50 px right of the satellite centre (252, 252)
    assert all(r["u_pd"] == pytest.approx(252 + 50.0) and r["v_pd"] == pytest.approx(252.0) for r in rows)
    assert rows[0]["u_gt"] == pytest.approx(252.0) and rows[0]["v_gt"] == pytest.approx(252.0)
    assert rows[0]["dist_m"] == pytest.approx(50.0 * kitti_data.satellite_m_per_px(), rel=1e-5)
    metrics = json.loads((out / "metrics.json").read_text())
    assert metrics["n_pairs_evaluated"] == 3.0
    info = json.loads((out / "run_info.json").read_text())
    assert info["seed"] == 1111 and info["split_name"] == "unknown" and info["n_pairs"] == 3
    assert info["form"] == "pad81" and info["size_hw"] == [504, 504]
    assert info["ground_hfov_deg"] == {DATE: pytest.approx(HFOV["pad81"], abs=1e-3)}
    assert not list(out.glob("*.tmp"))


def test_run_writes_settings_after_rows(tmp_path, stub, monkeypatch):
    split = make_kitti(tmp_path, frames=2)
    out = tmp_path / "out"
    real, seen = os.replace, []

    def recording_replace(src, dst):
        seen.append((Path(dst).name, sorted(p.name for p in Path(dst).parent.iterdir())))
        return real(src, dst)

    monkeypatch.setattr(os, "replace", recording_replace)
    eval_kitti.run(run_args(tmp_path, split, out, "--shard", "0/2"))
    assert [name for name, _ in seen] == ["shard_00_of_02.jsonl", "shard_00_of_02.json"]
    assert "shard_00_of_02.json" not in seen[0][1]           # no settings before the rows are in place
    assert "shard_00_of_02.jsonl" in seen[1][1]


def test_run_crash_leaves_no_settings(tmp_path, stub, monkeypatch):
    split = make_kitti(tmp_path, frames=2)
    out = tmp_path / "out"
    real = os.replace

    def failing_replace(src, dst):
        if str(dst).endswith(".json"):
            raise OSError("disk full")
        return real(src, dst)

    monkeypatch.setattr(os, "replace", failing_replace)
    with pytest.raises(OSError, match="disk full"):
        eval_kitti.run(run_args(tmp_path, split, out))
    assert (out / "shard_00_of_01.jsonl").exists() and not (out / "shard_00_of_01.json").exists()


def test_run_refuses_shards_of_another_count(tmp_path, stub):
    split = make_kitti(tmp_path, frames=2)
    out = tmp_path / "out"
    out.mkdir()
    (out / "shard_00_of_04.json").write_text("{}")
    with pytest.raises(SystemExit, match="fresh --out"):
        eval_kitti.run(run_args(tmp_path, split, out))
    assert stub == [] and not (out / "shard_00_of_01.jsonl").exists()


def test_run_accepts_shards_of_the_same_count(tmp_path, stub):
    split = make_kitti(tmp_path, frames=2)
    out = tmp_path / "out"
    eval_kitti.run(run_args(tmp_path, split, out, "--shard", "1/2"))
    eval_kitti.run(run_args(tmp_path, split, out, "--shard", "0/2"))
    assert merge.merge(out)["n_pairs_evaluated"] == 2.0


def test_run_refuses_unknown_split_before_anything(tmp_path, stub):
    split = make_kitti(tmp_path, frames=1)
    args = eval_kitti.parse_args(["--weights", "w", "--kitti-root", str(tmp_path), "--split-file", str(split),
                                  "--out", str(tmp_path / "out")])
    with pytest.raises(ValueError, match="not a known split file"):
        eval_kitti.run(args)
    assert stub == [] and not (tmp_path / "out").exists()


# ---------------------------------------------------------------- visualize.py

def test_figure_ground_root():
    info = {"ground_root": "/old/raw_data"}
    ns = lambda **kw: argparse.Namespace(**dict({"kitti_root": None, "ground_root": None}, **kw))  # noqa: E731
    assert visualize.ground_root(ns(), info) == "/old/raw_data"
    assert visualize.ground_root(ns(kitti_root="/new"), info) is None        # KittiPairs: /new/raw_data
    assert visualize.ground_root(ns(kitti_root="/new", ground_root="/g"), info) == "/g"
    assert visualize.ground_root(ns(ground_root="/g"), info) == "/g"
