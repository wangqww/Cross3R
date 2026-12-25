import math

import numpy as np
import pytest

from cross3r.export import (apply_frame, camera_on_satellite, camera_records, heading_deg, output_frame,
                            pose_in_frame, read_ply, write_ply)

SIZE = 504
SAT_MPP = 0.002     # model units per satellite input pixel
M_PER_UNIT = 100.0  # metres per model unit


def rotation(seed=1111):
    q = np.random.default_rng(seed).normal(size=4)
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def pose(R, t):
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, t
    return T


# camera orientations in the satellite frame (x image right, y image down, z down): columns x_cam, y_cam, z_cam
LOOK_RIGHT = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])   # level, facing image right
LOOK_UP = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])     # level, facing image up
NADIR_TOP_RIGHT = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])  # straight down, its top to the right


def scene():
    R_sat, t_sat = rotation(), np.array([1.0, 2.0, 3.0])
    sat = pose(R_sat, t_sat)
    P = np.array([0.1, -0.05, 0.3])  # camera centre in the satellite frame
    cam = pose(R_sat @ LOOK_RIGHT, t_sat + R_sat @ P)
    depth = np.full((SIZE, SIZE), 0.5)
    return sat, cam, P, depth


def test_rotations_are_proper():
    for R in (LOOK_RIGHT, LOOK_UP, NADIR_TOP_RIGHT, rotation()):
        assert np.allclose(R.T @ R, np.eye(3)) and np.isclose(np.linalg.det(R), 1.0)


def test_camera_on_satellite_position_and_heading():
    sat, cam, P, depth = scene()
    rec = camera_on_satellite(sat, cam, SAT_MPP, SIZE, depth, M_PER_UNIT)
    assert rec["u"] == pytest.approx(0.1 / SAT_MPP + SIZE / 2)   # 302
    assert rec["v"] == pytest.approx(-0.05 / SAT_MPP + SIZE / 2)  # 227
    assert rec["x_m"] == pytest.approx(10.0)
    assert rec["y_m"] == pytest.approx(5.0)  # above the image centre = positive y
    assert rec["x_m"] == pytest.approx((rec["u"] - SIZE / 2) * SAT_MPP * M_PER_UNIT)
    assert rec["y_m"] == pytest.approx(-(rec["v"] - SIZE / 2) * SAT_MPP * M_PER_UNIT)
    assert rec["heading_deg"] == pytest.approx(90.0)
    assert rec["tilt_down_deg"] == pytest.approx(0.0, abs=1e-9)
    assert rec["height_m"] == pytest.approx((0.5 - 0.3) * M_PER_UNIT)
    assert rec["inside_satellite"]


def test_headings():
    assert heading_deg(LOOK_UP) == pytest.approx(0.0)
    assert heading_deg(LOOK_RIGHT) == pytest.approx(90.0)
    assert heading_deg(np.diag([-1.0, -1.0, 1.0]) @ LOOK_UP) == pytest.approx(180.0)
    assert heading_deg(np.diag([-1.0, -1.0, 1.0]) @ LOOK_RIGHT) == pytest.approx(270.0)
    assert heading_deg(NADIR_TOP_RIGHT) == pytest.approx(90.0)  # looking down: the camera's up direction


def test_height_uses_local_ground():
    sat, cam, P, depth = scene()
    depth[200:260, 270:330] = 0.8  # raised ground block around the camera pixel (302, 227)
    rec = camera_on_satellite(sat, cam, SAT_MPP, SIZE, depth, M_PER_UNIT)
    assert rec["height_m"] == pytest.approx((0.8 - 0.3) * M_PER_UNIT)


def test_camera_outside_satellite():
    sat, cam, P, depth = scene()
    depth[:10, :10] = 0.9
    far = pose(cam[:3, :3], sat[:3, 3] + sat[:3, :3] @ np.array([1.0, 0.0, 0.3]))  # u = 752
    rec = camera_on_satellite(sat, far, SAT_MPP, SIZE, depth, M_PER_UNIT)
    assert not rec["inside_satellite"] and rec["u"] == pytest.approx(752.0)
    assert rec["height_m"] == pytest.approx((np.percentile(depth, 90) - 0.3) * M_PER_UNIT)


def test_records_and_output_frame():
    sat, cam, P, depth = scene()
    local = np.zeros((2, SIZE, SIZE, 3))
    local[0][..., 2] = depth
    pred = {"kinds": ["satellite", "ground"], "camera_poses": np.stack([sat, cam]),
            "sat_mpp": np.array([SAT_MPP, 0.0]), "local_points": local,
            "infos": [{"file": "sat.png", "size": SIZE, "crop_box": [100, 0, 1108, 1008], "scale": SIZE / 1008},
                      {"file": "g.jpg"}]}
    frame = output_frame(pred["camera_poses"], pred["kinds"], local, M_PER_UNIT)
    recs = camera_records(pred, frame, M_PER_UNIT)
    assert recs[0]["kind"] == "satellite" and "u" not in recs[0]
    c2w_sat = np.array(recs[0]["c2w"])
    assert np.allclose(c2w_sat[:3, :3], np.diag([1.0, -1.0, -1.0]), atol=1e-6)
    assert np.allclose(c2w_sat[:3, 3], [0.0, 0.0, 0.5 * M_PER_UNIT], atol=1e-4)
    c2w = np.array(recs[1]["c2w"])
    assert np.allclose(c2w[:3, 3], [recs[1]["x_m"], recs[1]["y_m"], recs[1]["height_m"]], atol=1e-4)
    assert np.allclose(c2w[:3, :3].T @ c2w[:3, :3], np.eye(3), atol=1e-6)
    assert recs[1]["u_original"] == pytest.approx(100 + 302 * 1008 / SIZE)
    assert recs[1]["v_original"] == pytest.approx(227 * 1008 / SIZE)
    # the ground below the satellite image centre maps to the origin
    below = sat[:3, 3] + sat[:3, :3] @ np.array([0.0, 0.0, 0.5])
    assert np.allclose(apply_frame(frame, below), 0.0, atol=1e-9)
    assert np.allclose(pose_in_frame(frame, cam), c2w, atol=1e-5)


def test_ply_round_trip(tmp_path):
    rng = np.random.default_rng(1111)
    xyz = rng.normal(size=(1000, 3)).astype(np.float32) * 50
    rgb = rng.integers(0, 256, size=(1000, 3), dtype=np.uint8)
    path = tmp_path / "points.ply"
    write_ply(path, xyz, rgb)
    data = path.read_bytes()
    header = data[:data.index(b"end_header\n") + len(b"end_header\n")].decode("ascii")
    assert header.startswith("ply\nformat binary_little_endian 1.0\nelement vertex 1000\n")
    assert "comment" not in header and "obj_info" not in header
    assert len(data) == len(header) + 15 * 1000
    xyz2, rgb2 = read_ply(path)
    assert np.array_equal(xyz2, xyz) and np.array_equal(rgb2, rgb)
