"""BeyondMimic's training motion, computed with numpy: orders, resampling, poses, velocities.

The two ``golden`` tests compare with what BeyondMimic's own converter wrote in
Isaac Lab. Those files are not in this repository (they come from another
project and a third-party clip): set ``ALCHEMYPOSE_BM_GOLDEN`` to the folder
that holds them, or the tests are skipped.
"""

import json
import os
from pathlib import Path

import numpy as np
import pytest

from alchemypose.errors import TrainingAssetError
from alchemypose.robot import bodies, export
from alchemypose.robot.urdf import load_urdf

URDF = Path(__file__).resolve().parents[1] / "fixtures" / "unitree_g1" / "g1_29dof_rev_1_0.urdf"
G1 = load_urdf(URDF)
ASSET = bodies.load_training_asset(URDF)
NAMES = list(G1.joint_names)
GOLDEN = Path(os.environ["ALCHEMYPOSE_BM_GOLDEN"]) if os.environ.get("ALCHEMYPOSE_BM_GOLDEN") else None
GOLDEN_FILES = ("street_dance_30fps.csv", "street_dance_beyondmimic_50fps.npz", "main_inspire.urdf", "isaac_order.json")
_absent = pytest.mark.skipif(
    GOLDEN is None or not all((GOLDEN / f).is_file() for f in GOLDEN_FILES),
    reason="set ALCHEMYPOSE_BM_GOLDEN to the folder with BeyondMimic's golden files",
)


def golden(test):  # type: ignore[no-untyped-def]
    """Marked ``golden`` and skipped without the files, like the ``models`` tests without weights."""
    return pytest.mark.golden(_absent(test))


def _yaw_quat(angle: np.ndarray) -> np.ndarray:
    return np.column_stack([np.cos(angle / 2), np.zeros_like(angle), np.zeros_like(angle), np.sin(angle / 2)])


def _rotvec_quat(vectors: np.ndarray) -> np.ndarray:
    angle = np.linalg.norm(vectors, axis=1, keepdims=True)
    axis = np.where(angle > 0, vectors / np.where(angle > 0, angle, 1.0), 0.0)
    return np.hstack([np.cos(angle / 2), axis * np.sin(angle / 2)])


def _quat_error(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """About the rotation angle between them, radians, with linear precision near zero."""
    sign = np.sign(np.sum(a * b, axis=-1, keepdims=True))
    return 2.0 * np.linalg.norm(a - np.where(sign == 0, 1.0, sign) * b, axis=-1)


# ------------------------------------------------------------- no fixtures


def test_the_isaac_joint_order_is_a_permutation_that_round_trips() -> None:
    assert sorted(bodies.ISAAC_JOINT_NAMES) == sorted(NAMES) and len(bodies.ISAAC_BODY_NAMES) == 30
    q = np.arange(29, dtype=float)[None]
    to_isaac = [NAMES.index(n) for n in bodies.ISAAC_JOINT_NAMES]
    back = [bodies.ISAAC_JOINT_NAMES.index(n) for n in NAMES]
    assert NAMES != list(bodies.ISAAC_JOINT_NAMES), "not the URDF's order"
    np.testing.assert_array_equal(q[:, to_isaac][:, back], q)
    states = bodies.body_states(ASSET, np.zeros((3, 3)), np.tile([1.0, 0, 0, 0], (3, 1)), np.repeat(q, 3, 0), NAMES, 50)
    np.testing.assert_array_equal(states["joint_pos"][0], q[0, to_isaac])


@pytest.mark.parametrize(("count", "fps", "frames"), [(918, 30.0, 1529), (2, 30.0, 2), (31, 30.0, 50), (100, 50.0, 99),
                                                        (61, 60.0, 50)])
def test_the_frame_count_follows_csv_to_npz_rule(count: int, fps: float, frames: int) -> None:
    i0, i1, blend = bodies.resample_rule(count, fps)
    assert len(i0) == frames == len(np.arange(0, (count - 1) / fps, 1 / 50))
    assert i0[0] == 0 and np.all(i1 <= count - 1) and np.all((blend >= 0) & (blend < 1 + 1e-12))


def test_a_still_pose_has_no_velocity() -> None:
    q = np.tile(np.linspace(-0.2, 0.2, 29), (12, 1))
    root_pos, root_quat = np.tile([0.1, 0.2, 0.78], (12, 1)), np.tile([1.0, 0, 0, 0], (12, 1))
    states = bodies.body_states(ASSET, root_pos, root_quat, q, NAMES, 50)
    for key in ("joint_vel", "body_lin_vel_w", "body_ang_vel_w"):
        assert np.abs(states[key]).max() == 0.0, key


def test_a_root_spinning_about_z_turns_every_body_at_its_rate() -> None:
    rate, count = 1.3, 20
    q = np.tile(np.linspace(-0.3, 0.3, 29), (count, 1))
    yaw = rate * np.arange(count) / 50
    states = bodies.body_states(ASSET, np.tile([0.0, 0.0, 0.78], (count, 1)), _yaw_quat(yaw), q, NAMES, 50)
    np.testing.assert_allclose(states["body_ang_vel_w"], np.broadcast_to([0.0, 0.0, rate], (count, 30, 3)), atol=1e-9)


def test_a_root_travelling_and_turning_about_every_axis_moves_every_body_rigidly() -> None:
    count, dt = 25, 1 / 50
    omega, velocity = np.array([0.4, -0.7, 1.1]), np.array([0.3, -0.2, 0.05])
    t = np.arange(count) * dt
    root_quat = _rotvec_quat(np.outer(t, omega))                  # constant world angular velocity
    root_pos = np.array([0.1, 0.0, 0.75]) + np.outer(t, velocity)
    q = np.tile(np.linspace(-0.4, 0.4, 29), (count, 1))          # joints held still
    states = bodies.body_states(ASSET, root_pos, root_quat, q, NAMES, 50)
    np.testing.assert_allclose(states["body_ang_vel_w"], np.broadcast_to(omega, (count, 30, 3)), atol=1e-9)
    for k in range(count):
        poses = G1.forward(q[k], np.vstack([np.hstack([bodies.quat_to_matrix(root_quat[k]), root_pos[k][:, None]]),
                                            [0, 0, 0, 1]]))
        centres = np.array([poses[b][:3, :3] @ ASSET.com[b] + poses[b][:3, 3] for b in bodies.ISAAC_BODY_NAMES])
        expected = velocity + np.cross(omega, centres - centres[0])
        np.testing.assert_allclose(states["body_lin_vel_w"][k], expected, atol=1e-9)


def test_the_centres_of_mass_include_what_is_fixed_to_each_body() -> None:
    # The hand-less model's rubber hand hangs off the wrist-yaw link on a fixed joint.
    alone = bodies.merged_centres_of_mass(URDF, ("left_wrist_yaw_link",))
    assert alone["left_wrist_yaw_link"][0] > 0.0
    assert set(ASSET.com) == set(bodies.ISAAC_BODY_NAMES)


def test_shepperds_quaternion_is_precise_near_zero_components() -> None:
    rng = np.random.default_rng(0)
    q = rng.normal(size=(500, 4))
    q[:100, 1:] *= 1e-7                                           # nearly identity
    q[100:200, 0] *= 1e-7                                         # nearly half turns
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    back = bodies.matrix_to_quat(bodies.quat_to_matrix(q))
    assert _quat_error(back, q).max() < 1e-12


def _broken_urdf(tmp_path: Path, old: str, new: str) -> Path:
    path = tmp_path / "robot.urdf"
    path.write_text(URDF.read_text().replace(old, new))
    return path


def test_a_training_urdf_missing_a_joint_or_a_link_is_refused(tmp_path: Path) -> None:
    with pytest.raises(TrainingAssetError, match="left_elbow_joint"):
        bodies.load_training_asset(_broken_urdf(tmp_path, '"left_elbow_joint"', '"left_elbow_hinge"'))
    with pytest.raises(TrainingAssetError, match="torso_link"):
        bodies.load_training_asset(_broken_urdf(tmp_path, '"torso_link"', '"chest_link"'))
    with pytest.raises(TrainingAssetError, match="not found"):
        bodies.load_training_asset(tmp_path / "nowhere.urdf")


def test_the_export_writes_every_key_the_trainer_reads_and_loads_without_pickle(tmp_path: Path) -> None:
    count = 31
    q = np.tile(np.linspace(-0.2, 0.2, 29), (count, 1))
    q[:, NAMES.index("left_elbow_joint")] += np.linspace(0, 0.5, count)
    rows = np.column_stack([np.zeros((count, 2)), np.full(count, 0.78), np.zeros((count, 3)), np.ones(count), q])
    reference = export.from_unitree_rows(rows, NAMES, fps=30.0)
    path = tmp_path / "m.npz"
    export.save_beyondmimic_npz(reference, URDF, path)
    with np.load(path) as data:
        assert data["fps"].dtype == np.int64 and data["fps"].tolist() == [50]
        frames = len(np.arange(0, 1.0, 1 / 50))
        for key, shape in (("joint_pos", (29,)), ("joint_vel", (29,)), ("body_pos_w", (30, 3)),
                           ("body_quat_w", (30, 4)), ("body_lin_vel_w", (30, 3)), ("body_ang_vel_w", (30, 3))):
            assert data[key].dtype == np.float32 and data[key].shape == (frames, *shape), key
        assert data["joint_names"].tolist() == list(bodies.ISAAC_JOINT_NAMES)
        assert data["body_names"].tolist() == list(bodies.ISAAC_BODY_NAMES)
        meta = json.loads(str(data["metadata"]))
    assert meta["training_urdf"] == URDF.name and len(meta["training_urdf_sha256"]) == 64
    assert len(meta["standing"]) == frames and meta["input_fps"] == 30.0


# ------------------------------------------------------------- against Isaac


@golden
def test_a_poses_and_velocities_match_isaac_on_its_own_50hz_inputs() -> None:
    assert GOLDEN is not None
    order = json.loads((GOLDEN / "isaac_order.json").read_text())
    assert tuple(order["isaac_joint_names"]) == bodies.ISAAC_JOINT_NAMES
    assert tuple(order["isaac_body_names"]) == bodies.ISAAC_BODY_NAMES
    gold = np.load(GOLDEN / "street_dance_beyondmimic_50fps.npz")
    asset = bodies.load_training_asset(GOLDEN / "main_inspire.urdf")
    states = bodies.body_states(asset, gold["body_pos_w"][:, 0], gold["body_quat_w"][:, 0],
                                gold["joint_pos"].astype(np.float64), list(bodies.ISAAC_JOINT_NAMES), 50)
    errors = {key: np.abs(states[key] - gold[key]).max()
              for key in ("joint_vel", "body_pos_w", "body_lin_vel_w", "body_ang_vel_w")}
    errors["body_quat_w"] = _quat_error(states["body_quat_w"], gold["body_quat_w"].astype(np.float64)).max()
    tolerance = {"joint_vel": 1e-5, "body_pos_w": 1e-5, "body_quat_w": 1e-5, "body_lin_vel_w": 1e-4,
                 "body_ang_vel_w": 1e-4}
    print({key: f"{value:.2e}" for key, value in errors.items()})
    for key, limit in tolerance.items():
        assert errors[key] <= limit, f"{key}: {errors[key]:.2e} > {limit:.0e}"


@golden
def test_b_the_export_matches_isaac_end_to_end_from_the_csv() -> None:
    assert GOLDEN is not None
    gold = np.load(GOLDEN / "street_dance_beyondmimic_50fps.npz")
    names = load_urdf(GOLDEN / "main_inspire.urdf").joint_names
    reference = export.from_unitree_rows(np.loadtxt(GOLDEN / "street_dance_30fps.csv", delimiter=","), names, fps=30.0)
    arrays = export.beyondmimic_arrays(reference, GOLDEN / "main_inspire.urdf")
    assert arrays["fps"].dtype == np.int64 and arrays["fps"].tolist() == [50]
    assert len(arrays["joint_pos"]) == 1529
    tolerance = {  # max, p99, median
        "joint_pos": (1e-5, 1e-5, 1e-6), "joint_vel": (1e-3, 2e-4, 1e-5), "body_pos_w": (2e-3, 5e-4, 1e-5),
        "body_quat_w": (6e-3, 3e-3, 1e-5), "body_lin_vel_w": (5e-2, 1.5e-2, 1e-4),
        "body_ang_vel_w": (1.5e-1, 6e-2, 1e-4),
    }
    for key, (top, p99, median) in tolerance.items():
        ours, theirs = arrays[key].astype(np.float64), gold[key].astype(np.float64)
        error = _quat_error(ours, theirs) if key == "body_quat_w" else np.abs(ours - theirs)
        print(f"{key}: max {error.max():.2e} p99 {np.percentile(error, 99):.2e} median {np.median(error):.2e}")
        assert error.max() <= top, f"{key} max {error.max():.2e}"
        assert np.percentile(error, 99) <= p99, f"{key} p99 {np.percentile(error, 99):.2e}"
        assert np.median(error) <= median, f"{key} median {np.median(error):.2e}"
