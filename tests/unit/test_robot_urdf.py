"""The G1's kinematic tree and forward kinematics, against MuJoCo's own answer."""

import json
from pathlib import Path

import numpy as np
import pytest

from alchemypose.robot import assets
from alchemypose.robot.urdf import axis_angle, load_urdf, rpy_matrix, transform

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "unitree_g1"
G1 = load_urdf(FIXTURES / "g1_29dof_rev_1_0.urdf")


def test_the_fixture_is_byte_for_byte_the_pinned_upstream_file() -> None:
    import hashlib

    digest = hashlib.sha256((FIXTURES / "g1_29dof_rev_1_0.urdf").read_bytes()).hexdigest()
    assert digest == assets.FILES[assets.URDF]


def test_the_g1_has_29_actuated_joints_in_unitree_motor_order() -> None:
    names = G1.joint_names
    assert len(names) == 29
    assert names[:6] == [
        "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint",
        "left_knee_joint", "left_ankle_pitch_joint", "left_ankle_roll_joint",
    ]
    assert names[12:15] == ["waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint"]
    assert names[-1] == "right_wrist_yaw_joint"
    assert G1.root == "pelvis"


def test_joint_limits_are_read() -> None:
    knee = G1.actuated[G1.index("left_knee_joint")]
    assert (knee.lower, knee.upper) == pytest.approx((-0.087267, 2.8798))
    assert np.all(G1.lower < G1.upper)


def test_every_mesh_the_model_draws_is_one_the_asset_registry_fetches() -> None:
    meshes = {visual.mesh for visuals in G1.visuals.values() for visual in visuals}
    assert meshes == {name for name in assets.FILES if name.startswith("meshes/")}


def test_rpy_is_fixed_axis_roll_then_pitch_then_yaw() -> None:
    # A quarter yaw maps x to y; a quarter roll maps y to z; together, x -> y.
    assert rpy_matrix(0, 0, np.pi / 2) @ np.array([1, 0, 0]) == pytest.approx([0, 1, 0])
    assert rpy_matrix(np.pi / 2, 0, 0) @ np.array([0, 1, 0]) == pytest.approx([0, 0, 1])
    combined = rpy_matrix(0.3, -0.2, 1.1)
    assert combined == pytest.approx(rpy_matrix(0, 0, 1.1) @ rpy_matrix(0, -0.2, 0) @ rpy_matrix(0.3, 0, 0))


def test_axis_angle_is_a_rotation() -> None:
    rotation = axis_angle(np.array([1.0, 2.0, -0.5]), 0.7)
    assert rotation @ rotation.T == pytest.approx(np.eye(3))
    assert np.linalg.det(rotation) == pytest.approx(1.0)


@pytest.mark.parametrize("case", range(3))
def test_forward_kinematics_matches_mujoco_on_every_link(case: int) -> None:
    golden = json.loads((FIXTURES / "fk_golden.json").read_text())["cases"][case]
    q = np.array([golden["q"][name] for name in G1.joint_names])
    poses = G1.forward(q)
    assert set(golden["links"]) <= set(poses)
    for link, expected in golden["links"].items():
        assert poses[link][:3, 3] == pytest.approx(expected["pos"], abs=1e-7), link
        assert poses[link][:3, :3].reshape(-1) == pytest.approx(expected["rot"], abs=1e-7), link


def _forward_one_joint_at_a_time(q: np.ndarray, base: np.ndarray) -> tuple[dict, np.ndarray, np.ndarray]:
    """Forward kinematics as written before it was precomputed: the arithmetic the speed-up must keep."""
    values = {j.name: float(v) for j, v in zip(G1.actuated, q, strict=True)}
    index = {j.name: i for i, j in enumerate(G1.actuated)}
    axes, origins = np.zeros((len(G1.actuated), 3)), np.zeros((len(G1.actuated), 3))
    poses = {G1.root: base}
    stack = [G1.root]
    while stack:
        parent = stack.pop()
        for joint in G1._children.get(parent, ()):
            frame = poses[parent] @ joint.origin
            if joint.name in index:
                axes[index[joint.name]] = frame[:3, :3] @ (joint.axis / np.linalg.norm(joint.axis))
                origins[index[joint.name]] = frame[:3, 3]
            local = joint.origin
            if joint.kind in ("revolute", "continuous"):
                local = local @ transform(axis_angle(joint.axis, values[joint.name]), np.zeros(3))
            poses[joint.child] = poses[parent] @ local
            stack.append(joint.child)
    return poses, axes, origins


def _random_bases(rng: np.random.Generator, count: int) -> np.ndarray:
    bases = np.tile(np.eye(4), (count, 1, 1))
    for t in range(count):
        bases[t, :3, :3] = rpy_matrix(*rng.uniform(-np.pi, np.pi, 3))
        bases[t, :3, 3] = rng.normal(size=3)
    return bases


def test_forward_kinematics_is_bit_for_bit_what_it_was_before_it_was_precomputed() -> None:
    rng = np.random.default_rng(7)
    for base in _random_bases(rng, 20):
        q = rng.uniform(G1.lower, G1.upper)
        poses, axes, origins = G1.forward_with_axes(q, base)
        old_poses, old_axes, old_origins = _forward_one_joint_at_a_time(q, base)
        assert list(poses) == list(old_poses), "the same links, visited in the same order"
        assert all(np.array_equal(poses[k], old_poses[k]) for k in poses)
        assert np.array_equal(axes, old_axes) and np.array_equal(origins, old_origins)


def test_many_frames_at_once_give_each_frame_bit_for_bit() -> None:
    rng = np.random.default_rng(8)
    count = 50
    q = rng.uniform(G1.lower, G1.upper, size=(count, len(G1.actuated)))
    bases = _random_bases(rng, count)
    poses, axes, origins = G1.forward_batch(q, bases)
    for t in range(count):
        one, one_axes, one_origins = G1.forward_with_axes(q[t], bases[t])
        assert all(np.array_equal(poses[k][t], one[k]) for k in one), t
        assert np.array_equal(axes[t], one_axes) and np.array_equal(origins[t], one_origins), t
    without = G1.forward_batch(q[:3])[0]["left_ankle_roll_link"]
    assert np.array_equal(without[1], G1.forward(q[1])["left_ankle_roll_link"]), "no base is the origin"
    with pytest.raises(ValueError, match="29"):
        G1.forward_batch(q[:, :5])
