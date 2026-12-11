"""Standing up into a clip and back: the pose, the timing, and what is marked."""

from pathlib import Path

import numpy as np
import pytest

from alchemypose.robot import export, stand
from alchemypose.robot.retarget import Retargeter, RobotMotion
from alchemypose.robot.urdf import load_urdf

G1 = load_urdf(Path(__file__).resolve().parents[1] / "fixtures" / "unitree_g1" / "g1_29dof_rev_1_0.urdf")
RETARGET = Retargeter(G1, trajectory_sigma=0.0)
LIMITS = np.array([j.velocity for j in G1.actuated])


def _motion(q: np.ndarray, valid: np.ndarray | None = None, fps: float = 30.0) -> RobotMotion:
    count = len(q)
    return RobotMotion(
        joint_names=G1.joint_names, times=np.arange(count) / fps, q=q,
        root_rotation=np.tile(np.eye(3), (count, 1, 1)),
        root_height=np.array([RETARGET.sole_height(q_t, np.eye(3)) for q_t in q]),
        valid=np.ones(count, dtype=bool) if valid is None else valid,
        error=np.zeros(count), camera_to_world=np.eye(3),
        targets=np.zeros((count, 20, 3)), human=np.zeros((count, 133, 3)),
    )


def _dance(count: int = 12) -> np.ndarray:
    """Between two poses the retarget could give: arms out of the body, soles level."""
    rng = np.random.default_rng(4)
    a, b = (RETARGET.settle(x) for x in rng.uniform(G1.lower, G1.upper, (2, 29)) * 0.5)
    return a + np.linspace(0.0, 1.0, count)[:, None] * (b - a)


def test_the_standing_pose_is_mjlabs_knees_bent_keyframe() -> None:
    q = stand.stand_q(G1.joint_names)
    named = dict(zip(G1.joint_names, q, strict=True))
    assert named["left_knee_joint"] == named["right_knee_joint"] == pytest.approx(0.669)
    assert named["left_hip_pitch_joint"] == pytest.approx(-0.312)
    assert named["left_shoulder_roll_joint"] == pytest.approx(0.2)
    assert named["right_shoulder_roll_joint"] == pytest.approx(-0.2)
    assert named["waist_yaw_joint"] == 0.0
    assert np.all((q >= G1.lower) & (q <= G1.upper))


def test_the_move_in_starts_still_and_lands_on_the_first_frame_within_the_speed_budget() -> None:
    q = _dance()
    reference = export.build_reference(_motion(q), RETARGET, root="fixed")
    standing = reference.standing
    lead = int(np.argmin(standing))                       # first frame of the clip itself
    assert standing[:lead].all() and not standing[lead:lead + len(q)].any() and standing[lead + len(q):].all()
    assert reference.joint_pos[0] == pytest.approx(stand.stand_q(G1.joint_names))
    assert reference.joint_pos[-1] == pytest.approx(stand.stand_q(G1.joint_names))
    assert reference.joint_pos[lead:lead + len(q)] == pytest.approx(q), "the clip itself is untouched"
    hold = int(round(stand.HOLD_S * reference.fps))
    assert np.abs(np.diff(reference.joint_pos[: hold + 1], axis=0)).max() == 0.0, "standing still first"
    peak = np.abs(np.gradient(reference.joint_pos, 1.0 / reference.fps, axis=0))[standing].max(axis=0)
    allowed = np.minimum(0.5 * LIMITS, 3.0)
    assert np.all(peak <= allowed * 1.05), "the moves keep to the same speed limit as the dance"
    from tests.unit.test_robot_retarget import _floor_tilts

    tilts = [_floor_tilts(x) for x in reference.joint_pos[standing]]
    assert max(tilts) <= 5.0 + 1e-6, "and keep a sole on the floor level on the way"


def test_a_pose_far_from_standing_takes_longer_than_one_close_to_it() -> None:
    pose = stand.stand_q(G1.joint_names)
    near, far = pose + 0.05, pose.copy()
    far[G1.joint_names.index("left_shoulder_pitch_joint")] = -2.5
    assert stand.move_seconds(pose, near, LIMITS) == stand.MIN_MOVE_S
    # The G1's shoulders turn at 37 rad/s, so at half of that even 2.7 rad takes
    # under the 1 s floor; a tighter budget shows the scaling.
    assert stand.move_seconds(pose, far, LIMITS) == stand.MIN_MOVE_S
    expected = stand.MIN_JERK_PEAK * 2.7 / (0.05 * 37.0)
    assert stand.move_seconds(pose, far, LIMITS, budget=0.05) == pytest.approx(expected)


def test_without_stand_the_reference_is_the_clip_alone() -> None:
    q = _dance()
    reference = export.build_reference(_motion(q), RETARGET, root="fixed", stand=False)
    assert reference.frames == len(q) and not reference.standing.any()
    assert reference.metadata["stand_pose"] is None


def test_standing_frames_survive_the_npz_and_older_files_read_as_none(tmp_path: Path) -> None:
    reference = export.build_reference(_motion(_dance()), RETARGET)
    path = tmp_path / "m.npz"
    export.save_npz(reference, path)
    assert np.array_equal(export.load_npz(path).standing, reference.standing)
    with np.load(path) as data:
        old = {k: data[k] for k in data.files if k != "standing"}
    np.savez(tmp_path / "old.npz", **old)
    assert not export.load_npz(tmp_path / "old.npz").standing.any()


def test_the_window_pads_a_clip_and_holds_frames_before_the_person_appears() -> None:
    q = _dance()
    valid = np.ones(len(q), dtype=bool)
    valid[:3] = False
    q[:3] = 0.0                                            # what the solve holds before anyone is seen
    padded, pad = stand.with_stand(_motion(q, valid), LIMITS, RETARGET.sole_height)
    assert pad.lead > 0 and pad.tail > 0 and len(padded.q) == pad.lead + len(q) + pad.tail
    clip = padded.q[pad.lead:pad.lead + len(q)]
    assert clip[:3] == pytest.approx(np.tile(q[3], (3, 1))), "held at the first solved pose, not zero"
    assert np.all(np.diff(padded.times) > 0)
    assert np.isnan(padded.targets[: pad.lead]).all() and np.isnan(padded.human[-pad.tail:]).all()
    assert padded.root_height[0] == pytest.approx(RETARGET.sole_height(stand.stand_q(G1.joint_names), np.eye(3)))


def test_a_clip_with_nobody_in_it_is_left_alone() -> None:
    motion = _motion(np.zeros((5, 29)), valid=np.zeros(5, dtype=bool))
    padded, pad = stand.with_stand(motion, LIMITS, RETARGET.sole_height)
    assert padded is motion and pad == stand.Padding(0, 0)


def test_a_move_slowed_through_the_other_hand_is_kept_apart_again_and_one_that_is_not_is_left_alone() -> None:
    """``close``: a slowed move with a sample under the gap is kept apart on the slowed frames, and slowed again."""
    start, end = _dance(2)
    settle = RETARGET.settle
    calls: list[int] = []

    def hands(path: np.ndarray) -> np.ndarray:
        calls.append(len(path))
        return path

    plain = stand._move(start, end, LIMITS, 30.0, 0.5, 3.0, settle, hands)
    never = stand._move(start, end, LIMITS, 30.0, 0.5, 3.0, settle, hands, close=lambda _q: False)
    assert np.array_equal(plain, never), "nothing too close: the move is exactly what it was"
    calls.clear()
    seen = {"rounds": 0}

    def close_once(_q: np.ndarray) -> bool:
        return seen["rounds"] == 0

    def hands_counting(path: np.ndarray) -> np.ndarray:
        calls.append(len(path))
        if len(calls) > 1:
            seen["rounds"] += 1
        return path

    again = stand._move(start, end, LIMITS, 30.0, 0.5, 3.0, settle, hands_counting, close=close_once)
    assert len(calls) == 2 and calls[1] == len(again) + 1, "kept apart again on the slowed frames (and the start)"
    assert np.allclose(again[-1], end)
