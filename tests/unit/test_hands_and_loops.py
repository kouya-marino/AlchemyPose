"""5.0.0: the hands kept a gap apart, and the dance looped."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from alchemypose.robot import looping
from alchemypose.robot import retarget as rt
from alchemypose.robot.retarget import Retargeter, RobotMotion
from alchemypose.robot.urdf import load_urdf

G1 = load_urdf(Path(__file__).resolve().parents[1] / "fixtures" / "unitree_g1" / "g1_29dof_rev_1_0.urdf")
KEEP = Retargeter(G1)                                     # default gap, 3 cm
OFF = Retargeter(G1, hand_gap=0.0)


def _arms(roll: float) -> np.ndarray:
    """Both arms straight out in front, rolled ``roll`` inwards (positive: the hands towards each other)."""
    q = np.zeros(29)
    q[G1.index("left_shoulder_pitch_joint")] = q[G1.index("right_shoulder_pitch_joint")] = -1.4
    q[G1.index("left_shoulder_roll_joint")] = -roll
    q[G1.index("right_shoulder_roll_joint")] = roll
    q[G1.index("left_elbow_joint")] = q[G1.index("right_elbow_joint")] = 1.2
    return q


def _clap(count: int = 60) -> np.ndarray:
    """Hands far apart, driven into each other, and apart again."""
    rolls = 0.55 * np.sin(np.linspace(0.0, np.pi, count)) - 0.45
    return np.stack([_arms(r) for r in rolls])


def test_a_clap_is_stopped_at_the_gap() -> None:
    q = _clap()
    before = np.array([KEEP.hand_gap_at(x) for x in q])
    assert before.min() < 0.0, "driven into each other"
    kept, stats = KEEP.keep_hands_apart(q)
    after = np.array([KEEP.hand_gap_at(x) for x in kept])
    assert after.min() >= rt.HAND_GAP_M - 1e-3
    assert stats["hand_gap_frames_fixed"] > 0 and stats["hand_gap_max_rad"] < 1.0
    far = before >= rt.HAND_GAP_NEAR_M
    assert far.any() and np.array_equal(kept[far], q[far]), "where the hands were far apart, nothing moves"


def test_hands_already_apart_are_left_exactly_as_they_were() -> None:
    q = np.stack([_arms(r) for r in np.linspace(-0.5, -0.3, 30)])
    assert min(KEEP.hand_gap_at(x) for x in q) > rt.HAND_GAP_NEAR_M
    kept, stats = KEEP.keep_hands_apart(q)
    assert np.array_equal(kept, q) and stats["hand_gap_frames_fixed"] == 0


def test_the_correction_is_shared_between_the_arms() -> None:
    kept, stats = KEEP.keep_hands_apart(_clap())
    per_joint = stats["hand_gap_max_rad_per_joint"]
    assert isinstance(per_joint, dict)
    assert any(name.startswith("left_") for name in per_joint) and any(name.startswith("right_") for name in per_joint)


def test_no_gap_is_no_change() -> None:
    q = _clap()
    kept, stats = OFF.keep_hands_apart(q)
    assert np.array_equal(kept, q) and stats["hand_gap_frames_fixed"] == 0
    with pytest.raises(ValueError, match="hand_gap"):
        Retargeter(G1, hand_gap=0.2)


# ------------------------------------------------------------------- loops


def _dance(count: int = 240, fps: float = 24.0) -> RobotMotion:
    """Arms swinging on a 2 s period: any window of whole periods loops perfectly."""
    t = np.arange(count) / fps
    q = np.zeros((count, 29))
    q[:, G1.index("left_shoulder_pitch_joint")] = 0.4 * np.sin(2 * np.pi * t / 2.0)
    q[:, G1.index("right_elbow_joint")] = 0.6 + 0.3 * np.sin(2 * np.pi * t / 2.0 + 0.7)
    return RobotMotion(
        joint_names=G1.joint_names, times=t, q=q, root_rotation=np.tile(np.eye(3), (count, 1, 1)),
        root_height=np.full(count, 0.75), valid=np.ones(count, dtype=bool), error=np.zeros(count),
        camera_to_world=np.eye(3), clip_time=t.copy(),
    )


def test_loops_add_whole_windows_and_nothing_else() -> None:
    dance = _dance()
    looped, window = looping.loop(dance, 3, OFF)
    assert window is not None
    assert len(looped.q) == len(dance.q) + 2 * (window.end - window.start)
    assert window.match < 0.05, "a periodic dance has a near-perfect window"
    assert window.end - window.start >= looping.LOOP_MIN_SHARE * len(dance.q)
    steps = np.abs(np.diff(looped.q, axis=0)).max()
    assert steps <= np.abs(np.diff(dance.q, axis=0)).max() + 1e-9, "no seam steeper than the dance"
    assert looped.q[: window.end - 12] == pytest.approx(dance.q[: window.end - 12]), "the intro is the dance's"
    assert looped.q[-50:] == pytest.approx(dance.q[-50:]), "and so is the outro"


def test_one_loop_is_the_dance_itself() -> None:
    dance = _dance()
    same, window = looping.loop(dance, 1, OFF)
    assert same is dance and window is None


def test_a_clip_too_short_to_loop_says_so() -> None:
    with pytest.raises(looping.LoopError, match="too short"):
        looping.loop(_dance(count=20), 2, OFF)


@pytest.mark.parametrize(("text", "seconds"), [("10min", 600.0), ("3m30s", 210.0), ("90s", 90.0), ("45", 45.0),
                                               ("1.5h", 5400.0)])
def test_durations_are_read(text: str, seconds: float) -> None:
    assert looping.parse_duration(text) == pytest.approx(seconds)


def test_a_duration_picks_the_nearest_number_of_loops() -> None:
    dance = _dance()
    window = looping.windows(dance)[0]
    once = len(dance.q) / dance.fps
    assert looping.loops_for(once + 2.4 * window.seconds, dance, window) == 3
    assert looping.loops_for(1.0, dance, window) == 1
    with pytest.raises(ValueError, match="duration"):
        looping.parse_duration("soon")


def test_the_loop_line_says_how_long() -> None:
    window = looping.LoopWindow(0, 295, 0.01, 24.0)
    expected = "loop 4x: 12.3 s window, total 3 min 41 s incl. 1.5 s stand-in, 2.0 s stand-out"
    assert window.describe(4, 221.0, 1.5, 2.0) == expected


def test_a_stretch_with_no_way_round_tries_the_last_resort_and_says_where(monkeypatch: pytest.MonkeyPatch) -> None:
    """Only when the ordinary ways round and the retries fail, and the straight line truly crosses:
    longer steps (``CROSSING_JUMP_LAST_RAD``), named in the extras."""
    count = 3
    q = np.zeros((count, 29))
    q[2, G1.index("left_shoulder_pitch_joint")] = 0.6                       # one stretch long enough to split
    motion = RobotMotion(
        joint_names=G1.joint_names, times=np.arange(count) / 24.0, q=q,
        root_rotation=np.tile(np.eye(3), (count, 1, 1)), root_height=np.full(count, 0.75),
        valid=np.ones(count, dtype=bool), error=np.zeros(count), camera_to_world=np.eye(3),
        clip_time=np.arange(count) / 24.0,
    )
    retargeter = Retargeter(G1)
    monkeypatch.setattr(retargeter, "keep_hands_apart", lambda q, **_k: (q.copy(), {}))

    def settled_with_a_jump(frames: np.ndarray, end: np.ndarray | None = None, rate: float = 0.0) -> np.ndarray:
        out = frames.copy()
        out[len(out) // 2, G1.index("left_elbow_joint")] += 1.0            # forwards, it jumps
        return out

    monkeypatch.setattr(retargeter, "settle_path", settled_with_a_jump)
    monkeypatch.setattr(retargeter, "settle_with_hands", lambda x: x)
    monkeypatch.setattr(retargeter, "hand_gap_at", lambda x: 0.0)          # the straight line passes through
    calls: list[bool] = []

    def way_round(start, end, count, step, last_resort=False):  # type: ignore[no-untyped-def]
        calls.append(last_resort)
        if not last_resort:
            return None
        f = np.arange(1, count) / count
        return f, start + np.outer(f, end - start)

    monkeypatch.setattr(retargeter, "_way_round", way_round)
    dense = retargeter.dense_path(motion)
    assert calls[-1] is True and calls.count(True) == 1 and False in calls, "the ordinary ways first"
    assert dense.extras["crossings"] == 0
    assert dense.extras["crossing_long_steps_s"] == [pytest.approx(1 / 24.0)]
    assert rt.CROSSING_JUMP_RAD < rt.CROSSING_JUMP_LAST_RAD <= 0.5
