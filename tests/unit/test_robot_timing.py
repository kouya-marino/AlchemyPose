"""The robot's speed limit decides how long a clip takes: stretching, and what each frame shows."""

import numpy as np
import pytest

from alchemypose.robot import timing
from alchemypose.robot.retarget import RobotMotion

NAMES = ["a_joint", "b_joint", "c_joint"]
LIMITS = np.array([20.0, 20.0, 20.0])


def _motion(q: np.ndarray, fps: float = 30.0) -> RobotMotion:
    count = len(q)
    return RobotMotion(
        joint_names=NAMES, times=np.arange(count) / fps, q=q, root_rotation=np.tile(np.eye(3), (count, 1, 1)),
        root_height=np.full(count, 0.75), valid=np.ones(count, dtype=bool), error=np.zeros(count),
        camera_to_world=np.eye(3), targets=np.zeros((count, 20, 3)), human=np.zeros((count, 133, 3)),
    )


def _burst(count: int = 120, fps: float = 30.0) -> np.ndarray:
    """Slow swaying, and one joint flicking 1.5 rad in 0.1 s in the middle (15 rad/s)."""
    t = np.arange(count) / fps
    q = np.zeros((count, 3))
    q[:, 0] = 0.3 * np.sin(2 * np.pi * 0.25 * t)                # at most 0.47 rad/s
    q[:, 1] = np.clip((t - 2.0) / 0.1, 0.0, 1.0) * 1.5
    return q


def _peak(motion: RobotMotion) -> np.ndarray:
    return np.abs(np.diff(motion.q, axis=0)).max(axis=0) * motion.fps


def test_the_limit_is_the_lower_of_the_speed_limit_and_the_motor_budget() -> None:
    caps = timing.speed_caps(np.array([37.0, 4.0]), max_speed=3.0, budget=0.5)
    assert caps == pytest.approx([3.0, 2.0])
    assert timing.speed_caps(np.array([37.0, 4.0]), max_speed=None) == pytest.approx([18.5, 2.0])


def test_stretched_locally_no_joint_is_faster_than_the_limit() -> None:
    caps = timing.speed_caps(LIMITS, 3.0)
    fitted = timing.fit_speed(_motion(_burst()), caps, "local")
    assert np.all(_peak(fitted) <= caps + 1e-9)
    assert fitted.fps == pytest.approx(30.0), "resampled at the clip's own frame rate"
    assert fitted.extras["slowest"] == pytest.approx(5.0, rel=0.01), "15 rad/s down to 3"


def test_only_the_fast_moment_is_slowed_and_the_rest_keeps_its_pace() -> None:
    caps = timing.speed_caps(LIMITS, 3.0)
    local = timing.fit_speed(_motion(_burst()), caps, "local")
    even = timing.fit_speed(_motion(_burst()), caps, "even")
    assert local.times[-1] < 0.5 * even.times[-1]
    # Away from the flick, a robot second shows a clip second.
    start = np.diff(local.clip_time[:30]) * local.fps
    assert start == pytest.approx(np.ones(29))
    around = local.clip_time[(local.clip_time > 1.95) & (local.clip_time < 2.15)]
    assert np.diff(around).max() * local.fps < 0.3, "the clip runs at a fifth of its speed through the flick"


def test_an_even_stretch_keeps_the_rhythm() -> None:
    caps = timing.speed_caps(LIMITS, 3.0)
    even = timing.fit_speed(_motion(_burst()), caps, "even")
    rate = np.diff(even.clip_time[:-2]) * even.fps
    assert rate == pytest.approx(np.full(len(rate), rate[0])), "one tempo throughout"
    assert even.extras["stretch"] == pytest.approx(5.0, rel=0.01)
    assert np.all(_peak(even) <= caps + 1e-9)


def test_a_clip_already_within_the_limit_is_left_as_it_is() -> None:
    motion = _motion(_burst() * 0.1)                             # 1.5 rad/s at most
    fitted = timing.fit_speed(motion, timing.speed_caps(LIMITS, 3.0))
    assert fitted.q == pytest.approx(motion.q)
    assert fitted.clip_time == pytest.approx(motion.times)
    assert fitted.extras["stretch"] == 1.0


def test_the_clip_time_runs_forward_from_the_first_frame_to_the_last() -> None:
    motion = _motion(_burst())
    fitted = timing.fit_speed(motion, timing.speed_caps(LIMITS, 3.0))
    assert fitted.clip_time[0] == motion.times[0] and fitted.clip_time[-1] == pytest.approx(motion.times[-1])
    assert np.all(np.diff(fitted.clip_time) >= 0.0)
    frames = timing.clip_frames(fitted.clip_time, motion.times)
    assert frames[0] == 0 and frames[-1] == len(motion.times) - 1
    assert set(np.diff(frames)) <= {0, 1}, "a slowed clip repeats frames; it never skips one"


def test_the_per_frame_records_follow_the_frames_they_show() -> None:
    motion = _motion(_burst())
    motion.human[:, 0, 0] = np.arange(len(motion.q))            # tag each frame
    fitted = timing.fit_speed(motion, timing.speed_caps(LIMITS, 3.0))
    shown = timing.clip_frames(fitted.clip_time, motion.times)
    assert fitted.human[:, 0, 0] == pytest.approx(shown)


def test_an_unknown_stretch_is_refused() -> None:
    with pytest.raises(ValueError, match="local"):
        timing.fit_speed(_motion(_burst()), timing.speed_caps(LIMITS, 3.0), "fast")  # type: ignore[arg-type]
