"""The G1 starts standing and ends standing: a lead-in and a lead-out around a clip.

A dance's first frame is wherever the dancer happened to be; a robot (or a
policy trained to track the motion) starts from a standing pose. So the motion
gets two short additions: hold the standing pose, move smoothly into the first
frame, dance, move smoothly back, hold.

**The standing pose** is mjlab's ``KNEES_BENT_KEYFRAME`` for the G1
(``mujocolab/mjlab`` @ ``a6a76e59bf02``,
``src/mjlab/asset_zoo/robots/unitree_g1/g1_constants.py``, Apache-2.0): the
pose mjlab starts every G1 from, so a reference that begins there begins where
training does. Joints it does not name are zero.

**The move** follows a minimum-jerk curve (zero velocity and acceleration at
both ends), timed so that no joint exceeds ``budget`` of its rated speed — the
same budget the dance itself is held to — and never shorter than
``MIN_MOVE_S``. A minimum-jerk move's peak speed is 15/8 of its average.

The move is in joint space and kinematic: if the dance starts in a wider
stance than the standing pose, the feet slide to it rather than step.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, replace

import numpy as np
from numpy.typing import NDArray

from alchemypose.robot.retarget import RobotMotion

F64 = NDArray[np.float64]

#: mjlab's KNEES_BENT_KEYFRAME, joint-name pattern -> radians.
STAND_POSE: dict[str, float] = {
    r".*_hip_pitch_joint": -0.312,
    r".*_knee_joint": 0.669,
    r".*_ankle_pitch_joint": -0.363,
    r".*_elbow_joint": 0.6,
    r"left_shoulder_roll_joint": 0.2,
    r"left_shoulder_pitch_joint": 0.2,
    r"right_shoulder_roll_joint": -0.2,
    r"right_shoulder_pitch_joint": 0.2,
}
STAND_SOURCE = "mjlab KNEES_BENT_KEYFRAME (mujocolab/mjlab@a6a76e59bf02, Apache-2.0)"

#: Standing still before the move in and after the move out, seconds.
HOLD_S = 0.5
#: The shortest move, seconds, however close the first frame is to standing.
MIN_MOVE_S = 1.0
#: A minimum-jerk move's peak speed over its average speed.
MIN_JERK_PEAK = 15.0 / 8.0


def stand_q(joint_names: list[str]) -> F64:
    """The standing pose in ``joint_names`` order."""
    q = np.zeros(len(joint_names))
    for i, name in enumerate(joint_names):
        for pattern, value in STAND_POSE.items():
            if re.fullmatch(pattern, name):
                q[i] = value
    return q


def move_seconds(q_from: F64, q_to: F64, limits: F64, budget: float = 0.5) -> float:
    """How long a minimum-jerk move takes with every joint within ``budget`` of ``limits``."""
    needed = MIN_JERK_PEAK * np.abs(q_to - q_from) / (budget * limits)
    return max(MIN_MOVE_S, float(needed.max(initial=0.0)))


def min_jerk(count: int) -> F64:
    """``count`` samples of the minimum-jerk curve, from just after 0 up to 1."""
    tau = np.arange(1, count + 1) / count
    return 10 * tau**3 - 15 * tau**4 + 6 * tau**5


def lead_in(stand: F64, first: F64, limits: F64, fps: float, budget: float = 0.5) -> F64:
    """``(n, J)``: standing held for ``HOLD_S``, then a move that ends on ``first`` (exclusive)."""
    hold = int(round(HOLD_S * fps))
    move = int(np.ceil(move_seconds(stand, first, limits, budget) * fps))
    s = min_jerk(move)[:-1]                          # the clip's first frame is the move's last
    return np.vstack([np.tile(stand, (hold + 1, 1)), stand + np.outer(s, first - stand)])


def lead_out(last: F64, stand: F64, limits: F64, fps: float, budget: float = 0.5) -> F64:
    """``(n, J)``: a move from ``last`` (exclusive) to standing, then standing held for ``HOLD_S``."""
    hold = int(round(HOLD_S * fps))
    move = int(np.ceil(move_seconds(last, stand, limits, budget) * fps))
    s = min_jerk(move)
    return np.vstack([last + np.outer(s, stand - last), np.tile(stand, (hold, 1))])


@dataclass(frozen=True)
class Padding:
    """Frames added before and after a clip."""

    lead: int
    tail: int


def with_stand(
    motion: RobotMotion, limits: F64, sole_height: object, budget: float = 0.5
) -> tuple[RobotMotion, Padding]:
    """``motion`` with a lead-in from standing and a lead-out back to it, at its own frame rate.

    Frames before the person is first seen hold the first solved pose (the move
    ends there), and frames after the last hold the last. Added frames face the
    clip's first (or last) heading; their root height puts the lowest sole on
    the floor. ``sole_height(q, rotation)`` is ``Retargeter.sole_height``.
    Per-frame targets and the human skeleton, if present, are NaN in added frames.
    """
    seen = np.flatnonzero(motion.valid)
    if seen.size == 0 or len(motion.q) < 2:
        return motion, Padding(0, 0)
    first, last = int(seen[0]), int(seen[-1])
    q = motion.q.copy()
    q[:first] = q[first]
    q[last + 1:] = q[last]
    held_rotation = motion.root_rotation.copy()
    held_rotation[:first] = held_rotation[first]
    held_rotation[last + 1:] = held_rotation[last]
    held_height = motion.root_height.astype(np.float64).copy()
    held_height[:first] = held_height[first]
    held_height[last + 1:] = held_height[last]
    fps = motion.fps
    stand = stand_q(motion.joint_names)
    before = lead_in(stand, q[first], limits, fps, budget)
    after = lead_out(q[-1], stand, limits, fps, budget)
    lead, tail = len(before), len(after)

    rotation = np.concatenate([
        np.repeat(motion.root_rotation[first:first + 1], lead, axis=0),
        held_rotation,
        np.repeat(motion.root_rotation[last:last + 1], tail, axis=0),
    ])
    heights = [sole_height(q_t, motion.root_rotation[first]) for q_t in before]  # type: ignore[operator]
    tail_heights = [sole_height(q_t, motion.root_rotation[last]) for q_t in after]  # type: ignore[operator]
    dt = 1.0 / fps
    times = np.concatenate([
        motion.times[0] - dt * np.arange(lead, 0, -1),
        motion.times,
        motion.times[-1] + dt * np.arange(1, tail + 1),
    ])
    nan = np.full(lead + tail, np.nan)

    def pad(values: F64 | None) -> F64 | None:
        if values is None:
            return None
        blank = np.full((1, *values.shape[1:]), np.nan)
        return np.concatenate([np.repeat(blank, lead, axis=0), values, np.repeat(blank, tail, axis=0)])

    padded = replace(
        motion,
        times=times,
        q=np.vstack([before, q, after]),
        root_rotation=rotation,
        root_height=np.concatenate([heights, held_height, tail_heights]),
        valid=np.concatenate([np.ones(lead, bool), motion.valid, np.ones(tail, bool)]),
        error=np.concatenate([nan[:lead], motion.error, nan[lead:]]),
        targets=pad(motion.targets),
        human=pad(motion.human),
        extras={**motion.extras, "stand_lead_frames": lead, "stand_tail_frames": tail},
    )
    return padded, Padding(lead, tail)
