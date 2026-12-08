"""How long a clip takes on the robot: its speed limit decides, not the dancer.

A dancer's arm can swing at 15-30 rad/s; a G1 run safely moves far slower. So
instead of asking the robot to keep up, the clip is *stretched* until no joint
goes faster than the limit — and the video is slowed with it, so what is shown
side by side is what the robot would really do, at the pace it could do it.

**The limit** is one speed for every joint, ``DEFAULT_MAX_SPEED`` = 3.0 rad/s —
a conservative limit for playing motion on a real G1, whose motors are rated at
20-37 rad/s (the URDF's ``velocity``) — and never more than ``budget`` of a
motor's rated speed. ``None`` leaves only the motor budget, which is what a
policy trained at the clip's own pace needs.

**Two ways to stretch.** ``"local"`` slows only where the clip is too fast:
each step between frames takes as long as its fastest joint needs, the factor
is spread over ``SMOOTH_S`` either side so the video does not lurch between
speeds, and the result never falls below what a step needs. ``"even"`` slows
the whole clip by its single worst step, which keeps its rhythm — and can make
it many times longer than needed (a dance tutorial clip: 9.8x for one twist).

Joint angles are interpolated linearly between the clip's frames; with each
step stretched to at least its need, no resampled step is faster than the
limit — by construction, not by a check afterwards.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from alchemypose.robot.retarget import RobotMotion

F64 = NDArray[np.float64]
Stretch = Literal["local", "even"]

#: rad/s, every joint (see the module docstring).
DEFAULT_MAX_SPEED = 3.0
#: The default share of a motor's rated speed a motion may use.
DEFAULT_BUDGET = 0.5
STRETCH_MODES: tuple[str, ...] = ("local", "even")
#: Seconds either side over which a local slow-down is spread.
SMOOTH_S = 0.25


def speed_caps(limits: F64, max_speed: float | None = DEFAULT_MAX_SPEED, budget: float = DEFAULT_BUDGET) -> F64:
    """The fastest each joint may move, rad/s: ``max_speed``, and never past ``budget`` of its motor's ``limits``."""
    caps = budget * np.asarray(limits, dtype=np.float64)
    if max_speed is not None:
        caps = np.minimum(caps, float(max_speed))
    return caps


def step_needs(q: F64, times: F64, caps: F64) -> F64:
    """``(T - 1,)`` how many times longer each step between frames must take for every joint to stay within ``caps``."""
    if len(q) < 2:
        return np.ones(0)
    dt = np.maximum(np.diff(times), 1e-9)
    return np.maximum(1.0, (np.abs(np.diff(q, axis=0)) / caps).max(axis=1) / dt)


def stretch_factors(q: F64, times: F64, caps: F64, mode: Stretch = "local", smooth_s: float = SMOOTH_S) -> F64:
    """``(T - 1,)`` the factor each step is stretched by: at least its need, eased (``"local"``) or all one."""
    need = step_needs(q, times, caps)
    if mode not in STRETCH_MODES:
        raise ValueError(f"stretch must be one of {', '.join(STRETCH_MODES)}, not {mode!r}")
    if not len(need):
        return need
    if mode == "even":
        return np.full(len(need), float(need.max()))
    # The spread is in steps, so it is measured in the steps' own rate (a
    # dense path has several steps to a clip frame).
    rate = (len(times) - 1) / max(float(times[-1] - times[0]), 1e-9)
    radius = max(1, int(round(smooth_s * rate)))
    padded = np.pad(need, radius, mode="edge")
    windows = np.lib.stride_tricks.sliding_window_view(padded, 2 * radius + 1)
    held = windows.max(axis=1)                       # a slow passage starts slowing before it
    offsets = np.arange(-radius, radius + 1)
    kernel = np.exp(-0.5 * (offsets / max(radius / 2.0, 1e-9)) ** 2)
    kernel /= kernel.sum()
    eased = np.convolve(np.pad(held, radius, mode="edge"), kernel, mode="valid")
    return np.maximum(eased, need)


def warp(times: F64, factors: F64, fps: float) -> tuple[F64, F64]:
    """Frames at ``fps`` on the stretched clock from 0, and the clip time each one shows.

    Each step between ``times`` lasts ``factors`` times as long; past the
    clip's end (the last frame's fraction) the last moment is held.
    """
    knots = np.concatenate([[0.0], np.cumsum(np.diff(times) * factors)])   # robot time at each clip frame
    count = int(np.ceil(knots[-1] * fps - 1e-6)) + 1
    robot_t = np.arange(count) / fps
    return robot_t, np.interp(robot_t, knots, times)


def stretch_of(times: F64, factors: F64) -> float:
    """How many times longer the clip lasts stretched by ``factors``."""
    span = float(times[-1] - times[0]) if len(times) > 1 else 0.0
    return float(np.sum(np.diff(times) * factors) / span) if span > 0 else 1.0


def _headings(rotations: F64) -> F64 | None:
    """Unwrapped yaw of each rotation, or ``None`` if any is not a turn about z alone."""
    if not np.allclose(rotations[:, 2, 2], 1.0, atol=1e-6):
        return None
    return np.unwrap(np.arctan2(rotations[:, 1, 0], rotations[:, 0, 0]))


def stretch_motion(motion: RobotMotion, factors: F64, fps: float | None = None) -> RobotMotion:
    """``motion`` with step ``i`` lasting ``factors[i]`` times as long, resampled at ``fps`` (default: its own).

    Joint angles, root height and the clip time are interpolated; a heading
    (a root rotation about z, as the retarget's are) is interpolated as an
    angle, any other rotation taken from the nearest frame, as are the
    per-frame records.
    """
    times = motion.times
    clip = motion.clip_time if motion.clip_time is not None else times
    robot_t, source = warp(times, factors, motion.fps if fps is None else fps)
    q = np.stack([np.interp(source, times, motion.q[:, j]) for j in range(motion.q.shape[1])], axis=1)
    nearest = np.clip(np.round(np.interp(source, times, np.arange(len(times)))).astype(int), 0, len(times) - 1)
    yaw = _headings(motion.root_rotation)
    if yaw is None:
        rotation = motion.root_rotation[nearest]
    else:
        turned = np.interp(source, times, yaw)
        c, s = np.cos(turned), np.sin(turned)
        rotation = np.zeros((len(turned), 3, 3))
        rotation[:, 0, 0], rotation[:, 0, 1], rotation[:, 1, 0], rotation[:, 1, 1] = c, -s, s, c
        rotation[:, 2, 2] = 1.0
    return replace(
        motion,
        times=times[0] + robot_t,
        q=q,
        root_rotation=rotation,
        root_height=np.interp(source, times, motion.root_height),
        valid=motion.valid[nearest],
        error=motion.error[nearest],
        targets=None if motion.targets is None else motion.targets[nearest],
        human=None if motion.human is None else motion.human[nearest],
        clip_time=np.interp(source, times, clip),
    )


def fit_speed(
    motion: RobotMotion,
    caps: F64,
    mode: Stretch = "local",
    smooth_s: float = SMOOTH_S,
    fps: float | None = None,
) -> RobotMotion:
    """``motion`` stretched in time until no joint is faster than ``caps``, resampled at ``fps``.

    ``fps`` defaults to the clip's frame rate (``extras["clip_fps"]`` for a
    path from ``Retargeter.dense_path``, whose frames are not evenly spaced;
    otherwise the motion's own). The result's ``clip_time`` says which moment
    of the clip each frame shows; ``extras["stretch"]`` is how many times
    longer it is, and ``extras["slowest"]`` the most any moment is slowed.

    Re-timing only: the poses are the motion's, and what lies between two of
    them is a straight line in joint space. Give it a dense path to keep
    those lines short (``Retargeter.dense_path``).
    """
    if fps is None:
        fps = float(motion.extras.get("clip_fps", motion.fps))  # type: ignore[arg-type]
    times = motion.times
    span = float(times[-1] - times[0]) if len(times) > 1 else 0.0
    clip = motion.clip_time if motion.clip_time is not None else times
    factors = stretch_factors(motion.q, times, caps, mode, smooth_s)
    even = len(times) < 3 or np.allclose(np.diff(times), 1.0 / fps, rtol=1e-6, atol=1e-9)
    if (not len(factors) or factors.max() <= 1.0 + 1e-9) and even:
        out = replace(motion, clip_time=np.asarray(clip, dtype=np.float64).copy())
    else:
        out = stretch_motion(motion, np.maximum(factors, 1.0) if len(factors) else factors, fps)
    stretch = float(out.times[-1] - out.times[0]) / span if span > 0 else 1.0
    return replace(out, extras={
        **motion.extras, "max_speed_caps": caps, "stretch_mode": mode, "stretch": stretch,
        "slowest": slowest_pace(out, fps),
    })


def slowest_pace(motion: RobotMotion, fps: float | None = None) -> float:
    """The most the clip is slowed at any moment: robot seconds per clip second, over a third of a second."""
    clip = motion.clip_time
    if clip is None or len(clip) < 3:
        return 1.0
    fps = motion.fps if fps is None else fps
    span = max(1, int(round(fps / 3)))
    if len(clip) <= span:
        return 1.0
    advance = (clip[span:] - clip[:-span]) * fps / span
    moving = advance[advance > 1e-9]
    return float(max(1.0, 1.0 / moving.min())) if len(moving) else 1.0


def clip_frames(clip_time: F64, frame_times: F64) -> NDArray[np.int64]:
    """For each robot frame, the index of the clip frame nearest its ``clip_time``."""
    if not len(frame_times):
        return np.zeros(len(clip_time), dtype=np.int64)
    index = np.interp(clip_time, frame_times, np.arange(len(frame_times)))
    return np.clip(np.round(index), 0, len(frame_times) - 1).astype(np.int64)
