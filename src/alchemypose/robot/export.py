"""A retargeted clip as reference motion a G1 policy can be trained to track.

This is the file a trainer reads, so every convention in it is stated rather
than assumed, and the formats that differ are converted explicitly:

* **Native ``.npz``** (:func:`save_npz`) — keyed by name, never by position:
  ``joint_names`` beside ``joint_pos``, ``quat_order`` beside ``root_quat``.
* **Unitree's CSV** (:func:`unitree_csv`) — the layout of Unitree's own
  retargeted G1 motion set, which BeyondMimic also consumes: one row per frame,
  no header, 36 columns — root position xyz, root quaternion **x y z w** (scalar
  last), then the 29 joints in the URDF's order. Read off Unitree's published
  data, not written from memory: its first column 6 is 0.9998, the w of an
  upright pose.
* **MuJoCo ``qpos``** (:func:`mujoco_qpos`) — the same 36 numbers with the
  quaternion **w x y z** (scalar first), MuJoCo's free-joint convention, which is
  what Unitree's own ``g1_29dof_rev_1_0.xml`` loads (its default ``qpos[:7]`` is
  ``0 0 0.793 1 0 0 0``).

**What is measured and what is estimated.** The joint angles come from the
retargeting. The root is the weak part of any single-camera reference: the 3D
keypoints are hip-relative, so there is no world position to read. The root
*height* puts the lowest sole on the floor; the root *orientation* is the
pelvis heading only (yaw — a monocular pelvis has no trustworthy pitch or
roll); and the root *travel* is either held fixed (``root="fixed"``) or
estimated by keeping the stance foot planted (``root="planted"``), which
cannot represent a jump. Both are labelled as estimates in the file.

This is a kinematic reference, not a controller. It is for training and
simulation; streaming it to a robot's motors would ignore balance entirely.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

from alchemypose import __version__
from alchemypose.robot.looping import LoopWindow, loop, loops_for, windows
from alchemypose.robot.retarget import (
    FOOT_RAISED_FREE_M,
    FOOT_RAISED_FROM_M,
    FOOT_TILT_MAX_DEG,
    TRAJECTORY_SIGMA_FRAMES,
    Retargeter,
    RobotMotion,
    speed_report,
)
from alchemypose.robot.stand import HOLD_S, STAND_SOURCE, lead_in, lead_out, stand_q
from alchemypose.robot.timing import DEFAULT_MAX_SPEED, Stretch, clip_frames, fit_speed, speed_caps, stretch_motion

F64 = NDArray[np.float64]
RootMode = Literal["fixed", "planted"]

#: A foot is in contact when its sole is within this of the floor, metres.
CONTACT_HEIGHT = 0.02
#: The stance foot changes only when the other one is lower by more than this.
STANCE_HYSTERESIS = 0.01
#: Low-pass on the planted root's horizontal path, frames. Holding the stance
#: foot still turns the legs' frame-to-frame noise into root travel: on the
#: reference clip, a median of 1 cm per frame — 30 cm/s of motion that is not
#: there. 4 frames (130 ms at 30 fps) removes that and keeps real steps.
ROOT_PATH_SIGMA_FRAMES = 4.0

_FEET = {"left": ("l_toe", "l_heel"), "right": ("r_toe", "r_heel")}


@dataclass
class ReferenceMotion:
    """Everything a tracking trainer needs, per frame, plus how it was made."""

    joint_names: list[str]
    fps: float
    times: F64                 # (T,) seconds from the first frame
    root_pos: F64              # (T, 3) metres, world: x forward, y left, z up
    root_quat: F64             # (T, 4) w x y z
    joint_pos: F64             # (T, 29) radians, ``joint_names`` order
    joint_vel: F64             # (T, 29) rad/s
    root_lin_vel: F64          # (T, 3) m/s, world
    root_ang_vel: F64          # (T, 3) rad/s, world
    contacts: NDArray[np.bool_]  # (T, 2) left foot, right foot
    interpolated: NDArray[np.bool_]  # (T,) frames with no person, filled between neighbours
    error: F64                 # (T,) retarget miss, metres (NaN where interpolated or standing)
    metadata: dict[str, Any] = field(default_factory=dict)
    #: (T,) frames added before and after the clip to stand up into it and return.
    standing: NDArray[np.bool_] = field(default_factory=lambda: np.zeros(0, dtype=bool))
    #: (T,) seconds: the moment of the source clip each frame shows. Where the
    #: motion was stretched to the robot's speed, it runs slower than ``times``.
    clip_time: F64 = field(default_factory=lambda: np.zeros(0))

    @property
    def frames(self) -> int:
        return int(self.joint_pos.shape[0])


# --------------------------------------------------------------- building it


def _heading(rotation: F64) -> float:
    return float(np.arctan2(rotation[1, 0], rotation[0, 0]))


def _yaw_quat(yaw: F64) -> F64:
    """w x y z for rotations about z; continuous because ``yaw`` is unwrapped."""
    return np.column_stack([np.cos(yaw / 2), np.zeros_like(yaw), np.zeros_like(yaw), np.sin(yaw / 2)])


def _lowpass(values: F64, sigma: float) -> F64:
    if sigma <= 0.0 or len(values) < 3:
        return values
    radius = max(1, int(round(3 * sigma)))
    offsets = np.arange(-radius, radius + 1)
    kernel = np.exp(-0.5 * (offsets / sigma) ** 2)
    kernel /= kernel.sum()
    flat = values.reshape(len(values), -1)
    padded = np.pad(flat, ((radius, radius), (0, 0)), mode="edge")
    out = np.stack([np.convolve(padded[:, j], kernel, mode="valid") for j in range(flat.shape[1])], axis=1)
    return out.reshape(values.shape)


def _trim_and_fill(motion: RobotMotion) -> tuple[RobotMotion, NDArray[np.bool_]]:
    """Cut to the first and last frame with the person; interpolate frames missing between."""
    valid = np.flatnonzero(motion.valid)
    if valid.size == 0:
        raise ValueError("the person was never seen; there is no motion to export")
    first, last = int(valid[0]), int(valid[-1]) + 1
    keep = slice(first, last)
    times = motion.times[keep]
    ok = motion.valid[keep]
    q = motion.q[keep].copy()
    if not ok.all():
        for j in range(q.shape[1]):
            q[~ok, j] = np.interp(times[~ok], times[ok], q[ok, j])
    trimmed = replace(
        motion, times=times, q=q, root_rotation=motion.root_rotation[keep], root_height=motion.root_height[keep],
        valid=ok, error=motion.error[keep], extras=dict(motion.extras),
        targets=None if motion.targets is None else motion.targets[keep],
        human=None if motion.human is None else motion.human[keep],
        clip_time=None if motion.clip_time is None else motion.clip_time[keep],
    )
    return trimmed, ~ok


def _soles(retargeter: Retargeter, q: F64, yaw: F64, height: F64) -> dict[str, F64]:
    """Each foot's sole midpoint in the world, ``(T, 3)`` per foot, with the root at the origin's xy.

    All frames in one batched forward pass (``Robot.forward_batch``), the same
    bits as one frame at a time: 0.75 s of per-frame calls on the reference
    clip's export.
    """
    count = len(q)
    c, s = np.cos(yaw), np.sin(yaw)
    base = np.tile(np.eye(4), (count, 1, 1))
    base[:, 0, 0], base[:, 0, 1], base[:, 1, 0], base[:, 1, 1] = c, -s, s, c
    base[:, 2, 3] = height
    poses = retargeter.robot.forward_batch(q, base)[0]
    out = {}
    for foot, names in _FEET.items():
        points = []
        for name in names:
            link, offset = retargeter._points[name]
            points.append((poses[link] @ np.append(offset, 1.0))[:, :3])
        out[foot] = np.mean(np.stack(points, axis=1), axis=1)
    return out


def _clip_seconds(motion: RobotMotion, frame: object) -> float | None:
    """Seconds into the clip of ``motion``'s frame ``frame`` (``None`` for none)."""
    if frame is None:
        return None
    return float(motion.times[int(frame)] - motion.times[0])  # type: ignore[call-overload]


#: The deepest dip under the hand gap ``_hands_after_timing`` opens back.
HANDS_AFTER_TIMING_M = 0.005


def _hands_after_timing(
    timed: RobotMotion, retargeter: Retargeter, caps: F64 | None, stretch: Stretch, fps: float
) -> RobotMotion:
    """``timed`` with any pose the timing made between two others opened back to the hand gap.

    Slowing a path samples it between its poses, and with the hands passing
    by each other a pose in between can be closer than either (0.6 mm under
    the gap, once, on the women's Awa Odori video). Those poses get the hand
    fix (``Retargeter.settle_with_hands``); where that makes a joint faster
    than ``caps``, the motion is slowed there again, at most twice. Only dips
    of up to ``HANDS_AFTER_TIMING_M``: a crossing the path could not resolve
    is deeper, reported, and left as it is.
    """
    if retargeter.hand_gap <= 0.0 or len(timed.q) < 2:
        return timed
    for _ in range(3):
        q = timed.q.copy()
        gaps = [retargeter.hand_gap_at(x) for x in q]
        under = [i for i, g in enumerate(gaps) if retargeter.hand_gap - HANDS_AFTER_TIMING_M <= g < retargeter.hand_gap]
        if not under:
            return timed
        for i in under:
            q[i] = retargeter.settle_with_hands(q[i])
        timed = replace(timed, q=q)
        if caps is None:
            return timed
        if (np.abs(np.diff(q, axis=0)) * timed.fps <= caps + 1e-9).all():
            return timed
        again = fit_speed(replace(timed, extras={**timed.extras, "clip_fps": fps}), caps, stretch, fps=fps)
        timed = replace(again, extras={**again.extras, "stretch": timed.extras.get("stretch", 1.0)})
    return timed


def build_reference(
    motion: RobotMotion,
    retargeter: Retargeter,
    *,
    root: RootMode = "planted",
    slowdown: float | Literal["auto"] = 1.0,
    budget: float = 0.5,
    max_speed: float | None = DEFAULT_MAX_SPEED,
    stretch: Stretch = "local",
    source: str = "",
    stand: bool = True,
    loops: int = 1,
    duration_s: float | None = None,
) -> ReferenceMotion:
    """Turn a retargeted clip into a training reference.

    ``loops`` > 1 repeats the best-matching window of the slowed dance that
    many times, cross-faded at each seam (``robot.looping``), the standing
    moves added once; ``duration_s`` picks the number of loops that comes
    closest to that length instead.

    ``slowdown`` plays the motion that many times slower. ``"auto"`` stretches
    it until every joint stays within its allowed speed — ``budget`` of its
    rated speed and at most ``max_speed`` rad/s (``None``: the budget alone) —
    where it is too fast (``stretch="local"``) or evenly (``"even"``); see
    ``robot.timing``. ``stand`` adds a lead-in from the standing pose and a
    lead-out back to it (see ``robot.stand``), marked in
    ``ReferenceMotion.standing``, its soles levelled by ``Retargeter.settle``.
    """
    trimmed, interpolated = _trim_and_fill(motion)
    clip0 = trimmed.clip_time if trimmed.clip_time is not None else trimmed.times
    height = _lowpass(trimmed.root_height.astype(np.float64), TRAJECTORY_SIGMA_FRAMES)
    limits = np.array([j.velocity for j in retargeter.robot.actuated])
    caps = speed_caps(limits, max_speed, budget)
    # Frames filled between sightings are timed and settled like the rest;
    # which they were is read back through the clip time.
    base = replace(trimmed, valid=np.ones(len(trimmed.q), dtype=bool), root_height=height,
                   times=trimmed.times - trimmed.times[0], clip_time=np.asarray(clip0, dtype=np.float64).copy())
    fps = trimmed.fps
    crossings, crossing_depth = 0, 0.0
    hands: dict[str, object] = {}
    if slowdown == "auto":
        # Slowed, the robot performs every pose between two clip frames: make
        # those feasible first, then time them (see ``Retargeter.dense_path``).
        dense = retargeter.dense_path(base)
        crossings = int(dense.extras["crossings"])  # type: ignore[call-overload]
        crossing_depth = float(dense.extras["crossing_depth_m"])  # type: ignore[arg-type]
        hands = {key: value for key, value in dense.extras.items()
                 if key.startswith(("hand_gap", "crossing", "foot_lift"))}
        timed = fit_speed(dense, caps, stretch, fps=fps)
    else:
        factor = max(1.0, float(slowdown))
        stretch = "even"
        # No path between the frames here (a set factor), so the hands are
        # kept apart at the clip's own frames only.
        kept, hands = retargeter.keep_hands_apart(base.q)
        base = replace(base, q=kept)
        timed = base
        if factor > 1.0 + 1e-9 and len(base.q) > 1:
            timed = stretch_motion(base, np.full(len(base.q) - 1, factor))
    timed = _hands_after_timing(timed, retargeter, caps if slowdown == "auto" else None, stretch, fps)
    once_s = float(timed.times[-1] - timed.times[0]) if len(timed.times) > 1 else 0.0
    window: LoopWindow | None = None
    if loops > 1 or duration_s is not None:
        if duration_s is not None:
            stand_s = 0.0
            if stand and len(timed.q) > 1:
                pose = stand_q(list(trimmed.joint_names))
                stand_s = (len(lead_in(pose, timed.q[0], limits, fps, budget, max_speed))
                           + len(lead_out(timed.q[-1], pose, limits, fps, budget, max_speed))) / fps
            loops = loops_for(duration_s, timed, windows(timed)[0], stand_s)
        timed, window = loop(timed, loops, retargeter)
    stretched = len(timed.q) != len(base.q) or not np.array_equal(timed.q, base.q)
    q, t = timed.q, timed.times - timed.times[0]
    clip = timed.clip_time if timed.clip_time is not None else t
    shown = clip_frames(clip, clip0)
    interpolated, error = interpolated[shown], trimmed.error[shown]
    yaw = np.unwrap(np.array([_heading(r) for r in timed.root_rotation]))
    if stretched:
        height = _lowpass(retargeter.sole_heights(q, np.eye(3)), TRAJECTORY_SIGMA_FRAMES)
    span = float(base.times[-1]) if len(base.times) > 1 else 0.0
    factor = once_s / span if span > 0 else 1.0                # the slowing alone, not the loops
    slowest = float(timed.extras.get("slowest", factor))  # type: ignore[arg-type]

    standing = np.zeros(len(t), dtype=bool)
    lead = tail = 0
    if stand and len(t) > 1:
        pose = stand_q(list(trimmed.joint_names))
        apart = retargeter.hands_kept_apart if retargeter.hand_gap > 0.0 else None
        opening = retargeter.hands_opened if retargeter.hand_gap > 0.0 else None
        before = lead_in(pose, q[0], limits, fps, budget, max_speed, retargeter.settle_with_hands, apart, opening,
                         retargeter.hands_too_close if apart is not None else None)
        after = lead_out(q[-1], pose, limits, fps, budget, max_speed, retargeter.settle_with_hands, apart, opening,
                         retargeter.hands_too_close if apart is not None else None)
        lead, tail = len(before), len(after)
        upright = np.eye(3)
        q = np.vstack([before, q, after])
        yaw = np.concatenate([np.full(lead, yaw[0]), yaw, np.full(tail, yaw[-1])])
        height = np.concatenate([
            retargeter.sole_heights(before, upright), height,
            retargeter.sole_heights(after, upright),
        ])
        interpolated = np.concatenate([np.zeros(lead, bool), interpolated, np.zeros(tail, bool)])
        error = np.concatenate([np.full(lead, np.nan), error, np.full(tail, np.nan)])
        standing = np.concatenate([np.ones(lead, bool), standing, np.ones(tail, bool)])
        clip = np.concatenate([np.full(lead, clip[0]), clip, np.full(tail, clip[-1])])
        t = np.arange(len(q)) / fps

    count = len(t)
    soles = _soles(retargeter, q, yaw, height)
    root_xy = np.zeros((count, 2))
    contacts = np.zeros((count, 2), dtype=bool)
    stance = "left" if soles["left"][0, 2] <= soles["right"][0, 2] else "right"
    for i in range(count):
        other = "right" if stance == "left" else "left"
        if soles[other][i, 2] < soles[stance][i, 2] - STANCE_HYSTERESIS:
            stance = other
        if root == "planted" and i > 0:
            # Keep the stance foot where it was: whatever it moved relative to
            # the root, the root moves the other way.
            moved = soles[stance][i, :2] - soles[stance][i - 1, :2]
            root_xy[i] = root_xy[i - 1] - moved
        elif i > 0:
            root_xy[i] = root_xy[i - 1]
        for k, foot in enumerate(("left", "right")):
            contacts[i, k] = foot == stance or soles[foot][i, 2] <= CONTACT_HEIGHT

    if root == "planted":
        root_xy = _lowpass(root_xy, ROOT_PATH_SIGMA_FRAMES)
    root_pos = np.column_stack([root_xy, height])
    dt = 1.0 / fps
    joint_vel = np.gradient(q, dt, axis=0) if count > 1 else np.zeros_like(q)
    root_lin_vel = np.gradient(root_pos, dt, axis=0) if count > 1 else np.zeros_like(root_pos)
    yaw_rate = np.gradient(yaw, dt) if count > 1 else np.zeros(count)
    root_ang_vel = np.column_stack([np.zeros(count), np.zeros(count), yaw_rate])

    from alchemypose.robot import assets

    exported = RobotMotion(
        joint_names=list(trimmed.joint_names), times=t, q=q, root_rotation=np.tile(np.eye(3), (count, 1, 1)),
        root_height=height, valid=~interpolated, error=error, camera_to_world=trimmed.camera_to_world,
    )
    report = speed_report(exported, limits, budget, max_speed)
    metadata = {
        "generator": f"alchemypose {__version__}",
        "kind": "kinematic reference motion — for training and simulation, never for direct playback on hardware",
        "robot": "unitree_g1_29dof_rev_1_0",
        "urdf": f"unitreerobotics/unitree_ros@{assets.COMMIT}/robots/g1_description/{assets.URDF}",
        "urdf_sha256": assets.FILES[assets.URDF],
        "units": {"position": "m", "angle": "rad", "time": "s"},
        "frame": "world, x forward, y left, z up; root is the pelvis link",
        "quat_order": "wxyz",
        "root_orientation": "estimated: pelvis heading (yaw) only; pitch and roll are zero",
        "root_height": "estimated: lowest sole on the floor (z = 0), low-passed",
        "root_travel": (
            "estimated: stance foot held planted, path low-passed; cannot represent a jump"
            if root == "planted" else "fixed: no horizontal travel"
        ),
        "root_mode": root,
        "slowdown": factor,
        "stretch_mode": stretch,
        "slowest": slowest,
        "speed_budget": budget,
        "max_speed_rad_s": max_speed,
        "peak_speed_fraction": report.worst_fraction,
        "peak_speed_joint": report.worst_joint,
        "peak_speed_rad_s": float(report.peak_velocity.max()),
        "hands": retargeter.hands,
        "loops": loops if window is not None else 1,
        "loop_window_s": [window.start / window.fps, window.end / window.fps] if window is not None else None,
        "loop_match_rad": window.match if window is not None else None,
        "duration_s": count / fps,
        "unresolved_crossings": crossings,
        "unresolved_crossing_depth_m": crossing_depth,
        "unresolved_crossing_times_s": hands.get("crossing_times_s", []),
        "crossings_before_hand_gap": hands.get("crossings_before_hand_gap", crossings),
        "crossing_long_steps_s": hands.get("crossing_long_steps_s", []),
        "hand_gap_m": retargeter.hand_gap,
        "min_hand_gap_m": float(min((retargeter.hand_gap_at(x) for x in q), default=0.0)),
        "hand_gap_frames_fixed": hands.get("hand_gap_frames_fixed", 0),
        "hand_gap_max_rad": hands.get("hand_gap_max_rad", 0.0),
        "hand_gap_max_rad_per_joint": hands.get("hand_gap_max_rad_per_joint", {}),
        "hand_gap_max_joint": hands.get("hand_gap_max_joint"),
        "hand_gap_max_time_s": _clip_seconds(trimmed, hands.get("hand_gap_max_frame")),
        "hand_gap_max_span_s": [_clip_seconds(trimmed, i) for i in hands.get("hand_gap_max_span_frames", [])] or None,  # type: ignore[attr-defined]
        "hand_gap_widened_s": hands.get("hand_gap_widened_s", []),
        "foot_tilt_max_deg": FOOT_TILT_MAX_DEG,
        "foot_tilt_applies_to": (
            f"a foot on the floor; eased to none for a foot {FOOT_RAISED_FROM_M * 100:g}-"
            f"{FOOT_RAISED_FREE_M * 100:g} cm above the other"
        ),
        "foot_lift_max_m": retargeter.max_lift,
        "foot_lift_slack_m": hands.get("foot_lift_slack_m", 0.0),
        "foot_lift_slack_s": hands.get("foot_lift_slack_s", []),
        "trajectory_sigma_frames": TRAJECTORY_SIGMA_FRAMES,
        "track_id": motion.track_id,
        "source": source,
        "interpolated_frames": int(interpolated.sum()),
        "contact_height_m": CONTACT_HEIGHT,
        "stand_pose": STAND_SOURCE if stand else None,
        "stand_lead_in_s": lead / fps,
        "stand_lead_out_s": tail / fps,
        "stand_hold_s": HOLD_S if stand else 0.0,
    }
    return ReferenceMotion(
        joint_names=list(trimmed.joint_names), fps=fps, times=t, root_pos=root_pos, root_quat=_yaw_quat(yaw),
        joint_pos=q, joint_vel=joint_vel, root_lin_vel=root_lin_vel, root_ang_vel=root_ang_vel,
        contacts=contacts, interpolated=interpolated, error=error, metadata=metadata, standing=standing,
        clip_time=np.asarray(clip, dtype=np.float64) - float(clip[0]) if len(clip) else np.zeros(0),
    )


# ---------------------------------------------------------------- the formats


def save_npz(reference: ReferenceMotion, path: Path) -> None:
    """The native format: every array named, conventions written beside them."""
    np.savez_compressed(
        path,
        joint_names=np.array(reference.joint_names),
        fps=np.array([reference.fps]),
        times=reference.times,
        root_pos=reference.root_pos,
        root_quat=reference.root_quat,
        quat_order=np.array("wxyz"),
        joint_pos=reference.joint_pos,
        joint_vel=reference.joint_vel,
        root_lin_vel=reference.root_lin_vel,
        root_ang_vel=reference.root_ang_vel,
        contact_names=np.array(["left_foot", "right_foot"]),
        contacts=reference.contacts,
        interpolated=reference.interpolated,
        error=reference.error,
        standing=reference.standing,
        clip_time=reference.clip_time,
        metadata=np.array(json.dumps(reference.metadata, ensure_ascii=False)),
    )


def load_npz(path: Path) -> ReferenceMotion:
    with np.load(path, allow_pickle=False) as data:
        if str(data["quat_order"]) != "wxyz":
            raise ValueError(f"{path} stores quaternions as {data['quat_order']}, expected wxyz")
        return ReferenceMotion(
            joint_names=[str(n) for n in data["joint_names"]], fps=float(data["fps"][0]), times=data["times"],
            root_pos=data["root_pos"], root_quat=data["root_quat"], joint_pos=data["joint_pos"],
            joint_vel=data["joint_vel"], root_lin_vel=data["root_lin_vel"], root_ang_vel=data["root_ang_vel"],
            contacts=data["contacts"], interpolated=data["interpolated"], error=data["error"],
            metadata=json.loads(str(data["metadata"])),
            # Files from before 4.2.0 have no standing frames.
            standing=data["standing"] if "standing" in data else np.zeros(len(data["times"]), dtype=bool),
            # Files from before 4.3.0 were never stretched: clip time is time.
            clip_time=data["clip_time"] if "clip_time" in data else np.array(data["times"]),
        )


def mujoco_qpos(reference: ReferenceMotion) -> F64:
    """``(T, 36)``: root xyz, quaternion w x y z, 29 joints — MuJoCo's free-joint layout."""
    return np.column_stack([reference.root_pos, reference.root_quat, reference.joint_pos])


def unitree_rows(reference: ReferenceMotion) -> F64:
    """``(T, 36)``: root xyz, quaternion **x y z w**, 29 joints — Unitree's CSV layout."""
    w, x, y, z = reference.root_quat.T
    return np.column_stack([reference.root_pos, x, y, z, w, reference.joint_pos])


def from_unitree_rows(rows: F64, joint_names: list[str], fps: float = 30.0) -> ReferenceMotion:
    """Read Unitree's 36-column layout back (quaternion x y z w) into a reference — e.g. their own data."""
    rows = np.asarray(rows, dtype=np.float64)
    if rows.ndim != 2 or rows.shape[1] != 7 + len(joint_names):
        raise ValueError(f"expected {7 + len(joint_names)} columns, got {rows.shape}")
    count = len(rows)
    x, y, z, w = rows[:, 3], rows[:, 4], rows[:, 5], rows[:, 6]
    zeros3 = np.zeros((count, 3))
    return ReferenceMotion(
        joint_names=list(joint_names), fps=fps, times=np.arange(count) / fps, root_pos=rows[:, :3],
        root_quat=np.column_stack([w, x, y, z]), joint_pos=rows[:, 7:], joint_vel=np.zeros((count, len(joint_names))),
        root_lin_vel=zeros3, root_ang_vel=zeros3, contacts=np.zeros((count, 2), dtype=bool),
        interpolated=np.zeros(count, dtype=bool), error=np.full(count, np.nan), metadata={"source": "unitree rows"},
        standing=np.zeros(count, dtype=bool), clip_time=np.arange(count) / fps,
    )


def unitree_csv(reference: ReferenceMotion) -> str:
    """Unitree's retargeted-motion CSV: no header, one row per frame, at ``reference.fps``."""
    rows = unitree_rows(reference)
    return "\n".join(",".join(f"{v:.6f}" for v in row) for row in rows) + "\n"


def beyondmimic_arrays(reference: ReferenceMotion, training_urdf: Path) -> dict[str, NDArray[Any]]:
    """BeyondMimic's training ``.npz``, computed with numpy (see ``robot.bodies``): every key ``train.py`` reads.

    ``reference`` is the final motion — as written to the CSV, slowed, with
    its standing lead-in and lead-out and its estimated root. It is resampled
    to 50 Hz by the rule of BeyondMimic's ``csv_to_npz.py`` (in float64, with a
    true slerp for the root), its joints reordered to Isaac's order, and every
    body of ``training_urdf`` posed and given its velocity; float32 at the end.
    Besides the keys the trainer reads — ``fps``, ``joint_pos``, ``joint_vel``,
    ``body_pos_w``, ``body_quat_w`` (w x y z), ``body_lin_vel_w``,
    ``body_ang_vel_w`` — it carries ``joint_names``, ``body_names`` and a JSON
    ``metadata`` string, which the trainer ignores.
    """
    from alchemypose.robot import bodies

    asset = bodies.load_training_asset(Path(training_urdf))
    count = reference.frames
    i0, i1, blend = bodies.resample_rule(count, reference.fps)
    w = blend[:, None]
    root_pos = (1.0 - w) * reference.root_pos[i0] + w * reference.root_pos[i1]
    root_quat = bodies.slerp(reference.root_quat[i0], reference.root_quat[i1], blend)
    joint_pos = (1.0 - w) * reference.joint_pos[i0] + w * reference.joint_pos[i1]
    states = bodies.body_states(asset, root_pos, root_quat, joint_pos, list(reference.joint_names), bodies.BM_FPS)
    nearest = np.where(blend < 0.5, i0, i1)
    standing = reference.standing[nearest] if len(reference.standing) == count else np.zeros(len(i0), dtype=bool)
    meta = reference.metadata
    metadata: dict[str, Any] = {
        "generator": f"alchemypose {__version__}",
        "kind": "BeyondMimic training motion — kinematic reference, never for direct playback on hardware",
        "source": meta.get("source", ""),
        "input_fps": reference.fps,
        "input_frames": count,
        "slowdown": meta.get("slowdown"),
        "max_speed_rad_s": meta.get("max_speed_rad_s"),
        "root_mode": meta.get("root_mode"),
        "training_urdf": asset.name,
        "training_urdf_sha256": asset.sha256,
        "joint_order": "Isaac Lab (see joint_names)",
        "body_order": "Isaac Lab (see body_names)",
        "quat_order": "wxyz",
        "body_lin_vel_w": "world velocity of each body's centre of mass",
        "body_pos_w": "world position of each body's link frame",
        "resampling": "csv_to_npz.py rule, float64, true slerp for the root",
        "standing": standing.astype(int).tolist(),
        **{key: meta[key] for key in (
            "stand_lead_in_s", "stand_lead_out_s", "duration_s",
            "hand_gap_m", "min_hand_gap_m", "hand_gap_frames_fixed", "hand_gap_max_rad", "hand_gap_max_rad_per_joint",
            "hand_gap_max_joint", "hand_gap_max_time_s", "hand_gap_max_span_s", "hand_gap_widened_s",
            "crossings_before_hand_gap", "crossing_long_steps_s",
            "unresolved_crossings", "unresolved_crossing_depth_m", "unresolved_crossing_times_s",
            "loops", "loop_window_s", "loop_match_rad", "foot_lift_max_m", "foot_lift_slack_m", "foot_lift_slack_s",
        ) if key in meta},
    }
    out: dict[str, NDArray[Any]] = {"fps": np.array([bodies.BM_FPS], dtype=np.int64)}
    for key in ("joint_pos", "joint_vel", "body_pos_w", "body_quat_w", "body_lin_vel_w", "body_ang_vel_w"):
        out[key] = states[key].astype(np.float32)
    out["joint_names"] = np.array(bodies.ISAAC_JOINT_NAMES)
    out["body_names"] = np.array(bodies.ISAAC_BODY_NAMES)
    out["metadata"] = np.array(json.dumps(metadata, ensure_ascii=False))
    return out


def save_beyondmimic_npz(reference: ReferenceMotion, training_urdf: Path, path: Path) -> None:
    """Write ``beyondmimic_arrays`` to ``path``, for ``train.py --motion_file``. Loads without ``allow_pickle``."""
    np.savez(path, **beyondmimic_arrays(reference, training_urdf))  # type: ignore[arg-type]


def beyondmimic_hint(csv_path: Path, reference: ReferenceMotion) -> str:
    """The command BeyondMimic's own converter takes for this CSV. The CSV carries no frame rate; this does."""
    return (
        "python scripts/csv_to_npz.py "
        f"--input_file {csv_path} --input_fps {reference.fps:g} --output_name {csv_path.stem} --headless"
    )
