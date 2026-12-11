"""A dance performed N times over: one section of it repeated, blended where it rejoins itself.

A clip is tens of seconds; a performance on the robot can be minutes. So a
window ``[A, B)`` of the (slowed) dance is played again and again: the dance
up to ``B``, then ``A .. B`` another ``loops - 1`` times, then the rest from
``B``. The window is where the pose *and velocity* at ``B`` best match those
at ``A`` — the score of the loop that has run on this dance before,
``max |q_B - q_A| + 3 * max |dq_B - dq_A|`` over the joints, plus the turn of
the heading — and at each seam the motion running on past ``B`` is
cross-faded into the motion running up to ``A`` over ``LOOP_FADE_S``, on a
cosine. Nothing is cut to make room for the fade, so the length is exactly
``frames + (loops - 1) * (B - A)``.

Every seam is checked as it is made: no joint step larger than the dance's own
largest, the hands kept apart and nothing touching (``Retargeter``); a window
whose seam fails gives way to the next best. The standing lead-in and lead-out
are added after (``robot.stand``), so they happen once.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
from numpy.typing import NDArray

from alchemypose.robot.retarget import CLEARANCE_M, Retargeter, RobotMotion

F64 = NDArray[np.float64]

#: How long each seam's cross-fade takes, seconds.
LOOP_FADE_S = 0.5
#: How much a velocity mismatch counts against a pose mismatch in the score.
VELOCITY_WEIGHT = 3.0
#: The shortest window, as a share of the dance: a few seconds repeated for
#: minutes is not the dance any more.
LOOP_MIN_SHARE = 0.3
#: Windows tried, best first, before giving up on a seam that will not pass.
LOOP_CANDIDATES = 40


class LoopError(ValueError):
    """No window of the dance loops cleanly."""


@dataclass(frozen=True)
class LoopWindow:
    """``[start, end)`` in frames of the slowed motion, and how well ``end`` matches ``start`` (radians)."""

    start: int
    end: int
    match: float
    fps: float

    @property
    def seconds(self) -> float:
        return (self.end - self.start) / self.fps

    def describe(self, loops: int, total_s: float, lead_s: float = 0.0, tail_s: float = 0.0) -> str:
        """``loop 4x: 12.3 s window, total 3 min 41 s incl. 1.5 s stand-in, 2.0 s stand-out``."""
        minutes, seconds = divmod(int(round(total_s)), 60)
        total = f"{minutes} min {seconds} s" if minutes else f"{seconds} s"
        stand = f" incl. {lead_s:.1f} s stand-in, {tail_s:.1f} s stand-out" if lead_s or tail_s else ""
        return f"loop {loops}x: {self.seconds:.1f} s window, total {total}{stand}"


def _headings(rotations: F64) -> F64:
    return np.asarray(np.unwrap(np.arctan2(rotations[:, 1, 0], rotations[:, 0, 0])))


def windows(motion: RobotMotion, min_share: float = LOOP_MIN_SHARE) -> list[LoopWindow]:
    """Every loop window of ``motion`` at least ``min_share`` of it long, with room for the fade, best first."""
    q, fps = motion.q, motion.fps
    count = len(q)
    half = max(1, int(round(LOOP_FADE_S * fps / 2)))
    shortest = max(2 * half + 1, int(np.ceil(min_share * count)))
    if count < shortest + 2 * half + 2:
        raise LoopError(f"{count / fps:.1f} s is too short to loop (a window needs {shortest / fps:.1f} s)")
    velocity = np.vstack([np.zeros((1, q.shape[1])), np.diff(q, axis=0)])
    heading = _headings(motion.root_rotation)
    found: list[tuple[float, int, int]] = []
    for a in range(half, count - half - shortest):
        b = np.arange(a + shortest, count - half)
        score = (np.abs(q[b] - q[a]).max(axis=1) + VELOCITY_WEIGHT * np.abs(velocity[b] - velocity[a]).max(axis=1)
                 + np.abs(heading[b] - heading[a]))
        best = int(np.argmin(score))
        found.append((float(score[best]), a, int(b[best])))
    found.sort()
    return [LoopWindow(a, b, score, fps) for score, a, b in found[:LOOP_CANDIDATES]]


def _blend(motion: RobotMotion, window: LoopWindow, loops: int) -> tuple[RobotMotion, list[int]]:
    """The motion looped through ``window``, and where each seam is (output frame of the first repeated pose)."""
    a, b, count = window.start, window.end, len(motion.q)
    half = max(1, int(round(LOOP_FADE_S * motion.fps / 2)))
    source = np.concatenate([np.arange(b)] + [np.arange(a, b)] * (loops - 1) + [np.arange(b, count)])
    q = motion.q[source].copy()
    heading = _headings(motion.root_rotation)[source].copy()
    seams = [b + k * (b - a) for k in range(loops - 1)]
    offsets = np.arange(-half, half)
    weight = 0.5 - 0.5 * np.cos(np.pi * (offsets + half + 0.5) / (2 * half))   # 0 -> 1 across the seam
    for seam in seams:
        old, new = b + offsets, a + offsets                     # running on past B, and running up to A
        frames = seam + offsets
        q[frames] = (1.0 - weight[:, None]) * motion.q[old] + weight[:, None] * motion.q[new]
        base = _headings(motion.root_rotation)
        heading[frames] = (1.0 - weight) * base[old] + weight * base[new]
        source[frames] = np.where(weight < 0.5, old, new)
    c, s = np.cos(heading), np.sin(heading)
    rotation = np.zeros((len(q), 3, 3))
    rotation[:, 0, 0], rotation[:, 0, 1], rotation[:, 1, 0], rotation[:, 1, 1] = c, -s, s, c
    rotation[:, 2, 2] = 1.0

    def pick(values: F64 | None) -> F64 | None:
        return None if values is None else values[source]

    clip = motion.clip_time if motion.clip_time is not None else motion.times
    return replace(
        motion,
        times=np.arange(len(q)) / motion.fps,
        q=q,
        root_rotation=rotation,
        root_height=motion.root_height[source],
        valid=motion.valid[source],
        error=motion.error[source],
        targets=pick(motion.targets),
        human=pick(motion.human),
        clip_time=np.asarray(clip)[source],
    ), seams


def _seam_fault(motion: RobotMotion, looped: RobotMotion, seams: list[int], retargeter: Retargeter | None) -> str:
    """Why a looped motion's seams are not acceptable ('' if they are)."""
    largest = float(np.abs(np.diff(motion.q, axis=0)).max()) if len(motion.q) > 1 else 0.0
    half = max(1, int(round(LOOP_FADE_S * motion.fps / 2)))
    for seam in seams:
        frames = np.arange(max(0, seam - half - 1), min(len(looped.q), seam + half + 1))
        step = float(np.abs(np.diff(looped.q[frames], axis=0)).max())
        if step > largest + 1e-9:
            return f"a joint steps {step:.3f} rad at a seam, more than the dance's own {largest:.3f}"
        if retargeter is not None:
            for x in looped.q[frames]:
                if retargeter.intrusion(x, legs=True) > CLEARANCE_M + 1e-4:
                    return "something touches at a seam"
                if retargeter.hand_gap > 0.0 and retargeter.hand_gap_at(x) < retargeter.hand_gap:
                    return "the hands come closer than the gap at a seam"
    return ""


def loop(
    motion: RobotMotion, loops: int, retargeter: Retargeter | None = None, min_share: float = LOOP_MIN_SHARE
) -> tuple[RobotMotion, LoopWindow | None]:
    """``motion`` (slowed, evenly timed) played ``loops`` times through its best clean window.

    ``loops`` 1 returns ``motion`` itself. Raises ``LoopError`` when no
    window's seams pass (see the module's docstring).
    """
    if loops < 1:
        raise LoopError(f"loops must be at least 1, not {loops}")
    if loops == 1:
        return motion, None
    faults = []
    for window in windows(motion, min_share):
        looped, seams = _blend(motion, window, loops)
        fault = _seam_fault(motion, looped, seams, retargeter)
        if not fault:
            return replace(looped, extras={**motion.extras, "loops": loops, "loop_window": window}), window
        faults.append(fault)
    raise LoopError(f"no window loops cleanly ({len(faults)} tried; the best: {faults[0] if faults else 'none'})")


def loops_for(duration_s: float, motion: RobotMotion, window: LoopWindow, stand_s: float = 0.0) -> int:
    """How many times through ``window`` bring the performance closest to ``duration_s`` (at least 1)."""
    once = len(motion.q) / motion.fps + stand_s
    return max(1, int(round((duration_s - once) / window.seconds)) + 1)


def parse_duration(text: str) -> float:
    """Seconds from ``10min``, ``3m30s``, ``90s``, ``1.5h`` or a bare number of seconds."""
    import re

    text = text.strip().lower().replace(" ", "")
    if re.fullmatch(r"\d+(\.\d+)?", text):
        return float(text)
    total, rest = 0.0, text
    units = {"h": 3600.0, "hr": 3600.0, "min": 60.0, "m": 60.0, "s": 1.0, "sec": 1.0}
    for number, unit in re.findall(r"(\d+(?:\.\d+)?)(h|hr|min|m|sec|s)", text):
        total += float(number) * units[unit]
        rest = rest.replace(f"{number}{unit}", "", 1)
    if rest or total <= 0:
        raise ValueError(f"not a duration: {text!r} (try 10min, 3m30s or 90s)")
    return total
