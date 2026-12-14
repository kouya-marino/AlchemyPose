"""The G1 in the window: fetch its model, retarget a clip to it, pose it per frame.

The retarget runs once per clip and person, in the background — 300 frames
take tens of seconds — and playback then reads joint angles by frame index,
exactly as the skeleton reads keypoints. It is kept on disk (``robot.cache``),
so the same clip, person and settings opened again are read back instead. Threading follows ``gui/bridge.py``:
the worker thread only emits; every slot runs on the GUI thread.

A clip's motion is shown as the robot would perform it: stretched in time
wherever the dancer moves faster than the robot's speed limit allows
(``robot.timing``), with the G1 standing up into it and back out
(``robot.stand``). ``timeline`` says which clip frame each robot frame shows,
so the window plays the video at the robot's pace; ``padding`` how many frames
the standing adds before and after. Changing the limit re-times the motion
without retargeting it again. The speed report is of the dance alone, as
retargeted, against the limit.
"""

from __future__ import annotations

import threading
from dataclasses import replace

import numpy as np
from PySide6.QtCore import QObject, Signal

from alchemypose.core.schema import PoseFrame
from alchemypose.robot import cache as motion_cache
from alchemypose.robot.looping import LoopError, LoopWindow, loop
from alchemypose.robot.retarget import (
    FOOT_LIFT_MAX_M,
    HAND_GAP_M,
    TARGET_NAMES,
    Retargeter,
    RobotMotion,
    SpeedReport,
    speed_report,
)
from alchemypose.robot.stand import Padding, with_stand
from alchemypose.robot.timing import DEFAULT_MAX_SPEED, Stretch, clip_frames, fit_speed, speed_caps
from alchemypose.robot.urdf import Robot


class RobotController(QObject):
    """Owns the G1 model and the motion retargeted onto it."""

    model_ready = Signal(object, object)            # Robot, prepared meshes
    progress = Signal(int, int)
    motion_ready = Signal(object, object)           # RobotMotion, SpeedReport
    failed = Signal(str)

    _model_loaded = Signal(object, object, int)
    _retargeted = Signal(object, object, object, int)     # shown, (dance, dense path, limit, stretch), Retargeter
    _failed = Signal(str, int)

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self.robot: Robot | None = None
        self.meshes: list[object] | None = None
        #: What the window shows: the dance with the stand-up and return around it.
        self.motion: RobotMotion | None = None
        #: The dance alone, as retargeted — what is exported (the export adds its own stand-up).
        self.dance: RobotMotion | None = None
        self.report: SpeedReport | None = None
        self.padding = Padding(0, 0)
        #: The clip frame each frame of ``motion`` shows (``None`` until a motion is ready).
        self.timeline: np.ndarray | None = None
        #: The speed limit (rad/s, every joint; ``None``: the motors' budget alone) and how the clip is slowed.
        self.max_speed: float | None = DEFAULT_MAX_SPEED
        self.stretch: Stretch = "local"
        self.hands = "inspire"
        #: How far one foot may lift above the other, metres (``Retargeter.max_lift``).
        self.max_lift = FOOT_LIFT_MAX_M
        #: The gap kept between the hands, metres (``Retargeter.hand_gap``; 0: none).
        self.hand_gap = HAND_GAP_M
        #: How many times the dance is performed (``robot.looping``), and the window it loops through.
        self.loops = 1
        self.loop_window: LoopWindow | None = None
        self.loop_problem = ""
        self._retargeter: Retargeter | None = None
        #: Read and keep retargets on disk (``robot.cache``): a clip opened again shows its G1 at once.
        self.use_cache = True
        #: The dance with the poses between its frames made feasible (``Retargeter.dense_path``), timed on demand.
        self._path: RobotMotion | None = None
        self._hips: dict[str, np.ndarray] = {}
        self._generation = 0
        self._stop = threading.Event()
        self._model_loaded.connect(self._on_model_loaded)
        self._retargeted.connect(self._on_retargeted)
        self._failed.connect(self._on_failed)

    @property
    def busy(self) -> bool:
        return self.motion is None and self._generation > 0 and not self._stop.is_set()

    def load_model(self) -> None:
        """Fetch (first time only, 19 MB) and parse the G1, off the GUI thread."""
        if self.robot is not None:
            self.model_ready.emit(self.robot, self.meshes)
            return
        generation = self._generation

        def run() -> None:
            try:
                from alchemypose.gui.view3d.robot import prepare_meshes
                from alchemypose.robot import assets
                from alchemypose.robot.urdf import load_urdf

                root = assets.ensure_g1()
                robot = load_urdf(root / assets.URDF)
                self._model_loaded.emit(robot, prepare_meshes(robot, root), generation)
            except Exception as exc:  # noqa: BLE001 - reported, never raised into Qt
                self._failed.emit(f"could not load the Unitree G1 model: {exc}", generation)

        threading.Thread(target=run, name="alchemypose-g1-model", daemon=True).start()

    def retarget(self, frames: tuple[PoseFrame, ...], track_id: int, to_world: np.ndarray | None = None) -> None:
        """Retarget ``track_id`` through ``frames`` in the background; supersedes any run in flight.

        ``to_world`` is for a source already in a gravity-aligned world (a fitted body); see ``Retargeter.retarget``.
        """
        robot = self.robot
        if robot is None:
            return
        self._stop.set()
        self._stop = threading.Event()
        self._generation += 1
        self.motion = None
        self.dance = None
        self._path = None
        self.report = None
        self.padding = Padding(0, 0)
        self.timeline = None
        generation, stop = self._generation, self._stop
        max_speed, stretch, hands, max_lift = self.max_speed, self.stretch, self.hands, self.max_lift
        hand_gap, loops = self.hand_gap, self.loops

        def run() -> None:
            try:
                retargeter = Retargeter(robot, hands=hands, max_lift=max_lift, hand_gap=hand_gap)

                def tick(done: int, total: int) -> None:
                    if stop.is_set():
                        raise _Superseded()
                    if done % 10 == 0 or done == total:
                        self.progress.emit(done, total)

                key = motion_cache.motion_key(
                    frames, track_id, to_world, joint_names=robot.joint_names, hands=hands, max_lift=max_lift,
                    hand_gap=hand_gap,
                )
                cached = motion_cache.load(key) if self.use_cache else None
                if cached is not None:
                    dance, path = cached
                else:
                    dance = retargeter.retarget(frames, track_id=track_id, on_progress=tick, to_world=to_world)
                    path = retargeter.dense_path(dance)
                    if self.use_cache and not stop.is_set():
                        motion_cache.store(key, dance, path)
                shown = timed(path, retargeter, max_speed, stretch, loops)
            except _Superseded:
                return
            except Exception as exc:  # noqa: BLE001
                self._failed.emit(f"retargeting failed: {exc}", generation)
                return
            self._retargeted.emit(shown, (dance, path, max_speed, stretch), retargeter, generation)

        threading.Thread(target=run, name="alchemypose-retarget", daemon=True).start()

    def set_loops(self, loops: int) -> None:
        """Perform the dance ``loops`` times; the motion on screen is re-timed at once (no new retarget)."""
        self.loops = max(1, int(loops))
        dance, path, retargeter = self.dance, self._path, self._retargeter
        if dance is None or path is None or retargeter is None or self.robot is None:
            return
        self._show(timed(path, retargeter, self.max_speed, self.stretch, self.loops), dance)

    def set_timing(self, max_speed: float | None, stretch: str) -> None:
        """Use a new speed limit or way of slowing; the motion on screen is re-timed at once (no new retarget)."""
        self.max_speed = max_speed
        self.stretch = "even" if stretch == "even" else "local"
        dance, path, retargeter = self.dance, self._path, self._retargeter
        if dance is None or path is None or retargeter is None or self.robot is None:
            return
        self._show(timed(path, retargeter, self.max_speed, self.stretch, self.loops), dance)

    def cancel(self) -> None:
        self._stop.set()
        self.motion = None
        self.dance = None
        self._path = None
        self.report = None
        self.padding = Padding(0, 0)
        self.timeline = None

    def pose(self, index: int) -> tuple[np.ndarray, np.ndarray, float] | None:
        motion = self.motion
        if motion is None or not len(motion.q):
            return None
        i = max(0, min(index, len(motion.q) - 1))
        return motion.q[i], motion.root_rotation[i], float(motion.root_height[i])

    def overlay(self, index: int) -> tuple[np.ndarray | None, dict[str, np.ndarray] | None]:
        """At ``index``: the dancer's keypoints and the solve's targets, pelvis frame (``None`` where absent).

        The dancer is moved so the midpoint of their hips sits midway between
        the robot's leg anchors, where the targets' legs start; the targets
        gain those two anchors as ``l_hip`` and ``r_hip``.
        """
        motion = self.motion
        if motion is None or motion.targets is None or motion.human is None or not len(motion.q):
            return None, None
        i = max(0, min(index, len(motion.q) - 1))
        human = motion.human[i]
        if np.isnan(human).all():
            return None, None
        centre = (self._hips["l"] + self._hips["r"]) / 2
        targets = {name: motion.targets[i, k] for k, name in enumerate(TARGET_NAMES)}
        targets["l_hip"], targets["r_hip"] = self._hips["l"], self._hips["r"]
        return human + centre, targets

    def _on_model_loaded(self, robot: Robot, meshes: list[object], generation: int) -> None:
        self.robot, self.meshes = robot, meshes
        self.model_ready.emit(robot, meshes)

    def _on_retargeted(
        self, shown: RobotMotion, retargeted: tuple[RobotMotion, RobotMotion, float | None, str],
        retargeter: Retargeter, generation: int,
    ) -> None:
        if generation != self._generation or self.robot is None:
            return
        dance, self._path, max_speed, stretch = retargeted
        if (max_speed, stretch) != (self.max_speed, self.stretch):     # the limit changed while it ran
            shown = timed(self._path, retargeter, self.max_speed, self.stretch, self.loops)
        self._retargeter = retargeter
        self._hips = retargeter.rest.hips
        self._show(shown, dance)

    def _show(self, shown: RobotMotion, dance: RobotMotion) -> None:
        assert self.robot is not None
        self.motion, self.dance = shown, dance
        window = shown.extras.get("loop_window")
        self.loop_window = window if isinstance(window, LoopWindow) else None
        self.loop_problem = str(shown.extras.get("loop_problem", ""))
        lead = int(shown.extras.get("stand_lead_frames", 0))  # type: ignore[call-overload]
        tail = int(shown.extras.get("stand_tail_frames", 0))  # type: ignore[call-overload]
        self.padding = Padding(lead, tail)
        clip = shown.clip_time if shown.clip_time is not None else shown.times
        self.timeline = clip_frames(clip, dance.times)
        limits = np.array([j.velocity for j in self.robot.actuated])
        self.report = speed_report(dance, limits, max_speed=self.max_speed)
        self.motion_ready.emit(dance, self.report)

    def _on_failed(self, message: str, generation: int) -> None:
        if generation == self._generation:
            self.failed.emit(message)


def timed(
    path: RobotMotion, retargeter: Retargeter, max_speed: float | None, stretch: Stretch, loops: int = 1
) -> RobotMotion:
    """``path`` (``Retargeter.dense_path``) as the robot would perform it: in its speed limit, ``loops`` times
    through its best window (``robot.looping``), standing at both ends.

    The loop window is in ``extras["loop_window"]``; a dance that will not loop
    is shown once, with the reason in ``extras["loop_problem"]``.
    """
    limits = np.array([j.velocity for j in retargeter.robot.actuated])
    fitted = fit_speed(path, speed_caps(limits, max_speed), stretch)
    problem = ""
    if loops > 1:
        try:
            fitted, _window = loop(fitted, loops, retargeter)
        except LoopError as exc:
            problem = str(exc)
    shown, _ = with_stand(
        fitted, limits, retargeter.sole_height, max_speed=max_speed, settle=retargeter.settle_with_hands,
        hands=retargeter.hands_kept_apart if retargeter.hand_gap > 0.0 else None,
        opening=retargeter.hands_opened if retargeter.hand_gap > 0.0 else None,
        close=retargeter.hands_too_close if retargeter.hand_gap > 0.0 else None,
    )
    return replace(shown, extras={**shown.extras, "loop_problem": problem})


class _Superseded(Exception):
    """A newer retarget replaced this one."""
