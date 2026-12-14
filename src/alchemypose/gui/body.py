"""A fitted SMPL-X body beside the clip: loaded once, aligned to the video's 3D, posed per frame.

The body comes from a model that fits SMPL-X to the video over time (PromptHMR
writes ``smplx.npz``), and the SMPL-X model file is the user's own (see
``core.body_model``). Its frame ``i`` is the clip's frame ``i``.

To draw it over the skeleton in the 3D panel, its world is turned into the
panel's by one rotation for the whole clip, fitted to the video's own 3D on
the frames both have (``fit_rotation``): a camera that does not move sees the
body the same way throughout, so whatever the two still disagree on is the
difference between the two reconstructions, not the fit. The rotation is
proper — a reflection would match a mirrored body just as well. With no 3D to
fit to, the body faces the viewer as the skeleton does.

The skeleton drawn with it is the body's own (``BodySource.skeleton``): the
video's 3D is read a frame at a time and slips on hard frames — on a
street-dance clip its shins ran 0.20-0.56 m and, with her arms overhead, it
tilted them 29-42 degrees towards the camera, its face landing on the mesh's
chest — while the fit keeps its bones. *Body → Skeleton from the body* turns
it off to compare the two.

Loading runs off the GUI thread and only emits, as everywhere here; a load
superseded by another, or by the clip being closed, is dropped.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from PySide6.QtCore import QObject, Signal

from alchemypose.core import body_model as bm
from alchemypose.core.schema import PoseFrame
from alchemypose.gui.view3d.geometry import to_world as camera_to_view

F64 = NDArray[np.float64]

#: The points the two bodies are aligned on: shoulders to ankles.
_ALIGN = tuple(range(5, 17))
_L_HIP, _R_HIP = 11, 12
#: From a fitted body's world turned to face forward (x forward, y left, z up)
#: to the panel's (x right, y away from the viewer, z up), the body facing the
#: viewer: its left on the viewer's right.
FACING_VIEWER = np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])


def fit_rotation(body: F64, video: list[F64 | None]) -> tuple[F64, float] | None:
    """The proper rotation taking ``body`` (``(T, 133, 3)``) onto ``video`` (panel axes), and its RMS miss in metres.

    Both are centred on their hips each frame first: the fit is of the
    body's turn alone. ``None`` with fewer than ten frames in common.
    """
    pairs = [
        (body[t][list(_ALIGN)] - (body[t][_L_HIP] + body[t][_R_HIP]) / 2,
         v[list(_ALIGN)] - (v[_L_HIP] + v[_R_HIP]) / 2)
        for t, v in enumerate(video[: len(body)])
        if v is not None and np.all(np.isfinite(v[list(_ALIGN)]))
    ]
    if len(pairs) < 10:
        return None
    source = np.concatenate([a for a, _b in pairs])
    target = np.concatenate([b for _a, b in pairs])
    u, _s, vt = np.linalg.svd(target.T @ source)
    sign = np.sign(np.linalg.det(u @ vt))
    rotation = u @ np.diag([1.0, 1.0, sign]) @ vt                   # proper: a mirror cannot fit
    miss = float(np.sqrt(np.mean(np.sum((source @ rotation.T - target) ** 2, axis=1))))
    return rotation, miss


@dataclass(frozen=True)
class BodySource:
    """A loaded body: its frames for the retarget, and its mesh for the panel."""

    path: Path
    model: bm.BodyModel
    posed: bm.Posed
    frames: tuple[PoseFrame, ...]
    points: F64              # (T, 133, 3) COCO-WholeBody, the body's own world
    to_world: F64            # the body's world -> the retarget's (faces forward)
    to_view: F64             # the body's world -> the 3D panel's
    fit_miss_m: float | None  # the alignment's RMS miss, or None where there was no 3D to fit to
    fps: float
    #: (T, 133, 3) and (133,): the points drawn as the skeleton on the mesh — ``points`` and the
    #: head, fingertips and face from the mesh's own vertices (``body_model.display_points``).
    display: F64 | None = None
    display_scores: NDArray[np.float32] | None = None
    #: (T,) the frames the fitter saw the person in (``None``: all), and the runs it did not.
    tracked: NDArray[np.bool_] | None = None
    lost: list[tuple[int, int]] | None = None

    def seen(self, frame: int) -> bool:
        return 0 <= frame < self.count and (self.tracked is None or bool(self.tracked[frame]))

    @property
    def count(self) -> int:
        return len(self.frames)

    def mesh(self, frame: int, anchor: tuple[float, float] = (0.0, 0.0)) -> NDArray[np.float32] | None:
        """The mesh at clip frame ``frame``, in panel axes: hips over ``anchor``, lowest point on the floor
        (``None`` where the fitter did not see the person: what it fitted there is not them)."""
        if not self.seen(frame):
            return None
        vertices = bm.skin_frame(self.model, self.posed, frame)
        hips = (self.points[frame, _L_HIP] + self.points[frame, _R_HIP]) / 2
        view = (vertices - hips) @ self.to_view.T
        view[:, 0] += anchor[0]
        view[:, 1] += anchor[1]
        view[:, 2] -= float(view[:, 2].min())
        return view.astype(np.float32)


    def skeleton(self, frame: int) -> NDArray[np.float32] | None:
        """The skeleton on the mesh at clip frame ``frame``, in camera axes about the hips, as the
        video's 3D is — so the 3D panel draws it, and places the mesh on it, the same way."""
        if self.display is None or not self.seen(frame):
            return None
        hips = (self.points[frame, _L_HIP] + self.points[frame, _R_HIP]) / 2
        view = (self.display[frame] - hips) @ self.to_view.T          # x right, y away, z up
        return np.column_stack([view[:, 0], -view[:, 2], view[:, 1]]).astype(np.float32)


#: What a fitted body for ``clip.mp4`` is called beside it, to be loaded with it.
BESIDE_SUFFIXES = (".smplx.npz",)


def body_beside(video: Path) -> Path | None:
    """A fitted body saved next to ``video`` as ``<name>.smplx.npz`` (a file or a link), or ``None``."""
    for suffix in BESIDE_SUFFIXES:
        candidate = video.with_name(video.stem + suffix)
        if candidate.is_file():
            return candidate
    return None


def load_body(
    motion_path: Path, model_path: Path, video_fps: float | None, video: list[F64 | None]
) -> BodySource:
    """Read, pose and align a body. ``video`` is the clip's tracked person per frame (camera axes), or ``None``s."""
    motion = bm.BodyMotion.load(motion_path)
    if video_fps and abs(motion.fps - video_fps) > 0.01 * video_fps:
        raise bm.BodyModelError(
            f"{motion_path.name} is at {motion.fps:g} fps and the clip at {video_fps:g}: not the same frames"
        )
    model = bm.BodyModel.load(model_path)
    posed = bm.pose(model, motion)
    points, _scores = bm.wholebody(model, posed)
    display, display_scores = bm.display_points(model, posed)
    frames = bm.to_frames(model, motion)
    to_world = bm.facing_world(points, motion.tracked)
    seen = motion.tracked
    fitted = fit_rotation(points, [
        None if v is None or (seen is not None and t < len(seen) and not seen[t])
        else camera_to_view(v.astype(np.float32)).astype(np.float64)
        for t, v in enumerate(video)
    ])
    to_view, miss = (fitted[0], fitted[1]) if fitted is not None else (FACING_VIEWER @ to_world, None)
    return BodySource(
        path=motion_path, model=model, posed=posed, frames=frames, points=points, to_world=to_world,
        to_view=to_view, fit_miss_m=miss, fps=motion.fps, display=display, display_scores=display_scores,
        tracked=seen, lost=motion.lost_spans(),
    )


class BodyController(QObject):
    """Loads a body in the background and holds the current one."""

    ready = Signal(object)          # BodySource
    failed = Signal(str)

    _loaded = Signal(object, int)
    _failed = Signal(str, int)

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self.source: BodySource | None = None
        self._generation = 0
        self._loaded.connect(self._on_loaded)
        self._failed.connect(self._on_failed)

    def load(self, motion_path: Path, model_path: Path, video_fps: float | None, video: list[F64 | None]) -> None:
        self._generation += 1
        self.source = None
        generation = self._generation

        def run() -> None:
            try:
                source = load_body(motion_path, model_path, video_fps, video)
            except Exception as exc:  # noqa: BLE001 - reported, never raised into Qt
                self._failed.emit(str(exc), generation)
                return
            self._loaded.emit(source, generation)

        threading.Thread(target=run, name="alchemypose-body", daemon=True).start()

    def clear(self) -> None:
        """Forget the body, and any load still running."""
        self._generation += 1
        self.source = None

    def _on_loaded(self, source: BodySource, generation: int) -> None:
        if generation == self._generation:
            self.source = source
            self.ready.emit(source)

    def _on_failed(self, message: str, generation: int) -> None:
        if generation == self._generation:
            self.failed.emit(message)


class BodyFitter(QObject):
    """Fits a body to a video with the user's GVHMR in the background (``inference.gvhmr``); one at a time.

    As ``BodyController``: each fit has a generation, and what a stopped one
    still reports (a stage already queued) is dropped.
    """

    stage = Signal(object)          # gvhmr.Stage
    done = Signal(object)           # Path of the body written
    failed = Signal(str)
    noted = Signal(str)             # how it runs: all on the CPU, say, when the GPU is full

    _staged = Signal(object, int)
    _finished = Signal(object, int)
    _broke = Signal(str, int)
    _noted = Signal(str, int)

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._cancel: threading.Event | None = None
        self._thread: threading.Thread | None = None
        self._generation = 0
        self._staged.connect(lambda s, g: self.stage.emit(s) if g == self._generation else None)
        self._finished.connect(lambda p, g: self.done.emit(p) if g == self._generation else None)
        self._broke.connect(lambda m, g: self.failed.emit(m) if g == self._generation else None)
        self._noted.connect(lambda m, g: self.noted.emit(m) if g == self._generation else None)

    @property
    def running(self) -> bool:
        return self._cancel is not None

    @property
    def stopping(self) -> bool:
        """A stopped fit whose process has not exited yet."""
        return self._cancel is None and self._thread is not None and self._thread.is_alive()

    def fit(self, video: Path, install: object) -> None:
        from alchemypose.inference import gvhmr

        assert isinstance(install, gvhmr.Install)
        self.stop()
        self._generation += 1
        generation = self._generation
        cancel = threading.Event()
        self._cancel = cancel

        def run() -> None:
            try:
                path = gvhmr.fit(video, install=install, cancel=cancel,
                                 on_stage=lambda s: self._staged.emit(s, generation),
                                 on_note=lambda m: self._noted.emit(m, generation))
            except Exception as exc:  # noqa: BLE001 - reported, never raised into Qt
                if not cancel.is_set():
                    self._broke.emit(str(exc), generation)
                return
            finally:
                if self._cancel is cancel:
                    self._cancel = None
            if not cancel.is_set():
                self._finished.emit(path, generation)

        self._thread = threading.Thread(target=run, name="alchemypose-gvhmr", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        """Stop a fit under way (its process too); nothing is written, and nothing more is reported."""
        if self._cancel is not None:
            self._cancel.set()
            self._cancel = None
            self._generation += 1
