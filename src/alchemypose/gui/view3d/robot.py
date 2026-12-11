"""The robot panel: the G1's meshes in an orbitable view, posed frame by frame.

Each link's mesh is uploaded to the GPU once, as its own item; a new pose only
moves the items (one 4x4 transform each), so playback costs forward kinematics
and 35 matrix uploads, not 393,000 triangles re-sent per frame.

Over the robot it can draw two skeletons: the dancer as the camera saw them
(grey), and the targets the solve aimed the robot's points at (orange) — the
dancer's bone directions rebuilt with the G1's own limb lengths. Where the
robot's limb is not on the orange line, the robot could not get there.

Like the skeleton panel, it shows a sentence instead where there is no OpenGL —
and everything that decides *where* each link goes (``robot.urdf.Robot.forward``)
runs without it.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtWidgets import QCheckBox, QComboBox, QDoubleSpinBox, QHBoxLayout, QLabel, QSpinBox, QVBoxLayout, QWidget

from alchemypose.gui import theme
from alchemypose.gui.view3d.widget import gl_unavailable_reason
from alchemypose.robot.retarget import FOOT_LIFT_MAX_M, HAND_GAP_M
from alchemypose.robot.timing import DEFAULT_MAX_SPEED
from alchemypose.robot.urdf import Robot

F64 = NDArray[np.float64]

#: The dancer's bones drawn over the robot: COCO-WholeBody body and feet.
HUMAN_BONES: tuple[tuple[int, int], ...] = (
    (5, 6), (5, 7), (7, 9), (6, 8), (8, 10), (5, 11), (6, 12), (11, 12),
    (11, 13), (13, 15), (12, 14), (14, 16),
    (15, 17), (15, 18), (15, 19), (16, 20), (16, 21), (16, 22),
)
#: The targets' bones: each side's leg from its anchor, foot, and arm.
TARGET_BONES: tuple[tuple[str, str], ...] = tuple(
    bone
    for s in "lr"
    for bone in (
        (f"{s}_hip", f"{s}_knee"), (f"{s}_knee", f"{s}_ankle"), (f"{s}_ankle", f"{s}_heel"),
        (f"{s}_ankle", f"{s}_toe"), (f"{s}_heel", f"{s}_toe"),
        (f"{s}_shoulder", f"{s}_elbow"), (f"{s}_elbow", f"{s}_wrist"), (f"{s}_wrist", f"{s}_hand"),
    )
) + (("l_hip", "r_hip"), ("l_shoulder", "r_shoulder"))
HUMAN_RGBA = (0.72, 0.75, 0.82, 0.9)
TARGET_RGBA = (1.0, 0.58, 0.12, 1.0)


def bone_segments(
    points: F64 | dict[str, F64], bones: tuple[tuple[Any, Any], ...], rotation: F64, height: float
) -> NDArray[np.float32]:
    """``(2N, 3)`` world line endpoints for every bone whose two ends are known (not NaN).

    ``points`` are in the pelvis frame; the pelvis is turned by ``rotation`` and
    raised to ``height``, as the robot is.
    """
    ends = []
    for a, b in bones:
        pa, pb = points[a], points[b]
        if np.isfinite(pa).all() and np.isfinite(pb).all():
            ends += [pa, pb]
    if not ends:
        return np.zeros((0, 3), dtype=np.float32)
    world = np.asarray(ends) @ rotation.T + np.array([0.0, 0.0, height])
    return world.astype(np.float32)


#: The G1's two tones, from the URDF's own two materials.
_BODY = (0.82, 0.84, 0.88, 1.0)
_DARK = (0.42, 0.44, 0.48, 1.0)


#: Light directions, in a link's own frame (links stay near upright, so this
#: reads as front-and-above). pyqtgraph's own "shaded" shader lights from
#: behind the viewer's line and drew the robot almost black.
_KEY_LIGHT = np.array([0.7, -0.35, 0.6]) / np.linalg.norm([0.7, -0.35, 0.6])
_FILL_LIGHT = np.array([-0.5, 0.6, 0.2]) / np.linalg.norm([-0.5, 0.6, 0.2])


def lit_mesh(
    triangles: NDArray[np.float32], rgba: tuple[float, float, float, float]
) -> tuple[NDArray[np.float32], NDArray[np.int32], NDArray[np.float32]]:
    """An indexed mesh with lighting baked into smooth per-vertex colours.

    Each triangle is lit two-sided (Unitree's STLs wind some faces inward, and
    one-sided lighting drew those black), then every vertex takes the mean of
    the triangles sharing it, so the GPU interpolates a smooth gradient instead
    of showing the meshes' irregular triangulation as blotches.
    """
    flat = triangles.reshape(-1, 3)
    vertices, inverse = np.unique(np.round(flat, 6), axis=0, return_inverse=True)
    faces = inverse.reshape(-1, 3).astype(np.int32)
    normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    lengths = np.linalg.norm(normals, axis=1, keepdims=True)
    normals = np.divide(normals, lengths, out=np.zeros_like(normals), where=lengths > 0)
    face_light = 0.50 + 0.45 * np.abs(normals @ _KEY_LIGHT) + 0.12 * np.abs(normals @ _FILL_LIGHT)
    total = np.zeros(len(vertices))
    count = np.zeros(len(vertices))
    np.add.at(total, faces.reshape(-1), np.repeat(face_light, 3))
    np.add.at(count, faces.reshape(-1), 1.0)
    light = total / np.maximum(count, 1.0)
    colours = np.empty((len(vertices), 4), dtype=np.float32)
    colours[:, :3] = np.clip(np.outer(light, rgba[:3]), 0.0, 1.0)
    colours[:, 3] = rgba[3]
    return vertices.astype(np.float32), faces, colours


#: One link's ready-to-upload mesh: (link name, visual origin, vertices, faces, colours).
PreparedMesh = tuple[str, F64, NDArray[np.float32], NDArray[np.int32], NDArray[np.float32]]


def prepare_meshes(robot: Robot, mesh_root: Path) -> list[PreparedMesh]:
    """Read and light every link's mesh. Pure numpy, so it runs off the GUI thread (about 1.5 s)."""
    from alchemypose.robot.stl import load_stl

    prepared: list[PreparedMesh] = []
    for link, visuals in robot.visuals.items():
        for visual in visuals:
            triangles, _normals = load_stl(mesh_root / visual.mesh)
            # The URDF's two materials, "white" (0.7) and "dark" (0.2), kept as
            # two tones but lifted: 0.2 vanishes into the dark canvas.
            colour = _DARK if max(visual.rgba[:3]) < 0.4 else _BODY
            vertices, faces, colours = lit_mesh(triangles, colour)
            prepared.append((link, visual.origin, vertices, faces, colours))
    return prepared


def link_transforms(robot: Robot, q: F64, rotation: F64, height: float) -> dict[str, F64]:
    """World transform of every link with the pelvis rotated by ``rotation`` at ``height``."""
    base = np.eye(4)
    base[:3, :3] = rotation
    base[2, 3] = height
    return robot.forward(q, base)


class RobotView(QWidget):
    """Shows one robot. Orbit with the left button, pan with the middle, zoom with the wheel."""

    #: ``(max speed in rad/s or None for the motors' budget alone, "local" | "even")``.
    timing_changed = Signal(object, str)
    #: The foot-lift limit chosen, metres, once the box has stopped changing.
    lift_changed = Signal(float)
    #: The hand gap chosen, metres, once the box has stopped changing.
    hand_gap_changed = Signal(float)
    #: How many times the dance is performed.
    loops_changed = Signal(int)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._layout = QVBoxLayout(self)
        self._layout.setContentsMargins(0, 0, 0, 0)
        self._view: Any = None
        self._items: list[tuple[str, F64, Any]] = []     # (link, visual origin, GL item)
        self._human_lines: Any = None
        self._target_lines: Any = None
        self._overlay: tuple[F64 | None, dict[str, F64] | None] = (None, None)
        self.human_box = QCheckBox("Dancer")
        self.human_box.setToolTip("The dancer as the camera saw them, hips on the robot's (grey)")
        self.target_box = QCheckBox("Target")
        self.target_box.setToolTip(
            "Where the robot was asked to put each point: the dancer's pose at the G1's size (orange)"
        )
        for box, rgba in ((self.human_box, HUMAN_RGBA), (self.target_box, TARGET_RGBA)):
            box.setChecked(True)
            colour = ",".join(str(round(c * 255)) for c in rgba[:3])
            box.setStyleSheet(f"QCheckBox {{ color: rgb({colour}); }}")
            box.toggled.connect(self._redraw_overlay)
        self.speed_box = QDoubleSpinBox()
        self.speed_box.setRange(0.0, 20.0)
        self.speed_box.setSingleStep(0.5)
        self.speed_box.setDecimals(1)
        self.speed_box.setSuffix(" rad/s")
        self.speed_box.setSpecialValueText("motors")
        self.speed_box.setValue(DEFAULT_MAX_SPEED)
        self.speed_box.setToolTip(
            "The G1's speed limit, every joint. Where the dancer moves faster, the clip is slowed so the robot\n"
            "can follow, and the video with it: what you see is the pace the robot could keep.\n"
            "'motors' (0): only half of each motor's rated speed."
        )
        self.stretch_box = QComboBox()
        self.stretch_box.addItem("where fast", "local")
        self.stretch_box.addItem("whole clip", "even")
        self.stretch_box.setToolTip(
            "Slow the clip only where the robot cannot keep up (where fast), or all of it evenly (whole clip:\n"
            "keeps its rhythm, runs longer)"
        )
        self.lift_box = QDoubleSpinBox()
        self.lift_box.setRange(0.0, 50.0)
        self.lift_box.setSingleStep(1.0)
        self.lift_box.setDecimals(0)
        self.lift_box.setSuffix(" cm")
        self.lift_box.setValue(FOOT_LIFT_MAX_M * 100)
        self.lift_box.setToolTip(
            "How far one foot may lift above the other. 15 cm keeps a real G1 steady; a dance with kicks\n"
            "may need 25; 0 keeps both soles on the floor (steps become slides). Changing it retargets the clip."
        )
        # Retargeting takes tens of seconds: wait until the value has settled.
        self._lift_timer = QTimer(self)
        self._lift_timer.setSingleShot(True)
        self._lift_timer.setInterval(800)
        self._lift_timer.timeout.connect(lambda: self.lift_changed.emit(float(self.lift_box.value()) / 100.0))
        self.lift_box.valueChanged.connect(lambda _v: self._lift_timer.start())
        self.hand_gap_box = QDoubleSpinBox()
        self.hand_gap_box.setRange(0.0, 9.0)
        self.hand_gap_box.setSingleStep(0.5)
        self.hand_gap_box.setDecimals(1)
        self.hand_gap_box.setSuffix(" cm")
        self.hand_gap_box.setSpecialValueText("off")
        self.hand_gap_box.setValue(HAND_GAP_M * 100)
        self.hand_gap_box.setToolTip(
            "The gap kept between the two hands, surface to surface: a margin for the robot's tracking\n"
            "error, so the fingers do not collide. Changing it retargets the clip."
        )
        self._gap_timer = QTimer(self)
        self._gap_timer.setSingleShot(True)
        self._gap_timer.setInterval(800)
        self._gap_timer.timeout.connect(lambda: self.hand_gap_changed.emit(float(self.hand_gap_box.value()) / 100.0))
        self.hand_gap_box.valueChanged.connect(lambda _v: self._gap_timer.start())
        self.loops_box = QSpinBox()
        self.loops_box.setRange(1, 50)
        self.loops_box.setSuffix("×")
        self.loops_box.setToolTip(
            "Perform the dance this many times: its best-matching section repeated, blended at the seams,\n"
            "standing at the start and end once. Every G1 export uses it."
        )
        self.loops_box.valueChanged.connect(lambda value: self.loops_changed.emit(int(value)))
        self.speed_box.valueChanged.connect(self._emit_timing)
        self.stretch_box.currentIndexChanged.connect(self._emit_timing)
        self.robot: Robot | None = None
        self.last_pose: tuple[F64, F64, float] | None = None
        self.unavailable_reason = gl_unavailable_reason()
        self._label = QLabel(self.unavailable_reason or "Loading the Unitree G1 ...")
        self._label.setWordWrap(True)
        self._label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._label.setStyleSheet(f"color: {theme.TEXT_DIM}; background: {theme.CANVAS_BG}; padding: 16px;")
        self._layout.addWidget(self._label)
        if self.unavailable_reason is None:
            self._build_gl()

    @property
    def max_speed(self) -> float | None:
        """The speed limit chosen, rad/s; ``None`` for the motors' budget alone."""
        value = float(self.speed_box.value())
        return None if value <= 0.0 else value

    @property
    def stretch(self) -> str:
        return str(self.stretch_box.currentData())

    def _emit_timing(self, *_args: object) -> None:
        self.timing_changed.emit(self.max_speed, self.stretch)

    @property
    def available(self) -> bool:
        return self._view is not None

    @property
    def loaded(self) -> bool:
        return self.robot is not None

    def _build_gl(self) -> None:
        import pyqtgraph.opengl as gl
        from PySide6.QtGui import QVector3D

        view = gl.GLViewWidget()
        view.setBackgroundColor(theme.CANVAS_BG)
        # In front of the robot (it faces +x), a little to its right, like the skeleton view.
        view.setCameraPosition(distance=2.3, elevation=10, azimuth=-15)
        view.opts["center"] = QVector3D(0.0, 0.0, 0.7)
        grid = gl.GLGridItem()
        grid.setSize(6, 6)
        grid.setSpacing(0.5, 0.5)
        grid.setColor((80, 86, 98, 160))
        view.addItem(grid)
        view.hide()
        self._view = view
        bar = QHBoxLayout()
        bar.setContentsMargins(8, 4, 8, 0)
        bar.addWidget(self.human_box)
        bar.addWidget(self.target_box)
        bar.addStretch(1)
        limit = QLabel("Speed")
        limit.setStyleSheet(f"color: {theme.TEXT_DIM};")
        bar.addWidget(limit)
        bar.addWidget(self.speed_box)
        bar.addWidget(self.stretch_box)
        for caption, box in (("Lift", self.lift_box), ("Hands", self.hand_gap_box), ("Loops", self.loops_box)):
            label = QLabel(caption)
            label.setStyleSheet(f"color: {theme.TEXT_DIM};")
            bar.addWidget(label)
            bar.addWidget(box)
        self._layout.addLayout(bar)
        self._layout.addWidget(view)

    def load(self, robot: Robot, meshes: list[PreparedMesh]) -> None:
        """Upload prepared meshes once. Safe without OpenGL (it then only records the robot)."""
        self.robot = robot
        if self._view is None:
            return
        import pyqtgraph.opengl as gl

        for _, _, item in self._items:
            self._view.removeItem(item)
        self._items = []
        for link, origin, vertices, faces, colours in meshes:
            mesh = gl.MeshData(vertexes=vertices, faces=faces, vertexColors=colours)
            # A few zero-area triangles in Unitree's meshes make pyqtgraph's
            # normal computation divide by zero; harmless, and lighting is baked.
            with np.errstate(divide="ignore", invalid="ignore"):
                item = gl.GLMeshItem(meshdata=mesh, smooth=True, shader=None, glOptions="opaque")
            self._view.addItem(item)
            self._items.append((link, origin, item))
        # Over the meshes, never hidden inside them: drawn last, depth test off.
        from OpenGL import GL

        on_top = {
            GL.GL_DEPTH_TEST: False, GL.GL_BLEND: True, GL.GL_CULL_FACE: False,
            "glBlendFunc": (GL.GL_SRC_ALPHA, GL.GL_ONE_MINUS_SRC_ALPHA),
        }
        for attr in ("_human_lines", "_target_lines"):
            if getattr(self, attr) is not None:
                self._view.removeItem(getattr(self, attr))
            lines = gl.GLLinePlotItem(mode="lines", width=2.5, antialias=True, glOptions=on_top)
            lines.setDepthValue(10)
            self._view.addItem(lines)
            setattr(self, attr, lines)
        self._label.hide()
        self._view.show()

    def set_pose(
        self,
        q: F64,
        rotation: F64,
        height: float,
        human: F64 | None = None,
        targets: dict[str, F64] | None = None,
    ) -> None:
        """Pose the robot; ``human`` and ``targets`` (pelvis frame) are the overlay, ``None`` for none."""
        self.last_pose = (q, rotation, height)
        self._overlay = (human, targets)
        if self._view is None or self.robot is None:
            return
        import pyqtgraph as pg

        poses = link_transforms(self.robot, q, rotation, height)
        for link, origin, item in self._items:
            world = poses[link] @ origin
            item.setTransform(pg.Transform3D(*world.astype(np.float32).reshape(-1)))
        self._redraw_overlay()

    def overlay_segments(self) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
        """The overlay's line endpoints as last posed (dancer, targets), honouring the toggles."""
        empty = np.zeros((0, 3), dtype=np.float32)
        if self.last_pose is None:
            return empty, empty
        _q, rotation, height = self.last_pose
        human, targets = self._overlay
        dancer = empty
        if human is not None and self.human_box.isChecked():
            dancer = bone_segments(human, HUMAN_BONES, rotation, height)
        aimed = empty
        if targets is not None and self.target_box.isChecked():
            aimed = bone_segments(targets, TARGET_BONES, rotation, height)
        return dancer, aimed

    def _redraw_overlay(self) -> None:
        if self._human_lines is None or self._target_lines is None:
            return
        dancer, aimed = self.overlay_segments()
        layers = ((self._human_lines, dancer, HUMAN_RGBA), (self._target_lines, aimed, TARGET_RGBA))
        for lines, segments, rgba in layers:
            # An empty array upsets pyqtgraph; one invisible segment stands in.
            shown = len(segments) > 0
            lines.setData(
                pos=segments if shown else np.zeros((2, 3), np.float32),
                color=rgba if shown else (0.0, 0.0, 0.0, 0.0),
                mode="lines",
            )

    def show_message(self, text: str) -> None:
        self._label.setText(text)
        self._label.show()
        if self._view is not None and self.robot is None:
            self._view.hide()
