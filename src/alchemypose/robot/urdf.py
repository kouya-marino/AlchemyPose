"""A URDF read into plain data, and forward kinematics over it, in numpy.

Only what drawing and retargeting need: the kinematic tree (links, joints,
origins, axes, limits) and each link's visual mesh. No dynamics, no
collision geometry. ``xml.etree`` reads it; nothing executes.

Conventions, as the URDF specification defines them and as MuJoCo's own URDF
import agrees (checked against it on random configurations — see the tests):

* A joint's ``origin`` places its child frame in its parent's: translation
  ``xyz``, rotation ``rpy`` = roll about x, then pitch about y, then yaw about z,
  all about the *fixed* axes, so ``R = Rz(yaw) @ Ry(pitch) @ Rx(roll)``.
* A revolute joint then rotates the child about ``axis`` (in the child's
  frame, after the origin) by ``q``: ``T_child = T_parent @ T_origin @ Rot(axis, q)``.
* Robot axes: x forward, y left, z up, metres.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

F64 = NDArray[np.float64]


def rpy_matrix(roll: float, pitch: float, yaw: float) -> F64:
    cr, sr, cp, sp, cy, sy = np.cos(roll), np.sin(roll), np.cos(pitch), np.sin(pitch), np.cos(yaw), np.sin(yaw)
    rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    return np.asarray(rz @ ry @ rx, dtype=np.float64)


def axis_angle(axis: F64, angle: float) -> F64:
    """Rodrigues: rotation by ``angle`` about the unit vector ``axis``."""
    x, y, z = axis / np.linalg.norm(axis)
    c, s = np.cos(angle), np.sin(angle)
    k = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.asarray(np.eye(3) + s * k + (1 - c) * (k @ k), dtype=np.float64)


def transform(rotation: F64, translation: F64) -> F64:
    out = np.eye(4)
    out[:3, :3] = rotation
    out[:3, 3] = translation
    return out


@dataclass(frozen=True)
class Visual:
    mesh: str                 # path relative to the URDF's folder
    origin: F64               # 4x4, in the link's frame
    rgba: tuple[float, float, float, float] = (0.7, 0.7, 0.72, 1.0)


@dataclass(frozen=True)
class Joint:
    name: str
    kind: str                 # revolute, continuous, prismatic, fixed
    parent: str
    child: str
    origin: F64               # 4x4
    axis: F64                 # unit 3-vector
    lower: float = -np.inf
    upper: float = np.inf
    velocity: float = np.inf  # rad/s

    @property
    def actuated(self) -> bool:
        return self.kind in ("revolute", "continuous", "prismatic")


@dataclass
class Robot:
    name: str
    root: str
    joints: list[Joint]
    visuals: dict[str, list[Visual]]
    #: Actuated joints in document order — for Unitree's files, the SDK's motor order.
    actuated: list[Joint] = field(default_factory=list)
    _children: dict[str, list[Joint]] = field(default_factory=dict)
    #: For each link, the actuated-joint indices on its path from the root.
    ancestors: dict[str, tuple[int, ...]] = field(default_factory=dict)
    #: The joints in the order forward kinematics visits them, each with what
    #: does not depend on ``q`` worked out once: see ``_Step``.
    _steps: list[_Step] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.actuated = [j for j in self.joints if j.actuated]
        self._children = {}
        for joint in self.joints:
            self._children.setdefault(joint.parent, []).append(joint)
        index = {j.name: i for i, j in enumerate(self.actuated)}
        self.ancestors = {self.root: ()}
        self._steps = []
        stack = [self.root]
        while stack:
            parent = stack.pop()
            for joint in self._children.get(parent, ()):
                own = (index[joint.name],) if joint.name in index else ()
                self.ancestors[joint.child] = self.ancestors[parent] + own
                self._steps.append(_Step.of(joint, index.get(joint.name, -1)))
                stack.append(joint.child)

    @property
    def joint_names(self) -> list[str]:
        return [j.name for j in self.actuated]

    @property
    def lower(self) -> F64:
        return np.array([j.lower for j in self.actuated])

    @property
    def upper(self) -> F64:
        return np.array([j.upper for j in self.actuated])

    def index(self, name: str) -> int:
        return self.joint_names.index(name)

    def link_names(self) -> list[str]:
        names = [self.root]
        names.extend(j.child for j in self.joints)
        return names

    def forward(self, q: F64, base: F64 | None = None) -> dict[str, F64]:
        """World transform of every link for joint angles ``q`` (actuated order)."""
        return self.forward_with_axes(q, base)[0]

    def forward_with_axes(self, q: F64, base: F64 | None = None) -> tuple[dict[str, F64], F64, F64]:
        """Link poses, plus each actuated joint's world axis and position, ``(J, 3)`` each.

        The axes and positions are what an exact Jacobian needs: a point ``p``
        moved by revolute joint ``j`` moves at ``axis_j x (p - position_j)``.
        """
        # The same arithmetic as building each joint's rotation with
        # ``axis_angle`` and ``transform``, in the same order — so the same
        # bits — with what does not depend on ``q`` precomputed (``_Step``).
        # The retargeter calls this ~10,000 times per 300-frame clip; the
        # per-call allocations were 8 of its 43 profiled seconds.
        if len(q) != len(self.actuated):
            raise ValueError(f"expected {len(self.actuated)} joint values, got {len(q)}")
        axes = np.zeros((len(self.actuated), 3))
        origins = np.zeros((len(self.actuated), 3))
        poses = {self.root: np.eye(4) if base is None else np.asarray(base, dtype=np.float64)}
        for step in self._steps:
            parent = poses[step.parent]
            frame = parent @ step.origin
            if step.index >= 0:
                axes[step.index] = frame[:3, :3] @ step.unit
                origins[step.index] = frame[:3, 3]
            local = step.origin
            if step.kind in ("revolute", "continuous"):
                angle = float(q[step.index])
                c, s = np.cos(angle), np.sin(angle)
                motion = _EYE4.copy()
                motion[:3, :3] = _EYE3 + s * step.k + (1 - c) * step.kk
                local = local @ motion
            elif step.kind == "prismatic":
                motion = _EYE4.copy()
                motion[:3, 3] = step.axis * float(q[step.index])
                local = local @ motion
            poses[step.child] = parent @ local
        return poses, axes, origins

    def forward_batch(self, q: F64, base: F64 | None = None) -> tuple[dict[str, F64], F64, F64]:
        """``forward_with_axes`` for many configurations at once: ``q`` is ``(T, J)``, ``base`` ``(T, 4, 4)``.

        Returns poses ``(T, 4, 4)`` per link and axes and positions ``(T, J, 3)``.
        Every product is a stacked ``matmul``, which numpy computes slice by
        slice exactly as the 2-D one, so frame ``t`` here is bit-for-bit
        ``forward_with_axes(q[t], base[t])`` (see the tests); ``einsum`` would
        not be. On the 1529-frame BeyondMimic export, one call replaced 1.5 s
        of per-frame calls.
        """
        q = np.asarray(q, dtype=np.float64)
        if q.ndim != 2 or q.shape[1] != len(self.actuated):
            raise ValueError(f"expected (frames, {len(self.actuated)}) joint values, got {q.shape}")
        count = len(q)
        axes = np.zeros((count, len(self.actuated), 3))
        origins = np.zeros((count, len(self.actuated), 3))
        root = np.broadcast_to(_EYE4, (count, 4, 4)) if base is None else np.asarray(base, dtype=np.float64)
        poses = {self.root: np.ascontiguousarray(root)}
        for step in self._steps:
            parent = poses[step.parent]
            frame = parent @ step.origin
            if step.index >= 0:
                axes[:, step.index] = frame[:, :3, :3] @ step.unit
                origins[:, step.index] = frame[:, :3, 3]
            local = step.origin
            if step.kind in ("revolute", "continuous"):
                angle = q[:, step.index]
                c, s = np.cos(angle)[:, None, None], np.sin(angle)[:, None, None]
                motion = np.tile(_EYE4, (count, 1, 1))
                motion[:, :3, :3] = _EYE3 + s * step.k + (1 - c) * step.kk
                local = step.origin @ motion
            elif step.kind == "prismatic":
                motion = np.tile(_EYE4, (count, 1, 1))
                motion[:, :3, 3] = step.axis * q[:, step.index, None]
                local = step.origin @ motion
            poses[step.child] = parent @ local
        return poses, axes, origins


_EYE3 = np.eye(3)
_EYE4 = np.eye(4)


@dataclass(frozen=True)
class _Step:
    """One joint as forward kinematics needs it: what ``axis_angle`` derives from the axis, once."""

    parent: str
    child: str
    kind: str
    index: int                # actuated index, -1 for a fixed joint
    origin: F64
    axis: F64
    unit: F64                 # the axis normalised
    k: F64                    # its cross-product matrix
    kk: F64                   # k @ k

    @classmethod
    def of(cls, joint: Joint, index: int) -> _Step:
        norm = np.linalg.norm(joint.axis)
        # A fixed joint's axis is never used, and may be all zeros.
        unit = joint.axis / norm if norm > 0.0 else np.zeros(3)
        x, y, z = unit
        k = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
        return cls(joint.parent, joint.child, joint.kind, index, joint.origin, joint.axis, unit, k, k @ k)


def _origin(element: ET.Element | None) -> F64:
    if element is None:
        return np.eye(4)
    xyz = np.array([float(v) for v in element.get("xyz", "0 0 0").split()])
    rpy = [float(v) for v in element.get("rpy", "0 0 0").split()]
    return transform(rpy_matrix(*rpy), xyz)


def load_urdf(path: Path) -> Robot:
    tree = ET.parse(path)
    root_el = tree.getroot()
    materials: dict[str, tuple[float, float, float, float]] = {}
    for material in root_el.findall("material"):
        colour = material.find("color")
        if colour is not None and material.get("name"):
            values = [float(v) for v in colour.get("rgba", "0.7 0.7 0.7 1").split()]
            materials[str(material.get("name"))] = (values[0], values[1], values[2], values[3])

    visuals: dict[str, list[Visual]] = {}
    for link in root_el.findall("link"):
        name = str(link.get("name"))
        for visual in link.findall("visual"):
            mesh = visual.find("geometry/mesh")
            if mesh is None or not mesh.get("filename"):
                continue
            rgba = (0.7, 0.7, 0.72, 1.0)
            own = visual.find("material")
            if own is not None:
                colour = own.find("color")
                if colour is not None:
                    v = [float(x) for x in colour.get("rgba", "0.7 0.7 0.7 1").split()]
                    rgba = (v[0], v[1], v[2], v[3])
                elif own.get("name") in materials:
                    rgba = materials[str(own.get("name"))]
            filename = str(mesh.get("filename")).removeprefix("package://")
            visuals.setdefault(name, []).append(Visual(filename, _origin(visual.find("origin")), rgba))

    joints: list[Joint] = []
    for el in root_el.findall("joint"):
        limit = el.find("limit")
        axis = el.find("axis")
        joints.append(
            Joint(
                name=str(el.get("name")),
                kind=str(el.get("type")),
                parent=str(el.find("parent").get("link")),  # type: ignore[union-attr]
                child=str(el.find("child").get("link")),  # type: ignore[union-attr]
                origin=_origin(el.find("origin")),
                axis=np.array([float(v) for v in (axis.get("xyz", "1 0 0") if axis is not None else "1 0 0").split()]),
                lower=float(limit.get("lower", "-inf")) if limit is not None else -np.inf,
                upper=float(limit.get("upper", "inf")) if limit is not None else np.inf,
                velocity=float(limit.get("velocity", "inf")) if limit is not None else np.inf,
            )
        )
    children = {j.child for j in joints}
    roots = [str(link.get("name")) for link in root_el.findall("link") if link.get("name") not in children]
    if len(roots) != 1:
        raise ValueError(f"{path.name} has {len(roots)} root links ({roots}); expected exactly one")
    return Robot(name=str(root_el.get("name")), root=roots[0], joints=joints, visuals=visuals)
