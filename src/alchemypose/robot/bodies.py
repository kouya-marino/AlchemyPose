"""Every body of the G1, posed and moving, as BeyondMimic's trainer reads it — with numpy alone.

BeyondMimic trains a tracking policy from a ``.npz`` of per-body world poses and
velocities. Its own converter (``scripts/csv_to_npz.py``) gets them by playing a
CSV through Isaac Sim. This module computes the same arrays directly: forward
kinematics for the poses, and for the velocities the rule PhysX itself uses to
propagate a joint-space state through the kinematic tree. Measured against
BeyondMimic's output (Isaac Lab 2.3.2 / Isaac Sim 5.1) on a 918-frame clip:
7.5e-6 m/s and 2.6e-5 rad/s at worst, float32 rounding.

**The training asset decides the file.** Bodies are indexed by position, and a
body's linear velocity is that of its *centre of mass*, which depends on the
masses in the URDF the policy is trained on — for a G1 with Inspire hands, each
wrist-yaw body's centre of mass sits 114 mm out along the hand. So the URDF is
always given (``load_training_asset``), never assumed; the pinned unitree_ros
model has no hands and would make every hand velocity silently wrong.

**What is not BeyondMimic's, on purpose.** Its converter resamples in float32
on the GPU, where Isaac Lab's ``quat_slerp`` returns the first quaternion
unchanged whenever two keyframes are closer than float32 rounding (about 0.1°),
so the root heading moves in small steps. Here the resampling is float64 and a
true slerp; the difference is far below anything a tracking reward can feel.
"""

from __future__ import annotations

import hashlib
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from alchemypose.errors import TrainingAssetError
from alchemypose.robot.urdf import Robot, load_urdf, rpy_matrix, transform

F64 = NDArray[np.float64]

#: BeyondMimic's training rate, frames per second.
BM_FPS = 50

#: The order Isaac Lab gives the G1's joints (breadth-first over the tree), which
#: BeyondMimic's arrays use by position. Read off Isaac Lab 2.3.2 / Isaac Sim 5.1
#: with BeyondMimic's ``G1_CYLINDER_CFG`` on ``main_inspire.urdf``. Not the
#: URDF / Unitree CSV order used everywhere else in this package.
ISAAC_JOINT_NAMES: tuple[str, ...] = (
    "left_hip_pitch_joint", "right_hip_pitch_joint", "waist_yaw_joint",
    "left_hip_roll_joint", "right_hip_roll_joint", "waist_roll_joint",
    "left_hip_yaw_joint", "right_hip_yaw_joint", "waist_pitch_joint",
    "left_knee_joint", "right_knee_joint", "left_shoulder_pitch_joint", "right_shoulder_pitch_joint",
    "left_ankle_pitch_joint", "right_ankle_pitch_joint", "left_shoulder_roll_joint", "right_shoulder_roll_joint",
    "left_ankle_roll_joint", "right_ankle_roll_joint", "left_shoulder_yaw_joint", "right_shoulder_yaw_joint",
    "left_elbow_joint", "right_elbow_joint", "left_wrist_roll_joint", "right_wrist_roll_joint",
    "left_wrist_pitch_joint", "right_wrist_pitch_joint", "left_wrist_yaw_joint", "right_wrist_yaw_joint",
)
#: The bodies, same source. Links joined by fixed joints (the Inspire hands, the
#: head, the logo) are merged into their parent and are not bodies.
ISAAC_BODY_NAMES: tuple[str, ...] = (
    "pelvis", "left_hip_pitch_link", "right_hip_pitch_link", "waist_yaw_link",
    "left_hip_roll_link", "right_hip_roll_link", "waist_roll_link",
    "left_hip_yaw_link", "right_hip_yaw_link", "torso_link",
    "left_knee_link", "right_knee_link", "left_shoulder_pitch_link", "right_shoulder_pitch_link",
    "left_ankle_pitch_link", "right_ankle_pitch_link", "left_shoulder_roll_link", "right_shoulder_roll_link",
    "left_ankle_roll_link", "right_ankle_roll_link", "left_shoulder_yaw_link", "right_shoulder_yaw_link",
    "left_elbow_link", "right_elbow_link", "left_wrist_roll_link", "right_wrist_roll_link",
    "left_wrist_pitch_link", "right_wrist_pitch_link", "left_wrist_yaw_link", "right_wrist_yaw_link",
)


@dataclass(frozen=True)
class TrainingAsset:
    """The robot a policy is trained on: its kinematics, and each body's centre of mass."""

    robot: Robot
    #: Body name -> centre of mass in the body's link frame, fixed-joint children merged.
    com: dict[str, F64]
    name: str
    sha256: str


def _origin(element: ET.Element | None) -> F64:
    if element is None:
        return np.eye(4)
    xyz = np.array([float(v) for v in element.get("xyz", "0 0 0").split()])
    roll, pitch, yaw = (float(v) for v in element.get("rpy", "0 0 0").split())
    return transform(rpy_matrix(roll, pitch, yaw), xyz)


def merged_centres_of_mass(urdf: Path, bodies: tuple[str, ...] = ISAAC_BODY_NAMES) -> dict[str, F64]:
    """Each body's centre of mass in its own link frame, with every link fixed to it counted in.

    The mass-weighted mean of the ``<inertial>`` origins of the link and of the
    links attached to it by fixed joints (and theirs), as a simulator merges
    them into one rigid body.
    """
    root = ET.parse(urdf).getroot()
    links = {link.get("name"): link for link in root.findall("link")}
    fixed: dict[str, list[tuple[str, F64]]] = {}
    for joint in root.findall("joint"):
        if joint.get("type") == "fixed":
            parent, child = joint.find("parent"), joint.find("child")
            if parent is not None and child is not None:
                attached = (str(child.get("link")), _origin(joint.find("origin")))
                fixed.setdefault(str(parent.get("link")), []).append(attached)

    def masses(link: str, pose: F64) -> list[tuple[float, F64]]:
        out = []
        inertial = links[link].find("inertial")
        if inertial is not None:
            mass = inertial.find("mass")
            if mass is not None:
                out.append((float(mass.get("value", "0")), (pose @ _origin(inertial.find("origin")))[:3, 3]))
        for child, offset in fixed.get(link, []):
            out += masses(child, pose @ offset)
        return out

    com = {}
    for body in bodies:
        parts = masses(body, np.eye(4))
        total = sum(m for m, _ in parts)
        if total <= 0.0:
            raise TrainingAssetError(f"{urdf.name}: body {body} has no mass, so it has no centre of mass")
        com[body] = sum((m * c for m, c in parts), np.zeros(3)) / total
    return com


def load_training_asset(urdf: Path) -> TrainingAsset:
    """The training URDF, checked: every Isaac joint actuated and every Isaac body present."""
    urdf = Path(urdf)
    if not urdf.is_file():
        raise TrainingAssetError(f"training URDF {urdf} not found")
    try:
        robot = load_urdf(urdf)
    except (ET.ParseError, KeyError, ValueError) as exc:
        raise TrainingAssetError(f"could not read the training URDF {urdf.name}: {exc}") from exc
    missing_joints = [n for n in ISAAC_JOINT_NAMES if n not in robot.joint_names]
    links = set(robot.ancestors)
    missing_links = [n for n in ISAAC_BODY_NAMES if n not in links]
    if missing_joints or missing_links:
        what = []
        if missing_joints:
            what.append(f"joints {', '.join(missing_joints)}")
        if missing_links:
            what.append(f"links {', '.join(missing_links)}")
        raise TrainingAssetError(
            f"{urdf.name} is not the G1 BeyondMimic trains: it has no {' and no '.join(what)}"
        )
    digest = hashlib.sha256(urdf.read_bytes()).hexdigest()
    return TrainingAsset(robot, merged_centres_of_mass(urdf), urdf.name, digest)


# ------------------------------------------------------------------ rotations


def quat_to_matrix(q: F64) -> F64:
    """``(..., 4)`` w x y z -> ``(..., 3, 3)``."""
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    w, x, y, z = np.moveaxis(q, -1, 0)
    return np.stack([
        np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
        np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
        np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1),
    ], -2)


def matrix_to_quat(rotation: F64) -> F64:
    """``(..., 3, 3)`` -> ``(..., 4)`` w x y z, by Shepperd's method.

    Branching on the largest of w, x, y, z keeps every component as precise as
    the matrix: the common ``sqrt`` + ``copysign`` formula loses it near zero
    components (4e-4 against 2e-6 on BeyondMimic's file). The sign is whatever
    the branch gives, not normalised — Isaac's own output has w < 0 on 0.3% of
    its samples.
    """
    m = np.asarray(rotation, dtype=np.float64)
    shape = m.shape[:-2]
    m = m.reshape(-1, 3, 3)
    trace = m[:, 0, 0] + m[:, 1, 1] + m[:, 2, 2]
    candidates = np.stack([trace, m[:, 0, 0], m[:, 1, 1], m[:, 2, 2]], axis=1)
    pick = np.argmax(candidates, axis=1)
    out = np.zeros((len(m), 4))
    for k in range(4):
        sel = pick == k
        if not sel.any():
            continue
        r = m[sel]
        if k == 0:
            s = 2.0 * np.sqrt(1.0 + trace[sel])
            out[sel] = np.stack([0.25 * s, (r[:, 2, 1] - r[:, 1, 2]) / s, (r[:, 0, 2] - r[:, 2, 0]) / s,
                                 (r[:, 1, 0] - r[:, 0, 1]) / s], axis=1)
        elif k == 1:
            s = 2.0 * np.sqrt(1.0 + r[:, 0, 0] - r[:, 1, 1] - r[:, 2, 2])
            out[sel] = np.stack([(r[:, 2, 1] - r[:, 1, 2]) / s, 0.25 * s, (r[:, 0, 1] + r[:, 1, 0]) / s,
                                 (r[:, 0, 2] + r[:, 2, 0]) / s], axis=1)
        elif k == 2:
            s = 2.0 * np.sqrt(1.0 + r[:, 1, 1] - r[:, 0, 0] - r[:, 2, 2])
            out[sel] = np.stack([(r[:, 0, 2] - r[:, 2, 0]) / s, (r[:, 0, 1] + r[:, 1, 0]) / s, 0.25 * s,
                                 (r[:, 1, 2] + r[:, 2, 1]) / s], axis=1)
        else:
            s = 2.0 * np.sqrt(1.0 + r[:, 2, 2] - r[:, 0, 0] - r[:, 1, 1])
            out[sel] = np.stack([(r[:, 1, 0] - r[:, 0, 1]) / s, (r[:, 0, 2] + r[:, 2, 0]) / s,
                                 (r[:, 1, 2] + r[:, 2, 1]) / s, 0.25 * s], axis=1)
    return out.reshape(*shape, 4)


def slerp(q0: F64, q1: F64, blend: F64) -> F64:
    """``(T, 4)`` true spherical interpolation, the shorter way round, renormalised."""
    q0, q1 = np.asarray(q0, np.float64), np.asarray(q1, np.float64).copy()
    dot = np.sum(q0 * q1, axis=-1)
    q1[dot < 0] *= -1.0
    dot = np.clip(np.abs(dot), -1.0, 1.0)
    angle = np.arccos(dot)
    sin = np.sin(angle)
    near = sin < 1e-12
    safe = np.where(near, 1.0, sin)
    a = np.where(near, 1.0 - blend, np.sin((1.0 - blend) * angle) / safe)
    b = np.where(near, blend, np.sin(blend * angle) / safe)
    out = a[:, None] * q0 + b[:, None] * q1
    return np.asarray(out / np.linalg.norm(out, axis=-1, keepdims=True), dtype=np.float64)


def rotation_log(rotation: F64) -> F64:
    """``(..., 3, 3)`` -> ``(..., 3)`` axis times angle, precise near zero (through the quaternion)."""
    q = matrix_to_quat(rotation)
    q = np.where(q[..., :1] < 0, -q, q)
    vector = q[..., 1:]
    norm = np.linalg.norm(vector, axis=-1, keepdims=True)
    angle = 2.0 * np.arctan2(norm, q[..., :1])
    scale = np.where(norm > 1e-12, angle / np.where(norm > 1e-12, norm, 1.0), 2.0)
    return np.asarray(vector * scale, dtype=np.float64)


def angular_rates(rotations: F64, dt: float) -> F64:
    """``(T, 3)`` world angular velocity from orientations, as BeyondMimic sets the root's.

    The central SO(3) difference ``log(R[t+1] R[t-1]^T) / (2 dt)``, with the
    first and last samples copied from their neighbours.
    """
    count = len(rotations)
    out = np.zeros((count, 3))
    if count < 3:
        return out
    relative = rotations[2:] @ np.swapaxes(rotations[:-2], -1, -2)
    out[1:-1] = rotation_log(relative) / (2.0 * dt)
    out[0], out[-1] = out[1], out[-2]
    return out


# ------------------------------------------------------------------ the arrays


def resample_rule(count: int, fps_in: float, fps_out: int = BM_FPS) -> tuple[NDArray[np.int64], NDArray[np.int64], F64]:
    """``(i0, i1, blend)`` for resampling ``count`` frames at ``fps_in`` to ``fps_out``, as ``csv_to_npz.py`` does.

    ``duration = (count - 1) / fps_in``; output times ``np.arange(0, duration,
    1 / fps_out)`` — the end time itself excluded.
    """
    if count < 2:
        raise ValueError("at least two frames are needed to resample a motion")
    duration = (count - 1) / fps_in
    t = np.arange(0.0, duration, 1.0 / fps_out)
    phase = t / duration
    i0 = np.floor(phase * (count - 1)).astype(np.int64)
    i1 = np.minimum(i0 + 1, count - 1)
    blend = phase * (count - 1) - i0
    return i0, i1, blend


def body_states(
    asset: TrainingAsset, root_pos: F64, root_quat: F64, joint_pos: F64, joint_names: list[str], fps: float
) -> dict[str, F64]:
    """Joint velocities and every body's world pose and velocity, float64, Isaac orders.

    ``root_pos`` (T, 3) and ``root_quat`` (T, 4, w x y z) are the pelvis;
    ``joint_pos`` (T, J) is in ``joint_names`` order, sampled at ``fps``.

    * joint velocity: ``np.gradient`` of the joint angles;
    * root: linear velocity ``np.gradient`` of its position, angular velocity
      the central SO(3) difference (``angular_rates``) — as BeyondMimic sets it;
    * body pose: forward kinematics, link frames (not centres of mass);
    * body velocity, as PhysX propagates it: with ``a_j``, ``o_j`` each
      actuated joint's world axis and position and ``x_b`` the body's world
      centre of mass, ``w_b = w_root + sum_j qdot_j a_j`` and ``v_b = v_root +
      w_root x (x_b - x_pelvis) + sum_j qdot_j a_j x (x_b - o_j)`` over the
      joints on the body's path — the root's linear velocity applied at the
      pelvis's centre of mass, as BeyondMimic's ``write_root_state_to_sim``
      does.
    """
    robot = asset.robot
    dt = 1.0 / fps
    count = len(joint_pos)
    column = {name: k for k, name in enumerate(joint_names)}
    missing = [n for n in ISAAC_JOINT_NAMES if n not in column]
    if missing:
        raise TrainingAssetError(f"the motion has no {', '.join(missing)}")
    isaac = np.asarray(joint_pos, np.float64)[:, [column[n] for n in ISAAC_JOINT_NAMES]]
    q = np.zeros((count, len(robot.actuated)))                 # the training robot's own order
    for j, name in enumerate(robot.joint_names):
        if name in column:
            q[:, j] = joint_pos[:, column[name]]
    qdot = np.asarray(np.gradient(q, dt, axis=0)) if count > 1 else np.zeros_like(q)
    root_pos = np.asarray(root_pos, np.float64)
    root_rot = quat_to_matrix(np.asarray(root_quat, np.float64))
    v_root = np.asarray(np.gradient(root_pos, dt, axis=0)) if count > 1 else np.zeros_like(root_pos)
    w_root = angular_rates(root_rot, dt)

    bodies = len(ISAAC_BODY_NAMES)
    lin = np.zeros((count, bodies, 3))
    ang = np.zeros((count, bodies, 3))
    paths = [np.array(robot.ancestors[b], dtype=np.int64) for b in ISAAC_BODY_NAMES]
    com = np.array([asset.com[b] for b in ISAAC_BODY_NAMES])
    # Every frame at once (``Robot.forward_batch``): one frame at a time took
    # 2.5 s for the 1529-frame golden clip.
    base = np.tile(np.eye(4), (count, 1, 1))
    base[:, :3, :3], base[:, :3, 3] = root_rot, root_pos
    poses, axes, origins = robot.forward_batch(q, base)
    frames = np.stack([poses[b] for b in ISAAC_BODY_NAMES], axis=1)            # (T, bodies, 4, 4)
    pos, rot = frames[:, :, :3, 3], frames[:, :, :3, :3]
    centres = np.einsum("tbij,bj->tbi", rot, com) + pos
    spin = axes * qdot[:, :, None]                              # each joint's contribution to angular velocity
    for b, path in enumerate(paths):
        ang[:, b] = w_root + spin[:, path].sum(axis=1)
        lin[:, b] = (v_root + np.cross(w_root, centres[:, b] - centres[:, 0])
                     + np.cross(spin[:, path], centres[:, b, None] - origins[:, path]).sum(axis=1))
    return {
        "joint_pos": isaac,
        "joint_vel": np.asarray(np.gradient(isaac, dt, axis=0)) if count > 1 else np.zeros_like(isaac),
        "body_pos_w": pos,
        "body_quat_w": matrix_to_quat(rot),
        "body_lin_vel_w": lin,
        "body_ang_vel_w": ang,
    }
