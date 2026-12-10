"""A stand-in for the SMPL-X model, written to a temporary folder by the tests that need one.

No SMPL-X model is used or shipped (MPI's licence forbids redistribution).
This one has SMPL-X's 55-joint tree, a coarse T-pose made up for these tests,
each joint its own vertex, and the foot vertices the importer reads placed at
plausible toes and heels.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from alchemypose.core import body_model as bm

#: SMPL-X's joint tree (each joint's parent): the topology, which is not the model.
PARENTS = [-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19, 15, 15, 15,
           20, 25, 26, 20, 28, 29, 20, 31, 32, 20, 34, 35, 20, 37, 38,
           21, 40, 41, 21, 43, 44, 21, 46, 47, 21, 49, 50, 21, 52, 53]
VERTICES = 10475


def rest_joints() -> np.ndarray:
    """A made-up T-pose in SMPL-X's rest axes (y up, facing +z, x to the body's left), metres."""
    j = np.zeros((55, 3))
    j[0] = (0.0, 0.0, 0.0)
    for side, x in ((1, 0.09), (2, -0.09)):                   # hips, knees, ankles, feet
        j[side] = (x, -0.08, 0.0)
        j[side + 3] = (x, -0.48, 0.0)
        j[side + 6] = (x, -0.88, -0.03)
        j[side + 9] = (x, -0.93, 0.10)
    j[3], j[6], j[9], j[12], j[15] = (0, 0.1, 0), (0, 0.22, 0), (0, 0.34, 0), (0, 0.48, 0), (0, 0.62, 0)
    j[22], j[23], j[24] = (0, 0.62, 0.08), (0.03, 0.66, 0.08), (-0.03, 0.66, 0.08)
    for collar, shoulder, x in ((13, 16, 1.0), (14, 17, -1.0)):   # arms straight out to the sides
        j[collar] = (0.07 * x, 0.42, 0.0)
        j[shoulder] = (0.17 * x, 0.42, 0.0)
        j[shoulder + 2] = (0.43 * x, 0.42, 0.0)
        j[shoulder + 4] = (0.67 * x, 0.42, 0.0)
    for start, wrist, x in ((25, 20, 1.0), (40, 21, -1.0)):
        for f in range(5):
            for k in range(3):
                j[start + 3 * f + k] = (j[wrist][0] + x * (0.08 + 0.03 * k), 0.42, 0.03 * (f - 2))
    return j


def write_model(path: Path) -> Path:
    joints = rest_joints()
    vertices = np.zeros((VERTICES, 3))
    vertices[:55] = joints
    weights = np.zeros((VERTICES, 55))
    weights[np.arange(55), np.arange(55)] = 1.0
    weights[55:, 0] = 1.0
    for name, vertex in bm.FOOT_VERTICES.items():
        ankle = joints[7] if name.startswith("left") else joints[8]
        offset = {"big_toe": (0.02, -0.07, 0.15), "small_toe": (0.06, -0.07, 0.12), "heel": (0.0, -0.07, -0.07)}
        part = name.split("_", 1)[1]
        side = 1.0 if name.startswith("left") else -1.0
        vertices[vertex] = ankle + np.array(offset[part]) * (side, 1.0, 1.0)
        weights[vertex] = 0.0
        weights[vertex, 7 if name.startswith("left") else 8] = 1.0
    regressor = np.zeros((55, VERTICES))
    regressor[np.arange(55), np.arange(55)] = 1.0
    np.savez(
        path, v_template=vertices, shapedirs=np.zeros((VERTICES, 3, 10)), J_regressor=regressor,
        kintree_table=np.stack([np.array(PARENTS) % (2**32), np.arange(55)]).astype(np.int64),
        weights=weights, f=np.zeros((1, 3), dtype=np.int64),
    )
    return path


def write_motion(path: Path, frames: int = 30, fps: float = 30.0, **override: np.ndarray) -> Path:
    arrays = {
        "root_orient": np.tile([np.pi / 2, 0.0, 0.0], (frames, 1)),     # stood up: rest y-up to z-up
        "pose_body": np.zeros((frames, 63)),
        "betas": np.zeros(10),
        "trans": np.tile([2.0, 1.0, 0.95], (frames, 1)),
        "mocap_frame_rate": np.array(fps),
    }
    arrays.update(override)
    np.savez(path, **arrays)
    return path
