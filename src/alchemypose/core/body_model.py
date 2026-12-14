"""SMPL-X motion in, COCO-WholeBody keypoints out: the body from a video model that fits one.

Video models that fit a parametric body to a person — PromptHMR, GVHMR and
others — write SMPL-X *parameters* per frame: a body shape (``betas``) and joint
rotations. Their skeleton keeps its bone lengths, and they solve over time, so
they read a limb's depth far more steadily than one-frame lifting does. On an
Awa Odori clip, RTMW3D's lifted shins ran from 19 to 42 cm across the clip; the
SMPL-X fit's stayed at 40.

The SMPL-X *model* — the template mesh, shape space and joint regressor those
parameters are applied to — is licensed by the Max Planck Institute for
non-commercial research, needs registration, and may not be redistributed. So
it is not in this package, and nothing here imports the ``smplx`` package
(same licence). The user downloads ``SMPLX_NEUTRAL.npz`` themselves and passes
its path; this module reads its plain arrays with ``allow_pickle=False`` (the
model's ``.pkl`` twin is refused: unpickling runs code) and does the forward
kinematics itself, in numpy, which is all a joint position needs.

What it computes, per frame: the 55 joints (pelvis to fingertips' bases), and
six vertices for the feet — the big toe, small toe and heel of each foot, which
SMPL-X has no joints for. They are mapped onto COCO-WholeBody, the layout the
rest of the package uses, with a score of 1 where SMPL-X has the point and 0
where it does not (face, fingertips).

The vertices are skinned without the pose-corrective blend shapes: for a toe
or heel that changes its position by millimetres.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from alchemypose.core.schema import PersonPose, PoseFrame, Space
from alchemypose.core.topology import KEYPOINT_NAMES
from alchemypose.errors import BodyModelError

F64 = NDArray[np.float64]

#: The joints of SMPL-X, and the ones used here.
JOINTS = 55
BODY_JOINTS = 21                      # after the pelvis; ``pose_body`` holds their rotations
PELVIS, L_HIP, R_HIP, L_KNEE, R_KNEE, L_ANKLE, R_ANKLE = 0, 1, 2, 4, 5, 7, 8
L_SHOULDER, R_SHOULDER, L_ELBOW, R_ELBOW, L_WRIST, R_WRIST = 16, 17, 18, 19, 20, 21
#: Finger joints, three per finger from the knuckle out: SMPL-X's order is
#: index, middle, pinky, ring, thumb, each hand from 25 (left) and 40 (right).
_FINGER_START = {"left": 25, "right": 40}
_FINGER_ORDER = ("index", "middle", "pinky", "ring", "thumb")

#: Mesh vertices standing for the points of the foot SMPL-X has no joint for.
#: Read off the template: each big toe 14 cm in front of its ankle, the small
#: toe outside it, the heel 12 cm behind.
FOOT_VERTICES: dict[str, int] = {
    "left_big_toe": 5770, "left_small_toe": 5780, "left_heel": 8846,
    "right_big_toe": 8463, "right_small_toe": 8474, "right_heel": 8635,
}

#: Mesh vertices for the head's points and the fingertips, drawn only (``display_points``):
#: SMPL-X's own vertex numbering, read off the template — the nose 11 cm in front of the
#: head's axis, the eyes 3.4 cm either side of it, the ears 7 cm, each fingertip at the end
#: of its finger.
HEAD_VERTICES: dict[str, int] = {
    "nose": 9120, "left_eye": 9448, "right_eye": 9929, "left_ear": 6, "right_ear": 616,
}
FINGERTIP_VERTICES: dict[str, int] = {
    "left_thumb_4": 5361, "left_index_4": 4933, "left_middle_4": 5058, "left_ring_4": 5169, "left_pinky_4": 5286,
    "right_thumb_4": 8079, "right_index_4": 7669, "right_middle_4": 7794, "right_ring_4": 7905, "right_pinky_4": 8022,
}

#: The model arrays read, and the shape each must have (``None``: any size).
_MODEL_ARRAYS: dict[str, tuple[int | None, ...]] = {
    "v_template": (None, 3),
    "shapedirs": (None, 3, None),
    "J_regressor": (JOINTS, None),
    "kintree_table": (2, JOINTS),
    "weights": (None, JOINTS),
    "f": (None, 3),
}


#: Where ``find_model`` looks for the user's SMPL-X model, after ``ALCHEMYPOSE_SMPLX_MODEL``.
MODEL_PLACES: tuple[str, ...] = (
    "body_models/smplx/SMPLX_NEUTRAL.npz",          # in the folder you work in (this repository ignores it)
    "~/body_models/smplx/SMPLX_NEUTRAL.npz",
    "~/body_models/SMPLX_NEUTRAL.npz",
)


def find_model() -> Path | None:
    """The user's own SMPL-X model: ``ALCHEMYPOSE_SMPLX_MODEL``, the one chosen before, then ``MODEL_PLACES``.

    Only ever a file the user downloaded: nothing is fetched.
    """
    from alchemypose import settings

    chosen = settings.remembered(settings.SMPLX_MODEL)       # the environment variable, or the one chosen before
    if chosen is not None:
        return chosen
    for place in MODEL_PLACES:
        path = Path(place).expanduser()
        if path.is_dir():
            path = path / "SMPLX_NEUTRAL.npz"
        if path.is_file():
            return path
    return None


def _wholebody_index() -> dict[str, int]:
    return {name: i for i, name in enumerate(KEYPOINT_NAMES)}


def _joint_map() -> list[tuple[int, int]]:
    """``(COCO-WholeBody index, SMPL-X joint)`` for every point SMPL-X has a joint at."""
    at = _wholebody_index()
    pairs = [
        (at["left_shoulder"], L_SHOULDER), (at["right_shoulder"], R_SHOULDER),
        (at["left_elbow"], L_ELBOW), (at["right_elbow"], R_ELBOW),
        (at["left_wrist"], L_WRIST), (at["right_wrist"], R_WRIST),
        (at["left_hip"], L_HIP), (at["right_hip"], R_HIP),
        (at["left_knee"], L_KNEE), (at["right_knee"], R_KNEE),
        (at["left_ankle"], L_ANKLE), (at["right_ankle"], R_ANKLE),
        (at["left_hand_root"], L_WRIST), (at["right_hand_root"], R_WRIST),
    ]
    for side in ("left", "right"):
        for f, finger in enumerate(_FINGER_ORDER):
            for k in range(3):                  # knuckle, middle, end joint; the tip (4) has none
                pairs.append((at[f"{side}_{finger}_{k + 1}"], _FINGER_START[side] + 3 * f + k))
    return pairs


JOINT_MAP: tuple[tuple[int, int], ...] = tuple(_joint_map())
VERTEX_MAP: tuple[tuple[int, int], ...] = tuple(
    (_wholebody_index()[name], vertex) for name, vertex in FOOT_VERTICES.items()
)


@dataclass(frozen=True)
class BodyModel:
    """The SMPL-X model arrays this needs: shape space, skeleton and skinning."""

    v_template: F64            # (V, 3)
    shapedirs: F64             # (V, 3, S)
    j_regressor: F64           # (55, V)
    parents: NDArray[np.int64]  # (55,), -1 at the root
    weights: F64               # (V, 55)
    faces: NDArray[np.int64]   # (F, 3)
    source: str = ""
    #: The 68 face landmarks (COCO-WholeBody's face, in iBUG order) as triangles of the
    #: mesh and barycentric weights in them: the jaw line as seen with the head straight,
    #: then the 51 of the brows, nose, eyes and mouth. ``None`` if the file has none.
    face_triangles: NDArray[np.int64] | None = None   # (68, 3) vertex indices
    face_weights: F64 | None = None                    # (68, 3)

    @classmethod
    def load(cls, path: Path) -> BodyModel:
        """``SMPLX_NEUTRAL.npz`` (or a folder holding it). Refuses ``.pkl`` and any malformed file."""
        path = Path(path).expanduser()
        if path.is_dir():
            for candidate in (path / "SMPLX_NEUTRAL.npz", path / "smplx" / "SMPLX_NEUTRAL.npz"):
                if candidate.is_file():
                    path = candidate
                    break
            else:
                raise BodyModelError(f"no SMPLX_NEUTRAL.npz in {path}")
        if path.suffix.lower() == ".pkl":
            raise BodyModelError(f"{path.name}: use the .npz model, not the .pkl (unpickling a file runs code)")
        if not path.is_file():
            raise BodyModelError(f"{path} not found")
        arrays: dict[str, Any] = {}
        try:
            with np.load(path, allow_pickle=False) as data:
                for key, shape in _MODEL_ARRAYS.items():
                    if key not in data.files:
                        raise BodyModelError(f"{path.name} has no {key!r}: not an SMPL-X model")
                    value = data[key]
                    if value.ndim != len(shape) or any(s is not None and s != v for s, v in zip(shape, value.shape)):
                        raise BodyModelError(f"{path.name}: {key} has shape {value.shape}, expected {shape}")
                    arrays[key] = value
        except BodyModelError:
            raise
        except (OSError, ValueError) as exc:
            raise BodyModelError(f"{path.name} is not a readable SMPL-X .npz ({exc})") from exc
        parents = arrays["kintree_table"][0].astype(np.int64)
        parents[0] = -1
        if np.any(parents[1:] >= np.arange(1, JOINTS)) or np.any(parents[1:] < 0):
            raise BodyModelError(f"{path.name}: its skeleton is not a tree in joint order")
        faces = arrays["f"].astype(np.int64)
        return cls(
            v_template=arrays["v_template"].astype(np.float64),
            shapedirs=arrays["shapedirs"].astype(np.float64),
            j_regressor=np.asarray(arrays["J_regressor"], dtype=np.float64),
            parents=parents,
            weights=arrays["weights"].astype(np.float64),
            faces=faces,
            source=path.name,
            **_face_landmarks(path, faces),
        )


def _face_landmarks(path: Path, faces: NDArray[np.int64]) -> dict[str, Any]:
    """The face landmarks' triangles and weights from the model file, or nothing if it has none.

    The jaw line is one of 79 ``dynamic`` contours, one per degree the head is
    turned; the first is the head straight on. A display needs no more.
    """
    try:
        with np.load(path, allow_pickle=False) as data:
            static_faces, static_weights = data["lmk_faces_idx"], data["lmk_bary_coords"]
            jaw_faces, jaw_weights = data["dynamic_lmk_faces_idx"][0], data["dynamic_lmk_bary_coords"][0]
    except (KeyError, IndexError, OSError, ValueError):
        return {}
    triangles = np.concatenate([jaw_faces, static_faces]).astype(np.int64)
    weights = np.concatenate([jaw_weights, static_weights]).astype(np.float64)
    if triangles.shape != (68,) or weights.shape != (68, 3) or triangles.max(initial=0) >= len(faces):
        return {}
    return {"face_triangles": faces[triangles], "face_weights": weights}


@dataclass(frozen=True)
class BodyMotion:
    """SMPL-X parameters per frame, as PromptHMR and GMR's tools write them (``smplx.npz``)."""

    betas: F64                 # (S,)
    root_orient: F64           # (T, 3), axis-angle
    pose_body: F64             # (T, 63), axis-angle per body joint
    trans: F64                 # (T, 3), metres
    fps: float
    #: (T,) whether the fitter saw the person in each frame (``fit-body`` writes it: GVHMR holds
    #: its last box where it lost them); ``None``, every frame, for a file without it.
    tracked: NDArray[np.bool_] | None = None

    @property
    def frames(self) -> int:
        return len(self.root_orient)

    def everywhere(self) -> BodyMotion:
        """This motion with every frame taken as seen (``retarget --whole-clip``)."""
        return replace(self, tracked=None)

    def lost_spans(self) -> list[tuple[int, int]]:
        """The ``(first, last)`` frames of each run the fitter did not see the person in."""
        if self.tracked is None:
            return []
        lost = np.r_[False, ~self.tracked, False].astype(np.int8)
        edges = np.flatnonzero(np.diff(lost))
        return [(int(a), int(b) - 1) for a, b in zip(edges[::2], edges[1::2], strict=True)]

    @classmethod
    def load(cls, path: Path) -> BodyMotion:
        """Read ``root_orient``, ``pose_body``, ``betas``, ``trans`` and ``mocap_frame_rate``, without pickle."""
        path = Path(path)
        if not path.is_file():
            raise BodyModelError(f"{path} not found")
        try:
            with np.load(path, allow_pickle=False) as data:
                missing = [k for k in ("root_orient", "pose_body", "betas", "trans") if k not in data.files]
                if missing:
                    raise BodyModelError(f"{path.name} is not SMPL-X motion: no {', '.join(missing)}")
                root = np.asarray(data["root_orient"], dtype=np.float64)
                body = np.asarray(data["pose_body"], dtype=np.float64)
                betas = np.asarray(data["betas"], dtype=np.float64).reshape(-1)
                trans = np.asarray(data["trans"], dtype=np.float64)
                fps = float(data["mocap_frame_rate"]) if "mocap_frame_rate" in data.files else 0.0
                tracked = np.asarray(data["tracked"], dtype=bool).reshape(-1) if "tracked" in data.files else None
        except BodyModelError:
            raise
        except (OSError, ValueError) as exc:
            raise BodyModelError(f"{path.name} is not a readable .npz ({exc})") from exc
        count = len(root)
        if root.shape != (count, 3) or body.shape != (count, 3 * BODY_JOINTS) or trans.shape != (count, 3):
            raise BodyModelError(
                f"{path.name}: root_orient {root.shape}, pose_body {body.shape}, trans {trans.shape} "
                f"do not describe {count} frames of SMPL-X"
            )
        if count < 2:
            raise BodyModelError(f"{path.name} has {count} frame(s); a motion needs at least 2")
        if not fps > 0.0:
            raise BodyModelError(f"{path.name} has no mocap_frame_rate")
        if tracked is not None and (tracked.shape != (count,) or not tracked.any()):
            tracked = None                          # not one per frame, or never seen: not to be trusted
        return cls(betas=betas, root_orient=root, pose_body=body, trans=trans, fps=fps, tracked=tracked)


def _rotations(axis_angle: F64) -> F64:
    """Rodrigues: ``(..., 3)`` axis-angle to ``(..., 3, 3)`` rotation matrices."""
    angle = np.linalg.norm(axis_angle, axis=-1, keepdims=True)
    axis = axis_angle / np.maximum(angle, 1e-12)
    x, y, z = axis[..., 0], axis[..., 1], axis[..., 2]
    zero = np.zeros_like(x)
    k = np.stack([zero, -z, y, z, zero, -x, -y, x, zero], axis=-1).reshape(*axis.shape[:-1], 3, 3)
    s, c = np.sin(angle)[..., None], np.cos(angle)[..., None]
    return np.asarray(np.eye(3) + s * k + (1.0 - c) * (k @ k))


@dataclass(frozen=True)
class Posed:
    """A motion put on a body: per frame, each joint's world transform, and the shaped rest body."""

    transforms: F64            # (T, 55, 4, 4), joint frames in the world
    rest_vertices: F64         # (V, 3), the shaped body at rest
    rest_joints: F64           # (55, 3)

    @property
    def joints(self) -> F64:
        return np.asarray(self.transforms[:, :, :3, 3])


def pose(model: BodyModel, motion: BodyMotion) -> Posed:
    """Forward kinematics of ``motion`` on ``model``: hands and face at rest (PromptHMR fits the body only)."""
    shapes = min(len(motion.betas), model.shapedirs.shape[2])
    vertices = model.v_template + model.shapedirs[:, :, :shapes] @ motion.betas[:shapes]
    rest = model.j_regressor @ vertices
    count = motion.frames
    axis_angle = np.zeros((count, JOINTS, 3))
    axis_angle[:, 0] = motion.root_orient
    axis_angle[:, 1 : 1 + BODY_JOINTS] = motion.pose_body.reshape(count, BODY_JOINTS, 3)
    local = _rotations(axis_angle)
    transforms = np.zeros((count, JOINTS, 4, 4))
    transforms[..., 3, 3] = 1.0
    transforms[:, 0, :3, :3] = local[:, 0]
    transforms[:, 0, :3, 3] = rest[0] + motion.trans
    for j in range(1, JOINTS):
        p = model.parents[j]
        transforms[:, j, :3, :3] = transforms[:, p, :3, :3] @ local[:, j]
        transforms[:, j, :3, 3] = transforms[:, p, :3, :3] @ (rest[j] - rest[p]) + transforms[:, p, :3, 3]
    return Posed(transforms=transforms, rest_vertices=vertices, rest_joints=rest)


def skin(model: BodyModel, posed: Posed, vertices: NDArray[np.int64] | None = None) -> F64:
    """``(T, V, 3)`` mesh vertices (or just ``vertices``), by linear blend skinning, no pose correctives."""
    index = np.arange(len(model.v_template)) if vertices is None else np.asarray(vertices)
    weights = model.weights[index]                                         # (n, 55)
    offsets = posed.rest_vertices[index][:, None, :] - posed.rest_joints[None]  # (n, 55, 3)
    rotations, origins = posed.transforms[:, :, :3, :3], posed.transforms[:, :, :3, 3]
    # Each joint's transform applied to the vertex's offset from that joint, blended by weight.
    moved = np.einsum("tjab,njb->tnja", rotations, offsets) + origins[:, None]  # (T, n, 55, 3)
    return np.asarray(np.einsum("nj,tnja->tna", weights, moved))


def skin_frame(model: BodyModel, posed: Posed, frame: int) -> F64:
    """``(V, 3)``: the whole mesh at one frame, as ``skin`` gives it, by blending the joints' matrices.

    Each vertex's transform is its weights times the joints' (rotation, and
    translation less the rotated rest joint): one ``(V, 55) @ (55, 12)``
    product, 0.6 ms for SMPL-X's 10,475 vertices, so a viewer can pose the
    mesh frame by frame instead of holding every frame's.
    """
    rotations = posed.transforms[frame, :, :3, :3]
    shift = posed.transforms[frame, :, :3, 3] - np.einsum("jab,jb->ja", rotations, posed.rest_joints)
    blended = model.weights @ np.concatenate([rotations.reshape(JOINTS, 9), shift], axis=1)   # (V, 12)
    return np.asarray(
        np.einsum("vab,vb->va", blended[:, :9].reshape(-1, 3, 3), posed.rest_vertices) + blended[:, 9:]
    )


def wholebody(model: BodyModel, posed: Posed) -> tuple[F64, NDArray[np.float32]]:
    """``(T, 133, 3)`` COCO-WholeBody points in the motion's world, and the ``(133,)`` scores (1 or 0)."""
    count = len(posed.transforms)
    points = np.zeros((count, len(KEYPOINT_NAMES), 3))
    scores = np.zeros(len(KEYPOINT_NAMES), dtype=np.float32)
    joints = posed.joints
    for coco, joint in JOINT_MAP:
        points[:, coco] = joints[:, joint]
        scores[coco] = 1.0
    feet = skin(model, posed, np.array([vertex for _coco, vertex in VERTEX_MAP]))
    for k, (coco, _vertex) in enumerate(VERTEX_MAP):
        points[:, coco] = feet[:, k]
        scores[coco] = 1.0
    return points, scores


def display_points(model: BodyModel, posed: Posed) -> tuple[F64, NDArray[np.float32]]:
    """``wholebody`` and the points it leaves out, to draw a skeleton on the mesh: the head, the
    fingertips and the face's 68, all from the mesh's own vertices.

    For the 3D panel only. The retarget reads ``wholebody``, which keeps to the
    points SMPL-X has joints for (and the feet), and does not change with this.
    """
    points, scores = wholebody(model, posed)
    at = _wholebody_index()
    extra = {**HEAD_VERTICES, **FINGERTIP_VERTICES}
    marks = skin(model, posed, np.array(list(extra.values())))
    for k, name in enumerate(extra):
        points[:, at[name]] = marks[:, k]
        scores[at[name]] = 1.0
    if model.face_triangles is not None and model.face_weights is not None:
        corners = skin(model, posed, model.face_triangles.reshape(-1)).reshape(len(points), 68, 3, 3)
        first = at["face_0"]
        points[:, first : first + 68] = np.einsum("tlkc,lk->tlc", corners, model.face_weights)
        scores[first : first + 68] = 1.0
    return points, scores


def to_frames(model: BodyModel, motion: BodyMotion, first_frame: int = 0) -> tuple[PoseFrame, ...]:
    """One person (track 0) per frame, the keypoints in the motion's world (``Space.WORLD_M``, z up).

    There is no image: the 2D keypoints are zeros, and everything that reads a
    person from a world-space source uses the 3D (see ``robot.retarget.foot_plant``).
    ``first_frame`` is the video frame the motion's first frame shows. A frame
    the fitter did not see the person in (``BodyMotion.tracked``) has no
    person, as a video frame without them has: the retarget holds the pose
    there, and an export leaves such frames out at either end and fills them
    in between (``robot.export``).
    """
    points, scores = wholebody(model, pose(model, motion))
    flat = np.zeros((points.shape[1], 2), dtype=np.float32)
    seen = np.ones(motion.frames, dtype=bool) if motion.tracked is None else motion.tracked
    return tuple(
        PoseFrame(
            frame_index=first_frame + t,
            timestamp_s=(first_frame + t) / motion.fps,
            image_size=(0, 0),
            people=(
                PersonPose(
                    keypoints=flat, scores=scores, track_id=0,
                    keypoints_3d=points[t].astype(np.float32), space_2d=Space.IMAGE_PX, space_3d=Space.WORLD_M,
                ),
            ) if seen[t] else (),
        )
        for t in range(motion.frames)
    )


def facing_world(points: F64, seen: NDArray[np.bool_] | None = None) -> F64:
    """The rotation about the vertical that turns the dancer's median facing to +x (forward).

    A fitted body's world has gravity on z, but its x axis points wherever the
    fit chose: PromptHMR's put an Awa Odori dancer 163 degrees from it, so the
    G1 exported from it faced backwards. A video's 3D is turned so that
    forward is towards the camera, which a dancer mostly faces; this turns a
    fitted body so that forward is where it mostly faces, by the circular
    median of its hips' facing. ``points`` are ``wholebody`` points, z up;
    ``seen`` keeps to the frames the fitter saw the person in.
    """
    if seen is not None and seen.any():
        points = points[seen]
    at = {name: i for i, name in enumerate(KEYPOINT_NAMES)}
    left = points[:, at["left_hip"]] - points[:, at["right_hip"]]
    forward = np.cross(left, np.array([0.0, 0.0, 1.0]))       # left x up = forward
    heading = np.arctan2(forward[:, 1], forward[:, 0])
    mean = float(np.arctan2(np.sin(heading).sum(), np.cos(heading).sum()))
    c, s = np.cos(-mean), np.sin(-mean)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
