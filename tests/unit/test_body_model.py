"""SMPL-X motion in: the importer's model and motion files, its kinematics, and the retarget from it.

No SMPL-X model is used or shipped (MPI's licence forbids redistribution).
The model here is a stand-in written to ``tmp_path``: SMPL-X's 55-joint tree,
a coarse T-pose made up for these tests, each joint its own vertex, and the
foot vertices the importer reads at plausible toes and heels.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

from alchemypose.cli import app
from alchemypose.core import body_model as bm
from alchemypose.core.schema import PersonPose, Space
from alchemypose.core.topology import KEYPOINT_NAMES
from alchemypose.errors import BodyModelError
from alchemypose.robot import retarget as rt

#: SMPL-X's joint tree (each joint's parent): the topology, which is not the model.
PARENTS = [-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19, 15, 15, 15,
           20, 25, 26, 20, 28, 29, 20, 31, 32, 20, 34, 35, 20, 37, 38,
           21, 40, 41, 21, 43, 44, 21, 46, 47, 21, 49, 50, 21, 52, 53]
VERTICES = 10475


def _rest_joints() -> np.ndarray:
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


def _write_model(path: Path) -> Path:
    joints = _rest_joints()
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


def _write_motion(path: Path, frames: int = 30, fps: float = 30.0, **override: np.ndarray) -> Path:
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


@pytest.fixture
def model(tmp_path: Path) -> bm.BodyModel:
    return bm.BodyModel.load(_write_model(tmp_path / "SMPLX_NEUTRAL.npz"))


# ------------------------------------------------------------- the files


def test_the_model_is_found_in_its_folder_and_its_pkl_is_refused(tmp_path: Path) -> None:
    _write_model(tmp_path / "SMPLX_NEUTRAL.npz")
    assert bm.BodyModel.load(tmp_path).source == "SMPLX_NEUTRAL.npz"
    (tmp_path / "SMPLX_NEUTRAL.pkl").write_bytes(b"not read")
    with pytest.raises(BodyModelError, match="unpickling"):
        bm.BodyModel.load(tmp_path / "SMPLX_NEUTRAL.pkl")
    (tmp_path / "empty").mkdir()
    with pytest.raises(BodyModelError, match="no SMPLX_NEUTRAL.npz"):
        bm.BodyModel.load(tmp_path / "empty")


def test_a_model_without_its_arrays_or_with_pickled_ones_is_refused(tmp_path: Path) -> None:
    np.savez(tmp_path / "partial.npz", v_template=np.zeros((4, 3)))
    with pytest.raises(BodyModelError, match="not an SMPL-X model"):
        bm.BodyModel.load(tmp_path / "partial.npz")
    np.savez(tmp_path / "objects.npz", v_template=np.array([{"code": 1}], dtype=object))
    with pytest.raises(BodyModelError):
        bm.BodyModel.load(tmp_path / "objects.npz")


def test_a_motion_must_be_whole(tmp_path: Path) -> None:
    good = bm.BodyMotion.load(_write_motion(tmp_path / "m.npz", frames=12, fps=24.0))
    assert (good.frames, good.fps) == (12, 24.0)
    np.savez(tmp_path / "no_body.npz", root_orient=np.zeros((5, 3)), betas=np.zeros(10), trans=np.zeros((5, 3)))
    with pytest.raises(BodyModelError, match="pose_body"):
        bm.BodyMotion.load(tmp_path / "no_body.npz")
    with pytest.raises(BodyModelError, match="do not describe"):
        bm.BodyMotion.load(_write_motion(tmp_path / "short.npz", frames=10, trans=np.zeros((9, 3))))
    np.savez(tmp_path / "no_fps.npz", root_orient=np.zeros((5, 3)), pose_body=np.zeros((5, 63)),
             betas=np.zeros(10), trans=np.zeros((5, 3)))
    with pytest.raises(BodyModelError, match="mocap_frame_rate"):
        bm.BodyMotion.load(tmp_path / "no_fps.npz")


# ------------------------------------------------------------- kinematics


def test_with_no_rotation_every_joint_is_at_rest_plus_the_translation(model: bm.BodyModel, tmp_path: Path) -> None:
    motion = bm.BodyMotion.load(_write_motion(tmp_path / "m.npz", root_orient=np.zeros((30, 3))))
    posed = bm.pose(model, motion)
    assert posed.joints[0] == pytest.approx(_rest_joints() + [2.0, 1.0, 0.95])


def test_a_bent_knee_carries_the_foot_with_it(model: bm.BodyModel, tmp_path: Path) -> None:
    body = np.zeros((30, 63))
    body[:, 3 * (bm.L_KNEE - 1)] = np.pi / 2                    # left knee, 90 degrees about x
    posed = bm.pose(model, bm.BodyMotion.load(_write_motion(tmp_path / "m.npz", root_orient=np.zeros((30, 3)),
                                                            trans=np.zeros((30, 3)), pose_body=body)))
    knee, ankle = posed.joints[0, bm.L_KNEE], posed.joints[0, bm.L_ANKLE]
    shin = _rest_joints()[bm.L_ANKLE] - _rest_joints()[bm.L_KNEE]
    turned = np.array([shin[0], -shin[2], shin[1]])             # R_x(90) applied to the shin
    assert ankle - knee == pytest.approx(turned)
    heel = bm.skin(model, posed, np.array([bm.FOOT_VERTICES["left_heel"]]))[0, 0]
    assert np.linalg.norm(heel - ankle) == pytest.approx(np.linalg.norm(
        model.v_template[bm.FOOT_VERTICES["left_heel"]] - _rest_joints()[bm.L_ANKLE]
    )), "the heel stays rigid on its ankle"


def test_wholebody_carries_the_body_feet_and_hands_and_scores_nothing_else(model: bm.BodyModel, tmp_path: Path) -> None:
    posed = bm.pose(model, bm.BodyMotion.load(_write_motion(tmp_path / "m.npz")))
    points, scores = bm.wholebody(model, posed)
    at = {name: i for i, name in enumerate(KEYPOINT_NAMES)}
    assert points[0, at["left_knee"]] == pytest.approx(posed.joints[0, bm.L_KNEE])
    assert points[0, at["right_middle_1"]] == pytest.approx(posed.joints[0, 43])
    assert scores[at["left_heel"]] == 1.0 and scores[at["nose"]] == 0.0 and scores[at["left_index_4"]] == 0.0
    assert int(scores.sum()) == 12 + 2 + 30 + 6                  # body, hand roots, finger joints, feet
    up = points[0, at["left_shoulder"]] - points[0, at["left_ankle"]]
    assert up[2] > 1.0, "stood up by the root rotation: z is up"


# ------------------------------------------------------------- retargeting


def _world_person(feet_x: float) -> PersonPose:
    kp = np.zeros((133, 3), dtype=np.float32)
    kp[[rt.L_SHOULDER, rt.R_SHOULDER], 2] = 1.4
    kp[[rt.L_HIP, rt.R_HIP], 2] = 0.9
    kp[[rt.L_HEEL, rt.L_BIG_TOE, rt.L_SMALL_TOE], 0] = feet_x
    return PersonPose(keypoints=np.zeros((133, 2), dtype=np.float32), scores=np.ones(133, dtype=np.float32),
                      keypoints_3d=kp, space_3d=Space.WORLD_M)


def test_a_fitted_bodys_feet_are_planted_by_their_speed_in_the_world() -> None:
    times = np.arange(20) / 20.0
    still = rt.foot_plant([_world_person(0.0) for _ in times], times)
    assert still[:, 0] == pytest.approx(np.ones(20))
    # 0.8 m/s with a 0.5 m torso: 1.6 torso lengths a second, well past PLANT_MOVING.
    moving = rt.foot_plant([_world_person(0.8 * t) for t in times], times)
    assert moving[:, 0] == pytest.approx(np.zeros(20))
    assert moving[:, 1] == pytest.approx(np.ones(20)), "the other foot stood still"


def test_a_t_pose_puts_the_robots_arms_out_to_the_sides_mirrored(model: bm.BodyModel, tmp_path: Path) -> None:
    from alchemypose.robot.urdf import load_urdf

    robot = load_urdf(Path(__file__).resolve().parents[1] / "fixtures" / "unitree_g1" / "g1_29dof_rev_1_0.urdf")
    frames = bm.to_frames(model, bm.BodyMotion.load(_write_motion(tmp_path / "m.npz", frames=10)))
    motion = rt.Retargeter(robot).retarget(frames, to_world=np.eye(3))
    q = motion.q[-1]
    left, right = q[robot.index("left_shoulder_roll_joint")], q[robot.index("right_shoulder_roll_joint")]
    assert left > 1.0 and right == pytest.approx(-left, abs=0.05), (left, right)
    assert abs(q[robot.index("left_knee_joint")]) < 0.2, "standing straight"


def test_the_cli_retargets_an_smplx_motion_with_the_users_model(
    model: bm.BodyModel, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from alchemypose.robot import assets

    # The G1 from the test fixtures: no network, and no model cached for later tests to find.
    fixtures = Path(__file__).resolve().parents[1] / "fixtures" / "unitree_g1"
    monkeypatch.setattr(assets, "ensure_g1", lambda progress=None: fixtures)
    motion = _write_motion(tmp_path / "dance.npz", frames=40)
    out = tmp_path / "dance_g1.npz"
    runner = CliRunner()
    result = runner.invoke(app, ["retarget", str(motion), "--body-model", str(tmp_path), "--npz", str(out)])
    assert result.exit_code == 0, result.output
    written = np.load(out)
    assert written["joint_pos"].shape[1] == 29 and np.isfinite(written["joint_pos"]).all()
    refused = runner.invoke(app, ["retarget", str(motion), "--npz", str(out)])
    assert refused.exit_code != 0 and "--body-model" in refused.output


_REAL = os.environ.get("ALCHEMYPOSE_SMPLX_MODEL")


@pytest.mark.skipif(not _REAL, reason="set ALCHEMYPOSE_SMPLX_MODEL to your SMPLX_NEUTRAL.npz to run")
def test_the_foot_vertices_are_toes_and_heels_on_the_real_model() -> None:
    """On MPI's SMPL-X (not shipped): each big toe ahead of its ankle, the small toe outside it, the heel behind."""
    real = bm.BodyModel.load(Path(str(_REAL)))
    joints = real.j_regressor @ real.v_template
    for side, ankle, outward in (("left", bm.L_ANKLE, 1.0), ("right", bm.R_ANKLE, -1.0)):
        big, small, heel = (real.v_template[bm.FOOT_VERTICES[f"{side}_{part}"]] - joints[ankle]
                            for part in ("big_toe", "small_toe", "heel"))
        assert big[2] > 0.12 and heel[2] < -0.04, "rest SMPL-X faces +z: toes ahead, heel behind"
        assert outward * (small[0] - big[0]) > 0.03, "the small toe is outside the big toe"
