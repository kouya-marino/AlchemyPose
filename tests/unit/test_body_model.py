"""SMPL-X motion in: the importer's model and motion files, its kinematics, and the retarget from it.

The model is a stand-in (``tests.support.smplx_stub``): no SMPL-X model is used or shipped.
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
from tests.support.smplx_stub import rest_joints, write_model, write_motion

#: The developer's own SMPL-X model, for the checks that need the real one (never shipped).
_REAL_MODEL = os.environ.get("ALCHEMYPOSE_SMPLX_MODEL")


@pytest.fixture(autouse=True)
def _no_model_of_the_users(monkeypatch: pytest.MonkeyPatch) -> None:
    """Never find the developer's own SMPL-X model: these tests use the stand-in."""
    monkeypatch.delenv("ALCHEMYPOSE_SMPLX_MODEL", raising=False)
    monkeypatch.setattr("alchemypose.core.body_model.MODEL_PLACES", ())


@pytest.fixture
def model(tmp_path: Path) -> bm.BodyModel:
    return bm.BodyModel.load(write_model(tmp_path / "SMPLX_NEUTRAL.npz"))


# ------------------------------------------------------------- the files


def test_the_model_is_found_in_its_folder_and_its_pkl_is_refused(tmp_path: Path) -> None:
    write_model(tmp_path / "SMPLX_NEUTRAL.npz")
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
    good = bm.BodyMotion.load(write_motion(tmp_path / "m.npz", frames=12, fps=24.0))
    assert (good.frames, good.fps) == (12, 24.0)
    np.savez(tmp_path / "no_body.npz", root_orient=np.zeros((5, 3)), betas=np.zeros(10), trans=np.zeros((5, 3)))
    with pytest.raises(BodyModelError, match="pose_body"):
        bm.BodyMotion.load(tmp_path / "no_body.npz")
    with pytest.raises(BodyModelError, match="do not describe"):
        bm.BodyMotion.load(write_motion(tmp_path / "short.npz", frames=10, trans=np.zeros((9, 3))))
    np.savez(tmp_path / "no_fps.npz", root_orient=np.zeros((5, 3)), pose_body=np.zeros((5, 63)),
             betas=np.zeros(10), trans=np.zeros((5, 3)))
    with pytest.raises(BodyModelError, match="mocap_frame_rate"):
        bm.BodyMotion.load(tmp_path / "no_fps.npz")


# ------------------------------------------------------------- kinematics


def test_with_no_rotation_every_joint_is_at_rest_plus_the_translation(model: bm.BodyModel, tmp_path: Path) -> None:
    motion = bm.BodyMotion.load(write_motion(tmp_path / "m.npz", root_orient=np.zeros((30, 3))))
    posed = bm.pose(model, motion)
    assert posed.joints[0] == pytest.approx(rest_joints() + [2.0, 1.0, 0.95])


def test_a_bent_knee_carries_the_foot_with_it(model: bm.BodyModel, tmp_path: Path) -> None:
    body = np.zeros((30, 63))
    body[:, 3 * (bm.L_KNEE - 1)] = np.pi / 2                    # left knee, 90 degrees about x
    posed = bm.pose(model, bm.BodyMotion.load(write_motion(tmp_path / "m.npz", root_orient=np.zeros((30, 3)),
                                                            trans=np.zeros((30, 3)), pose_body=body)))
    knee, ankle = posed.joints[0, bm.L_KNEE], posed.joints[0, bm.L_ANKLE]
    shin = rest_joints()[bm.L_ANKLE] - rest_joints()[bm.L_KNEE]
    turned = np.array([shin[0], -shin[2], shin[1]])             # R_x(90) applied to the shin
    assert ankle - knee == pytest.approx(turned)
    heel = bm.skin(model, posed, np.array([bm.FOOT_VERTICES["left_heel"]]))[0, 0]
    assert np.linalg.norm(heel - ankle) == pytest.approx(np.linalg.norm(
        model.v_template[bm.FOOT_VERTICES["left_heel"]] - rest_joints()[bm.L_ANKLE]
    )), "the heel stays rigid on its ankle"


def test_wholebody_carries_the_body_feet_and_hands_and_scores_nothing_else(model: bm.BodyModel, tmp_path: Path) -> None:
    posed = bm.pose(model, bm.BodyMotion.load(write_motion(tmp_path / "m.npz")))
    points, scores = bm.wholebody(model, posed)
    at = {name: i for i, name in enumerate(KEYPOINT_NAMES)}
    assert points[0, at["left_knee"]] == pytest.approx(posed.joints[0, bm.L_KNEE])
    assert points[0, at["right_middle_1"]] == pytest.approx(posed.joints[0, 43])
    assert scores[at["left_heel"]] == 1.0 and scores[at["nose"]] == 0.0 and scores[at["left_index_4"]] == 0.0
    assert int(scores.sum()) == 12 + 2 + 30 + 6                  # body, hand roots, finger joints, feet
    up = points[0, at["left_shoulder"]] - points[0, at["left_ankle"]]
    assert up[2] > 1.0, "stood up by the root rotation: z is up"


def test_display_points_add_the_head_fingertips_and_face_and_leave_wholebody_alone(tmp_path: Path) -> None:
    path = write_model(tmp_path / "SMPLX_NEUTRAL.npz")
    with np.load(path) as data:
        arrays = dict(data)
    # A face of 68 landmarks, each a third of the way along three vertices hung from the head (joint 15).
    corners = np.arange(1000, 1000 + 68 * 3).reshape(68, 3)
    arrays["v_template"][corners.reshape(-1)] = arrays["v_template"][15] + np.array([0.0, 0.05, 0.1])
    arrays["weights"][corners.reshape(-1)] = 0.0
    arrays["weights"][corners.reshape(-1), 15] = 1.0
    arrays["f"] = np.vstack([arrays["f"], corners])
    face_rows = np.arange(1, 69)
    np.savez(path, **arrays, lmk_faces_idx=face_rows[17:], lmk_bary_coords=np.full((51, 3), 1 / 3),
             dynamic_lmk_faces_idx=np.tile(face_rows[:17], (79, 1)),
             dynamic_lmk_bary_coords=np.full((79, 17, 3), 1 / 3))
    model = bm.BodyModel.load(path)
    assert model.face_triangles is not None and model.face_triangles.shape == (68, 3)
    posed = bm.pose(model, bm.BodyMotion.load(write_motion(tmp_path / "m.npz")))
    shown, scores = bm.display_points(model, posed)
    points, kept = bm.wholebody(model, posed)
    at = {name: i for i, name in enumerate(KEYPOINT_NAMES)}
    assert np.array_equal(shown[:, kept > 0], points[:, kept > 0]), "the retarget's points are the same"
    assert scores.min() == 1.0, "every one of the 133 is drawn"
    head = posed.joints[0, 15]
    assert np.linalg.norm(shown[0, at["face_30"]] - head) == pytest.approx(np.linalg.norm([0.0, 0.05, 0.1]))


def test_a_model_without_face_landmarks_still_draws_the_head_and_fingertips(
    model: bm.BodyModel, tmp_path: Path
) -> None:
    posed = bm.pose(model, bm.BodyMotion.load(write_motion(tmp_path / "m.npz")))
    _points, scores = bm.display_points(model, posed)
    at = {name: i for i, name in enumerate(KEYPOINT_NAMES)}
    assert model.face_triangles is None
    assert scores[at["nose"]] == scores[at["right_pinky_4"]] == 1.0 and scores[at["face_0"]] == 0.0


@pytest.mark.skipif(not _REAL_MODEL, reason="set ALCHEMYPOSE_SMPLX_MODEL to your SMPLX_NEUTRAL.npz to run")
def test_the_head_face_and_fingertips_are_where_they_belong_on_the_real_model() -> None:
    real = bm.BodyModel.load(Path(str(_REAL_MODEL)))
    v = real.v_template
    neck = (real.j_regressor @ v)[12]
    nose, l_eye, r_eye = (v[bm.HEAD_VERTICES[k]] for k in ("nose", "left_eye", "right_eye"))
    assert nose[2] > neck[2] + 0.08 and l_eye[0] > 0.02 > -0.02 > r_eye[0], "rest SMPL-X faces +z, its left is +x"
    assert v[bm.FINGERTIP_VERTICES["left_middle_4"]][0] > 0.8 > -0.8 > v[bm.FINGERTIP_VERTICES["right_middle_4"]][0]
    assert real.face_triangles is not None and real.face_weights is not None
    face = np.einsum("lkc,lk->lc", v[real.face_triangles], real.face_weights)
    assert np.all(np.abs(face[:, 1] - nose[1]) < 0.12), "all 68 on the face"
    assert face[0, 0] < 0 < face[16, 0] and abs(face[0, 0] + face[16, 0]) < 0.005, "the jaw line straight on"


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
    frames = bm.to_frames(model, bm.BodyMotion.load(write_motion(tmp_path / "m.npz", frames=10)))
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
    motion = write_motion(tmp_path / "dance.npz", frames=40)
    out = tmp_path / "dance_g1.npz"
    runner = CliRunner()
    result = runner.invoke(app, ["retarget", str(motion), "--body-model", str(tmp_path), "--npz", str(out)])
    assert result.exit_code == 0, result.output
    written = np.load(out)
    assert written["joint_pos"].shape[1] == 29 and np.isfinite(written["joint_pos"]).all()
    # The stand-in faces -y in its own world; exported, the G1 faces forward (+x), as from a video.
    w, x, y, z = written["root_quat"].T
    yaw = np.degrees(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))
    assert np.abs(yaw).max() < 5.0, yaw
    refused = runner.invoke(app, ["retarget", str(motion), "--npz", str(out)])
    assert refused.exit_code != 0 and "--body-model" in refused.output


def test_frames_the_fitter_lost_have_no_person_and_are_read_as_spans(model: bm.BodyModel, tmp_path: Path) -> None:
    tracked = np.ones(30, dtype=bool)
    tracked[24:] = False
    motion = bm.BodyMotion.load(write_motion(tmp_path / "m.npz", tracked=tracked))
    assert motion.lost_spans() == [(24, 29)]
    frames = bm.to_frames(model, motion)
    assert [len(f.people) for f in frames] == [1] * 24 + [0] * 6
    assert motion.everywhere().lost_spans() == [] and all(f.people for f in bm.to_frames(model, motion.everywhere()))
    never = bm.BodyMotion.load(write_motion(tmp_path / "n.npz", tracked=np.zeros(30, dtype=bool)))
    assert never.tracked is None, "a fit that never saw anyone is not trusted to say so"
    wrong = bm.BodyMotion.load(write_motion(tmp_path / "w.npz", tracked=np.ones(7, dtype=bool)))
    assert wrong.tracked is None


def test_the_cli_leaves_out_what_the_fitter_lost_unless_asked_and_takes_a_range(
    model: bm.BodyModel, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from alchemypose.robot import assets

    fixtures = Path(__file__).resolve().parents[1] / "fixtures" / "unitree_g1"
    monkeypatch.setattr(assets, "ensure_g1", lambda progress=None: fixtures)
    tracked = np.ones(40, dtype=bool)
    tracked[30:] = False
    motion = write_motion(tmp_path / "dance.npz", frames=40, tracked=tracked)
    runner = CliRunner()

    def frames(*extra: str) -> tuple[int, str]:
        out = tmp_path / "g1.npz"
        result = runner.invoke(app, ["retarget", str(motion), "--body-model", str(tmp_path), "--npz", str(out),
                                     "--no-stand", *extra])
        assert result.exit_code == 0, result.output
        return int(round(np.load(out)["clip_time"].max() * 30)) + 1, result.output

    cut, said = frames()
    assert cut == 30 and "lost the dancer at 1.00–1.33 s" in said
    assert frames("--whole-clip")[0] == 40
    ranged, said = frames("--start", "0.2", "--end", "0.6")
    assert ranged == 13 and "Using 0.20–0.60 s" in said
    refused = runner.invoke(app, ["retarget", str(motion), "--body-model", str(tmp_path), "--npz",
                                  str(tmp_path / "x.npz"), "--start", "1", "--end", "1"])
    assert refused.exit_code != 0 and "must come after" in refused.output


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


def test_one_frame_skinned_by_blended_matrices_is_the_same_mesh(model: bm.BodyModel, tmp_path: Path) -> None:
    body = np.zeros((30, 63))
    body[:, 3 * (bm.L_KNEE - 1)] = 0.7
    body[:, 3 * (bm.R_ELBOW - 1) + 1] = -0.9
    posed = bm.pose(model, bm.BodyMotion.load(write_motion(tmp_path / "m.npz", pose_body=body)))
    assert bm.skin_frame(model, posed, 3) == pytest.approx(bm.skin(model, posed)[3], abs=1e-12)


def test_a_fitted_body_is_turned_to_face_forward() -> None:
    at = {name: i for i, name in enumerate(KEYPOINT_NAMES)}
    points = np.zeros((5, 133, 3))
    points[:, at["left_hip"]] = (0.0, -0.1, 1.0)               # left is -y: the body faces -x
    points[:, at["right_hip"]] = (0.0, 0.1, 1.0)
    turned = (bm.facing_world(points) @ points[0].T).T
    left = turned[at["left_hip"]] - turned[at["right_hip"]]
    assert left[1] > 0.19 and abs(left[0]) < 1e-9, "after turning, the body's left is +y, so it faces +x"


def test_the_users_model_is_found_where_it_is_usually_put(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert bm.find_model() is None, "nothing named, nothing in the usual places: not found (never fetched)"
    folder = tmp_path / "body_models" / "smplx"
    folder.mkdir(parents=True)
    write_model(folder / "SMPLX_NEUTRAL.npz")
    monkeypatch.setattr("alchemypose.core.body_model.MODEL_PLACES", (str(folder / "SMPLX_NEUTRAL.npz"),))
    assert bm.find_model() == folder / "SMPLX_NEUTRAL.npz"
    elsewhere = tmp_path / "mine"
    elsewhere.mkdir()
    write_model(elsewhere / "SMPLX_NEUTRAL.npz")
    monkeypatch.setenv("ALCHEMYPOSE_SMPLX_MODEL", str(elsewhere))           # a folder will do
    assert bm.find_model() == elsewhere / "SMPLX_NEUTRAL.npz"


def test_the_cli_finds_the_model_by_itself(
    model: bm.BodyModel, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from alchemypose.robot import assets

    monkeypatch.setattr(assets, "ensure_g1", lambda progress=None: Path(__file__).resolve().parents[1] / "fixtures"
                        / "unitree_g1")
    monkeypatch.setenv("ALCHEMYPOSE_SMPLX_MODEL", str(tmp_path / "SMPLX_NEUTRAL.npz"))
    out = tmp_path / "found.npz"
    result = CliRunner().invoke(app, ["retarget", str(write_motion(tmp_path / "d.npz", frames=20)), "--npz", str(out)])
    assert result.exit_code == 0, result.output
    assert out.exists()


def test_a_still_foot_held_up_is_not_planted() -> None:
    """At the top of a kick a foot is still, but held up: planted, it would be levelled as if it stood."""
    times = np.arange(20) / 20.0
    people = []
    for _ in times:
        person = _world_person(0.0)
        assert person.keypoints_3d is not None
        person.keypoints_3d[[rt.L_HEEL, rt.L_BIG_TOE, rt.L_SMALL_TOE], 2] = 0.20    # left foot 20 cm up, still
        people.append(person)
    plant = rt.foot_plant(people, times)
    assert plant[:, 0] == pytest.approx(np.zeros(20)) and plant[:, 1] == pytest.approx(np.ones(20))
