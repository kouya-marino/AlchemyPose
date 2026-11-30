"""Depth decoding and the lift from pixels + depth to a metric skeleton."""

import numpy as np
import pytest

from alchemypose.core.lifting import (
    L_HIP,
    L_SHOULDER,
    R_HIP,
    R_SHOULDER,
    TORSO_M,
    lift,
    metres_per_pixel,
)
from alchemypose.inference.simcc import decode_simcc_depth

K = 133


def _depth_head(bins: list[int], width: int = 576) -> np.ndarray:
    head = np.zeros((1, len(bins), width), dtype=np.float32)
    for k, b in enumerate(bins):
        head[0, k, b] = 1.0
    return head


def test_the_middle_bin_is_the_root() -> None:
    """576 bins at split 2 span a 288-long depth axis; its middle (bin 288) is z = 0."""
    z = decode_simcc_depth(_depth_head([288]), z_range=2.1744869)
    assert z[0, 0] == pytest.approx(0.0, abs=1e-6)


def test_the_ends_of_the_depth_axis_are_plus_and_minus_z_range() -> None:
    z = decode_simcc_depth(_depth_head([0, 575]), z_range=2.0)
    assert z[0, 0] == pytest.approx(-2.0)
    assert z[0, 1] == pytest.approx(2.0 * (575 / 2 / 144 - 1))


def test_the_divisor_is_half_the_depth_axis_not_half_the_input_height() -> None:
    """rtmlib divides by 384 / 2; MMPose by 288 / 2. A quarter of the way along must be -z_range/2."""
    z = decode_simcc_depth(_depth_head([144]), z_range=2.0)
    assert z[0, 0] == pytest.approx(-1.0)


# --------------------------------------------------------------------- lifting


def _body(scale_px_per_m: float = 400.0, lean_dz: float = 0.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A front-facing torso: shoulders 0.36 m apart, hips 0.24 m.

    ``lean_dz`` tips the shoulders towards the camera by that much depth, keeping
    the shoulder-to-hip length at ``TORSO_M``.
    """
    truth = np.zeros((K, 3), dtype=np.float32)
    # Shoulders sit 0.06 m wider than hips each side, so the segment's vertical
    # extent is what is left of TORSO_M after that offset and the lean.
    in_plane = np.sqrt(TORSO_M**2 - 0.06**2 - lean_dz**2)
    truth[L_SHOULDER] = (0.18, -in_plane, -lean_dz)
    truth[R_SHOULDER] = (-0.18, -in_plane, -lean_dz)
    truth[L_HIP] = (0.12, 0.0, 0.0)
    truth[R_HIP] = (-0.12, 0.0, 0.0)
    pixels = truth[:, :2] * scale_px_per_m + np.array([500.0, 600.0], dtype=np.float32)
    scores = np.zeros(K, dtype=np.float32)
    scores[[L_SHOULDER, R_SHOULDER, L_HIP, R_HIP]] = 0.9
    return pixels.astype(np.float32), truth[:, 2].copy(), scores


def test_an_upright_torso_recovers_its_scale() -> None:
    pixels, z, scores = _body(scale_px_per_m=400.0)
    assert metres_per_pixel(pixels, z, scores) == pytest.approx(1 / 400.0, rel=1e-4)


def test_a_torso_leaning_at_the_camera_is_not_mistaken_for_a_distant_one() -> None:
    """Foreshortening shrinks the torso in the image; the depth extent accounts for it."""
    pixels, z, scores = _body(scale_px_per_m=400.0, lean_dz=0.3)
    assert metres_per_pixel(pixels, z, scores) == pytest.approx(1 / 400.0, rel=1e-4)


def test_lift_puts_the_hips_at_the_origin_in_metres() -> None:
    pixels, z, scores = _body(scale_px_per_m=250.0, lean_dz=0.1)
    lifted = lift(pixels, z, scores)
    assert lifted is not None
    assert np.allclose((lifted[L_HIP] + lifted[R_HIP]) / 2, 0.0, atol=1e-5)
    length = np.linalg.norm(lifted[L_SHOULDER] - lifted[L_HIP])
    assert length == pytest.approx(TORSO_M, rel=1e-3)


def test_without_hips_the_shoulders_set_the_scale() -> None:
    pixels, z, scores = _body(scale_px_per_m=300.0)
    scores[[L_HIP, R_HIP]] = 0.0
    assert metres_per_pixel(pixels, z, scores) == pytest.approx(1 / 300.0, rel=1e-3)


def test_nothing_to_measure_means_no_3d() -> None:
    pixels, z, scores = _body()
    scores[:] = 0.0
    assert lift(pixels, z, scores) is None


def test_a_peakless_keypoint_is_zeroed_in_3d_too() -> None:
    pixels, z, scores = _body()
    lifted = lift(pixels, z, scores)
    assert lifted is not None
    assert np.all(lifted[0] == 0.0)          # the nose scored 0


# ------------------------------------------------------- a turn seen in mirror

from dataclasses import replace  # noqa: E402

from alchemypose.core.lifting import facing_x, unmirror_turn, unmirror_turns  # noqa: E402
from alchemypose.core.schema import PersonPose, PoseFrame  # noqa: E402

L_ELBOW, L_WRIST, NOSE = 7, 9, 0
L_HEEL, L_BIG, L_SMALL, R_HEEL, R_BIG, R_SMALL = 19, 17, 18, 22, 20, 21


def _turned(mirrored: bool, *, feet_deg: tuple[float, float] = (-90.0, -90.0), turn_deg: float = 70.0):
    """A dancer turned ``turn_deg`` to face screen-left (-x), left arm reaching forward; 3D in metres, 2D at 400 px/m.

    Facing screen-left brings the *left* shoulder nearer the camera (-z). With
    ``mirrored``, the shoulders' depths are swapped, as RTMW3D sometimes swaps
    them: the chest then faces screen-right, and the forward-reaching arm,
    carried with its shoulder, comes out behind the back. ``feet_deg`` is
    where each foot points (left, right): 0 at the camera, -90 screen-left.
    """
    a = np.radians(turn_deg)
    forward = np.array([-np.sin(a), 0.0, -np.cos(a)])
    up = np.array([0.0, -1.0, 0.0])
    left = np.cross(up, forward)
    p = np.zeros((K, 3), dtype=np.float32)
    p[L_HIP], p[R_HIP] = 0.10 * left, -0.10 * left
    neck = 0.5 * up
    p[L_SHOULDER], p[R_SHOULDER] = neck + 0.18 * left, neck - 0.18 * left
    p[NOSE] = neck + 0.2 * up + 0.1 * forward
    p[L_ELBOW] = p[L_SHOULDER] + 0.28 * forward
    p[L_WRIST] = p[L_ELBOW] + 0.25 * forward
    p[91:112] = p[L_WRIST] + 0.05 * forward
    for (heel, big, small, side), deg in zip(((L_HEEL, L_BIG, L_SMALL, 1), (R_HEEL, R_BIG, R_SMALL, -1)), feet_deg):
        toes = np.radians(deg)
        base = np.array([0.0, 0.9, 0.0]) + side * 0.12 * left
        p[heel] = base
        p[big] = p[small] = base + 0.22 * np.array([np.sin(toes), 0.0, -np.cos(toes)])
    if mirrored:
        middle = (p[L_SHOULDER, 2] + p[R_SHOULDER, 2]) / 2
        for chain in ((5, 7, 9, *range(91, 112)), (6, 8, 10, *range(112, 133))):
            shift = 2 * (middle - p[chain[0], 2])
            p[list(chain), 2] += shift
    kp2d = (p[:, :2] * 400.0 + np.array([540.0, 960.0])).astype(np.float32)
    scores = np.zeros(K, dtype=np.float32)
    scores[np.any(p != 0.0, axis=1)] = 0.9
    scores[[L_HIP, R_HIP]] = 0.9
    return p, kp2d, scores


def _wrist_ahead(p: np.ndarray) -> float:
    up = (p[L_SHOULDER] + p[R_SHOULDER]) / 2 - (p[L_HIP] + p[R_HIP]) / 2
    up = up / np.linalg.norm(up)
    left = p[L_SHOULDER] - p[R_SHOULDER]
    left = left - up * (left @ up)
    left = left / np.linalg.norm(left)
    return float((p[L_WRIST] - (p[L_SHOULDER] + p[R_SHOULDER]) / 2) @ np.cross(left, up))


def test_the_fixture_is_the_bug_a_mirrored_turn_puts_a_forward_arm_behind_the_back() -> None:
    truth, _, _ = _turned(mirrored=False)
    seen, _, _ = _turned(mirrored=True)
    assert facing_x(truth) < -0.5 and _wrist_ahead(truth) > 0.3
    assert facing_x(seen) > 0.5 and _wrist_ahead(seen) < -0.3


def test_a_turn_that_contradicts_both_feet_is_unmirrored() -> None:
    truth, _, _ = _turned(mirrored=False)
    seen, kp2d, scores = _turned(mirrored=True)
    fixed = unmirror_turn(seen, kp2d, scores)
    assert facing_x(fixed) < -0.5
    assert _wrist_ahead(fixed) > 0.3, "the forward-reaching arm is still behind the back"
    np.testing.assert_allclose(fixed, truth, atol=1e-5)


def test_the_arm_keeps_its_own_depths_and_the_head_and_legs_do_not_move() -> None:
    seen, kp2d, scores = _turned(mirrored=True)
    fixed = unmirror_turn(seen, kp2d, scores)
    np.testing.assert_allclose(fixed[L_WRIST] - fixed[L_SHOULDER], seen[L_WRIST] - seen[L_SHOULDER], atol=1e-6)
    for index in (NOSE, L_HIP, R_HIP, L_HEEL, R_BIG):
        np.testing.assert_array_equal(fixed[index], seen[index])
    np.testing.assert_array_equal(fixed[:, :2], seen[:, :2])     # only depth changes


def test_a_turn_that_agrees_with_the_feet_is_left_alone() -> None:
    truth, kp2d, scores = _turned(mirrored=False)
    np.testing.assert_array_equal(unmirror_turn(truth, kp2d, scores), truth)


def test_an_ordinary_counter_twist_is_left_alone() -> None:
    """Torso 20 degrees one way, both feet 20 degrees the other: a pose dancers make, read correctly."""
    pose, kp2d, scores = _turned(mirrored=False, turn_deg=-20.0, feet_deg=(-20.0, -20.0))
    assert facing_x(pose) > 0.3
    np.testing.assert_array_equal(unmirror_turn(pose, kp2d, scores), pose)


def test_one_foot_pointing_at_the_camera_settles_nothing() -> None:
    seen, kp2d, scores = _turned(mirrored=True, feet_deg=(0.0, -90.0))
    np.testing.assert_array_equal(unmirror_turn(seen, kp2d, scores), seen)


def test_unseen_feet_settle_nothing() -> None:
    seen, kp2d, scores = _turned(mirrored=True)
    scores[R_HEEL] = 0.1
    np.testing.assert_array_equal(unmirror_turn(seen, kp2d, scores), seen)


def _frame(index: int, mirrored: bool, **kwargs: object) -> PoseFrame:
    p, kp2d, scores = _turned(mirrored, **kwargs)  # type: ignore[arg-type]
    person = PersonPose(keypoints=kp2d, scores=scores, bbox=(0, 0, 1, 1), bbox_score=1.0, track_id=0,
                        keypoints_3d=p)
    return PoseFrame(frame_index=index, timestamp_s=index / 30.0, image_size=(1080, 1920), people=(person,))


def test_a_clip_bridges_a_mirrored_run_over_frames_the_feet_cannot_judge() -> None:
    """The reference clip's turn: the feet settle most frames; a foot turning, or the model right for one frame, not."""
    unjudged = {"feet_deg": (0.0, -90.0)}                     # one foot at the camera: no verdict
    frames = (
        _frame(0, True), _frame(1, True), _frame(2, True, **unjudged),
        _frame(3, False),                                    # the model right for a frame
        _frame(4, True, **unjudged),
        _frame(30, True, **unjudged),                        # a second later: too far to carry
    )
    fixed = unmirror_turns(frames)
    for i in (0, 1, 2, 4):
        assert facing_x(fixed[i].people[0].keypoints_3d) < -0.5, f"frame {frames[i].frame_index} still mirrored"
    np.testing.assert_array_equal(fixed[3].people[0].keypoints_3d, frames[3].people[0].keypoints_3d)
    np.testing.assert_array_equal(fixed[5].people[0].keypoints_3d, frames[5].people[0].keypoints_3d)


def test_feet_that_confirm_a_reading_stop_the_bridge() -> None:
    confirmed = {"feet_deg": (90.0, 90.0)}                   # both feet point screen-right, as the reading faces
    frames = (_frame(0, True), _frame(1, True, **confirmed), _frame(2, True, feet_deg=(0.0, -90.0)))
    fixed = unmirror_turns(frames)
    assert facing_x(fixed[0].people[0].keypoints_3d) < -0.5
    np.testing.assert_array_equal(fixed[1].people[0].keypoints_3d, frames[1].people[0].keypoints_3d)
    np.testing.assert_array_equal(fixed[2].people[0].keypoints_3d, frames[2].people[0].keypoints_3d)


def test_untracked_people_are_never_bridged_onto_each_other() -> None:
    """A photograph: two people, no track ids, one timestamp. One mirror must not flip the other."""
    mirrored = _frame(0, True).people[0]
    other = _frame(0, True, feet_deg=(0.0, -90.0)).people[0]   # mirrored reading, feet cannot judge
    photo = PoseFrame(frame_index=0, timestamp_s=None, image_size=(1080, 1920),
                      people=(replace(mirrored, track_id=None), replace(other, track_id=None)))
    fixed = unmirror_turns((photo,))[0]
    assert facing_x(fixed.people[0].keypoints_3d) < -0.5
    np.testing.assert_array_equal(fixed.people[1].keypoints_3d, other.keypoints_3d)
