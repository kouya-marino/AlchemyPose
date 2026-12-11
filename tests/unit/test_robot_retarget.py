"""Retargeting human motion onto the G1: tests that can fail."""

from pathlib import Path

import numpy as np
import pytest

from alchemypose.robot import retarget as rt
from alchemypose.robot.retarget import (
    G1_POINTS,
    Retargeter,
    RobotMotion,
    camera_to_world,
    estimate_up,
    limit_speed,
    pelvis_frame,
    retime,
    speed_report,
)
from alchemypose.robot.urdf import load_urdf

G1 = load_urdf(Path(__file__).resolve().parents[1] / "fixtures" / "unitree_g1" / "g1_29dof_rev_1_0.urdf")
RETARGET = Retargeter(G1)
K = 133

#: Which human keypoint stands at which robot point, for building a human from the robot.
HUMAN_AT = {
    "l_knee": rt.L_KNEE, "r_knee": rt.R_KNEE, "l_ankle": rt.L_ANKLE, "r_ankle": rt.R_ANKLE,
    "l_shoulder": rt.L_SHOULDER, "r_shoulder": rt.R_SHOULDER, "l_elbow": rt.L_ELBOW, "r_elbow": rt.R_ELBOW,
    "l_wrist": rt.L_WRIST, "r_wrist": rt.R_WRIST, "l_heel": rt.L_HEEL, "r_heel": rt.R_HEEL,
}


def _point(poses: dict, name: str) -> np.ndarray:
    link, offset = G1_POINTS[name]
    return (poses[link] @ np.append(offset, 1.0))[:3]


def _human_from_robot(q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """A human whose every bone points the way the robot's does, in the pelvis frame.

    The exact inverse of how ``Retargeter.targets`` builds its goals: hips and
    shoulders at the robot's joints (so the torso frame they define is the
    robot's), and each limb chained from the robot's *anchor-relative* bone
    vectors — limbs start from anchors above the rest knee and elbow.
    """
    poses = G1.forward(q)
    rest = RETARGET.rest
    torso = poses["torso_link"][:3, :3]
    kp = np.zeros((K, 3))
    for s, hip, knee, ankle, toes, heel in (
        ("l", rt.L_HIP, rt.L_KNEE, rt.L_ANKLE, (rt.L_BIG_TOE, rt.L_SMALL_TOE), rt.L_HEEL),
        ("r", rt.R_HIP, rt.R_KNEE, rt.R_ANKLE, (rt.R_BIG_TOE, rt.R_SMALL_TOE), rt.R_HEEL),
    ):
        kp[hip] = poses[f"{'left' if s == 'l' else 'right'}_hip_pitch_link"][:3, 3]
        kp[knee] = kp[hip] + (_point(poses, f"{s}_knee") - rest.hips[s])
        kp[ankle] = kp[knee] + (_point(poses, f"{s}_ankle") - _point(poses, f"{s}_knee"))
        kp[toes[0]] = kp[toes[1]] = kp[ankle] + (_point(poses, f"{s}_toe") - _point(poses, f"{s}_ankle"))
        kp[heel] = kp[ankle] + (_point(poses, f"{s}_heel") - _point(poses, f"{s}_ankle"))
    for s, shoulder, elbow, wrist, root, middle in (
        ("l", rt.L_SHOULDER, rt.L_ELBOW, rt.L_WRIST, rt.L_HAND_ROOT, rt.L_MIDDLE_MCP),
        ("r", rt.R_SHOULDER, rt.R_ELBOW, rt.R_WRIST, rt.R_HAND_ROOT, rt.R_MIDDLE_MCP),
    ):
        kp[shoulder] = _point(poses, f"{s}_shoulder")
        anchor = kp[shoulder] + torso @ rest.arm_anchor[s]
        kp[elbow] = kp[shoulder] + (_point(poses, f"{s}_elbow") - anchor)
        kp[wrist] = kp[elbow] + (_point(poses, f"{s}_wrist") - _point(poses, f"{s}_elbow"))
        kp[root] = kp[wrist]
        kp[middle] = kp[wrist] + (_point(poses, f"{s}_hand") - _point(poses, f"{s}_wrist"))
    scores = np.zeros(K)
    scores[np.any(kp != 0.0, axis=1)] = 0.9
    return kp, scores


def _direction(poses: dict, a: str, b: str) -> np.ndarray:
    v = _point(poses, b) - _point(poses, a)
    return v / np.linalg.norm(v)


BONES = [("l_knee", "l_ankle"), ("r_knee", "r_ankle"), ("l_elbow", "l_wrist"), ("r_elbow", "r_wrist")]


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_a_pose_the_robot_can_make_is_recovered_from_its_own_keypoints(seed: int) -> None:
    rng = np.random.default_rng(seed)
    # Moderate poses: well inside the limits, waist and wrists left near neutral,
    # and clear of the robot's own body — a random draw can put an elbow
    # through the torso, which no G1 can do and the retarget keeps out of —
    # and with level soles, well inside the tilt the retarget allows.
    while True:
        q_true = rng.uniform(G1.lower, G1.upper) * 0.35
        for name in ("waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint"):
            q_true[G1.index(name)] = 0.0
        for side in ("left", "right"):                       # the ankle undoes the hip and knee: a level sole
            pitch = q_true[G1.index(f"{side}_hip_pitch_joint")] + q_true[G1.index(f"{side}_knee_joint")]
            q_true[G1.index(f"{side}_ankle_pitch_joint")] = -pitch
            q_true[G1.index(f"{side}_ankle_roll_joint")] = -q_true[G1.index(f"{side}_hip_roll_joint")]
        q_true = np.clip(q_true, G1.lower, G1.upper)
        left, right, _lift = RETARGET.feet(q_true)
        if RETARGET.intrusion(q_true) == 0.0 and max(left, right) <= rt.FOOT_TILT_PUSH_DEG - 2.0:
            break
    kp, scores = _human_from_robot(q_true)
    # Warm-started call after call, as a clip does: a held pose settles. One
    # cold solve from zeros would measure the regularisation, not the retarget.
    q = np.zeros(29)
    for _ in range(10):
        q, error = RETARGET.solve(kp, scores, q)
    # Not 0: the wrists are regularised towards neutral for stability on real
    # clips, and a random pose here has them away from it.
    assert error < 0.03, f"robot points miss their targets by {error * 100:.1f} cm"
    truth, found = G1.forward(q_true), G1.forward(q)
    for a, b in BONES:
        cosine = float(_direction(truth, a, b) @ _direction(found, a, b))
        assert cosine > np.cos(np.radians(10)), f"{a}->{b} off by {np.degrees(np.arccos(cosine)):.1f} degrees"


def test_every_solution_respects_the_joint_limits() -> None:
    rng = np.random.default_rng(9)
    kp = rng.normal(0, 0.5, (K, 3))                     # an impossible "pose"
    q, _ = RETARGET.solve(kp, np.full(K, 0.9), np.zeros(29), iterations=50)
    assert np.all(q >= G1.lower - 1e-9) and np.all(q <= G1.upper + 1e-9)


def _standing() -> tuple[np.ndarray, np.ndarray]:
    return _human_from_robot(np.zeros(29))


def test_a_bent_knee_bends_the_robots_knee_forward() -> None:
    q_bent = np.zeros(29)
    q_bent[G1.index("left_hip_pitch_joint")] = -0.6
    q_bent[G1.index("left_knee_joint")] = 1.2
    kp, scores = _human_from_robot(q_bent)
    q, _ = RETARGET.solve(kp, scores, np.zeros(29), iterations=150)
    assert q[G1.index("left_knee_joint")] > 0.8
    assert abs(q[G1.index("right_knee_joint")]) < 0.3


def test_an_arm_raised_forward_is_negative_shoulder_pitch() -> None:
    """Shoulder pitch turns about +y; swinging a hanging arm forward (+x) is a negative angle."""
    kp, scores = _standing()
    shoulder = kp[rt.L_SHOULDER]
    kp[rt.L_ELBOW] = shoulder + np.array([0.19, 0.0, 0.0])
    kp[rt.L_WRIST] = shoulder + np.array([0.37, 0.0, 0.0])
    scores[[rt.L_HAND_ROOT, rt.L_MIDDLE_MCP]] = 0.0
    q, _ = RETARGET.solve(kp, scores, np.zeros(29), iterations=150)
    assert q[G1.index("left_shoulder_pitch_joint")] < -0.8


def test_a_mirrored_human_gives_mirrored_joints() -> None:
    rng = np.random.default_rng(4)
    q_true = rng.uniform(G1.lower, G1.upper) * 0.3
    for name in ("waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint"):
        q_true[G1.index(name)] = 0.0
    kp, scores = _human_from_robot(q_true)
    mirrored = kp.copy()
    mirrored[:, 1] *= -1.0                               # reflect across the sagittal plane
    swap = {rt.L_SHOULDER: rt.R_SHOULDER, rt.L_ELBOW: rt.R_ELBOW, rt.L_WRIST: rt.R_WRIST, rt.L_HIP: rt.R_HIP,
            rt.L_KNEE: rt.R_KNEE, rt.L_ANKLE: rt.R_ANKLE, rt.L_BIG_TOE: rt.R_BIG_TOE,
            rt.L_SMALL_TOE: rt.R_SMALL_TOE, rt.L_HEEL: rt.R_HEEL, rt.L_HAND_ROOT: rt.R_HAND_ROOT,
            rt.L_MIDDLE_MCP: rt.R_MIDDLE_MCP}
    for a, b in list(swap.items()):
        mirrored[[a, b]] = mirrored[[b, a]]
    q, _ = RETARGET.solve(kp, scores, np.zeros(29), iterations=200)
    q_m, _ = RETARGET.solve(mirrored, scores, np.zeros(29), iterations=200)
    for joint in ("knee", "hip_pitch", "elbow", "shoulder_pitch"):
        left, right = G1.index(f"left_{joint}_joint"), G1.index(f"right_{joint}_joint")
        assert q_m[right] == pytest.approx(q[left], abs=0.15), joint
    for joint in ("hip_roll", "shoulder_roll"):                 # lateral joints flip sign
        left, right = G1.index(f"left_{joint}_joint"), G1.index(f"right_{joint}_joint")
        assert q_m[right] == pytest.approx(-q[left], abs=0.15), joint


# ------------------------------------------------------------------- frames


def test_camera_to_world_is_a_rotation_not_a_reflection() -> None:
    for up in ([0, -1, 0], [0, -0.98, -0.2], [0.1, -0.95, 0.1]):
        rotation = camera_to_world(np.array(up, dtype=float))
        assert rotation @ rotation.T == pytest.approx(np.eye(3), abs=1e-9)
        assert np.linalg.det(rotation) == pytest.approx(1.0)


def test_a_performer_facing_the_camera_has_their_left_on_camera_right() -> None:
    rotation = camera_to_world(np.array([0.0, -1.0, 0.0]))
    assert rotation @ np.array([1.0, 0.0, 0.0]) == pytest.approx([0, 1, 0])      # camera right -> left
    assert rotation @ np.array([0.0, 0.0, -1.0]) == pytest.approx([1, 0, 0])     # towards the camera -> forward
    assert rotation @ np.array([0.0, -1.0, 0.0]) == pytest.approx([0, 0, 1])     # camera up -> up


def test_up_is_estimated_from_the_body_not_the_camera() -> None:
    tilt = np.radians(12)
    up = np.array([0.0, -np.cos(tilt), -np.sin(tilt)])                     # a low camera looking up
    kp = np.zeros((K, 3))
    kp[[rt.L_ANKLE, rt.R_ANKLE]] = (0.1, 0.0, 0.0), (-0.1, 0.0, 0.0)
    kp[[rt.L_SHOULDER, rt.R_SHOULDER]] = kp[[rt.L_ANKLE, rt.R_ANKLE]] + up * 1.3
    estimated = estimate_up([(kp, np.full(K, 0.9))] * 5)
    assert estimated == pytest.approx(up, abs=1e-6)


def test_the_pelvis_frame_follows_the_hips_and_keeps_z_up() -> None:
    world = np.zeros((K, 3))
    world[rt.L_HIP], world[rt.R_HIP] = (0.0, 0.1, 0.9), (0.0, -0.1, 0.9)        # facing +x
    assert pelvis_frame(world) == pytest.approx(np.eye(3))
    world[rt.L_HIP], world[rt.R_HIP] = (-0.1, 0.0, 0.9), (0.1, 0.0, 0.9)       # turned to face +y
    frame = pelvis_frame(world)
    assert frame[:, 0] == pytest.approx([0, 1, 0])
    assert frame[:, 2] == pytest.approx([0, 0, 1])


# ------------------------------------------------------------ speed and time


def _motion(q: np.ndarray, fps: float = 30.0) -> RobotMotion:
    count = len(q)
    return RobotMotion(
        joint_names=G1.joint_names, times=np.arange(count) / fps, q=q,
        root_rotation=np.tile(np.eye(3), (count, 1, 1)), root_height=np.full(count, 0.8),
        valid=np.ones(count, dtype=bool), error=np.zeros(count), camera_to_world=np.eye(3),
    )


def test_the_speed_report_finds_the_fastest_joint_and_the_slowdown_it_needs() -> None:
    limits = np.full(29, 10.0)
    q = np.zeros((31, 29))
    q[:, 3] = np.linspace(0, 8.0, 31)                  # 8 rad over 1 s: 8 rad/s on joint 3
    report = speed_report(_motion(q), limits, budget=0.5)
    assert report.worst_joint == G1.joint_names[3]
    assert report.worst_fraction == pytest.approx(0.8)
    assert report.slowdown == pytest.approx(1.6)       # 8 rad/s must come down to 5


def test_a_gentle_motion_needs_no_slowdown() -> None:
    q = np.zeros((31, 29))
    q[:, 0] = np.linspace(0, 0.5, 31)
    assert speed_report(_motion(q), np.full(29, 10.0)).slowdown == 1.0


def test_retiming_stretches_the_clip_and_keeps_the_frame_rate() -> None:
    q = np.zeros((31, 29))
    q[:, 3] = np.linspace(0, 8.0, 31)
    slowed = retime(_motion(q), 2.0)
    assert slowed.fps == pytest.approx(30.0, rel=1e-3)
    assert slowed.times[-1] == pytest.approx(2.0)
    assert slowed.q[-1, 3] == pytest.approx(8.0)
    report = speed_report(slowed, np.full(29, 10.0), budget=0.5)
    assert report.worst_fraction == pytest.approx(0.4, rel=0.05)
    assert slowed.extras["slowdown"] == 2.0


def test_retargeting_never_hyperextends_the_elbow() -> None:
    """The G1's elbow travels past straight; a human's does not, so the retarget stops at straight.

    Without the cap the solver found a mimic — a backwards elbow plus a
    half-turn of shoulder yaw — got stuck in it, and snapped out at 36 rad/s.
    """
    for side in ("left", "right"):
        joint = G1.index(f"{side}_elbow_joint")
        cap = RETARGET.upper[joint]
        assert cap < G1.upper[joint] - 0.3
        s = side[0]

        def inner(value: float) -> float:
            q = np.zeros(29)
            q[joint] = value
            poses = G1.forward(q)
            upper = _point(poses, f"{s}_shoulder") - _point(poses, f"{s}_elbow")
            fore = _point(poses, f"{s}_wrist") - _point(poses, f"{s}_elbow")
            return float(np.degrees(np.arccos(upper @ fore / np.linalg.norm(upper) / np.linalg.norm(fore))))

        # The G1's offset arm is never perfectly straight; the cap is where it is straightest.
        assert inner(cap) > 160.0
        assert inner(cap) >= inner(cap - 0.05) and inner(cap) >= inner(cap + 0.05)
    straight_arm, scores = _standing()
    shoulder = straight_arm[rt.L_SHOULDER]
    straight_arm[rt.L_ELBOW] = shoulder + np.array([0.0, 0.0, -0.19])
    straight_arm[rt.L_WRIST] = shoulder + np.array([0.0, 0.0, -0.38])
    q, _ = RETARGET.solve(straight_arm, scores, np.zeros(29), iterations=100)
    assert q[G1.index("left_elbow_joint")] <= RETARGET.upper[G1.index("left_elbow_joint")] + 1e-9


def test_trajectory_smoothing_is_zero_phase_and_respects_limits() -> None:
    from alchemypose.robot.retarget import smooth_motion

    q = np.zeros((41, 29))
    q[20:, 3] = 1.0                                   # a step half-way through
    q[:, 0] = 50.0                                    # far outside any limit
    smoothed = smooth_motion(_motion(q), G1.lower, G1.upper, sigma_frames=1.5)
    assert smoothed.q[19, 3] + smoothed.q[20, 3] == pytest.approx(1.0, abs=0.15), "centred on the step: no lag"
    assert smoothed.q[0, 3] == 0.0 and smoothed.q[-1, 3] == pytest.approx(1.0)
    assert smoothed.q[:, 0].max() <= G1.upper[0] + 1e-9


def test_a_three_frame_tracking_glitch_is_flattened() -> None:
    from alchemypose.robot.retarget import smooth_motion

    q = np.zeros((41, 29))
    q[20, 18] = 1.2                                   # one-frame spike on an elbow
    smoothed = smooth_motion(_motion(q), G1.lower, G1.upper)
    assert smoothed.q[:, 18].max() < 0.4


def test_a_neutral_human_gives_the_robots_neutral_pose() -> None:
    """Legs and arms hanging straight down must not come out knock-kneed.

    The G1's rest thighs and upper arms slant outwards, so chains started at the
    hip and shoulder joints pulled a straight human limb inwards: ankles 0.11 m
    apart against 0.24 m at rest, ankle roll pinned at its limit. The round-trip
    test cannot see this — it builds its human from the robot. Seen to fail on
    the joint-anchored chains.
    """
    kp, scores = np.zeros((K, 3)), np.zeros(K)

    def put(index: int, point: tuple[float, float, float]) -> None:
        kp[index], scores[index] = point, 0.9

    sides = (
        (rt.L_HIP, rt.L_KNEE, rt.L_ANKLE, rt.L_HEEL, rt.L_BIG_TOE, rt.L_SMALL_TOE,
         rt.L_SHOULDER, rt.L_ELBOW, rt.L_WRIST, 1),
        (rt.R_HIP, rt.R_KNEE, rt.R_ANKLE, rt.R_HEEL, rt.R_BIG_TOE, rt.R_SMALL_TOE,
         rt.R_SHOULDER, rt.R_ELBOW, rt.R_WRIST, -1),
    )
    for hip, knee, ankle, heel, big, small, shoulder, elbow, wrist, side in sides:
        put(hip, (0, 0.09 * side, 0))
        put(knee, (0, 0.09 * side, -0.42))
        put(ankle, (0, 0.09 * side, -0.84))
        put(heel, (-0.05, 0.09 * side, -0.9))
        put(big, (0.15, 0.07 * side, -0.9))
        put(small, (0.15, 0.11 * side, -0.9))
        put(shoulder, (0, 0.18 * side, 0.5))
        put(elbow, (0, 0.18 * side, 0.22))
        put(wrist, (0, 0.18 * side, -0.02))
    q = np.zeros(29)
    for _ in range(10):
        q, _error = RETARGET.solve(kp, scores, q)
    for joint in ("hip_roll", "ankle_roll", "shoulder_roll"):
        for side in ("left", "right"):
            assert abs(q[G1.index(f"{side}_{joint}_joint")]) < 0.03, f"{side} {joint}"
    poses = G1.forward(q)
    rest = G1.forward(np.zeros(29))
    separation = np.linalg.norm(_point(poses, "l_ankle") - _point(poses, "r_ankle"))
    assert separation == pytest.approx(np.linalg.norm(_point(rest, "l_ankle") - _point(rest, "r_ankle")), abs=0.01)


# ------------------------------------------------------------- planted feet

from alchemypose.core.schema import PersonPose, PoseFrame  # noqa: E402


def _wide_stance_with_sloped_feet(splay_deg: float = 22.0, slope_deg: float = 10.0) -> tuple[np.ndarray, np.ndarray]:
    """Legs splayed wider than a G1 ankle can roll (15 degrees), toes lifted ``slope_deg`` under the heel.

    The slope is what RTMW3D's foot keypoints do on a flat-footed dancer: the
    toes come out about 9 degrees under the heel whichever way the foot points.
    """
    kp, scores = _standing()
    for side, hip, knee, ankle, toes, heel in (
        (1, rt.L_HIP, rt.L_KNEE, rt.L_ANKLE, (rt.L_BIG_TOE, rt.L_SMALL_TOE), rt.L_HEEL),
        (-1, rt.R_HIP, rt.R_KNEE, rt.R_ANKLE, (rt.R_BIG_TOE, rt.R_SMALL_TOE), rt.R_HEEL),
    ):
        a = np.radians(splay_deg)
        down = np.array([0.0, side * np.sin(a), -np.cos(a)])
        kp[knee] = kp[hip] + 0.3 * down
        kp[ankle] = kp[knee] + 0.3 * down
        s = np.radians(slope_deg)
        kp[heel] = kp[ankle] + np.array([-0.07, 0.0, -0.04])
        kp[toes[0]] = kp[toes[1]] = kp[heel] + 0.21 * np.array([np.cos(s), 0.0, -np.sin(s)])
    return kp, scores


def _sole_tilt_deg(q: np.ndarray, link: str) -> float:
    return float(np.degrees(np.arccos(np.clip(G1.forward(q)[link][2, 2], -1.0, 1.0))))


def test_a_planted_foot_is_flat_even_when_the_lifted_toes_slope_and_the_stance_is_wide() -> None:
    kp, scores = _wide_stance_with_sloped_feet()
    q = np.zeros(29)
    for _ in range(10):
        q, _ = RETARGET.solve(kp, scores, q, plant=(1.0, 1.0))
    for link in ("left_ankle_roll_link", "right_ankle_roll_link"):
        assert _sole_tilt_deg(q, link) < 3.0, f"{link} slants {_sole_tilt_deg(q, link):.1f} degrees"


def test_a_lifted_foot_keeps_the_dancers_foot_angle() -> None:
    kp, scores = _wide_stance_with_sloped_feet(splay_deg=5.0, slope_deg=20.0)
    q = np.zeros(29)
    for _ in range(10):
        q, _ = RETARGET.solve(kp, scores, q, plant=(0.0, 0.0))
    # Toes down: positive pitch of the foot, not flattened.
    assert _sole_tilt_deg(q, "left_ankle_roll_link") > 12.0


def _person(feet_at: np.ndarray) -> PersonPose:
    kp = np.zeros((K, 2), dtype=np.float32)
    kp[rt.L_SHOULDER], kp[rt.R_SHOULDER] = (480, 600), (600, 600)
    kp[rt.L_HIP], kp[rt.R_HIP] = (500, 800), (580, 800)                # torso: 200 px
    kp[[rt.L_HEEL, rt.L_BIG_TOE, rt.L_SMALL_TOE]] = feet_at[0]
    kp[[rt.R_HEEL, rt.R_BIG_TOE, rt.R_SMALL_TOE]] = feet_at[1]
    return PersonPose(keypoints=kp, scores=np.full(K, 0.9, dtype=np.float32), bbox=(0, 0, 1, 1), bbox_score=1.0)


def test_a_still_foot_is_planted_and_a_stepping_foot_is_not() -> None:
    times = np.arange(10) / 30.0
    # Left foot still; right foot sliding 20 px a frame = 3 torso lengths a second.
    people = [_person(np.array([[500.0, 1100.0], [580.0 + 20 * i, 1100.0]])) for i in range(10)]
    plant = rt.foot_plant(people, times)
    assert np.all(plant[:, 0] == 1.0)
    assert np.all(plant[:, 1] == 0.0)


def test_a_dancer_walking_away_is_planted_by_their_size_in_that_moment() -> None:
    """Twice as far, half the size on screen: a foot stepping at one speed must not read as slowing to a stop."""
    count = 60
    times = np.arange(count) / 30.0
    people = []
    for i in range(count):
        size = 1.0 - 0.5 * i / (count - 1)            # 200 px torso shrinking to 100 px
        person = _person(np.array([[0.0, 0.0], [0.0, 0.0]]))
        person.keypoints[:] = (person.keypoints - 540.0) * size + 540.0
        # The right foot steps at 1.2 torso lengths a second (moving), the left stands still.
        person.keypoints[[rt.L_HEEL, rt.L_BIG_TOE, rt.L_SMALL_TOE]] = (540.0, 900.0)
        x = 540.0 + sum(1.2 * 200.0 * (1.0 - 0.5 * k / (count - 1)) / 30.0 for k in range(i))
        person.keypoints[[rt.R_HEEL, rt.R_BIG_TOE, rt.R_SMALL_TOE]] = (x, 900.0)
        people.append(person)
    plant = rt.foot_plant(people, times)
    assert np.all(plant[5:-5, 1] == 0.0), "a stepping foot far away is still stepping"
    assert np.all(plant[:, 0] == 1.0)


def test_an_unseen_foot_or_absent_person_is_not_planted() -> None:
    times = np.arange(4) / 30.0
    people: list[PersonPose | None] = [_person(np.array([[500.0, 1100.0], [580.0, 1100.0]])) for _ in range(4)]
    people[2] = None
    hidden = people[0]
    assert hidden is not None
    hidden.scores[rt.R_HEEL] = 0.1
    plant = rt.foot_plant(people, times)
    assert plant[2].tolist() == [0.0, 0.0]
    assert plant[0, 1] == 0.0


def test_the_feet_slope_where_they_stand_is_measured_as_the_bias() -> None:
    kp, scores = _wide_stance_with_sloped_feet(splay_deg=0.0, slope_deg=9.0)
    cam = np.stack([kp[:, 1], -kp[:, 2], -kp[:, 0]], axis=1).astype(np.float32)   # pelvis frame -> camera axes
    person = PersonPose(keypoints=np.zeros((K, 2), np.float32), scores=scores.astype(np.float32),
                        bbox=(0, 0, 1, 1), bbox_score=1.0, keypoints_3d=cam)
    to_world = camera_to_world(np.array([0.0, -1.0, 0.0]))
    planted = np.ones((12, 2))
    assert np.degrees(rt.foot_bias([person] * 12, planted, to_world)) == pytest.approx(-9.0, abs=0.5)
    assert rt.foot_bias([person] * 3, planted[:3], to_world) == 0.0            # too few to trust


def test_a_moving_foots_pitch_is_capped() -> None:
    """A foot pointing at the camera mid-step lifts as nearly all depth; on the clip it asked for 87 degrees."""
    kp, scores = _wide_stance_with_sloped_feet(splay_deg=5.0, slope_deg=80.0)
    goals = RETARGET.targets(kp, scores, G1.forward(np.zeros(29)), plant=(0.0, 0.0))
    toe_from_heel = goals["l_toe"][0] - goals["l_heel"][0]
    pitch = np.degrees(np.arctan2(-toe_from_heel[2], np.linalg.norm(toe_from_heel[:2])))
    assert 29.0 < pitch < 31.0, f"the target asks for {pitch:.0f} degrees toes down"


def _clip_frame(index: int, kp: np.ndarray, scores: np.ndarray) -> PoseFrame:
    """A pelvis-frame human, seen by a camera it faces."""
    cam = np.stack([kp[:, 1], -kp[:, 2], -kp[:, 0]], axis=1)
    person = PersonPose(
        keypoints=(cam[:, :2] * 400 + np.array([540.0, 960.0])).astype(np.float32),
        scores=scores.astype(np.float32), bbox=(0, 0, 1, 1), bbox_score=1.0, track_id=0,
        keypoints_3d=cam.astype(np.float32),
    )
    return PoseFrame(frame_index=index, timestamp_s=index / 30.0, image_size=(1080, 1920), people=(person,))


def test_an_arm_that_reached_past_the_shoulders_range_comes_back_down() -> None:
    """The reference clip at 5.9 s: an arm across the chest, beyond the G1's shoulder roll, then lowered.

    Solved from the previous frame alone, the robot's arm stayed wound up at its
    shoulder limits for over a second after the dancer's arm came down.
    """
    standing, scores = _standing()
    scores[[rt.L_HAND_ROOT, rt.L_MIDDLE_MCP]] = 0.0
    frames = []
    for i in range(45):
        kp = standing.copy()
        if i < 15:                                       # sweep the left arm 130 degrees across, level
            f = min(1.0, (i + 1) / 8)
            a, e = np.radians(130.0 * f), np.radians(-90.0 * (1 - f))
            reach = np.array([np.cos(a) * np.cos(e), -np.sin(a) * np.cos(e), np.sin(e)])
            kp[rt.L_ELBOW] = kp[rt.L_SHOULDER] + 0.25 * reach
            kp[rt.L_WRIST] = kp[rt.L_SHOULDER] + 0.5 * reach
        frames.append(_clip_frame(i, kp, scores))
    motion = RETARGET.retarget(tuple(frames))
    poses = G1.forward(motion.q[-1])
    upper = _direction(poses, "l_shoulder", "l_elbow")
    assert np.degrees(np.arccos(-upper[2])) < 30.0, "the arm is still wound up after the dancer lowered it"


# ------------------------------------------------------- the robot's own body


def _arm_across(direction: tuple[float, float, float]) -> tuple[np.ndarray, np.ndarray]:
    """A standing human with the left arm straight out along ``direction`` from the shoulder."""
    kp, scores = _standing()
    reach = np.asarray(direction) / np.linalg.norm(direction)
    kp[rt.L_ELBOW] = kp[rt.L_SHOULDER] + 0.25 * reach
    kp[rt.L_WRIST] = kp[rt.L_SHOULDER] + 0.5 * reach
    scores[[rt.L_HAND_ROOT, rt.L_MIDDLE_MCP]] = 0.0
    return kp, scores


@pytest.mark.parametrize("plant", [(0.0, 0.0), (1.0, 1.0)])
def test_each_targets_jacobian_is_how_its_miss_changes(plant: tuple[float, float]) -> None:
    """Exact, including for goals hung from the robot itself — an arm's from its shoulder, a foot's from its ankle.

    Levered from the waist joint rather than the shoulder, the arm's rows told
    the waist that turning would close a miss that turns with it; on the
    reference clip the torso swung 37 degrees in a frame.
    """
    rng = np.random.default_rng(7)
    kp, scores = _arm_across((0.2, -1.0, -0.3))
    q = rng.uniform(G1.lower, G1.upper) * 0.3
    bias, eps = 0.05, 1e-6

    def miss(q_at: np.ndarray) -> dict[str, np.ndarray]:
        poses, axes, origins = G1.forward_with_axes(q_at)
        goals = RETARGET.targets(kp, scores, poses, plant, bias)
        return {name: row[1] for name, row in RETARGET.target_rows(goals, poses, axes, origins, plant).items()}

    poses, axes, origins = G1.forward_with_axes(q)
    rows = RETARGET.target_rows(RETARGET.targets(kp, scores, poses, plant, bias), poses, axes, origins, plant)
    assert {"l_elbow", "l_wrist", "l_toe"} <= rows.keys()
    for j in range(29):
        step = np.zeros(29)
        step[j] = eps
        ahead, behind = miss(q + step), miss(q - step)
        for name, (jac, _, _) in rows.items():
            if not jac[:, j].any():
                continue                                 # a joint this target is not allowed to move
            moved = -(ahead[name] - behind[name]) / (2 * eps)
            assert np.allclose(jac[:, j], moved, atol=1e-5), f"{name} / {G1.joint_names[j]}"


def test_an_arm_reaching_through_the_chest_goes_round_it() -> None:
    """On the G1's shorter arms and 15 cm-deep chest, a dancer's arm across the body points into it."""
    kp, scores = _arm_across((0.0, -1.0, 0.0))
    q = np.zeros(29)
    for _ in range(10):
        q, _ = RETARGET.solve(kp, scores, q)
    assert RETARGET.intrusion(q) < rt.CLEARANCE_M, "an arm sphere is inside the body"
    poses = G1.forward(q)
    elbow = (np.linalg.inv(poses["torso_link"]) @ poses["left_elbow_link"][:, 3])[:3]
    assert elbow[0] > 0.084, "the elbow is not in front of the chest"     # the torso mesh's front


def test_an_arm_left_in_the_body_is_moved_out_by_the_arm_alone() -> None:
    q = np.zeros(29)
    q[G1.index("left_shoulder_pitch_joint")] = -0.5
    q[G1.index("left_shoulder_roll_joint")] = -0.9                       # swung in, through the torso
    q[G1.index("left_elbow_joint")] = 1.0
    assert RETARGET.intrusion(q) > 0.05
    cleared = RETARGET.settle(q)
    assert RETARGET.intrusion(cleared) <= rt.CLEARANCE_M
    # The arms only: the left one out of the torso, the right one out of the
    # way of the left's 26 cm Inspire hand. Never the waist or a leg.
    arms = [j for j, name in enumerate(G1.joint_names) if any(k in name for k in ("shoulder", "elbow", "wrist"))]
    others = np.setdiff1d(np.arange(29), arms)
    np.testing.assert_array_equal(cleared[others], q[others])


def test_a_joint_that_would_jump_is_held_to_the_speed_limit() -> None:
    times = np.arange(6) / 30.0
    q = np.zeros((6, 3))
    q[3:, 0] = 1.0                                  # an arm joint jumps
    q[3:, 1] = 1.0                                  # so does a leg joint
    valid = np.array([True, True, True, True, False, True])
    out = limit_speed(q, valid, times, np.full(3, 3.0), np.array([True, False, False]))
    # 0.1 rad a frame; a frame without the person holds the pose as held back, and its gap counts twice
    np.testing.assert_allclose(out[:, 0], [0.0, 0.0, 0.0, 0.1, 0.1, 0.3])
    np.testing.assert_array_equal(out[:, 1], q[:, 1])


def _left_arm(**angles: float) -> np.ndarray:
    q = np.zeros(29)
    for joint, angle in angles.items():
        q[G1.index(f"left_{joint}_joint")] = angle
    return q


def test_a_hand_in_the_body_is_turned_out_by_its_wrist_alone() -> None:
    """As for its target. Pushed out by the whole arm, a hand turned to the chest swung the arm behind the back."""
    q = _left_arm(shoulder_pitch=-0.6, shoulder_yaw=-1.0, wrist_pitch=-1.5, wrist_yaw=-1.5)
    poses, axes, origins = G1.forward_with_axes(q)
    rubber = Retargeter(G1, hands="rubber")       # the long Inspire hand also meets the other arm here
    assert rubber.intrusion(q) > 0.05
    rows = rubber._keep_out_rows(poses, axes, origins)[0]
    moved = {G1.joint_names[j] for j in np.flatnonzero(np.abs(rows).sum(axis=0))}
    assert moved and all(name.startswith("left_wrist_") for name in moved), moved


def test_two_arms_in_each_other_are_pushed_apart_by_both_arms() -> None:
    """The Inspire hand is 26 cm long: reaching across the chest, it meets the other arm."""
    q = _left_arm(shoulder_pitch=-0.6, shoulder_yaw=-1.0, wrist_pitch=-1.5, wrist_yaw=-1.5)
    poses, axes, origins = G1.forward_with_axes(q)
    centres = RETARGET._sphere_centres(poses)
    assert RETARGET._arm_contacts(centres), "the left hand is against the right arm"
    settled = RETARGET.settle(q)
    assert not RETARGET._arm_contacts(RETARGET._sphere_centres(G1.forward(settled)))
    moved = {G1.joint_names[j] for j in np.flatnonzero(settled != q)}
    assert any(name.startswith("right_") for name in moved), "the other arm makes way too"
    assert all(any(k in name for k in ("shoulder", "elbow", "wrist")) for name in moved), moved


def test_the_hands_are_a_choice_and_an_unknown_one_is_refused() -> None:
    assert Retargeter(G1).hands == "inspire"
    with pytest.raises(ValueError, match="inspire"):
        Retargeter(G1, hands="dex3")


def _arm_clip(directions: list[tuple[float, float, float]]) -> tuple[PoseFrame, ...]:
    standing, scores = _standing()
    scores[[rt.L_HAND_ROOT, rt.L_MIDDLE_MCP]] = 0.0
    frames = []
    for i, direction in enumerate(directions):
        kp = standing.copy()
        reach = np.asarray(direction) / np.linalg.norm(direction)
        kp[rt.L_ELBOW] = kp[rt.L_SHOULDER] + 0.25 * reach
        kp[rt.L_WRIST] = kp[rt.L_SHOULDER] + 0.5 * reach
        frames.append(_clip_frame(i, kp, scores))
    return tuple(frames)


def test_an_arm_flung_overhead_is_held_to_the_speed_budget() -> None:
    motion = RETARGET.retarget(_arm_clip([(0.0, 0.2, -1.0)] * 10 + [(0.0, 0.2, 1.0)] * 15))
    report = speed_report(motion, np.array([joint.velocity for joint in G1.actuated]))
    assert report.worst_fraction <= rt.ARM_SPEED_LIMIT + 1e-6, f"{report.worst_joint} at {report.worst_fraction:.0%}"


def test_no_arm_is_left_in_the_body_by_smoothing_between_clear_poses() -> None:
    """Whatever each frame's solve gives: the reference clip's elbow sank 5.6 cm in between two clear frames."""
    forward = _left_arm(shoulder_pitch=-1.4, shoulder_roll=-0.2, elbow=1.5)
    back = _left_arm(shoulder_pitch=1.0, shoulder_roll=-0.2, elbow=1.5)
    assert RETARGET.intrusion(forward) == RETARGET.intrusion(back) == 0.0
    assert RETARGET.intrusion((forward + back) / 2) > 0.035

    class Alternating(Retargeter):
        calls = 0

        def solve(self, *args: object, **kwargs: object) -> tuple[np.ndarray, float]:
            self.calls += 1
            return (forward if (self.calls // 3) % 2 else back), 0.0

    motion = Alternating(G1).retarget(_arm_clip([(0.0, 0.0, -1.0)] * 24))
    assert max(RETARGET.intrusion(q) for q in motion.q) <= rt.CLEARANCE_M


def test_each_frame_records_where_the_solve_aimed_and_the_dancer_beside_it() -> None:
    q_bent = np.zeros(29)
    q_bent[G1.joint_names.index("left_elbow_joint")] = 1.0
    q_bent[G1.joint_names.index("left_shoulder_pitch_joint")] = -0.8
    q_bent[G1.joint_names.index("waist_yaw_joint")] = 0.4     # arm targets hang from the turned shoulder
    q_bent[G1.joint_names.index("right_knee_joint")] = 0.6
    kp, scores = _human_from_robot(q_bent)
    frames = tuple(_clip_frame(i, kp, scores) for i in range(3))
    motion = Retargeter(G1, trajectory_sigma=0.0).retarget(frames)
    assert motion.targets is not None and motion.human is not None
    assert motion.targets.shape == (3, len(rt.TARGET_NAMES), 3)
    poses = G1.forward(motion.q[2])
    for name in ("l_wrist", "l_elbow", "r_ankle", "r_knee"):
        aimed = motion.targets[2, rt.TARGET_NAMES.index(name)]
        assert np.linalg.norm(aimed - _point(poses, name)) < 0.03, f"{name}: a reachable target is reached"
    human = motion.human[2]
    assert np.linalg.norm((human[rt.L_HIP] + human[rt.R_HIP]) / 2) < 1e-6, "hips' midpoint at the origin"
    assert np.isnan(human[30]).all(), "keypoints with no confidence are left out"


def test_a_foot_raised_too_high_is_brought_down_to_the_lift_limit_without_turning_the_hip() -> None:
    q = np.zeros(29)
    hip, knee = G1.index("left_hip_pitch_joint"), G1.index("left_knee_joint")
    q[hip], q[knee] = -1.6, 1.6                      # thigh well up, shin hanging: the foot 25+ cm up
    q[G1.index("left_ankle_pitch_joint")] = 0.0
    assert RETARGET.feet(q)[2] > rt.FOOT_LIFT_MAX_M + 0.05
    settled = RETARGET.settle(q)
    assert RETARGET.feet(settled)[2] <= rt.FOOT_LIFT_MAX_M + 1e-3
    assert _floor_tilts(settled) <= rt.FOOT_TILT_MAX_DEG + 1e-6, "the foot on the floor stays level"
    for name in ("left_hip_yaw_joint", "right_hip_yaw_joint"):
        assert settled[G1.index(name)] == q[G1.index(name)], "the foot's heading is left alone"


def test_the_solve_keeps_a_kicking_dancers_foot_within_the_lift_limit() -> None:
    standing, scores = _standing()
    kp = standing.copy()
    kp[rt.L_KNEE] = kp[rt.L_HIP] + np.array([0.45, 0.0, 0.0])          # thigh straight out in front
    kp[rt.L_ANKLE] = kp[rt.L_KNEE] + np.array([0.0, 0.0, -0.1])
    for toe in (rt.L_BIG_TOE, rt.L_SMALL_TOE):
        kp[toe] = kp[rt.L_ANKLE] + np.array([0.15, 0.0, -0.05])
    kp[rt.L_HEEL] = kp[rt.L_ANKLE] + np.array([-0.05, 0.0, -0.05])
    q = np.zeros(29)
    for _ in range(5):
        q, _ = RETARGET.solve(kp, scores, q)
    assert RETARGET.feet(RETARGET.settle(q))[2] <= rt.FOOT_LIFT_MAX_M + 1e-3


def test_the_dense_path_keeps_the_clip_frames_and_clears_the_poses_between() -> None:
    """An arm swung from in front to behind: the straight line between takes the forearm 2.9 cm into the hip."""
    forward = _left_arm(shoulder_pitch=-1.4, shoulder_roll=-0.2, shoulder_yaw=0.5, elbow=0.5)
    back = _left_arm(shoulder_pitch=1.0, shoulder_roll=-0.2, shoulder_yaw=0.5, elbow=0.5)
    assert max(RETARGET.intrusion(forward + t * (back - forward)) for t in np.linspace(0, 1, 11)) > 0.02
    q = np.array([forward, back])
    motion = RobotMotion(G1.joint_names, np.array([0.0, 1 / 30]), q, np.tile(np.eye(3), (2, 1, 1)),
                         np.full(2, 0.75), np.ones(2, dtype=bool), np.zeros(2), np.eye(3))
    path = RETARGET.dense_path(motion)
    assert len(path.q) > 2 and path.extras["clip_fps"] == pytest.approx(30.0)
    assert path.q[0] == pytest.approx(forward) and path.q[-1] == pytest.approx(back), "clip frames as they were"
    assert path.clip_time[0] == 0.0 and path.clip_time[-1] == pytest.approx(1 / 30)
    assert np.all(np.diff(path.clip_time) > 0)
    assert np.abs(np.diff(path.q, axis=0)).max() <= 2 * rt.DENSE_STEP_RAD + 1e-9
    assert path.extras["crossings"] == 0
    assert max(RETARGET.intrusion(x) for x in path.q[1:-1]) <= rt.CLEARANCE_M, "nothing between them in the body"


def test_a_crossing_with_no_smooth_way_round_is_counted_and_left_straight() -> None:
    a, b = _left_arm(elbow=0.3), _left_arm(elbow=1.3)
    motion = RobotMotion(G1.joint_names, np.array([0.0, 1 / 30]), np.array([a, b]), np.tile(np.eye(3), (2, 1, 1)),
                         np.full(2, 0.75), np.ones(2, dtype=bool), np.zeros(2), np.eye(3))

    class Jumpy(Retargeter):
        def settle(self, q: np.ndarray) -> np.ndarray:            # pushes some poses far away
            return q + (0.5 if q[G1.index("left_elbow_joint")] > 0.8 else 0.0)

    path = Jumpy(G1).dense_path(motion)
    assert path.extras["crossings"] == 1
    straight = a + np.outer(np.linspace(0, 1, len(path.q)), b - a)
    assert path.q == pytest.approx(straight), "the straight line, not a jump to slow down for"


# ------------------------------------------------------------------ the legs


def _crossed_knees(roll: float = 0.45) -> np.ndarray:
    """Both legs rolled inwards until the knees pass through each other ("knees inward", overdone)."""
    q = np.zeros(29)
    q[G1.index("left_hip_roll_joint")] = -roll
    q[G1.index("right_hip_roll_joint")] = roll
    q[G1.index("left_knee_joint")] = q[G1.index("right_knee_joint")] = 0.6
    q[G1.index("left_hip_pitch_joint")] = q[G1.index("right_hip_pitch_joint")] = -0.3
    return q


def test_the_hips_turn_no_further_than_a_persons() -> None:
    for side, outward in (("left", 1.0), ("right", -1.0)):
        j = G1.index(f"{side}_hip_yaw_joint")
        out, inward = sorted((RETARGET.lower[j] * outward, RETARGET.upper[j] * outward))[::-1]
        assert np.degrees(out) == pytest.approx(rt.HIP_YAW_OUT_DEG)
        assert np.degrees(-inward) == pytest.approx(rt.HIP_YAW_IN_DEG)
        assert G1.upper[j] > np.radians(150), "the robot's own range is wider: the limit is the retarget's"


def test_a_leg_wound_round_bends_its_knee_forward_again() -> None:
    """An Awa Odori clip at 13.6 s: a foot read toes backwards turned the hip round to 150 degrees.

    From there the knee could no longer bend forwards, and it stayed locked
    straight for 40 s while the dancer's was bent. Within a person's hip
    range, solving on from that pose bends the knee as the dancer does.
    """
    q_bent = np.zeros(29)
    q_bent[G1.index("right_hip_pitch_joint")] = -0.6
    q_bent[G1.index("right_knee_joint")] = 1.2
    kp, scores = _human_from_robot(q_bent)
    wound = np.zeros(29)
    wound[G1.index("right_hip_yaw_joint")] = np.radians(150.0)
    wound[G1.index("right_knee_joint")] = G1.lower[G1.index("right_knee_joint")]
    q, _ = RETARGET.solve(kp, scores, wound, iterations=40)
    assert abs(q[G1.index("right_hip_yaw_joint")]) <= np.radians(rt.HIP_YAW_OUT_DEG) + 1e-9
    assert q[G1.index("right_knee_joint")] > 0.8, "the knee bends forward when the dancer's does"


def test_knee_targets_that_cross_are_opened_to_where_the_legs_can_be() -> None:
    kp, scores = _human_from_robot(_crossed_knees())
    goals = RETARGET.targets(kp, scores, G1.forward(np.zeros(29)))
    assert goals["l_knee"][0][1] - goals["r_knee"][0][1] >= rt.LEG_TARGET_GAP_M["knee"] - 1e-9
    assert goals["l_ankle"][0][1] - goals["r_ankle"][0][1] >= rt.LEG_TARGET_GAP_M["ankle"] - 1e-9
    # Opened symmetrically, sideways only: each knee keeps its height and depth.
    plain = RETARGET.rest.hips["l"] + _unit(kp[rt.L_KNEE] - kp[rt.L_HIP]) * RETARGET.rest.lengths["l_thigh"]
    assert goals["l_knee"][0][[0, 2]] == pytest.approx(plain[[0, 2]])


def _unit(v: np.ndarray) -> np.ndarray:
    return v / np.linalg.norm(v)


def test_crossed_legs_are_solved_apart() -> None:
    """Solved, then settled, as the retarget does every frame: the legs apart, and both soles level.

    The solve levels a sole on the floor with its ankle alone, which, the knees
    rolled this far in, gets it to 12 degrees; ``settle`` may use the leg.
    """
    kp, scores = _human_from_robot(_crossed_knees())
    q, _ = RETARGET.solve(kp, scores, np.zeros(29), iterations=60)
    q = RETARGET.settle(q)
    _centres, contacts = RETARGET._leg_contacts(G1.forward(q))
    assert all(depth <= rt.CLEARANCE_M for _a, _b, _n, depth in contacts), "the legs are not in each other"
    assert _floor_tilts(q) <= rt.FOOT_TILT_MAX_DEG + 1e-6


def test_legs_left_in_each_other_are_moved_apart_at_the_hips_alone() -> None:
    q = _crossed_knees()
    assert RETARGET._leg_contacts(G1.forward(q))[1], "the knees are in each other"
    settled = RETARGET.settle(q)
    limit = rt.CLEARANCE_M - rt.SETTLE_BUFFER_M + 1e-3
    assert not [c for c in RETARGET._leg_contacts(G1.forward(settled))[1] if c[3] > limit]
    moved = {G1.joint_names[j] for j in np.flatnonzero(np.abs(settled - q) > 1e-12)}
    assert moved and all("hip_pitch" in name or "hip_roll" in name or "ankle" in name for name in moved), moved
    left, right = G1.index("left_hip_roll_joint"), G1.index("right_hip_roll_joint")
    assert settled[left] > q[left] and settled[right] < q[right], "each leg rolled outwards, never through"


def _floor_tilts(q: np.ndarray) -> float:
    """The steepest tilt of a sole on the floor (within ``FOOT_RAISED_FROM_M`` of the other's height), degrees."""
    poses = G1.forward(q)
    lows = {
        side: min(float((poses[f"{side}_ankle_roll_link"] @ np.append(c, 1.0))[2]) for c in rt.SOLE_CORNERS)
        for side in ("left", "right")
    }
    tilts = dict(zip(("left", "right"), RETARGET.feet(q)[:2], strict=True))
    return max(
        (tilts[side] for side, other in (("left", "right"), ("right", "left"))
         if lows[side] - lows[other] <= rt.FOOT_RAISED_FROM_M),
        default=0.0,
    )


def test_a_sole_on_the_floor_is_held_to_five_degrees_and_a_raised_one_is_not() -> None:
    assert rt.tilt_allowance(0.0) == pytest.approx(np.radians(5.0))
    assert rt.tilt_allowance(rt.FOOT_RAISED_FROM_M) == pytest.approx(np.radians(5.0))
    middle = rt.tilt_allowance((rt.FOOT_RAISED_FROM_M + rt.FOOT_RAISED_FREE_M) / 2)
    assert middle is not None and np.radians(5.0) < middle < np.radians(90.0)
    assert rt.tilt_allowance(rt.FOOT_RAISED_FREE_M) is None
    heights = np.linspace(0.0, rt.FOOT_RAISED_FREE_M - 1e-6, 200)
    allowed = np.array([rt.tilt_allowance(h) for h in heights], dtype=float)
    assert np.all(np.diff(allowed) >= -1e-12), "eased: never tighter as the foot rises"
    # A foot kicked back and pointed (ankle pitched 40 degrees), 13 cm up, under the lift limit: left as it is.
    q = np.zeros(29)
    q[G1.index("left_hip_pitch_joint")], q[G1.index("left_knee_joint")] = 0.2, 1.0
    q[G1.index("left_ankle_pitch_joint")] = 0.7
    assert rt.FOOT_RAISED_FREE_M < RETARGET.feet(q)[2] < rt.FOOT_LIFT_MAX_M
    settled = RETARGET.settle(q)
    assert settled[G1.index("left_ankle_pitch_joint")] == q[G1.index("left_ankle_pitch_joint")]


def test_the_lift_limit_is_a_setting() -> None:
    q = np.zeros(29)
    q[G1.index("left_hip_pitch_joint")], q[G1.index("left_knee_joint")] = -1.6, 1.6
    higher = Retargeter(G1, max_lift=0.30)
    assert higher.max_lift == 0.30
    assert higher.feet(higher.settle(q))[2] > rt.FOOT_LIFT_MAX_M + 0.05, "a 30 cm limit leaves a 25 cm lift"
    with pytest.raises(ValueError, match="max_lift"):
        Retargeter(G1, max_lift=-0.01)


@pytest.mark.parametrize("raised", [0.3, 1.6])
def test_a_lift_limit_of_zero_keeps_both_soles_on_the_floor(raised: float) -> None:
    """0: a raised foot is brought level with the other, within ``FOOT_LEVEL_M``, its sole still flat."""
    q = np.zeros(29)
    q[G1.index("left_hip_pitch_joint")], q[G1.index("left_knee_joint")] = -raised, raised
    flat = Retargeter(G1, max_lift=0.0)
    assert flat.feet(q)[2] > 0.01
    left, right, rise = flat.feet(flat.settle(q))
    assert rise <= rt.FOOT_LEVEL_M + 1e-4 and max(left, right) <= rt.FOOT_TILT_MAX_DEG + 0.5
    assert flat.feet(flat.settle(np.zeros(29)))[2] == pytest.approx(0.0, abs=1e-9), "level already: unchanged"


def test_a_stretch_stuck_on_the_floor_may_lift_a_foot_by_the_least_slack_only_below_two_cm() -> None:
    """``FOOT_LIFT_SLACK_M``: the slack raises the limit while it is set, and is never offered at 2 cm and up."""
    q = np.zeros(29)
    q[G1.index("left_hip_pitch_joint")], q[G1.index("left_knee_joint")] = -0.3, 0.3
    flat = Retargeter(G1, max_lift=0.0)
    rise = flat.feet(q)[2]
    assert rt.FOOT_LIFT_SLACK_M[0] < rise < rt.FOOT_LIFT_SLACK_M[-1] - 0.002
    assert any(side == "lift" for side, *_ in flat._foot_limits(G1.forward(q)))
    flat._lift_slack = rt.FOOT_LIFT_SLACK_M[-1]
    assert not any(side == "lift" and past > 0 for side, _d, _push, past in flat._foot_limits(G1.forward(q)))
    assert list(rt.FOOT_LIFT_SLACK_M) == sorted(rt.FOOT_LIFT_SLACK_M) and rt.FOOT_LIFT_SLACK_M[-1] <= 0.02
