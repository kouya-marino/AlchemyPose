"""Human 3D keypoints -> the G1's 29 joint angles, frame by frame.

**What is matched.** Not positions — a dancer and a 1.3 m robot have different
limbs — but *directions*. Each human chain is rebuilt on the robot's own link
lengths from the robot's own hips and shoulders: the robot's knee target is its
hip plus the human thigh's direction times the robot's thigh length, its ankle
target that knee target plus the human shin's direction times the robot's shin,
and so on out to the elbows, wrists and hands. Rigid end segments are matched
as frames, not as loose directions: the torso by its up and across axes, each
foot by its heel-to-toe line and the edges of its sole, hung from the robot's
own ankle so they ask for the foot's angle alone. A foot still in the image is
planted and held level (``foot_plant``).

**Frames.** The human 3D is root-relative OpenCV camera space. It is turned into
a world frame — x forward, y left, z up, the robot's convention — by a proper
rotation (determinant +1; a reflection would match every direction and swap
left for right). "Up" is estimated once per clip as the median direction from
the ankles to the shoulders, because a low phone camera's "down" is not
gravity. The pelvis gets a frame each instant — z up, y along the hips, x
forward — whose heading is 1€-smoothed, because a 20 cm hip baseline is a noisy
compass. Joint angles are solved in that pelvis frame, so they do not depend on
which way the dancer faces; the facing goes into the root pose.

**Solving.** Per frame, a few iterations of damped least squares on the stacked
point errors, each step bounded and clamped to the joint limits, warm-started
from the previous frame. The Jacobian is exact (``axis x (p - o)`` per joint).
A target fades in with its keypoints' confidence rather than switching on at a
threshold, since a target that blinks on and off between frames is a jump. A
few joints are regularised where the targets leave them free — see
``JOINT_REGULARISATION`` and the shoulder-twist hold.

**The robot's own body.** Directions rebuilt on the G1's shorter arms point an
arm reaching across a dancer's chest into the robot's deeper one, so each
forearm and hand (``ARM_SPHERES``) is pushed out of the torso, hips and thighs
(``BODY_SHAPES``) by its own arm's joints; after the trajectory smoothing, any
frame left touching is moved out again. An arm kept out of the body cannot take
the short way through it, so an arm joint is held to ``ARM_SPEED_LIMIT`` of its
motor's speed from frame to frame — before that final push, which can exceed it.

**What it is not.** Kinematics only: nothing here knows mass, balance, contact
forces or motor torque, and nothing here talks to a robot. A matched pose can
still be one the G1 cannot hold; :func:`speed_report` flags motion too fast for
its motors, and training a policy in simulation is what makes a motion
balanceable.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np
from numpy.typing import NDArray

from alchemypose.core.schema import PersonPose, PoseFrame, Space
from alchemypose.core.smoothing import OneEuroFilter
from alchemypose.robot.urdf import Robot

F64 = NDArray[np.float64]
#: Confidences arrive as float32 from the engine; anything floating will do.
Scores = NDArray[np.floating[Any]]

#: COCO-WholeBody indices used here.
L_SHOULDER, R_SHOULDER, L_ELBOW, R_ELBOW, L_WRIST, R_WRIST = 5, 6, 7, 8, 9, 10
L_HIP, R_HIP, L_KNEE, R_KNEE, L_ANKLE, R_ANKLE = 11, 12, 13, 14, 15, 16
L_BIG_TOE, L_SMALL_TOE, L_HEEL, R_BIG_TOE, R_SMALL_TOE, R_HEEL = 17, 18, 19, 20, 21, 22
L_HAND_ROOT, L_MIDDLE_MCP, R_HAND_ROOT, R_MIDDLE_MCP = 91, 100, 112, 121

#: A target's weight ramps from 0 at ``SCORE_FLOOR`` to full at ``SCORE_FULL``
#: (the smallest of its keypoints' confidences). On the reference clip, a hard
#: 0.3 cut-off let the right arm's targets blink on and off at frames 176-177,
#: and the arm jumped each time.
SCORE_FLOOR = 0.2
SCORE_FULL = 0.4
#: The confidence below which a keypoint is not trusted at all (scale, up).
MIN_SCORE = 0.3

#: Robot points, as (link, offset in that link's frame). The foot and hand
#: offsets were read off the meshes' bounds: the G1's sole is 3.5 cm under the
#: ankle-roll frame, its toe 14.2 cm in front, its heel 6.6 cm behind. The
#: wrist point is the wrist-*pitch* joint centre, which is rigid on the
#: forearm; the wrist-yaw origin moves 2 cm when the wrist pitches.
G1_POINTS: dict[str, tuple[str, tuple[float, float, float]]] = {
    "l_knee": ("left_knee_link", (0.0, 0.0, 0.0)),
    "r_knee": ("right_knee_link", (0.0, 0.0, 0.0)),
    "l_ankle": ("left_ankle_roll_link", (0.0, 0.0, 0.0)),
    "r_ankle": ("right_ankle_roll_link", (0.0, 0.0, 0.0)),
    "l_toe": ("left_ankle_roll_link", (0.142, 0.0, -0.035)),
    "r_toe": ("right_ankle_roll_link", (0.142, 0.0, -0.035)),
    "l_heel": ("left_ankle_roll_link", (-0.066, 0.0, -0.035)),
    "r_heel": ("right_ankle_roll_link", (-0.066, 0.0, -0.035)),
    # Mid-sole, at each edge: the heel and toe lie on one line, which leaves the
    # foot free to roll about it; these two set the roll.
    "l_edge_left": ("left_ankle_roll_link", (0.038, 0.038, -0.035)),
    "l_edge_right": ("left_ankle_roll_link", (0.038, -0.038, -0.035)),
    "r_edge_left": ("right_ankle_roll_link", (0.038, 0.038, -0.035)),
    "r_edge_right": ("right_ankle_roll_link", (0.038, -0.038, -0.035)),
    "l_shoulder": ("left_shoulder_pitch_link", (0.0, 0.0, 0.0)),
    "r_shoulder": ("right_shoulder_pitch_link", (0.0, 0.0, 0.0)),
    "l_elbow": ("left_elbow_link", (0.0, 0.0, 0.0)),
    "r_elbow": ("right_elbow_link", (0.0, 0.0, 0.0)),
    "l_wrist": ("left_wrist_pitch_link", (0.0, 0.0, 0.0)),
    "r_wrist": ("right_wrist_pitch_link", (0.0, 0.0, 0.0)),
    "l_hand": ("left_rubber_hand", (0.10, 0.0, 0.01)),
    "r_hand": ("right_rubber_hand", (0.10, 0.0, 0.01)),
}
#: The four corners of each sole, in the ankle-roll frame, from the foot mesh's
#: bounds. The floor height uses all four: with the ankle rolled, an edge of the
#: 7.6 cm-wide sole dips below the centreline, and MuJoCo put a centreline-only
#: estimate 4.3 cm under the floor.
SOLE_CORNERS: tuple[tuple[float, float, float], ...] = (
    (0.142, 0.038, -0.035), (0.142, -0.038, -0.035), (-0.066, 0.038, -0.035), (-0.066, -0.038, -0.035),
)
_SOLE_LINKS = ("left_ankle_roll_link", "right_ankle_roll_link")
_SOLE_CORNERS_H = tuple(np.append(corner, 1.0) for corner in SOLE_CORNERS)

#: Hip joint frames: where the robot's legs start.
_HIPS = {"l": "left_hip_pitch_link", "r": "right_hip_pitch_link"}
#: The pivot the torso turns about (the waist joints sit at the pelvis origin).
_WAIST = "waist_yaw_link"

#: How far the retargeted hips may turn the leg about its own axis, degrees:
#: out (toes and knee away from the body) and in. A hip's range, with 10-15
#: degrees more outwards for the shin's twist, which the G1's knee lacks. The
#: SMPL-X fit of an Awa Odori clip, knees turned well out, stays within 36.
HIP_YAW_OUT_DEG = 60.0
HIP_YAW_IN_DEG = 45.0

#: Per-joint regularisation, by name fragment: (pull towards the previous
#: frame, pull towards zero), each on the scale of a joint's Jacobian term (a
#: 10 cm lever is about 0.01). The wrists' three joints chase one noisy hand
#: point, so the answer is not unique; left free, they flailed at 24 rad/s on
#: the reference clip. A gentle pull keeps the waist upright when the torso
#: targets are weak.
JOINT_REGULARISATION: dict[str, tuple[float, float]] = {
    "wrist": (0.02, 0.005),
    "waist": (0.0, 0.005),
}
#: Shoulder yaw is a twist about the upper arm, which only the elbow's bend
#: reveals: with the arm straight it moves nothing the targets can see. So it is
#: held to the previous frame in proportion to how straight the *human* arm is —
#: free when bent, firmly held as it straightens — rather than by a constant
#: pull that would freeze it when bent too.
TWIST_HOLD = 0.05
TWIST_FREE_BELOW_DEG = 140.0
TWIST_HELD_ABOVE_DEG = 170.0

#: How much each kind of target counts.
WEIGHTS = {
    "knee": 1.0, "ankle": 1.0, "toe": 0.5, "heel": 0.5, "edge_left": 0.5, "edge_right": 0.5,
    "shoulder": 1.5, "elbow": 1.0, "wrist": 1.0, "hand": 0.15,
}

#: End segments are their own joints' job. A hand target may move only the
#: wrist joints, a toe or heel target only the ankles: otherwise a hand the
#: wrists cannot point (they are regularised) drags the whole arm to make up
#: for it — on a reachable test pose, 13 degrees of forearm error.
END_SEGMENT_JOINTS: dict[str, str] = {
    "hand": "wrist", "toe": "ankle", "heel": "ankle", "edge_left": "ankle", "edge_right": "ankle",
}
#: The foot's own points. A *planted* foot is the exception to the rule above:
#: its points may move the whole leg to keep the sole level, because a G1 ankle
#: rolls only 15 degrees each way and in a wide stance it cannot keep the sole
#: flat on its own — on the reference clip ankle roll sat at its limit in 37%
#: of frames.
FOOT_PARTS = ("toe", "heel", "edge_left", "edge_right")

#: A foot is planted when its heel and toes are still in the image: below
#: ``PLANT_STILL`` torso lengths per second it is fully planted, above
#: ``PLANT_MOVING`` not at all, in between partly. The 2D image is used, not
#: the lifted height: under a low camera the nearer foot always lifts lower.
#: On the reference clip, still feet move under 0.5 and stepping feet over 1.5.
PLANT_STILL = 0.4
PLANT_MOVING = 1.0
#: A foot more than this above the other (metres, a fitted body's world only)
#: is not planted however still it is: it is held up, not standing.
PLANT_RAISED_M = 0.05
#: How much more a fully planted foot's *level* counts than a moving foot's
#: points. A flat planted sole and the human leg's angle cannot both be met
#: when the stance is wider than the G1's ankle can roll; this settles it for
#: the sole, and the robot stands a little narrower. Large, because the level
#: is read off points 4-7 cm from the ankle: 8 degrees of tilt moves them 5 mm,
#: the size of an ordinary knee miss. From 16 up, the reference clip's planted
#: soles stop changing (median tilt 0.5 degrees, against 24 in 4.1.0).
PLANTED_FOOT_WEIGHT = 64.0
#: From this much planted on, a foot may move the whole leg to stay level.
PLANTED = 0.5
#: The steepest a moving foot is pitched, toes up or down, after the clip's
#: foot bias is taken out. The lifted heel-to-toe line of a foot pointing at
#: the camera is nearly all depth, and on the reference clip it asked for 50 to
#: 87 degrees, toes down, on feet a step from the floor.
FOOT_PITCH_MAX = np.radians(30.0)
#: A shoulder joint this close to a limit (radians) prompts a second solve
#: from the arms at rest (see ``Retargeter.retarget``).
PINNED = 0.02
#: The fresh solve replaces the warm one only when clearly closer — by both a
#: fraction and a distance. Taken whenever merely closer, it flipped an arm
#: between near-equal poses frame to frame where the wrist was barely seen,
#: swinging shoulder yaw at 64% of motor speed.
RESTART_KEEP = 0.85
RESTART_GAIN_M = 0.01
#: Planted feet needed before their median slope is trusted as the bias.
FOOT_BIAS_SAMPLES = 10

#: The largest change any joint may make in one solver iteration, radians.
#: Twelve bounded steps a frame still allow 3 rad of motion per frame, and the
#: bound keeps a single iteration from leaping to a different arm configuration.
MAX_STEP = 0.25

#: The G1's body as the arms must see it: rounded boxes, each as (link, lower
#: corner, upper corner, corner radius) in that link's frame, metres, fitted to
#: the extents of the MJCF's collision meshes (the torso a little narrower than
#: its 10.8 cm half-width at the shoulders, which it keeps only there). The
#: dancer's directions, rebuilt on the robot's shorter arms and 15 cm-deep
#: chest, put an arm reaching across the body *inside* it: on the reference
#: clip the elbow's own target lay 5 cm inside the torso at 5.7-5.9 s, and the
#: elbow sank 10 cm in.
BODY_SHAPES: tuple[tuple[str, tuple[float, float, float], tuple[float, float, float], float], ...] = (
    ("torso_link", (-0.067, -0.100, -0.009), (0.084, 0.100, 0.300), 0.03),
    # The head, fixed to the torso, from its mesh's extents in the torso frame:
    # an Inspire thumb reached 6 cm into it on a dance tutorial clip.
    ("torso_link", (-0.062, -0.078, 0.281), (0.078, 0.078, 0.487), 0.06),
    ("pelvis", (-0.058, -0.068, -0.152), (0.061, 0.068, -0.028), 0.02),
    *(
        shape
        for side, lo_y, hi_y in (("left", 0.0, 0.099), ("right", -0.099, 0.0))
        for shape in (
            # The hip joint's housing, beside the pelvis, from its mesh: a hand
            # hanging by the hip went 7.8 cm into it on the reference clip.
            (f"{side}_hip_pitch_link", (-0.042, lo_y, -0.080), (0.040, hi_y, 0.037), 0.02),
            (f"{side}_hip_roll_link", (-0.026, -0.049, -0.124), (0.080, 0.049, 0.046), 0.02),
            (f"{side}_hip_yaw_link", (-0.127, -0.045, -0.226), (0.052, 0.045, 0.0), 0.03),
            (f"{side}_knee_link", (-0.040, -0.036, -0.315), (0.064, 0.036, 0.040), 0.02),
        )
    ),
)
#: Each arm as spheres (link suffix, centre in that link's frame, radius,
#: part), shoulder to wrist; the hand's spheres are in ``HAND_SPHERES``. The
#: sign of each y is the left arm's; the right arm's is mirrored. The upper
#: arm's sphere sits below the shoulder joint, where its link pressed into the
#: torso's side up to 3 cm in MuJoCo when an arm swept across the chest; the
#: forearm reached the torso first on the reference clip.
ARM_SPHERES: tuple[tuple[str, tuple[float, float, float], float, str], ...] = (
    # The shoulder itself (the collision cylinders of the pitch and roll
    # links), against the other arm only: it is fixed beside the torso. A
    # hand reaching across to the other shoulder put its thumb 2.8 cm in.
    ("shoulder_pitch_link", (0.0, 0.04, -0.01), 0.035, "shoulder"),
    ("shoulder_roll_link", (-0.004, 0.006, -0.053), 0.033, "shoulder"),
    ("shoulder_yaw_link", (0.0, 0.0, -0.035), 0.03, "upper"),
    ("elbow_link", (0.0, 0.0, 0.0), 0.03, "fore"),
    ("elbow_link", (0.07, 0.0, 0.0), 0.03, "fore"),
    ("wrist_roll_link", (0.03, 0.0, 0.0), 0.03, "fore"),
    ("wrist_yaw_link", (0.01, 0.0, 0.0), 0.03, "fore"),
)
#: The hand on the end of each arm, as spheres (link suffix, centre, radius).
#: ``"inspire"`` is the Inspire RH56DFQ that many G1s carry, fingers open,
#: fitted to the collision meshes of Unitree's
#: ``g1_29dof_rev_1_0_with_inspire_hand_DFQ.urdf`` (``unitree_ros`` at the
#: same commit as the model, BSD-3-Clause): a palm 14 cm long, 8 cm across and
#: 5 cm thick from 4 cm past the wrist-yaw joint, fingers to 26 cm, and the
#: thumb standing 12 cm off the palm. ``"rubber"`` is the stub hand the drawn
#: model ends in.
HAND_SPHERES: dict[str, tuple[tuple[str, tuple[float, float, float], float], ...]] = {
    "inspire": (
        *(("wrist_yaw_link", (x, 0.0, z), 0.028) for x in (0.065, 0.11, 0.155) for z in (-0.016, 0.012)),
        *(("wrist_yaw_link", (x, 0.0, z), 0.024) for x in (0.195, 0.235) for z in (-0.018, 0.012)),
        ("wrist_yaw_link", (0.105, -0.02, 0.04), 0.02),
        ("wrist_yaw_link", (0.13, -0.025, 0.07), 0.02),
        ("wrist_yaw_link", (0.155, -0.03, 0.10), 0.02),
    ),
    "rubber": (
        ("rubber_hand", (0.035, -0.012, 0.01), 0.035),
        ("rubber_hand", (0.095, -0.012, 0.01), 0.035),
    ),
}
HANDS = tuple(HAND_SPHERES)
_LEFT = np.array([0.0, 1.0, 0.0])
#: The least sideways distance, metres, between the left and right knee
#: targets and between the ankle targets: about where the robot's knee
#: spheres (and ankle spheres) touch, plus the clearance. Closer, the
#: targets ask for legs through each other (see ``Retargeter._keep_legs_apart``).
LEG_TARGET_GAP_M = {"knee": 0.13, "ankle": 0.09}
#: Each leg as spheres (link suffix, centre in that link's frame, radius),
#: fitted to the leg meshes: the radius is the 90th percentile of each slab's
#: vertices about the line from the joint to the next. Against the other leg
#: only. Unchecked, the knees and thighs of an Awa Odori "knees inward" step
#: went up to 8.3 cm into each other in 37% of frames. Standing, the two legs
#: are 11 cm apart.
LEG_SPHERES: tuple[tuple[str, tuple[float, float, float], float], ...] = (
    ("hip_yaw_link", (-0.015, 0.0, -0.020), 0.060),
    ("hip_yaw_link", (-0.026, 0.0, -0.068), 0.060),
    ("hip_yaw_link", (-0.034, 0.0, -0.117), 0.050),
    ("hip_yaw_link", (-0.053, 0.0, -0.162), 0.056),
    ("knee_link", (0.013, 0.0, -0.038), 0.055),
    ("knee_link", (-0.005, 0.0, -0.113), 0.054),
    ("knee_link", (0.016, 0.0, -0.188), 0.041),
    ("knee_link", (0.003, 0.0, -0.263), 0.032),
    ("ankle_roll_link", (-0.030, 0.0, -0.012), 0.035),
    ("ankle_roll_link", (0.040, 0.0, -0.012), 0.035),
    ("ankle_roll_link", (0.110, 0.0, -0.015), 0.032),
)
#: An arm sphere this close to the body (metres) is pushed away, in proportion
#: to how far inside this distance it is, so the push fades in before contact
#: rather than switching on at it.
CLEARANCE_M = 0.015
#: How much that push counts against the arm's targets: a target pulling the
#: elbow 5 cm into the chest leaves it about 1 mm in.
KEEP_OUT_WEIGHT = 50.0
#: The most iterations a frame may take while an arm is still inside the body.
KEEP_OUT_ITERATIONS = 40
#: How far a sole on the floor may tilt from level, and how far one foot may
#: lift above the other: a real G1 stands badly on a foot on its edge. A sole is
#: pushed back from ``FOOT_TILT_PUSH_DEG`` so that it stops before
#: ``FOOT_TILT_MAX_DEG``; a foot from ``max_lift`` less ``FOOT_LIFT_PUSH_GAP_M``.
#: On three dance clips soles tilted up to 39, 27 and 85 degrees before 4.3.0
#: limited them to 10; 4.8.0 holds a foot on the floor to 5.
FOOT_TILT_MAX_DEG = 5.0
FOOT_TILT_PUSH_DEG = 3.5
#: A raised foot balances nothing, so its tilt is limited less the higher it
#: is: as a foot on the floor up to ``FOOT_RAISED_FROM_M`` above the other,
#: not at all from ``FOOT_RAISED_FREE_M``, eased in between. On an Awa Odori
#: clip the 10-degree rule held the kicking foot at its limit in 58% of frames,
#: and the foot on the floor never.
FOOT_RAISED_FROM_M = 0.03
FOOT_RAISED_FREE_M = 0.08
#: The default for ``Retargeter.max_lift``, and how far below it the push starts.
FOOT_LIFT_MAX_M = 0.15
FOOT_LIFT_PUSH_GAP_M = 0.01
#: ``max_lift`` 0 keeps both soles on the floor: level within this, since a
#: solve cannot hold two heights exactly equal. Below ``FOOT_LIFT_PUSH_GAP_M``
#: the push starts at once, whenever one foot is higher at all.
FOOT_LEVEL_M = 0.002
#: Below the last of these, a leg that must swing round the other between two
#: clip frames, with no way round on the floor, may lift its foot by the first
#: of them that finds one, for that stretch alone (``dense_path``). On an Awa
#: Odori clip held to 0 cm, the right leg stepped round the left lifting 4 mm.
FOOT_LIFT_SLACK_M = (0.005, 0.01, 0.02)
#: A sole's tilt counts in the solve as the movement of a point this far from
#: the ankle, so that its weight compares with the arms' keep-out in metres.
FOOT_LEVER_M = 0.1
#: ``Retargeter.settle`` brings a sole this far inside ``FOOT_TILT_MAX_DEG``.
FOOT_SETTLE_INSIDE_DEG = 0.5
#: ``Retargeter.settle`` keeps every arm sphere this far from the body and the
#: other arm, metres: it moves a sphere closer than this to just past it, and
#: leaves one further away alone — one line for both, so that a frame just
#: inside it and the frame before, just outside, stay a step apart. Not the
#: contact line itself: the spheres are a fit, and an upper arm half a
#: centimetre clear of its sphere's box was 1.7 cm into the torso's mesh.
SETTLE_BUFFER_M = 0.01
#: How far past its line ``Retargeter.settle`` moves what is over it, metres
#: (or metres at ``FOOT_LEVER_M`` for a sole's tilt).
SETTLE_MARGIN_M = 0.001
#: The default gap kept between the two hands (any left-hand sphere and any
#: right-hand sphere, surface to surface), metres: a margin for a policy's
#: tracking error on the robot, not a contact line (that is ``CLEARANCE_M``).
#: On the robot, Inspire fingers 2 cm apart in the reference collided.
HAND_GAP_M = 0.03
#: The hands are moved apart only while closer than this (surface to
#: surface, before any correction), eased in from it; further apart, the arms
#: are exactly as retargeted.
HAND_GAP_NEAR_M = 0.10
#: The hands are solved this much further apart than the gap: the timing moves
#: in straight lines between poses, which sag towards each other between two
#: poses each just at it (2.8-2.9 cm between poses at 3.1 on an Awa Odori clip).
HAND_GAP_HEADROOM_M = 0.004
#: A frame keeps the previous frame's way of pushing the hands apart unless
#: another opens them with less than this share of its change: chosen afresh
#: each frame, neighbours pushed different ways and their poses disagreed.
HAND_GAP_SWITCH_RATIO = 0.7
#: How much each arm joint is preferred for moving the hands apart: a cost
#: per joint (higher: used less). Shoulder roll and yaw open the arms outwards;
#: the elbow and the shoulder's pitch share in it at twice their cost, on both
#: arms, so no one joint takes it all (with the elbow at three times and the
#: pitch at 2.5, one shoulder's roll moved 0.81 rad on an Awa Odori clip; with
#: the elbow as cheap as the shoulder, the hands' paths could no longer be
#: bridged twice on another). The wrist turns the hand's shape, and is used least.
HAND_GAP_COSTS = {"shoulder_roll": 1.0, "shoulder_yaw": 1.0, "elbow": 2.0, "shoulder_pitch": 2.0, "wrist": 4.0}
#: How much wider than the gap the hands are opened, at most, half way through
#: a stretch they cannot otherwise get through apart (``Retargeter._way_round``).
HAND_GAP_WIDE_M = 0.04
#: How much wider the hands are kept apart in the moves to and from standing
#: (``Retargeter.hands_kept_apart``).
HAND_GAP_STAND_MARGIN_M = 0.01
#: A frame of ``keep_hands_apart`` is topped up while its hands are less than
#: this past the gap, and every frame it changed is settled against the body
#: again if ``HAND_GAP_SETTLE_ALL`` (else only those it left touching).
HAND_GAP_TOPUP_M = 0.002
#: Where ``dense_path`` finds no way from one clip frame to the next, the arms
#: around it are opened the shoulder-first way: these costs (the elbow and the
#: shoulder's pitch dearer), and ``HAND_GAP_WIDE_SHOULDERS_M`` past the gap at
#: a sharp turn, over ``HAND_GAP_RETRY_S`` either side (and as long again to
#: fade). It moves the arms more, so only where it is needed.
HAND_GAP_COSTS_SHOULDERS = {
    "shoulder_roll": 1.0, "shoulder_yaw": 1.0, "shoulder_pitch": 2.5, "elbow": 3.0, "wrist": 6.0,
}
HAND_GAP_WIDE_SHOULDERS_M = 0.07
HAND_GAP_RETRY_S = 0.25
#: Where that leaves a stretch stuck, these windows are tried for it alone, in
#: order: a narrower one keeps the shoulder-first arms off frames nearby that
#: they themselves get stuck on (reference clip at a 0 cm lift limit: 0.25 s
#: freed 5.67 s and stuck 5.37 s; 0.15 s freed it alone).
HAND_GAP_RETRY_MORE_S = (0.15, 0.1, 0.05, 0.4)
HAND_GAP_SETTLE_ALL = True
#: Two frames whose hands' bearings to each other differ by more than this,
#: degrees, are held ``HAND_GAP_WIDE_M`` further apart (``keep_hands_apart``).
HAND_GAP_TURN_DEG = 45.0
#: With a hand gap, the largest step a settled way between two clip frames
#: may take before the straight line is kept instead (``Retargeter._way_round``):
#: 0.07 s at 3 rad/s, which the timing slows the robot through.
CROSSING_JUMP_RAD = 0.2
#: The last resort for a stretch with no way round within that: one step up to
#: this large, if every point along it, not only its middle, is clear, and the
#: hands opened to either side. A step the speed limit slows the robot through
#: is better than a straight line through the other hand: on a GVHMR body of the
#: Awa Odori men's clip, the arms swapping at 52.8 s went round in 0.36 rad
#: steps where the straight line passed one hand 5 cm through the other.
CROSSING_JUMP_LAST_RAD = 0.5
#: Steps between clip frames larger than this, radians on any joint, are
#: split for ``Retargeter.dense_path``.
DENSE_STEP_RAD = 0.05
#: The fastest an arm joint is let move from frame to frame, as a fraction of
#: its motor's limit (the export's default speed budget). An arm kept out of
#: the body cannot take the short way through it, and where the dancer's arm
#: does, the G1's catches up all at once: a shoulder twist held behind the
#: chest unwound in one frame at the end of the reference clip's reach.
ARM_SPEED_LIMIT = 0.5


#: Standard deviation of the zero-phase Gaussian applied to the joint
#: trajectories, in frames. 1.5 frames at 30 fps is 50 ms: it keeps movement up
#: to about 5 Hz — any dance — and removes what the keypoint smoothing cannot,
#: such as the reference clip's frames 174-177, where the tracked right elbow
#: folded from 138 to 71 degrees and back to 130 in a tenth of a second.
TRAJECTORY_SIGMA_FRAMES = 1.5


def tilt_allowance(raised: float) -> float | None:
    """How far a sole ``raised`` metres above the other foot's may tilt, radians (``None``: no limit).

    ``FOOT_TILT_MAX_DEG`` on the floor (up to ``FOOT_RAISED_FROM_M`` above the
    other), eased with a cosine to no limit at ``FOOT_RAISED_FREE_M``: a limit
    that switched off as the foot left the floor would let its angle jump.
    """
    if raised >= FOOT_RAISED_FREE_M:
        return None
    floor = np.radians(FOOT_TILT_MAX_DEG)
    if raised <= FOOT_RAISED_FROM_M:
        return float(floor)
    eased = (raised - FOOT_RAISED_FROM_M) / (FOOT_RAISED_FREE_M - FOOT_RAISED_FROM_M)
    weight = 0.5 - 0.5 * np.cos(np.pi * eased)              # 0 at the floor, 1 where it is free
    return float(floor + weight * (np.pi / 2 - floor))


def _joint_costs(names: Sequence[str], costs: dict[str, float]) -> F64:
    """One cost per joint: the first fragment of ``costs`` in its name, else 1."""
    out = np.ones(len(names))
    for j, name in enumerate(names):
        for fragment, cost in costs.items():
            if fragment in name:
                out[j] = cost
                break
    return out


def _gaussian(values: F64, sigma: float) -> F64:
    """Each column smoothed with a Gaussian of ``sigma`` samples, edges held."""
    radius = max(1, int(np.ceil(3 * sigma)))
    kernel = np.exp(-0.5 * (np.arange(-radius, radius + 1) / sigma) ** 2)
    kernel /= kernel.sum()
    padded = np.pad(values, ((radius, radius), (0, 0)), mode="edge")
    return np.stack([np.convolve(padded[:, j], kernel, mode="valid") for j in range(values.shape[1])], axis=1)


def _unit(v: F64) -> F64:
    # What ``np.linalg.norm`` computes for a real vector — ``sqrt(v.dot(v))``,
    # both correctly rounded — without its argument handling.
    n = math.sqrt(float(v.dot(v)))
    return v / n if n > 1e-9 else np.zeros_like(v)


def _cross(a: F64, b: F64) -> F64:
    """``np.cross`` of 3-vectors, or of rows of them, without its overhead.

    The same products and differences in the same order as ``np.cross``, so
    the same bits. ``np.cross`` spends ~18 µs a call on argument handling, and
    the solver called it 720,000 times on the 300-frame reference clip: half
    of the retarget's time.
    """
    if a.ndim == 1 and b.ndim == 1:
        return np.array([a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]])
    a0, a1, a2 = a[..., 0], a[..., 1], a[..., 2]
    b0, b1, b2 = b[..., 0], b[..., 1], b[..., 2]
    out = np.empty(np.broadcast_shapes(a.shape, b.shape))
    out[..., 0] = a1 * b2 - a2 * b1
    out[..., 1] = a2 * b0 - a0 * b2
    out[..., 2] = a0 * b1 - a1 * b0
    return out


def _dot_rows(rows: F64, v: F64) -> F64:
    """``v @ row`` for each row, summed in the order a 1-D dot sums three terms.

    ``rows @ v`` goes through BLAS, whose sum differs in the last bit from the
    per-row dot it replaces in 86% of random cases; this does not.
    """
    return np.asarray(rows[:, 0] * v[0] + rows[:, 1] * v[1] + rows[:, 2] * v[2])


def _homogeneous(offset: Any) -> F64:
    return np.append(np.asarray(offset, dtype=np.float64), 1.0)


def _ramp(score: float) -> float:
    # ``min``/``max`` rather than ``np.clip``: the same value (a NaN stays NaN)
    # at a tenth of the cost, over 155,000 calls on the reference clip.
    return float(min(max((score - SCORE_FLOOR) / (SCORE_FULL - SCORE_FLOOR), 0.0), 1.0))


def _inner_angle(kp: F64, a: int, b: int, c: int) -> float:
    u, w = _unit(kp[a] - kp[b]), _unit(kp[c] - kp[b])
    return float(np.degrees(np.arccos(np.clip(u @ w, -1.0, 1.0))))


# ------------------------------------------------------------------ frames


def camera_to_world(up_cam: F64) -> F64:
    """The proper rotation taking OpenCV camera axes to x-forward, y-left, z-up.

    ``up_cam`` is the clip's estimated up direction in camera axes. Forward is
    *towards* the camera (a performer faces it), made perpendicular to up; left
    completes a right-handed frame. Rows are the world axes in camera terms, so
    ``world = R @ camera``.
    """
    up = _unit(np.asarray(up_cam, dtype=np.float64))
    towards = np.array([0.0, 0.0, -1.0])
    forward = _unit(towards - up * float(towards @ up))
    left = np.cross(up, forward)
    rotation = np.stack([forward, left, up])
    assert np.linalg.det(rotation) > 0.0
    return rotation


def estimate_up(frames: list[tuple[F64, Scores]]) -> F64:
    """The median ankles-to-shoulders direction over a clip, in camera axes.

    ``frames`` are ``(keypoints_3d, scores)`` pairs. A standing dancer's
    full-body line averages out to vertical even when a single frame leans;
    falls back to camera "up" (``-y``) when nothing qualifies.
    """
    directions = []
    for kp, scores in frames:
        needed = (L_SHOULDER, R_SHOULDER, L_ANKLE, R_ANKLE)
        if all(scores[i] >= MIN_SCORE for i in needed):
            line = (kp[L_SHOULDER] + kp[R_SHOULDER]) / 2 - (kp[L_ANKLE] + kp[R_ANKLE]) / 2
            if np.linalg.norm(line) > 1e-6:
                directions.append(_unit(line))
    if not directions:
        return np.array([0.0, -1.0, 0.0])
    return _unit(np.median(np.asarray(directions), axis=0))


def heading_of(world_kp: F64) -> float:
    """The pelvis heading (yaw, radians) from the hips: 0 when facing +x."""
    across = world_kp[L_HIP] - world_kp[R_HIP]
    return float(np.arctan2(-across[0], across[1]))


def pelvis_frame(world_kp: F64, heading: float | None = None) -> F64:
    """Rotation of the human pelvis in world axes: z up, y along the hips (left), x forward."""
    yaw = heading_of(world_kp) if heading is None else heading
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


# ---------------------------------------------------------------- the solve


@dataclass
class _Chain:
    """Robot rest geometry the targets are rebuilt from, measured once at q = 0.

    The legs and arms start from *anchors*, not from the hip and shoulder
    joints: the point directly above the robot's rest knee (at hip height) and
    the point beside its rest shoulder directly above the rest elbow. The G1's
    rest thighs and upper arms slant outwards — hip joint at y = 0.064, knee at
    0.119; shoulder at 0.100, elbow at 0.147 — so starting a human limb that
    hangs straight down from the joint itself pulled the robot's limb inwards.
    A neutral human came out knock-kneed, ankles 0.11 m apart against 0.24 m at
    rest and ankle roll pinned at its limit. From the anchors, a neutral human
    maps onto the robot's neutral pose.
    """

    hips: dict[str, F64]           # leg anchors, pelvis frame
    lengths: dict[str, float]
    torso_offsets: dict[str, F64]
    waist: F64
    foot: dict[str, F64]
    arm_anchor: dict[str, F64]     # offset from the shoulder point, in the torso link's frame


def _rest(robot: Robot) -> _Chain:
    poses = robot.forward(np.zeros(len(robot.actuated)))

    def point(name: str) -> F64:
        link, offset = G1_POINTS[name]
        return (poses[link] @ np.append(offset, 1.0))[:3]

    hips, lengths, arm_anchor = {}, {}, {}
    torso_rotation = poses["torso_link"][:3, :3]
    for s in "lr":
        hip_joint, knee = poses[_HIPS[s]][:3, 3], point(f"{s}_knee")
        hips[s] = np.array([knee[0], knee[1], hip_joint[2]])
        lengths[f"{s}_thigh"] = float(hip_joint[2] - knee[2])
        shoulder, elbow = point(f"{s}_shoulder"), point(f"{s}_elbow")
        arm_anchor[s] = torso_rotation.T @ np.array([elbow[0] - shoulder[0], elbow[1] - shoulder[1], 0.0])
        lengths[f"{s}_shin"] = float(np.linalg.norm(point(f"{s}_ankle") - point(f"{s}_knee")))
        lengths[f"{s}_upper_arm"] = float(shoulder[2] - elbow[2])
        lengths[f"{s}_forearm"] = float(np.linalg.norm(point(f"{s}_wrist") - point(f"{s}_elbow")))
        lengths[f"{s}_hand"] = float(np.linalg.norm(point(f"{s}_hand") - point(f"{s}_wrist")))
    waist = poses[_WAIST][:3, 3]
    torso = {s: point(f"{s}_shoulder") - waist for s in "lr"}
    # At q = 0 the foot frame is the pelvis frame (x forward, z up), so these
    # offsets are already in foot-frame terms.
    foot = {f"{s}_{part}": point(f"{s}_{part}") - point(f"{s}_ankle") for s in "lr" for part in FOOT_PARTS}
    return _Chain(hips, lengths, torso, waist, foot, arm_anchor)


@dataclass
class RobotMotion:
    """A clip as the robot would perform it."""

    joint_names: list[str]
    times: F64                 # (T,)
    q: F64                     # (T, J) radians, in ``joint_names`` order
    root_rotation: F64         # (T, 3, 3) pelvis in world, x forward / y left / z up
    root_height: F64           # (T,) pelvis height that puts the lowest sole on z = 0
    valid: NDArray[np.bool_]   # (T,) whether the frame had enough of a person to solve
    error: F64                 # (T,) RMS distance of matched points from their targets, metres
    camera_to_world: F64       # (3, 3)
    track_id: int = 0
    extras: dict[str, object] = field(default_factory=dict)
    #: (T, len(TARGET_NAMES), 3): where the solve asked each robot point to be,
    #: pelvis frame; NaN where a point had no target. ``None`` if not recorded.
    targets: F64 | None = None
    #: (T, 133, 3): the dancer's keypoints in the same pelvis frame, hips'
    #: midpoint at the origin, at the dancer's own size; NaN where not trusted.
    human: F64 | None = None
    #: (T,): the moment of the clip each frame shows, seconds — the clip's own
    #: time when the motion was stretched to the robot's speed (``robot.timing``)
    #: or stood still before and after it (``robot.stand``). ``None``: ``times``.
    clip_time: F64 | None = None

    @property
    def fps(self) -> float:
        if len(self.times) < 2:
            return 30.0
        return float((len(self.times) - 1) / max(self.times[-1] - self.times[0], 1e-9))


Targets = dict[str, tuple[F64, float]]

#: The order of ``RobotMotion.targets``' second axis.
TARGET_NAMES: tuple[str, ...] = tuple(G1_POINTS)


class Retargeter:
    """Turns a tracked person's 3D keypoints into the robot's joint angles."""

    def __init__(
        self,
        robot: Robot,
        iterations: int = 12,
        damping: float = 0.05,
        smoothness: float = 0.002,
        trajectory_sigma: float = TRAJECTORY_SIGMA_FRAMES,
        hands: str = "inspire",
        max_lift: float = FOOT_LIFT_MAX_M,
        hand_gap: float = HAND_GAP_M,
    ) -> None:
        if not 0.0 <= max_lift <= 1.0:
            raise ValueError(f"max_lift must be between 0 and 1 m, not {max_lift}")
        if not 0.0 <= hand_gap < HAND_GAP_NEAR_M:
            raise ValueError(f"hand_gap must be from 0 to {HAND_GAP_NEAR_M} m, not {hand_gap}")
        #: The gap kept between the hands, metres; 0 for none (``keep_hands_apart``).
        self.hand_gap = hand_gap
        #: How far one foot may lift above the other, metres (``--max-lift``); 0 keeps both on the floor.
        self.max_lift = max_lift
        #: A lift allowed for the moment over ``max_lift`` (``FOOT_LIFT_SLACK_M``).
        self._lift_slack = 0.0
        self.robot = robot
        self.trajectory_sigma = trajectory_sigma
        self.iterations = iterations
        self.damping = damping
        self.smoothness = smoothness
        self.rest = _rest(robot)
        self._points = {name: (link, np.asarray(off)) for name, (link, off) in G1_POINTS.items()}
        self.lower, self.upper = robot.lower.copy(), robot.upper.copy()
        # The G1's elbow travels *past* straight: its arm is straightest near
        # q = 1.43 and at the 2.09 limit the forearm bends backwards. A
        # hyperextended elbow plus a half-turn of shoulder yaw imitates an
        # ordinary bend; the solver found that mimic, stuck in it pinned at both
        # limits, and snapped out at 36 rad/s. Human elbows do not hyperextend,
        # so retargeting stops at straight.
        for side in ("left", "right"):
            joint = robot.index(f"{side}_elbow_joint")
            self.upper[joint] = min(self.upper[joint], self._straight_elbow(side))
        # The G1's hip yaw turns 158 degrees each way; a person's hip, about
        # 45 out and 40 in. Given the robot's range, a lifted foot read toes
        # backwards (depth reversed: heel-to-toe 116-150 degrees from forward
        # at 13-14 s of an Awa Odori clip) turned the hip round to the limit
        # over ten frames, the knee then locked straight because it could no
        # longer bend forwards, and the leg stayed so for 40 s.
        for side, outward in (("left", 1.0), ("right", -1.0)):
            joint = robot.index(f"{side}_hip_yaw_joint")
            out, inward = np.radians(HIP_YAW_OUT_DEG), np.radians(HIP_YAW_IN_DEG)
            low, high = (-inward, out) if outward > 0 else (-out, inward)
            self.lower[joint] = max(self.lower[joint], low)
            self.upper[joint] = min(self.upper[joint], high)
        self._to_previous = np.full(len(robot.actuated), smoothness)
        self._to_zero = np.zeros(len(robot.actuated))
        for j, name in enumerate(robot.joint_names):
            for fragment, (previous, zero) in JOINT_REGULARISATION.items():
                if fragment in name:
                    self._to_previous[j] = max(smoothness, previous)
                    self._to_zero[j] = zero
        self._twist = {s: robot.index(f"{side}_shoulder_yaw_joint") for s, side in (("l", "left"), ("r", "right"))}
        self._leg = np.array([any(k in n for k in ("hip", "knee", "ankle")) for n in robot.joint_names])
        self._arm = np.array([any(k in n for k in ("shoulder", "elbow", "wrist")) for n in robot.joint_names])
        self._shoulder = np.array(["shoulder" in n for n in robot.joint_names])
        self._leg_trap = np.array([("knee" in n or "hip_yaw" in n) for n in robot.joint_names])
        self._waist = np.array(["waist" in n for n in robot.joint_names])
        self._arm_speed = ARM_SPEED_LIMIT * np.array([joint.velocity for joint in robot.actuated])
        self._movers: dict[str, tuple[int, ...]] = {}
        self._planted_movers: dict[str, tuple[int, ...]] = {}
        for name, (link, _offset) in self._points.items():
            kind = name.split("_", 1)[1]
            joints = robot.ancestors[link]
            if kind in FOOT_PARTS:
                self._planted_movers[name] = joints
            if kind in END_SEGMENT_JOINTS:
                joints = tuple(j for j in joints if END_SEGMENT_JOINTS[kind] in robot.joint_names[j])
            self._movers[name] = joints
        # The same, as what the hot loops index with: per point its offset in
        # homogeneous form, its movers as index arrays and its kind's weight.
        self._points_h = {name: _homogeneous(offset) for name, (_link, offset) in self._points.items()}
        self._movers_at = {name: np.array(joints, dtype=int) for name, joints in self._movers.items()}
        self._planted_at = {name: np.array(joints, dtype=int) for name, joints in self._planted_movers.items()}
        self._weight_of = {name: WEIGHTS[name.split("_", 1)[1]] for name in self._points}
        self._waist_at = np.flatnonzero(self._waist)
        # Keeping out of the body moves the arm's own joints only: not the
        # waist or a leg to make way for a hand. And a hand only its wrist, as
        # for its target: pushed out by the whole arm, a hand turned towards
        # the chest swung the arm round behind the back (reference clip, 5.6 s).
        # Two arms in each other are pushed apart by both arms' joints.
        if hands not in HAND_SPHERES:
            raise ValueError(f"hands must be one of {', '.join(HANDS)}, not {hands!r}")
        self.hands = hands
        self._spheres = []
        sides, parts = [], []
        for side, sign in (("left", 1.0), ("right", -1.0)):
            for suffix, (x, y, z), radius, part in (
                *ARM_SPHERES,
                *((suffix, centre, radius, "hand") for suffix, centre, radius in HAND_SPHERES[hands]),
            ):
                link = f"{side}_{suffix}"
                movers = tuple(
                    j for j in robot.ancestors[link]
                    if self._arm[j] and (part != "hand" or "wrist" in robot.joint_names[j])
                )
                self._spheres.append((link, np.array([x, sign * y, z]), radius, movers))
                sides.append(side)
                parts.append(part)
        self._radii = np.array([radius for _link, _offset, radius, _movers in self._spheres])
        self._arm_movers = {
            side: tuple(j for j in robot.ancestors[f"{side}_wrist_yaw_link"] if self._arm[j])
            for side in ("left", "right")
        }
        left = [k for k, side in enumerate(sides) if side == "left"]
        right = [k for k, side in enumerate(sides) if side == "right"]
        # Upper arms are 30 cm apart at the shoulders: never against each other.
        top = ("shoulder", "upper")
        pairs = [(a, b) for a in left for b in right if not (parts[a] in top and parts[b] in top)]
        self._against_body = np.array([part != "shoulder" for part in parts])
        self._pair_a = np.array([a for a, _b in pairs], dtype=int)
        self._pair_b = np.array([b for _a, b in pairs], dtype=int)
        self._sphere_side = sides
        self._hand_left = np.array([k for k in left if parts[k] == "hand"], dtype=int)
        self._hand_right = np.array([k for k in right if parts[k] == "hand"], dtype=int)
        self._shapes = [
            (link, (np.add(lo, hi)) / 2, (np.subtract(hi, lo)) / 2 - radius, radius)
            for link, lo, hi, radius in BODY_SHAPES
        ]
        # A sole is levelled by its ankle first; the whole leg only where the
        # ankle is at its limit (see ``settle``) — but never by hip yaw, which
        # turns the foot's heading, the one thing a foot's own points cannot
        # turn back.
        self._sole = {"left": "left_ankle_roll_link", "right": "right_ankle_roll_link"}
        self._leg_movers = {
            side: tuple(j for j in robot.ancestors[link] if self._leg[j] and "hip_yaw" not in robot.joint_names[j])
            for side, link in self._sole.items()
        }
        self._ankle_movers = {
            side: tuple(j for j in movers if "ankle" in robot.joint_names[j])
            for side, movers in self._leg_movers.items()
        }
        self._sphere_h = [_homogeneous(offset) for _link, offset, _radius, _movers in self._spheres]
        self._sphere_at = [np.array(movers, dtype=int) for _link, _offset, _radius, movers in self._spheres]
        self._arm_at = {side: np.array(movers, dtype=int) for side, movers in self._arm_movers.items()}
        self._hand_cost = _joint_costs(robot.joint_names, HAND_GAP_COSTS)
        self._hand_cost_shoulders = _joint_costs(robot.joint_names, HAND_GAP_COSTS_SHOULDERS)
        self._leg_at = {side: np.array(movers, dtype=int) for side, movers in self._leg_movers.items()}
        self._ankle_at = {side: np.array(movers, dtype=int) for side, movers in self._ankle_movers.items()}
        # The legs against each other, every left sphere with every right
        # one, moved apart at the hips only: roll and pitch, as a dancer
        # uncrosses them. With the knee and ankle free to help, a leg escaped
        # by folding — on an Awa Odori clip a knee bent from 26 to 110
        # degrees for one frame and back. Not yaw: that is the foot's heading.
        self._leg_spheres = [
            (f"{side}_{suffix}", _homogeneous(centre), radius, side)
            for side in ("left", "right")
            for suffix, centre, radius in LEG_SPHERES
        ]
        self._leg_radii = np.array([radius for _l, _c, radius, _s in self._leg_spheres])
        half = len(LEG_SPHERES)
        self._leg_pair_a = np.repeat(np.arange(half), half)
        self._leg_pair_b = np.tile(np.arange(half, 2 * half), half)
        self._leg_apart_at = {
            side: np.array([robot.index(f"{side}_hip_{axis}_joint") for axis in ("pitch", "roll")])
            for side in ("left", "right")
        }

    def _straight_elbow(self, side: str) -> float:
        """The elbow angle at which this arm is straightest, found on the robot's own geometry."""
        joint = self.robot.index(f"{side}_elbow_joint")
        s = side[0]
        best, best_angle = self.robot.upper[joint], -1.0
        for value in np.linspace(self.robot.lower[joint], self.robot.upper[joint], 400):
            q = np.zeros(len(self.robot.actuated))
            q[joint] = value
            poses = self.robot.forward(q)
            points = {}
            for name in (f"{s}_shoulder", f"{s}_elbow", f"{s}_wrist"):
                link, offset = self._points[name]
                points[name] = (poses[link] @ np.append(offset, 1.0))[:3]
            upper = _unit(points[f"{s}_shoulder"] - points[f"{s}_elbow"])
            fore = _unit(points[f"{s}_wrist"] - points[f"{s}_elbow"])
            angle = float(np.arccos(np.clip(upper @ fore, -1.0, 1.0)))
            if angle > best_angle:
                best, best_angle = float(value), angle
        return best

    # ------------------------------------------------------------- targets

    def targets(
        self,
        kp: F64,
        scores: Scores,
        poses: dict[str, F64],
        plant: tuple[float, float] = (0.0, 0.0),
        foot_bias: float = 0.0,
    ) -> Targets:
        """Where each robot point should be (pelvis frame), and how much it counts.

        ``kp`` is the human, already in the pelvis frame. Arm targets start at
        the robot's *current* shoulders, so they follow the torso as it turns.
        ``plant`` is how planted each foot is (left, right), from 0 to 1;
        ``foot_bias`` the lifted feet's slope where they stand flat (radians,
        negative toes down), taken out of every foot (see ``foot_bias``).
        """
        rest, out = self.rest, {}

        def weight(*indices: int) -> float:
            return min(_ramp(float(scores[i])) for i in indices)

        def direction(a: int, b: int) -> F64:
            return _unit(kp[b] - kp[a])

        for s, hip, knee, ankle, toes, heel, planted in (
            ("l", L_HIP, L_KNEE, L_ANKLE, (L_BIG_TOE, L_SMALL_TOE), L_HEEL, plant[0]),
            ("r", R_HIP, R_KNEE, R_ANKLE, (R_BIG_TOE, R_SMALL_TOE), R_HEEL, plant[1]),
        ):
            w_thigh = weight(hip, knee)
            if w_thigh <= 0.0:
                continue
            knee_t = rest.hips[s] + direction(hip, knee) * rest.lengths[f"{s}_thigh"]
            out[f"{s}_knee"] = (knee_t, w_thigh)
            w_shin = min(w_thigh, weight(knee, ankle))
            if w_shin <= 0.0:
                continue
            ankle_t = knee_t + direction(knee, ankle) * rest.lengths[f"{s}_shin"]
            out[f"{s}_ankle"] = (ankle_t, w_shin)
            w_foot = min(w_shin, weight(heel, *toes))
            if w_foot <= 0.0:
                continue
            # One rigid foot frame from the heel-to-toe line, kept level across
            # (the human toe pair is too close together to set a roll). Its
            # pitch is the dancer's less the clip's foot bias — the lifted toes
            # sit about 9 degrees under the heel on a flat foot, which is the
            # model, not the dancer — capped for a moving foot, and none at all
            # for a planted one: copied, it slanted every planted sole on the
            # reference clip.
            heel_to_toe = (kp[toes[0]] + kp[toes[1]]) / 2 - kp[heel]
            level = np.array([heel_to_toe[0], heel_to_toe[1], 0.0])
            if np.linalg.norm(level) < 1e-6:
                continue
            slope = float(np.arctan2(heel_to_toe[2], np.linalg.norm(level))) - foot_bias
            slope = float(np.clip(slope, -FOOT_PITCH_MAX, FOOT_PITCH_MAX)) * (1.0 - planted)
            forward = _unit(level) * np.cos(slope) + np.array([0.0, 0.0, np.sin(slope)])
            across = _unit(_cross(np.array([0.0, 0.0, 1.0]), forward))
            across = _unit(across)
            foot = np.stack([forward, across, _cross(forward, across)], axis=1)
            # The foot's points hang from the robot's *current* ankle, so they
            # ask for the foot's angle and nothing else; the ankle target above
            # places the leg. Hung from the human's ankle, they also asked for
            # its position, and wherever the robot's ankle could not be exactly
            # there the foot turned to make up the distance: moving feet near
            # the floor pointed their toes down twice as far as the dancer's,
            # and a straight leg splayed wider than the ankle rolls (15 degrees)
            # could not be both there and flat.
            link, _offset = self._points[f"{s}_ankle"]
            base = (poses[link] @ self._points_h[f"{s}_ankle"])[:3]
            for part in FOOT_PARTS:
                out[f"{s}_{part}"] = (base + foot @ rest.foot[f"{s}_{part}"], w_foot)

        self._keep_legs_apart(out)

        w_torso = weight(L_SHOULDER, R_SHOULDER, L_HIP, R_HIP)
        if w_torso > 0.0:
            up = _unit((kp[L_SHOULDER] + kp[R_SHOULDER]) / 2 - (kp[L_HIP] + kp[R_HIP]) / 2)
            across = kp[L_SHOULDER] - kp[R_SHOULDER]
            left = _unit(across - up * float(across @ up))
            torso = np.stack([_cross(left, up), left, up], axis=1)
            for s in "lr":
                out[f"{s}_shoulder"] = (rest.waist + torso @ rest.torso_offsets[s], w_torso)

        for s, shoulder, elbow, wrist, hand_root, middle in (
            ("l", L_SHOULDER, L_ELBOW, L_WRIST, L_HAND_ROOT, L_MIDDLE_MCP),
            ("r", R_SHOULDER, R_ELBOW, R_WRIST, R_HAND_ROOT, R_MIDDLE_MCP),
        ):
            w_upper = weight(shoulder, elbow)
            if w_upper <= 0.0:
                continue
            current = self._arm_anchor(poses, s)
            elbow_t = current + direction(shoulder, elbow) * rest.lengths[f"{s}_upper_arm"]
            out[f"{s}_elbow"] = (elbow_t, w_upper)
            w_fore = min(w_upper, weight(elbow, wrist))
            if w_fore <= 0.0:
                continue
            wrist_t = elbow_t + direction(elbow, wrist) * rest.lengths[f"{s}_forearm"]
            out[f"{s}_wrist"] = (wrist_t, w_fore)
            w_hand = min(w_fore, weight(hand_root, middle))
            if w_hand > 0.0:
                out[f"{s}_hand"] = (wrist_t + direction(hand_root, middle) * rest.lengths[f"{s}_hand"], w_hand)
        return out

    @staticmethod
    def _keep_legs_apart(out: Targets) -> None:
        """Move crossing knee and ankle targets apart, sideways, to where the robot's legs can be.

        The dancer's knees may meet or cross in the lifted 3D (an Awa Odori
        "knees inward" step crossed them by up to 8 cm in 37% of frames; the
        SMPL-X fit of the same clip never crossed them). The robot's legs are
        kept apart (``LEG_SPHERES``), and a target past that point is not
        missed quietly: the ankle hung from it was then reached by turning
        the thigh out, feet in, the hip at its limit a third of the time. So
        each pair is opened symmetrically along the pelvis's left to the gap
        the robot's legs keep, the knee's shift carried to its ankle. (The
        foot's points hang from the robot's own ankle and ask only its angle.)
        """
        for joint, gap, carried in (("knee", LEG_TARGET_GAP_M["knee"], ("ankle",)),
                                    ("ankle", LEG_TARGET_GAP_M["ankle"], ())):
            left, right = out.get(f"l_{joint}"), out.get(f"r_{joint}")
            if left is None or right is None:
                continue
            short = gap - float(left[0][1] - right[0][1])
            if short <= 0.0:
                continue
            for s, sign in (("l", 0.5), ("r", -0.5)):
                shift = np.array([0.0, sign * short, 0.0])
                for name in (joint, *carried):
                    if f"{s}_{name}" in out:
                        point, weight = out[f"{s}_{name}"]
                        out[f"{s}_{name}"] = (point + shift, weight)

    def _arm_anchor(self, poses: dict[str, F64], s: str) -> F64:
        """Where side ``s``'s arm targets start: beside the current shoulder (see ``_Chain``)."""
        link, _offset = self._points[f"{s}_shoulder"]
        return np.asarray(
            (poses[link] @ self._points_h[f"{s}_shoulder"])[:3] + poses["torso_link"][:3, :3] @ self.rest.arm_anchor[s]
        )

    def twist_hold(self, kp: F64, scores: Scores) -> F64:
        """Extra hold-previous weight per joint: shoulder yaw, as the human arm straightens."""
        hold = np.zeros(len(self.robot.actuated))
        for s, shoulder, elbow, wrist in (("l", L_SHOULDER, L_ELBOW, L_WRIST), ("r", R_SHOULDER, R_ELBOW, R_WRIST)):
            if min(scores[shoulder], scores[elbow], scores[wrist]) < SCORE_FLOOR:
                hold[self._twist[s]] = TWIST_HOLD                  # arm unseen: keep the twist
                continue
            angle = _inner_angle(kp, shoulder, elbow, wrist)
            straight = (angle - TWIST_FREE_BELOW_DEG) / (TWIST_HELD_ABOVE_DEG - TWIST_FREE_BELOW_DEG)
            hold[self._twist[s]] = TWIST_HOLD * float(np.clip(straight, 0.0, 1.0))
        return hold

    # ---------------------------------------------------------------- solve

    def solve(
        self,
        kp: F64,
        scores: Scores,
        q0: F64,
        iterations: int | None = None,
        plant: tuple[float, float] = (0.0, 0.0),
        foot_bias: float = 0.0,
    ) -> tuple[F64, float]:
        """Joint angles for one frame (``kp`` in the pelvis frame), from ``q0``. Returns ``(q, rms error)``.

        ``plant`` is how planted each foot is (left, right), see ``foot_plant``;
        ``foot_bias`` the clip's foot slope bias, see ``foot_bias``.
        """
        robot = self.robot
        q = np.clip(q0.copy(), self.lower, self.upper)
        to_previous = self._to_previous + self.twist_hold(kp, scores)
        error = 0.0
        planned = iterations or self.iterations
        for iteration in range(max(planned, KEEP_OUT_ITERATIONS)):
            poses, axes, origins = robot.forward_with_axes(q)
            # A sole tilted past its limit is levelled here by its ankle
            # alone: given the whole leg against the knee and ankle targets,
            # the solve wound hip yaw round to make up for the hip pitch it
            # spent, and the foot's heading with it. ``settle`` uses the leg
            # afterwards where the ankle was at its limit.
            keep_out = self._keep_out_rows(poses, axes, origins, whole_leg=False)
            # Past the planned iterations, only while an arm is still inside
            # the body or a foot past its limits: pushed out against its
            # targets, it converges slowly.
            if iteration >= planned and (keep_out is None or keep_out[2] <= 0.0):
                break
            goals = self.targets(kp, scores, poses, plant, foot_bias)
            if not goals:
                break
            rows, residuals, weights = zip(*self.target_rows(goals, poses, axes, origins, plant).values(), strict=True)
            jac_all = np.vstack(rows)
            res = np.concatenate(residuals)
            w = np.concatenate(weights)
            # Over what is asked for: a planted foot's heading is not.
            error = float(np.sqrt(np.mean(res[w > 0.0] ** 2)) * np.sqrt(3))
            if keep_out is not None:
                jac_all = np.vstack([jac_all, keep_out[0]])
                res = np.concatenate([res, keep_out[1]])
                w = np.concatenate([w, np.full(len(keep_out[1]), KEEP_OUT_WEIGHT)])
            jtw = jac_all.T * w
            lhs = jtw @ jac_all + np.diag(self.damping**2 + to_previous + self._to_zero)
            rhs = jtw @ res + to_previous * (q0 - q) - self._to_zero * q
            step = self._step_within_limits(lhs, rhs, q)
            q = np.clip(q + step, self.lower, self.upper)
        return q, error

    def target_rows(
        self,
        goals: Targets,
        poses: dict[str, F64],
        axes: F64,
        origins: F64,
        plant: tuple[float, float] = (0.0, 0.0),
    ) -> dict[str, tuple[F64, F64, F64]]:
        """Per target: ``(Jacobian (3, joints), goal - point, weight per axis)`` at the pose ``poses`` describes.

        Each Jacobian is the point's motion *relative to its goal*, which for a
        goal hung from the robot itself (an arm from its shoulder, a foot from
        its ankle) is not the point's motion alone.
        """
        out = {}
        for name, (goal, confidence) in goals.items():
            link, _offset = self._points[name]
            p = (poses[link] @ self._points_h[name])[:3]
            jac = np.zeros((3, len(self.robot.actuated)))
            planted = plant[0] if name[0] == "l" else plant[1]
            if name in self._planted_movers:
                # Hung from the current ankle (see ``targets``): only how
                # the foot turns about its ankle moves this point's error.
                # A moving foot turns on its ankle joints; a planted one
                # may turn the whole leg to stay level.
                link, _offset = self._points[f"{name[0]}_ankle"]
                ankle = (poses[link] @ self._points_h[f"{name[0]}_ankle"])[:3]
                movers = self._planted_at[name] if planted >= PLANTED else self._movers_at[name]
                jac[:, movers] = _cross(axes[movers], p - ankle).T
            else:
                movers = self._movers_at[name]
                jac[:, movers] = _cross(axes[movers], p - origins[movers]).T
                if name[2:] in ("elbow", "wrist"):
                    # These targets hang from the current shoulder, so
                    # they turn with the waist: the waist moves the point
                    # *relative to its target* only about that anchor.
                    # Levered from the waist joint instead, an arm that
                    # could not reach its target yawed the torso towards
                    # it — and the target with it (reference clip,
                    # 5.6-6.1 s: 37 degrees in one frame).
                    anchor = self._arm_anchor(poses, name[0])
                    waist = self._waist_at
                    jac[:, waist] = _cross(axes[waist], p - anchor).T
            axis_weights = np.full(3, self._weight_of[name] * confidence)
            if planted >= PLANTED and name in self._planted_movers:
                # The pelvis frame's z is up, so a planted foot point's
                # vertical miss is how far the sole is from level, and that
                # is all it asks for. Its horizontal miss is the foot's
                # heading, which the lifted toes give noisily: free to move
                # the whole leg, it swung the hips' yaw at 60% of motor
                # speed on the reference clip. (Before planting, foot points
                # moved only the ankles, which cannot yaw, so the heading
                # never steered the leg either.)
                axis_weights[:2] = 0.0
                axis_weights[2] *= 1.0 + (PLANTED_FOOT_WEIGHT - 1.0) * planted
            out[name] = (jac, goal - p, axis_weights)
        return out

    def _sphere_centres(self, poses: dict[str, F64]) -> F64:
        return np.array([
            (poses[link] @ h)[:3] for (link, _offset, _r, _m), h in zip(self._spheres, self._sphere_h, strict=True)
        ])

    def _intrusions(self, poses: dict[str, F64], centres: F64 | None = None) -> list[tuple[int, F64, float]]:
        """Each arm sphere within ``CLEARANCE_M`` of the body: (sphere, outward normal, how far inside it)."""
        if centres is None:
            centres = self._sphere_centres(poses)
        found = []
        for body, centre, half, rounding in self._shapes:
            rotation = poses[body][:3, :3]
            local = (centres - poses[body][:3, 3]) @ rotation - centre      # each sphere in the shape's frame
            excess = np.abs(local) - half
            outside = np.maximum(excess, 0.0)
            spread = np.linalg.norm(outside, axis=1)
            distance = spread + np.minimum(excess.max(axis=1), 0.0) - rounding - self._radii
            for k in map(int, np.flatnonzero((distance < CLEARANCE_M) & self._against_body)):
                if spread[k] > 1e-9:
                    normal = np.sign(local[k]) * outside[k] / spread[k]
                else:                                 # centre inside the core: out through the nearest face
                    axis = int(np.argmax(excess[k]))
                    normal = np.zeros(3)
                    normal[axis] = 1.0 if local[k, axis] >= 0.0 else -1.0
                found.append((k, rotation @ normal, CLEARANCE_M - float(distance[k])))
        return found

    def _arm_contacts(self, centres: F64) -> list[tuple[int, int, F64, float]]:
        """Each left/right pair of arm spheres within ``CLEARANCE_M``: (a, b, normal from b to a, how far inside)."""
        gap = centres[self._pair_a] - centres[self._pair_b]
        length = np.linalg.norm(gap, axis=1)
        distance = length - self._radii[self._pair_a] - self._radii[self._pair_b]
        found = []
        for k in map(int, np.flatnonzero(distance < CLEARANCE_M)):
            normal = gap[k] / length[k] if length[k] > 1e-9 else np.array([0.0, 1.0, 0.0])
            found.append((int(self._pair_a[k]), int(self._pair_b[k]), normal, CLEARANCE_M - float(distance[k])))
        return found

    def _leg_contacts(self, poses: dict[str, F64]) -> tuple[F64, list[tuple[int, int, F64, float]]]:
        """Leg sphere centres, and each left/right pair within ``CLEARANCE_M``: (left, right, push, depth).

        The push is always the pelvis's left: the left leg to the left, the
        right to the right. Along the line between the two spheres instead,
        it turned round once a knee had passed the other's centre and drove
        the legs on through each other — a hip rolling 51, 95, 20, 95 degrees
        in four frames of an Awa Odori clip.
        """
        centres = np.array([(poses[link] @ c)[:3] for link, c, _r, _s in self._leg_spheres])
        gap = centres[self._leg_pair_a] - centres[self._leg_pair_b]
        distance = np.linalg.norm(gap, axis=1) - self._leg_radii[self._leg_pair_a] - self._leg_radii[self._leg_pair_b]
        return centres, [
            (int(self._leg_pair_a[k]), int(self._leg_pair_b[k]), _LEFT, CLEARANCE_M - float(distance[k]))
            for k in map(int, np.flatnonzero(distance < CLEARANCE_M))
        ]

    def _foot_limits(self, poses: dict[str, F64]) -> list[tuple[str, F64, float, float]]:
        """What the soles are past: ``(side, direction, how far past the push line, how far past the limit)``.

        For a tilt, ``side`` is the foot and ``direction`` the axis to turn it
        about to level it, both amounts in metres at ``FOOT_LEVER_M``; the
        limit is ``FOOT_TILT_MAX_DEG`` for a foot on the floor, eased away for
        a raised one (``tilt_allowance``). For a lift, ``side`` is ``"lift"``
        and ``direction`` holds the indices of the higher and the lower foot
        and the lowest corner of each.
        """
        out: list[tuple[str, F64, float, float]] = []
        up = np.array([0.0, 0.0, 1.0])
        lowest, normals = {}, {}
        for side, link in self._sole.items():
            pose = poses[link]
            normals[side] = pose[:3, 2]
            corners = np.array([(pose @ c)[:3] for c in _SOLE_CORNERS_H])
            lowest[side] = corners[int(np.argmin(corners[:, 2]))]
        for side, other in (("left", "right"), ("right", "left")):
            allowance = tilt_allowance(float(lowest[side][2] - lowest[other][2]))
            if allowance is None:
                continue
            normal = normals[side]
            tilt = float(np.arccos(np.clip(normal[2], -1.0, 1.0)))
            push = allowance - np.radians(FOOT_TILT_MAX_DEG - FOOT_TILT_PUSH_DEG)
            if tilt > push:
                axis = _unit(_cross(normal, up))
                out.append((side, axis, FOOT_LEVER_M * (tilt - push), FOOT_LEVER_M * (tilt - allowance)))
        rise = float(lowest["left"][2] - lowest["right"][2])
        limit = max(self.max_lift, FOOT_LEVEL_M, self._lift_slack)
        push = max(limit - FOOT_LIFT_PUSH_GAP_M, 0.0)
        if abs(rise) > push:
            high, low = ("left", "right") if rise > 0 else ("right", "left")
            out.append(("lift", np.concatenate([lowest[high], lowest[low], [float(high == "left")]]),
                        abs(rise) - push, abs(rise) - limit))
        return out

    def _keep_out_rows(
        self, poses: dict[str, F64], axes: F64, origins: F64, whole_leg: bool = True
    ) -> tuple[F64, F64, float, F64] | None:
        """Rows that push arms out of the body and each other, the legs apart, and bring the feet within their limits.

        Returns ``(rows, how far to move along each, the worst violation, what
        ``settle`` must move per row)``: a violation is how far something is
        actually past a limit — inside the body or the other arm, or past the
        feet's limits — in metres, 0 or below if it is not; the rows
        themselves push on to the clearance (or push line) beyond. ``settle``
        works to ``SETTLE_BUFFER_M`` from contact, and to a sole's limit. A row's sole movers are its
        own joints: an arm's for an arm, a foot's ankle (or, with
        ``whole_leg``, its leg) for a sole.
        """
        centres = self._sphere_centres(poses)
        body = self._intrusions(poses, centres)
        arms = self._arm_contacts(centres)
        feet = self._foot_limits(poses)
        leg_centres, legs = self._leg_contacts(poses)
        if not (body or arms or feet or legs):
            return None
        joints = len(self.robot.actuated)
        rows = np.zeros((len(body) + len(arms) + len(feet) + len(legs), joints))
        residuals = np.zeros(len(rows))
        past = np.zeros(len(rows))
        need = np.zeros(len(rows))
        # Each row's joints at once (``_cross``, ``_dot_rows``), with the same
        # arithmetic per joint as one at a time.
        r = 0
        for k, normal, depth in body:
            movers = self._sphere_at[k]
            rows[r, movers] = _dot_rows(_cross(axes[movers], centres[k] - origins[movers]), normal)
            residuals[r] = depth
            past[r] = depth - CLEARANCE_M
            need[r] = past[r] + SETTLE_BUFFER_M
            r += 1
        for a, b, normal, depth in arms:
            for k, sign in ((a, 1.0), (b, -1.0)):
                movers = self._arm_at[self._sphere_side[k]]
                rows[r, movers] += sign * _dot_rows(_cross(axes[movers], centres[k] - origins[movers]), normal)
            residuals[r] = depth
            past[r] = depth - CLEARANCE_M
            need[r] = past[r] + SETTLE_BUFFER_M
            r += 1
        for side, direction, push, beyond in feet:
            if side == "lift":
                high_point, low_point = direction[:3], direction[3:6]
                high, low = ("left", "right") if direction[6] > 0.5 else ("right", "left")
                movers = self._leg_at[high]
                rows[r, movers] -= _cross(axes[movers], high_point - origins[movers])[:, 2]
                movers = self._leg_at[low]
                rows[r, movers] += _cross(axes[movers], low_point - origins[movers])[:, 2]
            else:
                movers = self._leg_at[side] if whole_leg else self._ankle_at[side]
                rows[r, movers] = FOOT_LEVER_M * _dot_rows(axes[movers], direction)
            residuals[r] = push
            past[r] = beyond
            # Settled a little inside the limit, so that the straight line
            # between two settled frames, which can bow past it, stays inside.
            need[r] = beyond + FOOT_LEVER_M * np.radians(FOOT_SETTLE_INSIDE_DEG)
            r += 1
        for a, b, normal, depth in legs:
            for k, sign in ((a, 1.0), (b, -1.0)):
                p = leg_centres[k]
                at = self._leg_apart_at[self._leg_spheres[k][3]]
                rows[r, at] += sign * _dot_rows(_cross(axes[at], p - origins[at]), normal)
            residuals[r] = depth
            past[r] = depth - CLEARANCE_M
            need[r] = past[r] + SETTLE_BUFFER_M
            r += 1
        return rows, residuals, float(past.max()), need

    def settle(self, q: F64) -> F64:
        """``q`` with every limit met by the least change: arms out of the body and of each other, feet level.

        A sole is levelled by its ankle while that can, then by the whole leg.
        Only what is over its line moves — an arm sphere within
        ``SETTLE_BUFFER_M`` of the body or the other arm, a sole past its
        limits — and only to ``SETTLE_MARGIN_M`` past the line: pushed on to
        the clearance, a hand just touching jumped 1.6 cm from the frame
        before, just clear and left alone.
        """
        q = q.copy()
        for iteration in range(KEEP_OUT_ITERATIONS):
            poses, axes, origins = self.robot.forward_with_axes(q)
            rows = self._keep_out_rows(poses, axes, origins, whole_leg=iteration >= KEEP_OUT_ITERATIONS // 2)
            if rows is None or rows[3].max() <= 0.0:
                break
            active = rows[3] > 0.0
            jac, depths = rows[0][active], rows[3][active] + SETTLE_MARGIN_M
            lhs = jac.T @ jac + np.eye(len(q)) * self.damping**2
            step = np.clip(np.linalg.solve(lhs, jac.T @ depths), -MAX_STEP, MAX_STEP)
            q = np.clip(q + step, self.lower, self.upper)
        return q

    #: The name before feet and the other arm were checked too.
    clear_of_body = settle

    # ---------------------------------------------------------- the hand gap

    def hand_gap_at(self, q: F64) -> float:
        """The least distance between any left-hand and any right-hand sphere at ``q``, surface to surface (m)."""
        centres = self._sphere_centres(self.robot.forward(q))
        return float(self._hand_distances(centres).min())

    def _hand_distances(self, centres: F64) -> F64:
        left, right = centres[self._hand_left], centres[self._hand_right]
        gap = np.linalg.norm(left[:, None] - right[None], axis=2)
        return np.asarray(gap - self._radii[self._hand_left][:, None] - self._radii[self._hand_right][None])

    def _hands_apart(self, q: F64, normal: F64, gap: float, cost: F64 | None = None) -> F64:
        """``q`` with the hands at least ``gap`` apart, moved along ``normal`` (left hand that way), arms only.

        Least change, weighted by ``HAND_GAP_COSTS`` so that the shoulders
        open the arms rather than the wrists turning the hands; within the
        joint limits. Where they cannot get there, as far as they can.
        """
        q = q.copy()
        target = gap + SETTLE_MARGIN_M
        left_at, right_at = self._arm_at["left"], self._arm_at["right"]
        for _ in range(KEEP_OUT_ITERATIONS):
            poses, axes, origins = self.robot.forward_with_axes(q)
            centres = self._sphere_centres(poses)
            distances = self._hand_distances(centres)
            close = np.argwhere(distances < target)
            if not len(close):
                break
            rows = np.zeros((len(close), len(q)))
            for r, (a, b) in enumerate(close):
                pa, pb = centres[self._hand_left[a]], centres[self._hand_right[b]]
                rows[r, left_at] += _dot_rows(_cross(axes[left_at], pa - origins[left_at]), normal)
                rows[r, right_at] -= _dot_rows(_cross(axes[right_at], pb - origins[right_at]), normal)
            need = target - distances[close[:, 0], close[:, 1]]
            lhs = rows.T @ rows + np.diag((self.damping * (self._hand_cost if cost is None else cost)) ** 2)
            step = np.clip(np.linalg.solve(lhs, rows.T @ need), -MAX_STEP, MAX_STEP)
            moved = np.clip(q + step, self.lower, self.upper)
            if np.abs(moved - q).max() < 1e-9:
                break
            q = moved
        return q

    def _hand_direction(self, q: F64) -> F64:
        """The way to push the hands apart at ``q`` (left hand along it) that opens the gap with the least change."""
        return self._hand_fix(q, direction=True)

    def _hand_fix(
        self, q: F64, direction: bool = False, prefer: F64 | None = None, gap: float | None = None,
        cost: F64 | None = None,
    ) -> F64:
        """The least arm change that opens the hands to ``hand_gap`` at ``q`` (zeros if they already are).

        Pushed one of three ways — apart along the line between their two
        closest spheres, between the hands' centres, or straight sideways —
        whichever opens the gap with the least change. One way alone is
        sometimes very wrong: the closest pair's line, for a thumb against
        the other palm, asked for 1.4 rad on an Awa Odori clip where pushing
        the hands sideways took 0.19.
        """
        gap = self.hand_gap if gap is None else gap
        centres = self._sphere_centres(self.robot.forward(q))
        distances = self._hand_distances(centres)
        if distances.min() >= gap and not direction:
            return np.zeros_like(q)
        a, b = np.unravel_index(int(np.argmin(distances)), distances.shape)
        left, right = centres[self._hand_left], centres[self._hand_right]
        side = 1.0 if left.mean(axis=0)[1] >= right.mean(axis=0)[1] else -1.0
        best: tuple[tuple[bool, float], F64, F64] | None = None
        target = gap + HAND_GAP_HEADROOM_M
        ways = [left[a] - right[b], left.mean(axis=0) - right.mean(axis=0), np.array([0.0, side, 0.0])]
        for k, apart in enumerate(([prefer] if prefer is not None else []) + ways):
            if np.linalg.norm(apart) < 1e-9:
                continue
            fixed = self._hands_apart(q, _unit(apart), target, cost)
            short = max(0.0, gap - self.hand_gap_at(fixed))
            change = float(np.abs(fixed - q).max())
            if prefer is not None and k > 0:
                change /= HAND_GAP_SWITCH_RATIO           # another way must be clearly cheaper to switch to
            score = (short > 1e-3, change)                # reached first, then the least change
            if best is None or score < best[0]:
                best = (score, fixed, _unit(apart))
        if direction:
            return np.array([0.0, side, 0.0]) if best is None else best[2]
        return np.zeros_like(q) if best is None else best[1] - q

    def keep_hands_apart(
        self, q: F64, sigma: float = 2.0, rounds: int = 4, gap: float | None = None, shoulders: bool = False,
    ) -> tuple[F64, dict[str, object]]:
        """``q`` (a path, frame by frame) with the hands kept ``hand_gap`` apart, changed only where they come close.

        Each frame whose hands are closer than the gap gets the least arm
        change that opens them (``_hand_fix``), solved from its own pose.
        Solved one by one, those fixes jump from frame to frame, so they are
        smoothed over time (a Gaussian of ``sigma`` frames), and any frame the
        smoothing left short is topped up in later rounds. Throughout, the
        correction is faded with how close the hands were before any of it —
        whole within the gap, nothing from ``HAND_GAP_NEAR_M`` — so frames
        whose hands were that far apart are exactly as they were. Run before
        the timing, which then slows the robot wherever the arms move faster.
        On the women's Awa Odori clip, the hands were within 3 cm in 55% of
        its frames (thumbs, mostly, held at the 1.5 cm contact line); the
        median frame moved 0.04 rad. ``gap``: another gap than ``hand_gap``
        (``hands_kept_apart``), used only if ``hand_gap`` is on. With
        ``shoulders``, the arms are opened by the shoulders first
        (``HAND_GAP_COSTS_SHOULDERS``) and held ``HAND_GAP_WIDE_SHOULDERS_M``
        wider at a sharp turn: ``dense_path``'s way through a stretch it found
        none for.
        """
        stats: dict[str, object] = {"hand_gap_m": self.hand_gap, "hand_gap_frames_fixed": 0, "hand_gap_max_rad": 0.0}
        if self.hand_gap <= 0.0 or len(q) == 0:
            return q, stats
        gap = self.hand_gap if gap is None else min(gap, HAND_GAP_NEAR_M - 0.01)
        before = np.array([self.hand_gap_at(x) for x in q])
        fade = np.clip((HAND_GAP_NEAR_M - before) / (HAND_GAP_NEAR_M - gap - 0.005), 0.0, 1.0)
        fade = 0.5 - 0.5 * np.cos(np.pi * fade)                   # 0 at HAND_GAP_NEAR_M, 1 inside the gap
        near = (before < HAND_GAP_NEAR_M)[:, None]
        # Where the hands' bearing to each other turns sharply between two
        # frames, close together (three times on an Awa Odori clip, the lifted
        # 3D turning them 55-89 degrees in a frame), the robot has to swing them
        # round each other: both frames hold them wider apart, to make room.
        wanted = np.full(len(q), gap)
        bearings = np.array([self._hands_between(x) for x in q])
        turns = np.einsum("ij,ij->i", bearings[:-1], bearings[1:]) < np.cos(np.radians(HAND_GAP_TURN_DEG))
        wide = HAND_GAP_WIDE_SHOULDERS_M if shoulders else HAND_GAP_WIDE_M
        cost = self._hand_cost_shoulders if shoulders else None
        for i in np.flatnonzero(turns & (before[:-1] < HAND_GAP_NEAR_M) & (before[1:] < HAND_GAP_NEAR_M)):
            wanted[i : i + 2] = gap + wide
        out = q.copy()
        for round_ in range(rounds):
            now = np.array([self.hand_gap_at(x) for x in out])
            needing = np.flatnonzero(now < wanted + HAND_GAP_TOPUP_M)
            if not len(needing):
                break
            fixes = np.zeros_like(out)
            previous: tuple[int, F64] | None = None
            for i in needing:
                prefer = previous[1] if previous is not None and previous[0] == i - 1 else None
                want = float(wanted[i])
                fixes[i] = self._hand_fix(out[i], prefer=prefer, gap=want, cost=cost)
                previous = (int(i), self._hand_fix(out[i], direction=True, prefer=prefer, gap=want, cost=cost))
            spread = _gaussian(fixes * (fade[:, None] if round_ == 0 else 1.0), sigma if round_ == 0 else 1.0)
            # Smoothing lowers a fix's peak: where one was needed, it is whole.
            kept, own = spread[needing], fixes[needing]
            spread[needing] = np.where(np.abs(kept) > np.abs(own), kept, own)
            out = np.clip(out + spread * near, self.lower, self.upper)
        # Opening the arms can bring an arm onto the body — an upper arm onto
        # the torso (0.7 cm), a hand onto the hip's housing (0.6 cm) on Awa
        # Odori clips: every changed frame is settled again, body and hands.
        for i in np.flatnonzero(np.abs(out - q).max(axis=1) > 1e-9):
            if HAND_GAP_SETTLE_ALL or self.intrusion(out[i]) > SETTLE_BUFFER_M:
                out[i] = self.settle_with_hands(out[i])
        stats.update(self._correction_stats(out - q))
        return out, stats

    def _correction_stats(self, change: F64) -> dict[str, object]:
        """How much ``keep_hands_apart`` changed a path: frames, the most, per joint, and where (frames)."""
        changed = np.abs(change).max(axis=1)
        stats: dict[str, object] = {
            "hand_gap_frames_fixed": int(np.sum(changed > 1e-9)),
            "hand_gap_max_rad": float(changed.max()) if len(changed) else 0.0,
            "hand_gap_max_rad_per_joint": {
                name: round(float(v), 4) for name, v in zip(self.robot.joint_names, np.abs(change).max(axis=0),
                                                             strict=True) if v > 1e-6
            },
        }
        if len(changed) and changed.max() > 1e-9:
            frame, joint = np.unravel_index(int(np.argmax(np.abs(change))), change.shape)
            moved = changed > 1e-3
            start, end = frame, frame
            while start > 0 and moved[start - 1]:
                start -= 1
            while end + 1 < len(moved) and moved[end + 1]:
                end += 1
            stats["hand_gap_max_joint"] = self.robot.joint_names[int(joint)]
            stats["hand_gap_max_frame"] = int(frame)
            stats["hand_gap_max_span_frames"] = [int(start), int(end)]
        return stats

    def intrusion(self, q: F64, legs: bool = False) -> float:
        """How far the deepest arm sphere is inside ``CLEARANCE_M`` of the body or other arm, metres (0 if clear).

        With ``legs``, a leg sphere against the other leg counts too. Not by
        default: deciding about an arm, a leg near the other leg is beside the
        point, and counted, it changed which arm a frame kept (the reference
        clip's 5.6-6.1 s).
        """
        poses = self.robot.forward(q)
        centres = self._sphere_centres(poses)
        depths = [depth for _k, _n, depth in self._intrusions(poses, centres)]
        depths += [depth for _a, _b, _n, depth in self._arm_contacts(centres)]
        if legs:
            depths += [depth for _a, _b, _n, depth in self._leg_contacts(poses)[1]]
        return max(depths, default=0.0)

    def feet(self, q: F64) -> tuple[float, float, float]:
        """``(left sole tilt, right sole tilt, one foot's height above the other)`` at ``q``: degrees, degrees, m."""
        poses = self.robot.forward(q)
        tilts, lowest = [], []
        for link in self._sole.values():
            pose = poses[link]
            tilts.append(float(np.degrees(np.arccos(np.clip(pose[2, 2], -1.0, 1.0)))))
            lowest.append(min(float((pose @ c)[2]) for c in _SOLE_CORNERS_H))
        return tilts[0], tilts[1], abs(lowest[0] - lowest[1])

    def settle_path(self, frames: F64, end: F64 | None = None, rate: float = DENSE_STEP_RAD) -> F64:
        """``frames`` settled in order (see ``settle_along``); ``end``: the pose the path must reach as it is.

        With a ``hand_gap``, each pose's hands are kept that far apart too
        (``settle_with_hands``): the clip's own frames are apart already
        (``keep_hands_apart``), and carried from one pose to the next, the
        correction between them stays as smooth as the rest of the settling.
        """
        if self.hand_gap <= 0.0 or not len(frames):
            return settle_along(self.settle, frames, rate, end is not None)
        # The way apart turns, across the stretch, from how the hands are apart
        # where it starts to how they are where it ends: held one way, a
        # stretch whose ends are apart different ways could not land on its end.
        first = self._hands_between(frames[0])
        last = self._hands_between(end if end is not None else frames[-1])
        count, done = len(frames), [0]

        def settle(q: F64) -> F64:
            fraction = (done[0] + 1) / (count + 1)
            done[0] += 1
            q = self.settle(q)
            if self.hand_gap_at(q) >= self.hand_gap + HAND_GAP_HEADROOM_M / 2:
                return q
            way = _unit((1.0 - fraction) * first + fraction * last + 1e-9 * np.array([0.0, 1.0, 0.0]))
            return np.clip(self._hands_apart(q, way, self.hand_gap + HAND_GAP_HEADROOM_M), self.lower, self.upper)

        return settle_along(settle, frames, rate, end is not None)

    def _hands_between(self, q: F64) -> F64:
        """The unit vector from the right hand's centre to the left's at ``q``."""
        centres = self._sphere_centres(self.robot.forward(q))
        apart = centres[self._hand_left].mean(axis=0) - centres[self._hand_right].mean(axis=0)
        return _unit(apart) if np.linalg.norm(apart) > 1e-9 else np.array([0.0, 1.0, 0.0])

    def dense_path(self, motion: RobotMotion, step: float = DENSE_STEP_RAD) -> RobotMotion:
        """``motion`` with every step larger than ``step`` split into settled sub-frames, at fractional clip times.

        The clip's frames are poses; between two of them the robot moves, and
        a straight line in joint space can take an arm through the body — a
        shoulder that unwinds a radian between two clear frames swings the
        forearm through the chest. Slowed to the robot's speed (``robot.timing``)
        every pose on that line is shown and performed, so the line is made
        feasible here, in the clip's own time, once per retarget: split into
        sub-frames no more than ``step`` apart, each settled from the one
        before (``settle_path``). Where a settled sub-frame still jumps more
        than twice ``step`` from the one before, the crossing is not resolved
        and the step stays a straight line: ``extras["crossings"]`` counts
        those steps and
        ``extras["crossing_depth_m"]`` is the deepest straight-line intrusion
        among them. The result's ``times`` are clip times and not evenly
        spaced; ``extras["clip_fps"]`` keeps the clip's frame rate.
        """
        times = motion.times
        # The hands apart at the clip's own frames first, where each fix is
        # small (0.09 rad median on an Awa Odori clip), before the poses
        # between them are made: those are then settled from frames already
        # apart, and need only a local touch (below).
        q, clip_hands = self.keep_hands_apart(motion.q)
        clip = motion.clip_time if motion.clip_time is not None else times
        fps = motion.fps
        if len(q) < 2:
            return replace(motion, clip_time=np.asarray(clip, dtype=np.float64).copy(),
                           extras={**motion.extras, "clip_fps": fps, "crossings": 0, "crossing_depth_m": 0.0})

        slacked: dict[int, float] = {}                    # stretch: the lift it was allowed
        long_steps: set[int] = set()                     # stretches gone round in steps up to CROSSING_JUMP_LAST_RAD

        def bridge(i: int, q: F64, last_resort: bool = False) -> tuple[F64, F64, bool, F64] | None:
            """The poses between clip frames ``i`` and ``i + 1``: fractions, poses, unresolved, the straight line."""
            slacked.pop(i, None)
            long_steps.discard(i)
            delta = q[i + 1] - q[i]
            count = int(np.ceil(np.abs(delta).max() / step))
            if count <= 1 or not (motion.valid[i] and motion.valid[i + 1]):
                return None
            f = np.arange(1, count) / count
            straight = q[i] + np.outer(f, delta)
            settled = self.settle_path(straight, end=q[i + 1])
            path = np.vstack([q[i], settled, q[i + 1]])
            jumps = bool(np.abs(np.diff(path, axis=0)).max() > 2 * step + 1e-9)
            if jumps and self.hand_gap > 0.0:
                found = self._way_round(q[i], q[i + 1], count, step)
                for slack in (s for s in FOOT_LIFT_SLACK_M if s > self.max_lift):
                    if found is not None or self.max_lift >= FOOT_LIFT_SLACK_M[-1]:
                        break
                    self._lift_slack = slack
                    try:
                        found = self._way_round(q[i], q[i + 1], count, step)
                    finally:
                        self._lift_slack = 0.0
                    if found is not None:
                        slacked[i] = slack
                if found is None and last_resort:
                    found = self._way_round(q[i], q[i + 1], count, step, last_resort=True)
                    if found is not None:
                        long_steps.add(i)
                if found is not None:
                    f, settled = found
                    jumps = False
            if jumps:
                # No smooth way round found: keep the straight line (and say
                # so) rather than a jump the timing would crawl through.
                settled = straight
            return f, settled, jumps, straight

        stretches = [bridge(i, q) for i in range(len(q) - 1)]
        if self.hand_gap > 0.0:
            # A stretch with no way through: around it (``HAND_GAP_RETRY_S``
            # either side, faded in and out on a cosine), the arms are opened
            # the shoulder-first way, wider at a sharp turn, and the stretches
            # there made again; kept if fewer are left unresolved. A stretch
            # still stuck then tries ``HAND_GAP_RETRY_MORE_S`` alone. Elsewhere the
            # correction stays the spread-out one (once on the women's Awa
            # Odori video, where the lifted 3D swaps the hands' places in a
            # frame: 61 degrees, the right shoulder's yaw 0.6 rad).
            def unresolved(found: tuple[F64, F64, bool, F64] | None) -> bool:
                return found is not None and found[2]

            stuck = [i for i, b in enumerate(stretches) if unresolved(b)]
            if stuck:
                alt, _alt_hands = self.keep_hands_apart(motion.q, shoulders=True)

                def attempt(around: list[int], seconds: float) -> bool:
                    """Blend ``alt`` in around ``around``; keep it (``q``, ``stretches``) if fewer are left stuck."""
                    nonlocal q
                    reach = max(1, int(round(seconds * fps)))
                    weight = np.zeros(len(q))
                    for i in around:
                        for k in range(max(0, i - 2 * reach), min(len(q), i + 2 * reach + 2)):
                            far = max(0.0, (i - k) if k <= i else (k - i - 1)) / reach   # 0 at the stretch
                            fade = 0.5 + 0.5 * np.cos(np.pi * min(far - 1.0, 1.0))       # 1 a reach away, 0 at two
                            weight[k] = max(weight[k], 1.0 if far <= 1.0 else fade)
                    mixed = q + weight[:, None] * (alt - q)
                    for m in np.flatnonzero((weight > 0) & (weight < 1)):
                        if self.hand_gap_at(mixed[m]) < self.hand_gap or self.intrusion(mixed[m]) > SETTLE_BUFFER_M:
                            mixed[m] = self.settle_with_hands(mixed[m])
                    moved = np.abs(mixed - q).max(axis=1) > 1e-9
                    again = {i: bridge(i, mixed) for i in range(len(q) - 1) if moved[i] or moved[i + 1]}
                    if sum(map(unresolved, again.values())) >= sum(unresolved(stretches[i]) for i in again):
                        return False
                    for i, b in again.items():
                        stretches[i] = b
                    q = mixed
                    return True

                widened = []
                if attempt(stuck, HAND_GAP_RETRY_S):
                    widened = list(stuck)
                for i in stuck:
                    if unresolved(stretches[i]):
                        for seconds in HAND_GAP_RETRY_MORE_S:
                            if attempt([i], seconds):
                                widened.append(i)
                                break
                if widened:
                    clip_hands = {**clip_hands, **self._correction_stats(q - motion.q),
                                  "hand_gap_widened_s": [float(times[i] - times[0]) for i in sorted(set(widened))]}
                # Last, and only for what is still stuck: longer steps, checked
                # all along (``CROSSING_JUMP_LAST_RAD``). After the retries, so
                # that what they do is as it was; this can only take a
                # crossing away.
                def crosses(found: tuple[F64, F64, bool, F64]) -> bool:
                    """Whether a stretch left straight really passes through (else it stays straight)."""
                    return any(self.intrusion(x, legs=True) > CLEARANCE_M + 1e-4
                               or self.hand_gap_at(x) < self.hand_gap - 1e-3 for x in found[3])

                for i, b in enumerate(stretches):
                    if b is not None and b[2] and crosses(b):
                        again_i = bridge(i, q, last_resort=True)
                        if not unresolved(again_i):
                            stretches[i] = again_i
        parts_t, parts_q, parts_i = [np.array([0.0])], [q[:1]], [np.array([0])]
        crossings, deepest = 0, 0.0
        crossed: list[int] = []
        for i, b in enumerate(stretches):
            if b is not None:
                f, settled, jumps, straight = b
                if jumps:
                    crossings += 1
                    crossed.append(i)
                    deepest = max(deepest, max(self.intrusion(x, legs=True) for x in straight))
                parts_t.append(i + f)
                parts_q.append(settled)
                parts_i.append(np.where(f < 0.5, i, i + 1))
            parts_t.append(np.array([i + 1.0]))
            parts_q.append(q[i + 1 : i + 2])
            parts_i.append(np.array([i + 1]))
        position = np.concatenate(parts_t)                 # in frames, fractional
        dense_q = np.vstack(parts_q)
        nearest = np.concatenate(parts_i)
        hands = dict(clip_hands)
        if self.hand_gap > 0.0 and crossed:
            # A crossing the hand gap has opened no longer touches: count
            # only those still in contact, or with the hands still too close.
            def clear(x: F64) -> bool:
                touching = self.intrusion(x, legs=True) > CLEARANCE_M + 1e-4
                return not touching and self.hand_gap_at(x) >= self.hand_gap - 1e-3

            remaining = [i for i in crossed if not all(clear(x) for x in dense_q[(position > i) & (position < i + 1)])]
            deepest = max((self.intrusion(x, legs=True) for i in remaining
                           for x in dense_q[(position > i) & (position < i + 1)]), default=0.0)
            hands["crossings_before_hand_gap"] = crossings
            crossings = len(remaining)
            crossed = remaining
        frames = np.arange(len(q))
        new_times = np.interp(position, frames, times)
        yaw = np.unwrap(np.arctan2(motion.root_rotation[:, 1, 0], motion.root_rotation[:, 0, 0]))
        if np.allclose(motion.root_rotation[:, 2, 2], 1.0, atol=1e-6):
            turned = np.interp(position, frames, yaw)
            c, s = np.cos(turned), np.sin(turned)
            rotation = np.zeros((len(turned), 3, 3))
            rotation[:, 0, 0], rotation[:, 0, 1], rotation[:, 1, 0], rotation[:, 1, 1] = c, -s, s, c
            rotation[:, 2, 2] = 1.0
        else:
            rotation = motion.root_rotation[nearest]
        return replace(
            motion,
            times=new_times,
            q=dense_q,
            root_rotation=rotation,
            root_height=np.interp(position, frames, motion.root_height),
            valid=motion.valid[nearest],
            error=motion.error[nearest],
            targets=None if motion.targets is None else motion.targets[nearest],
            human=None if motion.human is None else motion.human[nearest],
            clip_time=np.interp(position, frames, clip),
            extras={**motion.extras, "clip_fps": fps, "crossings": crossings, "crossing_depth_m": deepest,
                    "crossing_times_s": [float(clip[i]) for i in crossed], **hands,
                    "foot_lift_slack_s": [float(clip[i]) for i in sorted(slacked)],
                    "foot_lift_slack_m": max(slacked.values(), default=0.0),
                    "crossing_long_steps_s": [float(clip[i]) for i in sorted(long_steps)]},
        )

    def _way_round(
        self, start: F64, end: F64, count: int, step: float, last_resort: bool = False
    ) -> tuple[F64, F64] | None:
        """Sub-frame positions (0-1) and poses from ``start`` to ``end`` that keep everything apart, or ``None``.

        For a stretch whose path settled forwards jumps: settled backwards from
        ``end``, and forwards at a quarter of the step, the candidate with the
        smallest jump is kept if that jump is at most ``CROSSING_JUMP_RAD`` and
        every pose, and every point half way between two, is out of contact
        with the hands ``hand_gap`` apart (the timing moves in straight lines
        between poses). On an Awa Odori clip, 14 of 18 such stretches settled
        clear but jumped 0.10-0.19 rad, over the plain rule's 0.10.
        ``last_resort``: the hands opened to both sides, as wide again too, a
        jump up to ``CROSSING_JUMP_LAST_RAD``, every step checked all along.
        """
        delta = end - start
        f = np.arange(1, count) / count
        fine = np.arange(1, 4 * count) / (4 * count)
        straight = start + np.outer(fine, delta)
        candidates = [
            (f, self.settle_path(start + np.outer(f, delta), end=end)),
            (f, self.settle_path((start + np.outer(f, delta))[::-1], end=start)[::-1]),
            (fine, self.settle_path(straight, end=end, rate=step / 4)),
        ]
        # Where the hands' bearing to each other turns most of a right angle
        # in a single frame (the lifted 3D's, three times on an Awa Odori
        # clip), no push between the two bearings keeps them apart: open them
        # sideways, wider towards the middle of the stretch, and close again.
        side = 1.0 if self._hands_between(start)[1] + self._hands_between(end)[1] >= 0.0 else -1.0
        wide = np.array([
            self._hands_apart(x, np.array([0.0, side, 0.0]), self.hand_gap + HAND_GAP_WIDE_M * np.sin(np.pi * t))
            for x, t in zip(straight, fine, strict=True)
        ])
        candidates.append((fine, self.settle_path(wide, end=end, rate=step / 4)))
        if last_resort:
            for sign, width in ((-side, HAND_GAP_WIDE_M), (side, 2 * HAND_GAP_WIDE_M), (-side, 2 * HAND_GAP_WIDE_M)):
                opened = np.array([
                    self._hands_apart(x, np.array([0.0, sign, 0.0]), self.hand_gap + width * np.sin(np.pi * t))
                    for x, t in zip(straight, fine, strict=True)
                ])
                candidates.append((fine, self.settle_path(opened, end=end, rate=step / 4)))
        limit = CROSSING_JUMP_LAST_RAD if last_resort else CROSSING_JUMP_RAD

        def jump(path: F64) -> float:
            return float(np.abs(np.diff(np.vstack([start, path, end]), axis=0)).max())

        def clear(path: F64) -> bool:
            poses = np.vstack([start, path, end])
            between = [(poses[:-1] + poses[1:]) / 2]
            if last_resort:                                 # a long step can pass through between its ends
                for a, b in zip(poses[:-1], poses[1:], strict=True):
                    parts = int(np.ceil(np.abs(b - a).max() / (step / 2)))
                    if parts > 2:
                        between.append(a + np.outer(np.arange(1, parts) / parts, b - a))
            for x in np.vstack([path, *between]):
                if self.intrusion(x, legs=True) > CLEARANCE_M + 1e-4 or self.hand_gap_at(x) < self.hand_gap - 2e-3:
                    return False
            return True

        for positions, path in sorted(candidates, key=lambda c: jump(c[1])):
            if jump(path) <= limit + 1e-9 and clear(path):
                return positions, path
        return None

    def hands_opened(self, q: F64) -> F64 | None:
        """``q`` with the hands opened ``HAND_GAP_WIDE_M`` past the gap, sideways, if they are closer than that.

        A waypoint for ``robot.stand``'s moves: hands together overhead,
        lowered straight to standing, pass close by each other on the way down.
        """
        if self.hand_gap <= 0.0 or self.hand_gap_at(q) >= self.hand_gap + HAND_GAP_WIDE_M:
            return None
        side = 1.0 if self._hands_between(q)[1] >= 0.0 else -1.0
        opened = self._hands_apart(q, np.array([0.0, side, 0.0]), self.hand_gap + HAND_GAP_WIDE_M)
        return np.asarray(self.settle(opened))

    def hands_kept_apart(self, q: F64) -> F64:
        """``keep_hands_apart``'s path alone, ``HAND_GAP_STAND_MARGIN_M`` wider (for ``robot.stand``'s moves).

        A stand move is slowed after its hands are kept apart, which samples
        it between its poses: with the hands passing by each other, a pose in
        between can be closer than either (1.8 mm on an Awa Odori clip).
        """
        return self.keep_hands_apart(q, gap=self.hand_gap + HAND_GAP_STAND_MARGIN_M)[0]

    def hands_too_close(self, q: F64) -> bool:
        """Whether ``q``'s hands are closer than ``hand_gap`` (never, with the gap off)."""
        return self.hand_gap > 0.0 and self.hand_gap_at(q) < self.hand_gap

    def settle_with_hands(self, q: F64) -> F64:
        """``settle``, and the hands opened to ``hand_gap`` if they are closer (for poses made outside the path)."""
        q = self.settle(q)
        if self.hand_gap > 0.0 and self.hand_gap_at(q) < self.hand_gap + HAND_GAP_HEADROOM_M / 2:
            q = np.clip(q + self._hand_fix(q), self.lower, self.upper)
        return q

    def _step_within_limits(self, lhs: F64, rhs: F64, q: F64) -> F64:
        """The least-squares step, re-solved without the leg joints a limit stops.

        Solving as if there were no limits and clipping afterwards loses the
        correction outright when the cheapest joint for it is already at its
        limit: the step gives that joint the work, the clip discards it, and
        no other joint takes it up. A planted sole in a wide stance stayed
        tilted by exactly the stance angle beyond the ankle's 15 degrees of
        roll, at any weight, because the hip that could level it never moved.

        Legs only. Freed the same way, an arm reaching across the chest past
        the G1's shoulder-roll limit found a detour through shoulder pitch and
        yaw, raised overhead, and stayed in it after the dancer's arm came
        down (reference clip, 5.9-6.1 s).
        """
        free = np.ones(len(q), dtype=bool)
        step = np.zeros(len(q))
        for _ in range(4):
            step[:] = 0.0
            step[free] = np.linalg.solve(lhs[np.ix_(free, free)], rhs[free])
            step = np.clip(step, -MAX_STEP, MAX_STEP)
            at_limit = ((q <= self.lower + 1e-9) & (step < 0.0)) | ((q >= self.upper - 1e-9) & (step > 0.0))
            stopped = free & self._leg & at_limit
            if not stopped.any():
                break
            free &= ~stopped
        return step

    def sole_height(self, q: F64, rotation: F64) -> float:
        """Pelvis height that puts the lowest sole corner on the floor."""
        poses = self.robot.forward(q)
        lowest = np.inf
        for link in _SOLE_LINKS:
            for corner in _SOLE_CORNERS_H:
                p = rotation @ (poses[link] @ corner)[:3]
                lowest = min(lowest, float(p[2]))
        return -lowest

    def sole_heights(self, q: F64, rotations: F64) -> F64:
        """``sole_height`` of every frame at once: ``q`` ``(T, J)``, ``rotations`` ``(T, 3, 3)`` or one ``(3, 3)``.

        Bit-for-bit the per-frame answer (stacked ``matmul`` throughout, see
        ``Robot.forward_batch``), for a fraction of the per-frame calls' cost.
        """
        q = np.asarray(q, dtype=np.float64)
        if len(q) == 0:
            return np.zeros(0)
        rotations = np.asarray(rotations, dtype=np.float64)
        if rotations.ndim == 2:
            rotations = np.tile(rotations, (len(q), 1, 1))
        poses = self.robot.forward_batch(q)[0]
        heights = []
        for link in _SOLE_LINKS:
            for corner in _SOLE_CORNERS_H:
                p = rotations @ (poses[link] @ corner)[:, :3, None]
                heights.append(p[:, 2, 0])
        z = np.stack(heights, axis=1)
        # As ``min`` over the corners in turn: a NaN corner is passed over.
        return np.asarray(-np.where(np.isnan(z), np.inf, z).min(axis=1))

    def retarget(
        self,
        frames: tuple[PoseFrame, ...],
        track_id: int = 0,
        on_progress: Callable[[int, int], None] | None = None,
        to_world: F64 | None = None,
    ) -> RobotMotion:
        """Every frame of ``frames`` for ``track_id``. Frames without the person hold the last pose.

        ``to_world`` is the rotation from the keypoints' axes to x-forward,
        y-left, z-up. Left out, it is estimated, which a camera's axes need
        (``estimate_up``); a source already in a gravity-aligned world passes
        it, since a dancer leaning forward all clip would tilt the estimate.
        """
        people = [next((p for p in f.people if p.track_id == track_id), None) for f in frames]
        samples = [
            (p.keypoints_3d.astype(np.float64), p.scores)
            for p in people
            if p is not None and p.keypoints_3d is not None
        ]
        if to_world is None:
            to_world = camera_to_world(estimate_up(samples))
        times = np.array(
            [f.timestamp_s if f.timestamp_s is not None else float(i) for i, f in enumerate(frames)], dtype=np.float64
        )

        plants = foot_plant(people, times)
        bias = foot_bias(people, plants, to_world)
        count, joints = len(frames), len(self.robot.actuated)
        q_all = np.zeros((count, joints))
        rotations = np.tile(np.eye(3), (count, 1, 1))
        valid = np.zeros(count, dtype=bool)
        errors = np.full(count, np.nan)
        aimed = np.full((count, len(TARGET_NAMES), 3), np.nan)
        size = len(samples[0][1]) if samples else 0
        human = np.full((count, size, 3), np.nan)
        q = np.zeros(joints)
        rotation = np.eye(3)
        heading_filter = OneEuroFilter(min_cutoff=0.8, beta=0.3)
        unwrapped: float | None = None
        first = True
        for t, person in enumerate(people):
            if person is not None and person.keypoints_3d is not None:
                world = person.keypoints_3d.astype(np.float64) @ to_world.T
                raw = heading_of(world)
                if unwrapped is not None:                      # keep the heading continuous through ±pi
                    raw = unwrapped + (raw - unwrapped + np.pi) % (2 * np.pi) - np.pi
                unwrapped = float(heading_filter(np.array([raw]), float(times[t]))[0])
                rotation = pelvis_frame(world, unwrapped)
                hip_mid = (world[L_HIP] + world[R_HIP]) / 2
                local = (world - hip_mid) @ rotation          # into the pelvis frame
                plant_t = (plants[t, 0], plants[t, 1])
                warm, errors[t] = self.solve(
                    local, person.scores, q, iterations=40 if first else None, plant=plant_t, foot_bias=bias
                )
                q = warm
                if np.any(self._shoulder & ((warm <= self.lower + PINNED) | (warm >= self.upper - PINNED))):
                    # A shoulder pinned at a limit may be wound up: started
                    # from the last frame, an arm that reached past the G1's
                    # range stays at its limits after the dancer's arm moves
                    # on. Solve again from the arms at rest; keep the better.
                    seed = warm.copy()
                    seed[self._arm] = 0.0
                    fresh, error = self.solve(local, person.scores, seed, iterations=40, plant=plant_t, foot_bias=bias)
                    closer = error < min(RESTART_KEEP * errors[t], errors[t] - RESTART_GAIN_M)
                    if closer and self.intrusion(fresh) <= self.intrusion(warm) + 1e-3:
                        q, errors[t] = fresh, error
                if np.any(self._leg_trap & ((q <= self.lower + PINNED) | (q >= self.upper - PINNED))):
                    # The same for a leg: a knee locked straight, or a hip
                    # turned to the end of its yaw, can be a leg wound round
                    # that cannot bend forwards. On an Awa Odori clip a hip at
                    # its inward limit held the knee straight for 25 s while
                    # the dancer's was bent 53 degrees.
                    # Only the legs are taken from it: the arms were settled
                    # already, and re-solved they can land elsewhere.
                    seed = q.copy()
                    seed[self._leg] = 0.0
                    fresh, error = self.solve(local, person.scores, seed, iterations=40, plant=plant_t, foot_bias=bias)
                    legs = q.copy()
                    legs[self._leg] = fresh[self._leg]
                    closer = error < min(RESTART_KEEP * errors[t], errors[t] - RESTART_GAIN_M)
                    if closer and self.intrusion(legs, legs=True) <= self.intrusion(q, legs=True) + 1e-3:
                        q, errors[t] = legs, error
                goals = self.targets(local, person.scores, self.robot.forward(q), plant_t, bias)
                for k, name in enumerate(TARGET_NAMES):
                    if name in goals:
                        aimed[t, k] = goals[name][0]
                trusted = person.scores >= MIN_SCORE
                human[t, trusted] = local[trusted]
                valid[t] = True
                first = False
            q_all[t] = q
            rotations[t] = rotation
            if on_progress is not None:
                on_progress(t + 1, count)
        heights = self.sole_heights(q_all, rotations)
        q_all = limit_speed(q_all, valid, times, self._arm_speed, self._arm)
        motion = RobotMotion(
            joint_names=self.robot.joint_names,
            times=times,
            q=q_all,
            root_rotation=rotations,
            root_height=heights,
            valid=valid,
            error=errors,
            camera_to_world=to_world,
            track_id=track_id,
            targets=aimed,
            human=human,
        )
        if self.trajectory_sigma > 0.0:
            motion = smooth_motion(motion, self.lower, self.upper, self.trajectory_sigma)
        # Averaging two clear poses, or holding back a fast arm, can put it
        # through the body: on the reference clip, an elbow 5.6 cm into the
        # torso at 6.07 s between frames that each kept it out. The same goes
        # for a sole's tilt.
        for t in map(int, np.flatnonzero(motion.valid)):
            motion.q[t] = self.settle(motion.q[t])
        motion.root_height = self.sole_heights(motion.q, motion.root_rotation)
        return motion


def limit_speed(q: F64, valid: NDArray[np.bool_], times: F64, speed: F64, joints: NDArray[np.bool_]) -> F64:
    """``q`` with each of ``joints`` kept within ``speed`` (radians per second) of its previous valid frame.

    Forward in time: a joint that would jump is held back and catches up at
    that speed, and a frame without the person holds the last pose as it was
    held back, not as solved. The trajectory smoothing after it averages
    neighbouring frames, which cannot make a step larger; the push out of the
    body after that can (see ``Retargeter.retarget``).
    """
    out = q.copy()
    previous: int | None = None
    for t in range(len(q)):
        if previous is not None:
            if valid[t]:
                step = speed * max(float(times[t] - times[previous]), 0.0)
                out[t] = np.where(joints, np.clip(out[t], out[previous] - step, out[previous] + step), out[t])
            else:
                out[t] = np.where(joints, out[previous], out[t])
        if valid[t]:
            previous = t
    return out


def settle_along(settle: Callable[[F64], F64], frames: F64, rate: float, ends_fixed: bool = True) -> F64:
    """``frames`` — a path — passed through ``settle`` in order, the correction carried from one to the next.

    Settled one by one, neighbouring poses can be pushed out of the body
    different ways — a hand one way round a hip and the next the other — and
    the robot would have to jump between them. Each frame starts instead from
    the last one's correction, so the path stays on one side; and the
    correction relaxes by at most ``rate`` (radians, any joint) a frame, so an
    arm that has gone round the body comes back gradually once it is past,
    not all at once. With ``ends_fixed`` the path must arrive at its next pose
    as it is, so the correction is also held to what can still relax in the
    frames left.
    """
    out = np.array(frames, dtype=np.float64, copy=True)
    correction = np.zeros(out.shape[1])
    count = len(out)
    for k in range(count):
        relaxed = correction - np.clip(correction, -rate, rate)
        if ends_fixed:
            room = rate * (count - k)
            relaxed = np.clip(relaxed, -room, room)
        settled = settle(out[k] + relaxed)
        correction = settled - out[k]
        out[k] = settled
    return out


# ------------------------------------------------------------- planted feet

#: Seconds either side over which a person's on-screen torso length is
#: averaged to measure foot speed in (see ``foot_plant``).
PLANT_SCALE_S = 0.25


def _plant_points(person: PersonPose) -> tuple[NDArray[np.floating[Any]], float]:
    """The points ``foot_plant`` measures a person by, and the smallest torso that counts as seen.

    The image, for a person from a video: a low camera's lifted feet always sit
    nearer the floor than they are. A fitted body in a gravity-aligned world
    (``Space.WORLD_M``) has no image, and its feet are where they are: those, in
    metres.
    """
    if person.space_3d is Space.WORLD_M and person.keypoints_3d is not None:
        return person.keypoints_3d, 0.05
    return person.keypoints, 1.0


def foot_plant(people: list[PersonPose | None], times: F64) -> F64:
    """``(T, 2)`` how planted each foot (left, right) is per frame, 0 to 1, from its speed.

    A foot's speed is that of the mean of its heel and two toes — in the image,
    or in the world for a fitted body (``_plant_points``) — in torso lengths
    (hip midpoint to shoulder midpoint) per second: the person's torso *in that
    moment*, averaged over ``PLANT_SCALE_S`` either side, not over the whole
    clip: a dancer twice as far from the camera is half the size on screen,
    and measured in the clip's median torso their feet read half as fast,
    still while they step. Frames without the person, or with the foot unseen,
    are 0.
    """
    count = len(people)
    plant = np.zeros((count, 2))
    points = [_plant_points(p) if p is not None else None for p in people]
    floor = next((item[1] for item in points if item is not None), 1.0)
    torso = np.array([
        float(np.linalg.norm((item[0][L_SHOULDER] + item[0][R_SHOULDER]) / 2 - (item[0][L_HIP] + item[0][R_HIP]) / 2))
        if item is not None else np.nan
        for item in points
    ])
    seen_torso = np.isfinite(torso)
    if count < 2 or not seen_torso.any() or np.median(torso[seen_torso]) < floor:
        return plant
    # Per frame, a moving average of the frames where the person is seen.
    fps = (count - 1) / max(float(times[-1] - times[0]), 1e-9)
    radius = max(1, int(round(PLANT_SCALE_S * fps)))
    sums = np.concatenate([[0.0], np.cumsum(np.where(seen_torso, torso, 0.0))])
    counts = np.concatenate([[0.0], np.cumsum(seen_torso.astype(np.float64))])
    lo = np.clip(np.arange(count) - radius, 0, count)
    hi = np.clip(np.arange(count) + radius + 1, 0, count)
    total, weight = sums[hi] - sums[lo], counts[hi] - counts[lo]
    scale = np.where(weight > 0, total / np.maximum(weight, 1e-9), np.median(torso[seen_torso]))
    scale = np.maximum(scale, floor)
    dims = next(item[0].shape[1] for item in points if item is not None)
    feet = ((L_HEEL, L_BIG_TOE, L_SMALL_TOE), (R_HEEL, R_BIG_TOE, R_SMALL_TOE))
    for side, parts in enumerate(feet):
        index = list(parts)
        seen = np.array([p is not None and bool(np.all(p.scores[index] >= MIN_SCORE)) for p in people])
        where = np.array([
            item[0][index].mean(axis=0) if item is not None else np.full(dims, np.nan) for item in points
        ], dtype=np.float64)
        speed = np.linalg.norm(np.gradient(where, times, axis=0), axis=1) / scale
        planted = np.clip((PLANT_MOVING - speed) / (PLANT_MOVING - PLANT_STILL), 0.0, 1.0)
        plant[:, side] = np.where(seen & np.isfinite(planted), planted, 0.0)
    if dims == 3:
        # In a world with z up, a still foot can be held up (at the top of a
        # kick) rather than standing: only a foot near the other's height is
        # planted. On an Awa Odori clip 7% of the frames with a foot raised
        # over 10 cm had it planted, and so levelled as if it stood.
        for side, (own, other) in enumerate(((feet[0], feet[1]), (feet[1], feet[0]))):
            raised = np.array([
                float(item[0][list(own), 2].min() - item[0][list(other), 2].min()) if item is not None else 0.0
                for item in points
            ])
            plant[raised > PLANT_RAISED_M, side] = 0.0
    return plant


def foot_bias(people: list[PersonPose | None], plant: F64, to_world: F64) -> float:
    """The lifted feet's median slope where they are planted, radians (negative: toes down).

    A planted foot is flat, so whatever slope its keypoints show is the
    model's, not the dancer's — about 9 degrees toes down on the reference
    clip, whichever way the foot points. It is taken out of every foot, moving
    ones included. 0 when too few planted feet are seen to measure it.
    """
    slopes = []
    for t, person in enumerate(people):
        if person is None or person.keypoints_3d is None:
            continue
        world = person.keypoints_3d.astype(np.float64) @ to_world.T
        for side, (heel, big, small) in enumerate(((L_HEEL, L_BIG_TOE, L_SMALL_TOE), (R_HEEL, R_BIG_TOE, R_SMALL_TOE))):
            if plant[t, side] < 1.0:
                continue
            v = (world[big] + world[small]) / 2 - world[heel]
            slopes.append(float(np.arctan2(v[2], np.linalg.norm(v[:2]))))
    if len(slopes) < FOOT_BIAS_SAMPLES:
        return 0.0
    return float(np.clip(np.median(slopes), -FOOT_PITCH_MAX, FOOT_PITCH_MAX))


# ---------------------------------------------------------- trajectory smoothing

def smooth_motion(
    motion: RobotMotion, lower: F64, upper: F64, sigma_frames: float = TRAJECTORY_SIGMA_FRAMES
) -> RobotMotion:
    """``motion`` with each joint's trajectory low-passed forwards and backwards, then re-clamped.

    Zero-phase (a symmetric kernel), so a move is not delayed — the robot does
    not lag the dancer it sits beside. Only valid frames are smoothed; frames
    without the person keep the held pose. Root heights are recomputed by the
    caller if needed; this touches joint angles only.
    """
    if sigma_frames <= 0.0 or len(motion.q) < 3:
        return motion
    radius = max(1, int(round(3 * sigma_frames)))
    offsets = np.arange(-radius, radius + 1)
    kernel = np.exp(-0.5 * (offsets / sigma_frames) ** 2)
    kernel /= kernel.sum()
    padded = np.pad(motion.q, ((radius, radius), (0, 0)), mode="edge")
    smoothed = np.stack([np.convolve(padded[:, j], kernel, mode="valid") for j in range(motion.q.shape[1])], axis=1)
    q = np.where(motion.valid[:, None], np.clip(smoothed, lower, upper), motion.q)
    return replace(motion, q=q, extras={**motion.extras, "trajectory_sigma_frames": sigma_frames})


# ------------------------------------------------------------ speed and time


@dataclass(frozen=True)
class SpeedReport:
    """How hard a motion drives the motors, against the speed each joint may use."""

    peak_velocity: F64         # (J,) rad/s
    limit: F64                 # (J,) rad/s, the motors' rated speeds (the URDF's ``velocity``)
    worst_joint: str
    worst_fraction: float      # peak / motor limit for the joint nearest its allowed speed
    slowdown: float            # play at 1/slowdown to keep every joint within its allowed speed
    budget: float
    #: (J,) rad/s, the speed each joint may use: ``budget`` of its motor, and
    #: at most the speed limit if one was given.
    allowed: F64 | None = None
    max_speed: float | None = None


def speed_report(motion: RobotMotion, limits: F64, budget: float = 0.5, max_speed: float | None = None) -> SpeedReport:
    """Peak joint speeds of exactly this trajectory, and how much slower it must run to stay within what is allowed.

    The URDF's ``velocity`` is the motor's ceiling, not a comfortable speed;
    ``budget`` is the fraction of it a motion may use (0.5 by default), and
    ``max_speed`` (rad/s, every joint) a lower limit still, if given. The
    peak is the true maximum of the trajectory as it will be played or
    exported — not a percentile — so a fast moment is never averaged away.
    """
    allowed = budget * np.asarray(limits, dtype=np.float64)
    if max_speed is not None:
        allowed = np.minimum(allowed, float(max_speed))
    q, t = motion.q, motion.times
    if len(t) < 3:
        zero = np.zeros(q.shape[1])
        return SpeedReport(zero, limits, motion.joint_names[0], 0.0, 1.0, budget, allowed, max_speed)
    velocity = np.gradient(q, t, axis=0)
    velocity[~motion.valid] = 0.0
    peak = np.abs(velocity).max(axis=0)
    over = peak / allowed
    worst = int(np.argmax(over))
    slowdown = max(1.0, float(over[worst]))
    return SpeedReport(
        peak, limits, motion.joint_names[worst], float(peak[worst] / limits[worst]), slowdown, budget,
        allowed, max_speed
    )


def retime(motion: RobotMotion, slowdown: float) -> RobotMotion:
    """The same motion played ``slowdown`` times slower, resampled at the original frame rate.

    Joint angles are interpolated linearly between solved frames; root heights
    likewise; root rotations are taken from the nearest frame (they change
    slowly at a frame's scale and a nearest pick keeps them orthonormal).
    """
    if slowdown <= 1.0 + 1e-9:
        return motion
    t = motion.times - motion.times[0]
    fps = motion.fps
    new_t = np.arange(0.0, t[-1] * slowdown + 1e-9, 1.0 / fps)
    source = new_t / slowdown
    q = np.stack([np.interp(source, t, motion.q[:, j]) for j in range(motion.q.shape[1])], axis=1)
    nearest = np.clip(np.searchsorted(t, source), 0, len(t) - 1)
    return replace(
        motion,
        times=new_t + motion.times[0],
        q=q,
        root_rotation=motion.root_rotation[nearest],
        root_height=np.interp(source, t, motion.root_height),
        valid=motion.valid[nearest],
        error=motion.error[nearest],
        targets=None if motion.targets is None else motion.targets[nearest],
        human=None if motion.human is None else motion.human[nearest],
        clip_time=np.interp(source, t, motion.clip_time if motion.clip_time is not None else motion.times),
        extras={**motion.extras, "slowdown": slowdown},
    )
