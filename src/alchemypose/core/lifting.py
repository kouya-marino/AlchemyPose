"""From image pixels plus root-relative depth to a metric 3D skeleton.

RTMW3D gives each keypoint an image position in pixels and a depth in metres
relative to the hips. A 3D skeleton needs all three axes in the same unit, so
the pixel offsets have to become metres — and the scale that does that depends
on how far away the person is, which a single camera cannot know.

The scale is recovered from the body itself. The two shoulder-to-hip segments
are close to one length on adults (``TORSO_M``), and unlike a limb they are
rarely bent or hidden. For each one, its true length ``L`` relates to what is
measured by ``L² = (s · d_px)² + dz²``: ``d_px`` is the segment's length in the
image, ``dz`` its depth extent from the model, ``s`` the unknown metres per pixel.
So ``s = sqrt(L² - dz²) / d_px``, which accounts for a torso leaning towards the
camera instead of mistaking the foreshortening for distance. The two estimates
are averaged; a frame with neither falls back to the shoulder width.

That is weak perspective — one scale for the whole person — which is accurate to
a few percent for a body a few metres from a phone camera, and it is what makes
the result usable for the one thing the 3D side needs from it: the *direction* of
every bone. The absolute size is only as good as ``TORSO_M`` is for this person,
and nothing downstream depends on it.

Axes are OpenCV's camera axes, right-handed: x right, y down, z away from the
camera, metres, origin at the midpoint of the hips (``Space.ROOT_REL``). The
y-up conversion for glTF happens at export and nowhere else.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
from numpy.typing import NDArray

from alchemypose.core.schema import PoseFrame

F32 = NDArray[np.float32]

#: Shoulder-to-hip length, metres, for COCO's shoulder and hip keypoints.
TORSO_M = 0.50
#: Shoulder-to-shoulder, metres, for the fallback.
SHOULDERS_M = 0.36

L_SHOULDER, R_SHOULDER, L_HIP, R_HIP = 5, 6, 11, 12
#: A keypoint below this confidence is not trusted to set the scale.
MIN_SCORE = 0.3


def root_of(points: F32) -> F32:
    """The midpoint of the hips — MMPose's root for RTMW3D."""
    return np.asarray((points[L_HIP] + points[R_HIP]) / 2.0, dtype=np.float32)


def _segment_scale(kp2d: F32, z: F32, a: int, b: int, length: float) -> float | None:
    d_px = float(np.linalg.norm(kp2d[a] - kp2d[b]))
    if d_px < 2.0:
        return None
    dz = float(z[a] - z[b])
    # A depth extent at or beyond the segment length would mean an impossible
    # pose; keep at least 30% of the length in the image plane.
    in_plane = np.sqrt(max(length**2 - dz**2, (0.3 * length) ** 2))
    return float(in_plane / d_px)


def metres_per_pixel(kp2d: F32, z: F32, scores: F32) -> float | None:
    """The weak-perspective scale for one person, or ``None`` if nothing sets it."""
    estimates = [
        scale
        for a, b in ((L_SHOULDER, L_HIP), (R_SHOULDER, R_HIP))
        if scores[a] >= MIN_SCORE and scores[b] >= MIN_SCORE
        and (scale := _segment_scale(kp2d, z, a, b, TORSO_M)) is not None
    ]
    if estimates:
        return float(np.mean(estimates))
    if scores[L_SHOULDER] >= MIN_SCORE and scores[R_SHOULDER] >= MIN_SCORE:
        return _segment_scale(kp2d, z, L_SHOULDER, R_SHOULDER, SHOULDERS_M)
    return None


def lift(kp2d: F32, z: F32, scores: F32) -> F32 | None:
    """``(K, 3)`` metres, root-relative, OpenCV axes — or ``None`` if no scale is found."""
    scale = metres_per_pixel(kp2d, z, scores)
    if scale is None:
        return None
    xy = (kp2d - root_of(kp2d)) * scale
    out = np.column_stack([xy, z - (z[L_HIP] + z[R_HIP]) / 2.0]).astype(np.float32)
    out[scores <= 0.0] = 0.0
    return out


# ------------------------------------------------------- a turn seen in mirror

#: Feet, as (heel, big toe, small toe), for the facing check.
_FEET = ((19, 17, 18), (22, 20, 21))
#: Each arm from its shoulder down: elbow, wrist, and the 21 hand keypoints.
_ARMS = {
    5: (5, 7, 9, *range(91, 112)),
    6: (6, 8, 10, *range(112, 133)),
}
#: A foot's length in torso lengths (about 0.22 m against ``TORSO_M``): a foot
#: pointing straight across the image spans this much of it.
FOOT_TORSO = 0.45
#: The least twist between where the torso faces and where *both* feet point,
#: degrees, that is taken as a mirrored reading rather than a pose. Hips to
#: shoulders twist 45-60 degrees at most, and feet are turned out from the hips
#: rather than against them; a dancer's ordinary counter-twist of 40 degrees
#: must be left alone. On the reference clip's turn the reading implied 90-140.
TWIST_IMPOSSIBLE_DEG = 70.0
#: A run of mirrored frames is carried this far (seconds) into neighbours whose
#: feet do not settle it, but whose torso keeps the same mirrored reading.
#: RTMW3D flickers: through the reference clip's turn it read the mirror on
#: frames the feet could not judge (the torso near facing, a foot turning).
BRIDGE_S = 0.2


def facing_x(points: F32) -> float:
    """The x (image-across) component of the torso's forward axis, built as the retargeter builds it."""
    up = (points[L_SHOULDER] + points[R_SHOULDER]) / 2 - (points[L_HIP] + points[R_HIP]) / 2
    up = up / max(float(np.linalg.norm(up)), 1e-9)
    left = points[L_SHOULDER] - points[R_SHOULDER]
    left = left - up * float(left @ up)
    left = left / max(float(np.linalg.norm(left)), 1e-9)
    return float(np.cross(left, up)[0])


def feet_across(kp2d: F32, scores: F32) -> float | None:
    """Which way both feet point across the image — or ``None`` if they disagree or are unseen.

    In the image a foot's heel-to-toe line shows directly whether the toes point
    left or right; that part of a foot's direction needs no depth at all. The
    value is signed (negative: towards image left) and is the sine of the less
    sideways foot's angle off pointing at the camera.
    """
    torso_px = float(np.linalg.norm(root_of(kp2d) - (kp2d[L_SHOULDER] + kp2d[R_SHOULDER]) / 2))
    if torso_px < 2.0:
        return None
    across = []
    for heel, big, small in _FEET:
        if min(scores[heel], scores[big], scores[small]) < MIN_SCORE:
            return None
        across.append(float(((kp2d[big] + kp2d[small]) / 2 - kp2d[heel])[0]) / torso_px / FOOT_TORSO)
    if np.sign(across[0]) != np.sign(across[1]):
        return None
    return float(np.sign(across[0]) * min(1.0, min(abs(a) for a in across)))


def turn_verdict(points: F32, kp2d: F32, scores: F32) -> int:
    """+1 if the torso's turn contradicts both feet (a mirrored reading), -1 if both feet confirm it, else 0."""
    if min(scores[L_SHOULDER], scores[R_SHOULDER], scores[L_HIP], scores[R_HIP]) < MIN_SCORE:
        return 0
    turn = facing_x(points)
    feet = feet_across(kp2d, scores)
    if feet is None:
        return 0
    if np.sign(turn) == np.sign(feet):
        return -1 if min(abs(turn), abs(feet)) > 0.0 else 0
    twist = np.degrees(np.arcsin(min(1.0, abs(turn)))) + np.degrees(np.arcsin(abs(feet)))
    return 1 if twist >= TWIST_IMPOSSIBLE_DEG else 0


def swap_shoulder_depths(points: F32, scores: F32) -> F32:
    """``points`` with the shoulders' depths swapped about their midpoint; each arm and hand moves with its shoulder."""
    out = points.copy()
    middle = (points[L_SHOULDER, 2] + points[R_SHOULDER, 2]) / 2.0
    for shoulder, chain in _ARMS.items():
        shift = 2.0 * (middle - points[shoulder, 2])
        index = np.array(chain)
        seen = scores[index] > 0.0
        out[index[seen], 2] += shift
    return out


def unmirror_turn(points: F32, kp2d: F32, scores: F32) -> F32:
    """One frame on its own: ``points`` with a mirrored turn corrected (see ``unmirror_turns``)."""
    return swap_shoulder_depths(points, scores) if turn_verdict(points, kp2d, scores) > 0 else points


def unmirror_turns(frames: tuple[PoseFrame, ...]) -> tuple[PoseFrame, ...]:
    """``frames`` with each tracked person's mirrored turns corrected, in place of the model's reading.

    A body turned side-on looks the same in one image whether it turned left or
    right; only the depth tells them apart, and RTMW3D sometimes picks the
    mirror — on the reference clip it flickers between the two through a turn.
    The mirror turns the chest away from where the dancer faces, so an arm
    reaching forward across the chest comes out *behind* the back, and a
    retargeted robot copies it.

    The feet settle it. When the torso faces one way and both feet clearly point
    the other — a twist past ``TWIST_IMPOSSIBLE_DEG`` — the shoulders swap depth
    about their midpoint and each arm and hand moves with its shoulder (the
    model's depths *along* the arm are kept); the head, hips and legs do not
    move. A run of such frames is carried up to ``BRIDGE_S`` into neighbours
    that keep the same mirrored reading, and stops where the feet confirm that
    reading; frames the model already reads the right way round are left as
    they are, and do not stop it.
    """
    # A person without a track id is on their own: nothing says the
    # untracked people of a photograph, or of two frames, are one person.
    tracks: dict[object, list[tuple[int, int]]] = {}
    for f, frame in enumerate(frames):
        for p, person in enumerate(frame.people):
            if person.keypoints_3d is not None:
                key = person.track_id if person.track_id is not None else ("untracked", f, p)
                tracks.setdefault(key, []).append((f, p))
    flips: set[tuple[int, int]] = set()
    for members in tracks.values():
        people = [frames[f].people[p] for f, p in members]
        times = np.array([
            frames[f].timestamp_s if frames[f].timestamp_s is not None else frames[f].frame_index / 30.0
            for f, _ in members
        ])
        verdicts = [turn_verdict(q.keypoints_3d, q.keypoints, q.scores) for q in people]  # type: ignore[arg-type]
        turns = [facing_x(q.keypoints_3d) for q in people]  # type: ignore[arg-type]
        for k, verdict in enumerate(verdicts):
            if verdict <= 0:
                continue
            flips.add(members[k])
            mirrored = np.sign(turns[k])
            for step in (-1, 1):
                j = k + step
                while 0 <= j < len(members) and abs(times[j] - times[k]) <= BRIDGE_S + 1e-9:
                    if np.sign(turns[j]) == mirrored:
                        if verdicts[j] < 0:          # the feet confirm this reading: not a mirror
                            break
                        flips.add(members[j])
                    j += step
    if not flips:
        return frames
    out = []
    for f, frame in enumerate(frames):
        fixed = tuple(
            replace(person, keypoints_3d=swap_shoulder_depths(person.keypoints_3d, person.scores))
            if (f, p) in flips and person.keypoints_3d is not None else person
            for p, person in enumerate(frame.people)
        )
        out.append(replace(frame, people=fixed))
    return tuple(out)
