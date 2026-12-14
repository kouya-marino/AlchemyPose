"""Retargeted motion kept on disk, so a clip opened again shows its G1 at once.

Retargeting a clip takes minutes (every frame solved, then every step between
frames made feasible); reading it back takes milliseconds. What is kept is what
the retarget produced before any timing — the dance and its dense path
(``Retargeter.retarget`` and ``Retargeter.dense_path``) — because the speed
limit, the loops and the standing up are re-applied on every change anyway.

The key is a hash of exactly what the retarget reads: the chosen person's
keypoints on every frame (2D, 3D, scores, frame times), the body's world
rotation when there is one, the retarget's settings and this package's version.
A different preset, body, person or setting is a different key; nothing has to
be told when a clip changes. Files are plain ``.npz`` arrays with the extras as
JSON — pickle is never enabled — and are written to a temporary name first, so
an interrupted write leaves nothing to be read back. An unreadable entry is a
miss, never a crash.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import tempfile
from pathlib import Path

import numpy as np

from alchemypose import __version__
from alchemypose.core.schema import PoseFrame
from alchemypose.inference import weights
from alchemypose.robot.retarget import RobotMotion

_log = logging.getLogger(__name__)

#: RobotMotion's arrays that are always there, and the ones that may be ``None``.
_ARRAYS = ("times", "q", "root_rotation", "root_height", "valid", "error", "camera_to_world")
_OPTIONAL = ("targets", "human", "clip_time")


def retarget_cache_dir() -> Path:
    path = weights.cache_dir() / "retargets"
    path.mkdir(parents=True, exist_ok=True)
    return path


def motion_key(
    frames: tuple[PoseFrame, ...],
    track_id: int,
    to_world: np.ndarray | None,
    *,
    joint_names: list[str],
    hands: str,
    max_lift: float,
    hand_gap: float,
) -> str:
    """Identifies one retarget of one person through one set of frames."""
    digest = hashlib.sha256()
    digest.update(f"{__version__}|{track_id}|{hands}|{max_lift!r}|{hand_gap!r}|{','.join(joint_names)}".encode())
    digest.update(b"none" if to_world is None else np.ascontiguousarray(to_world, dtype=np.float64).tobytes())
    for frame in frames:
        digest.update(f"|{frame.frame_index}|{frame.timestamp_s!r}|{frame.image_size}".encode())
        person = next((p for p in frame.people if p.track_id == track_id), None)
        if person is None:
            digest.update(b"-")
            continue
        digest.update(np.ascontiguousarray(person.keypoints).tobytes())
        digest.update(np.ascontiguousarray(person.scores).tobytes())
        digest.update(b"-" if person.keypoints_3d is None else np.ascontiguousarray(person.keypoints_3d).tobytes())
        digest.update(f"{person.space_3d}".encode())
    return digest.hexdigest()[:32]


def _encode(value: object) -> object:
    if isinstance(value, np.ndarray):
        return {"__ndarray__": value.tolist(), "dtype": str(value.dtype)}
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"{type(value).__name__} is not kept in the retarget cache")


def _decode(value: dict[str, object]) -> object:
    if "__ndarray__" in value:
        return np.asarray(value["__ndarray__"], dtype=str(value["dtype"]))
    return value


def _arrays(prefix: str, motion: RobotMotion) -> dict[str, np.ndarray]:
    out = {f"{prefix}.{name}": np.asarray(getattr(motion, name)) for name in _ARRAYS}
    for name in _OPTIONAL:
        value = getattr(motion, name)
        if value is not None:
            out[f"{prefix}.{name}"] = np.asarray(value)
    out[f"{prefix}.meta"] = np.array(json.dumps(
        {"joint_names": motion.joint_names, "track_id": motion.track_id, "extras": motion.extras}, default=_encode,
    ))
    return out


def _motion(prefix: str, data: np.lib.npyio.NpzFile) -> RobotMotion:
    meta = json.loads(str(data[f"{prefix}.meta"]), object_hook=_decode)

    def optional(name: str) -> np.ndarray | None:
        return data[f"{prefix}.{name}"] if f"{prefix}.{name}" in data.files else None

    return RobotMotion(
        joint_names=list(meta["joint_names"]),
        times=data[f"{prefix}.times"],
        q=data[f"{prefix}.q"],
        root_rotation=data[f"{prefix}.root_rotation"],
        root_height=data[f"{prefix}.root_height"],
        valid=data[f"{prefix}.valid"],
        error=data[f"{prefix}.error"],
        camera_to_world=data[f"{prefix}.camera_to_world"],
        track_id=int(meta["track_id"]),
        extras=dict(meta["extras"]),
        targets=optional("targets"),
        human=optional("human"),
        clip_time=optional("clip_time"),
    )


def load(key: str) -> tuple[RobotMotion, RobotMotion] | None:
    """The cached ``(dance, dense path)`` for ``key``, or ``None``."""
    path = retarget_cache_dir() / f"{key}.npz"
    if not path.exists():
        return None
    try:
        with np.load(path, allow_pickle=False) as data:
            return _motion("dance", data), _motion("path", data)
    except Exception as exc:  # noqa: BLE001 - a corrupt entry is a miss, not a crash
        _log.warning("ignoring unreadable cached retarget %s (%s)", path.name, exc)
        return None


def store(key: str, dance: RobotMotion, path: RobotMotion) -> Path | None:
    """Keep ``(dance, dense path)`` under ``key``; ``None`` (and a log line) if it cannot be kept."""
    target = retarget_cache_dir() / f"{key}.npz"
    try:
        arrays = {**_arrays("dance", dance), **_arrays("path", path)}
    except TypeError as exc:                  # an extra that is not plain data: run again next time
        _log.warning("retarget not cached: %s", exc)
        return None
    fd, tmp = tempfile.mkstemp(dir=target.parent, suffix=".part.npz")
    try:
        with os.fdopen(fd, "wb") as handle:
            np.savez(handle, **arrays)  # type: ignore[arg-type]
        os.replace(tmp, target)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
    return target
