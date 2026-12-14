"""Retargets kept on disk: read back exactly as they were made, keyed on what they were made from."""

from dataclasses import fields, replace
from pathlib import Path

import numpy as np
import pytest

from alchemypose.robot import cache, export
from alchemypose.robot.retarget import Retargeter, RobotMotion
from alchemypose.robot.urdf import load_urdf
from tests.unit.test_robot_retarget import _arm_clip

G1 = load_urdf(Path(__file__).resolve().parents[1] / "fixtures" / "unitree_g1" / "g1_29dof_rev_1_0.urdf")


@pytest.fixture(autouse=True)
def _private_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cache, "retarget_cache_dir", lambda: tmp_path)


def _key(frames, track_id=0, to_world=None, **settings):  # type: ignore[no-untyped-def]
    return cache.motion_key(frames, track_id, to_world, joint_names=G1.joint_names,
                            **{"hands": "inspire", "max_lift": 0.15, "hand_gap": 0.03, **settings})


def _same(a: RobotMotion, b: RobotMotion) -> None:
    for f in fields(RobotMotion):
        x, y = getattr(a, f.name), getattr(b, f.name)
        if isinstance(x, np.ndarray) or isinstance(y, np.ndarray):
            assert x is not None and y is not None, f.name
            assert np.array_equal(x, y, equal_nan=True), f.name
            assert np.asarray(x).dtype == np.asarray(y).dtype, f.name
        else:
            assert x == y, f.name


@pytest.fixture(scope="module")
def made() -> tuple[tuple, RobotMotion, RobotMotion]:
    frames = _arm_clip([(0.0, 0.2, -1.0)] * 8 + [(0.0, 0.2, 1.0)] * 8 + [(0.3, -1.0, 0.0)] * 8)
    retargeter = Retargeter(G1)
    dance = retargeter.retarget(frames)
    return frames, dance, retargeter.dense_path(dance)


def test_a_kept_retarget_reads_back_array_for_array(made) -> None:  # type: ignore[no-untyped-def]
    frames, dance, path = made
    key = _key(frames)
    assert cache.load(key) is None
    cache.store(key, dance, path)
    hit = cache.load(key)
    assert hit is not None
    _same(hit[0], dance)
    _same(hit[1], path)


def test_its_export_is_the_same_file_as_a_fresh_one(made, tmp_path: Path) -> None:  # type: ignore[no-untyped-def]
    frames, dance, path = made
    key = _key(frames)
    cache.store(key, dance, path)
    hit = cache.load(key)
    assert hit is not None
    for name, motion in (("fresh", dance), ("kept", hit[0])):
        export.save_npz(export.build_reference(motion, Retargeter(G1), source="clip.mp4"), tmp_path / f"{name}.npz")
    with np.load(tmp_path / "fresh.npz") as a, np.load(tmp_path / "kept.npz") as b:
        assert a.files == b.files
        for name in a.files:
            assert np.array_equal(a[name], b[name], equal_nan=a[name].dtype.kind == "f"), name


def test_the_key_changes_with_anything_the_retarget_reads(made) -> None:  # type: ignore[no-untyped-def]
    frames, _dance, _path = made
    base = _key(frames)
    assert _key(frames) == base
    moved = list(frames)
    person = moved[3].people[0]
    assert person.keypoints_3d is not None
    moved[3] = replace(moved[3], people=(replace(person, keypoints_3d=person.keypoints_3d + np.float32(0.001)),))
    others = {
        _key(tuple(moved)),
        _key(frames, track_id=1),
        _key(frames, to_world=np.eye(3)),
        _key(frames, max_lift=0.0),
        _key(frames, hand_gap=0.0),
        _key(frames[:-1]),
    }
    assert base not in others and len(others) == 6


def test_an_unreadable_entry_is_a_miss(made, tmp_path: Path) -> None:  # type: ignore[no-untyped-def]
    frames, _dance, _path = made
    key = _key(frames)
    (tmp_path / f"{key}.npz").write_bytes(b"not an npz")
    assert cache.load(key) is None
