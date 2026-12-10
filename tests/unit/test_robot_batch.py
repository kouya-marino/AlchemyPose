"""Many clips: analysed in turn, retarget side by side in worker processes, one failure not stopping the rest."""

from pathlib import Path

import numpy as np
import pytest

from alchemypose.core.schema import PersonPose, PoseFrame, PoseResult, Space
from alchemypose.core.topology import COCO_WHOLEBODY_133
from alchemypose.robot import batch
from alchemypose.robot.retarget import camera_to_world
from tests.unit.test_robot_retarget import _human_from_robot

URDF = Path(__file__).resolve().parents[1] / "fixtures" / "unitree_g1" / "g1_29dof_rev_1_0.urdf"


def _analysis(frames: int = 8, bend: float = 0.0) -> PoseResult:
    """A robot-shaped 'human' with the left elbow bending through the clip, as the engine would hand it over."""
    to_camera = camera_to_world(np.array([0.0, -1.0, 0.0])).T
    out = []
    for i in range(frames):
        q = np.zeros(29)
        q[18] = bend * i / max(frames - 1, 1)                     # left elbow
        kp, scores = _human_from_robot(q)
        out.append(PoseFrame(i, i / 30.0, (320, 240), (PersonPose(
            keypoints=np.zeros((133, 2), dtype=np.float32), scores=scores.astype(np.float32), track_id=0,
            keypoints_3d=(kp @ to_camera.T).astype(np.float32), space_3d=Space.ROOT_REL),)))
    return PoseResult(COCO_WHOLEBODY_133, tuple(out), "clip.mp4", "rtmw3d_x_384x288")


def test_half_the_cores_but_never_more_workers_than_clips() -> None:
    assert batch.default_jobs(10, 28) == 10
    assert batch.default_jobs(40, 28) == 14
    assert batch.default_jobs(3, 1) == 1
    assert batch.default_jobs(3, None) == 1


def test_worker_processes_write_what_one_process_writes_and_a_failure_does_not_stop_the_rest(tmp_path: Path) -> None:
    analyses = {"a.mp4": _analysis(bend=0.6), "b.mp4": _analysis(bend=1.2)}

    def analyse(clip: Path) -> tuple[PoseResult, float]:
        if clip.name == "broken.mp4":
            raise ValueError("cannot be read")
        return analyses[clip.name], 30.0

    seen: dict[str, tuple[str | None, str | None]] = {}
    options = batch.Options(stand=False)
    for jobs, folder in ((1, tmp_path / "one"), (2, tmp_path / "two")):
        folder.mkdir()
        clips = [(Path(name), folder / f"{Path(name).stem}.g1.npz") for name in ("a.mp4", "broken.mp4", "b.mp4")]
        # A worker's own failure: its output folder does not exist.
        clips.append((Path("a.mp4"), tmp_path / "missing" / "c.g1.npz"))
        failures = batch.run(clips, analyse, URDF, options, jobs,
                             lambda clip, summary, error: seen.setdefault(f"{jobs}:{clip.name}:{summary is None}",
                                                                          (summary, error)))
        assert failures == 2, jobs
        assert seen[f"{jobs}:broken.mp4:True"][1] == "cannot be read"
    for name in ("a", "b"):
        with np.load(tmp_path / "one" / f"{name}.g1.npz") as one, np.load(tmp_path / "two" / f"{name}.g1.npz") as two:
            assert sorted(one.files) == sorted(two.files)
            for key in one.files:
                assert np.array_equal(one[key], two[key], equal_nan=one[key].dtype.kind == "f"), (name, key)
    summary = seen["2:a.mp4:False"][0]
    assert summary is not None and "frames at 30 fps" in summary


@pytest.mark.parametrize("jobs", [1, 2])
def test_nothing_to_do_is_no_failure(jobs: int) -> None:
    assert batch.run([], lambda clip: (_analysis(), 30.0), URDF, batch.Options(), jobs, lambda *a: None) == 0
