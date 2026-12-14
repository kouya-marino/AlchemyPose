"""Fitting a body with the user's GVHMR: its world turned z up, the install found, the process run and stopped.

GVHMR itself is never run here: a stand-in runner speaks the same protocol
(``@@stage`` lines, ``@@done``), and the SMPL-X model is the stand-in from
``tests.support.smplx_stub``.
"""

from __future__ import annotations

import sys
import textwrap
import threading
from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

from alchemypose.core import body_model as bm
from alchemypose.inference import gvhmr as gv
from alchemypose.inference import gvhmr_runner as runner
from tests.support.smplx_stub import write_model


@pytest.fixture(autouse=True)
def _nothing_of_the_users(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Never find the developer's own GVHMR or settings."""
    for name in ("ALCHEMYPOSE_GVHMR", "ALCHEMYPOSE_GVHMR_PYTHON"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("ALCHEMYPOSE_CONFIG_DIR", str(tmp_path / "config"))
    monkeypatch.setattr(gv, "DEFAULT_PLACES", ())
    monkeypatch.setattr(gv, "work_folder", lambda: tmp_path / "work")
    monkeypatch.setattr(gv, "gpu_memory_gb", lambda: None)              # this machine's GPU is not the test's


# ---------------------------------------------------------------- the world


def _random_rotations(count: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    axis = rng.normal(size=(count, 3))
    axis /= np.linalg.norm(axis, axis=1, keepdims=True)
    return axis * rng.uniform(0.0, np.pi - 1e-4, (count, 1))


def test_axis_angle_round_trips_including_half_turns() -> None:
    turns = np.vstack([_random_rotations(200), [[np.pi, 0.0, 0.0], [0.0, np.pi, 0.0], [0.0, 0.0, np.pi]],
                       [[np.pi / np.sqrt(2), np.pi / np.sqrt(2), 0.0]]])
    back = runner.rotations(runner.axis_angles(runner.rotations(turns)))
    assert back == pytest.approx(runner.rotations(turns), abs=1e-6)


def test_the_turn_is_a_proper_rotation_putting_y_up_on_z() -> None:
    assert np.linalg.det(runner.Y_UP_TO_Z_UP) == pytest.approx(1.0)
    assert runner.Y_UP_TO_Z_UP @ [0.0, 1.0, 0.0] == pytest.approx([0.0, 0.0, 1.0])


def _gvhmr_params(frames: int = 8) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(1)
    return {
        "global_orient": _random_rotations(frames, 2),
        "body_pose": rng.normal(0.0, 0.2, (frames, 63)),
        "betas": np.tile(rng.normal(0.0, 0.5, 10), (frames, 1)),
        "transl": rng.normal(0.0, 0.5, (frames, 3)),
    }


def test_the_whole_body_is_turned_with_the_world_not_just_its_root(tmp_path: Path) -> None:
    """Every joint of the converted body is the GVHMR body's, turned z up — the pelvis offset included."""
    model_path = write_model(tmp_path / "SMPLX_NEUTRAL.npz")
    model = bm.BodyModel.load(model_path)
    params = _gvhmr_params()
    arrays = runner.to_alchemypose(params, 25.0, lambda betas: runner.rest_pelvis(model_path, betas))
    betas = params["betas"][0]
    before = bm.pose(model, bm.BodyMotion(betas, params["global_orient"], params["body_pose"], params["transl"], 25.0))
    after = bm.pose(model, bm.BodyMotion(
        arrays["betas"].astype(float), arrays["root_orient"].astype(float), arrays["pose_body"].astype(float),
        arrays["trans"].astype(float), float(arrays["mocap_frame_rate"])))
    assert after.joints == pytest.approx(before.joints @ runner.Y_UP_TO_Z_UP.T, abs=1e-4)


def test_a_standing_gvhmr_body_stands_up_in_alchemypose(tmp_path: Path) -> None:
    """GVHMR's rest pose stands along y; converted, the same body stands along z, as PromptHMR's do."""
    model_path = write_model(tmp_path / "SMPLX_NEUTRAL.npz")
    frames = 4
    params = {"global_orient": np.zeros((frames, 3)), "body_pose": np.zeros((frames, 63)),
              "betas": np.zeros((frames, 10)), "transl": np.zeros((frames, 3))}
    arrays = runner.to_alchemypose(params, 30.0, lambda betas: runner.rest_pelvis(model_path, betas))
    assert arrays["root_orient"] == pytest.approx(np.tile([np.pi / 2, 0.0, 0.0], (frames, 1)), abs=1e-6)
    np.savez(tmp_path / "m.smplx.npz", **arrays)
    motion = bm.BodyMotion.load(tmp_path / "m.smplx.npz")
    assert motion.fps == 30.0 and motion.frames == frames


# --------------------------------------------------------------- the install


def _fake_install(folder: Path, runner_source: str, monkeypatch: pytest.MonkeyPatch) -> gv.Install:
    for rel in gv.NEEDED.values():
        (folder / rel).parent.mkdir(parents=True, exist_ok=True)
        (folder / rel).write_bytes(b"")
    script = folder.parent / "fake_runner.py"
    script.write_text(textwrap.dedent(runner_source))
    monkeypatch.setattr(gv, "RUNNER", script)
    monkeypatch.setenv("ALCHEMYPOSE_GVHMR_PYTHON", sys.executable)
    install = gv.find_install(folder)
    assert install is not None
    return install


_WRITES_A_BODY = """
    import argparse, sys
    import numpy as np
    p = argparse.ArgumentParser(); p.add_argument("--video"); p.add_argument("--out"); p.add_argument("--work")
    p.add_argument("--moving-camera", action="store_true"); p.add_argument("--min-free-gb")
    p.add_argument("--images-on-cpu", action="store_true"); p.add_argument("--cpu", action="store_true")
    a = p.parse_args()
    for i, name in enumerate(["copy", "person", "2d pose", "features", "camera", "body", "save"], 1):
        print(f"@@stage {i} 7 {name}", flush=True)
    print("some GVHMR chatter", flush=True)
    n = 6
    np.savez(a.out, root_orient=np.zeros((n, 3)), pose_body=np.zeros((n, 63)), betas=np.zeros(10),
             trans=np.zeros((n, 3)), mocap_frame_rate=np.array(12.0 if not a.moving_camera else 24.0))
    print(f"@@done {a.out}", flush=True)
"""


def test_nothing_installed_is_none_and_a_bare_clone_lacks_its_weights(tmp_path: Path) -> None:
    assert gv.find_install(tmp_path) is None
    (tmp_path / "tools" / "demo").mkdir(parents=True)
    (tmp_path / "tools" / "demo" / "demo.py").write_text("")
    install = gv.find_install(tmp_path)
    assert install is not None
    lacking = install.missing()
    assert any("GVHMR weights" in m for m in lacking) and any("SMPL-X" in m for m in lacking)


def test_the_folder_comes_from_the_environment_then_the_remembered_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from alchemypose import settings

    for name in ("a", "b"):
        (tmp_path / name / "tools" / "demo").mkdir(parents=True)
        (tmp_path / name / "tools" / "demo" / "demo.py").write_text("")
    settings.remember(settings.GVHMR, tmp_path / "b")
    found = gv.find_install()
    assert found is not None and found.folder == (tmp_path / "b").resolve()
    monkeypatch.setenv("ALCHEMYPOSE_GVHMR", str(tmp_path / "a"))
    found = gv.find_install()
    assert found is not None and found.folder == (tmp_path / "a").resolve()


def test_a_fit_reports_its_stages_and_writes_the_body_beside_the_video(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    install = _fake_install(tmp_path / "GVHMR", _WRITES_A_BODY, monkeypatch)
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"")
    stages: list[gv.Stage] = []
    lines: list[str] = []
    out = gv.fit(video, install=install, on_stage=stages.append, on_line=lines.append)
    assert out == tmp_path / "clip.smplx.npz" and bm.BodyMotion.load(out).frames == 6
    assert [s.name for s in stages] == list(gv.STAGES) and stages[-1].count == len(gv.STAGES)
    assert lines == ["some GVHMR chatter"]
    assert tuple(runner.STAGES) == gv.STAGES, "the runner and the caller count the same stages"


def test_a_failed_fit_says_why_with_its_last_words(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    install = _fake_install(tmp_path / "GVHMR", """
        print("@@stage 1 7 copy", flush=True)
        raise SystemExit("CUDA out of memory")
    """, monkeypatch)
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"")
    with pytest.raises(gv.GvhmrError, match="CUDA out of memory"):
        gv.fit(video, install=install)
    assert not (tmp_path / "clip.smplx.npz").exists()


def test_a_fit_can_be_stopped(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    install = _fake_install(tmp_path / "GVHMR", """
        import time
        print("@@stage 1 7 copy", flush=True)
        time.sleep(60)
    """, monkeypatch)
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"")
    cancel = threading.Event()
    with pytest.raises(gv.GvhmrError, match="stopped"):
        gv.fit(video, install=install, cancel=cancel, on_stage=lambda _s: cancel.set())


def test_a_fit_without_an_install_says_where_to_get_one(tmp_path: Path) -> None:
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"")
    with pytest.raises(gv.GvhmrError, match="github.com/zju3dv/GVHMR"):
        gv.fit(video)


# --------------------------------------------------------------------- CLI


def test_fit_body_writes_beside_the_video_and_will_not_overwrite_unasked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from alchemypose.cli import app

    _fake_install(tmp_path / "GVHMR", _WRITES_A_BODY, monkeypatch)
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"")
    cli = CliRunner()
    result = cli.invoke(app, ["fit-body", str(video), "--gvhmr", str(tmp_path / "GVHMR")])
    assert result.exit_code == 0, result.output
    assert "7/7 save" in result.output and "6 frames at 12 fps" in result.output
    again = cli.invoke(app, ["fit-body", str(video), "--gvhmr", str(tmp_path / "GVHMR")])
    assert again.exit_code != 0 and "--force" in again.output
    moving = cli.invoke(app, ["fit-body", str(video), "--gvhmr", str(tmp_path / "GVHMR"), "--force",
                              "--moving-camera"])
    assert moving.exit_code == 0 and "at 24 fps" in moving.output, "the flag reaches the runner"


def test_fit_body_without_gvhmr_says_how_to_get_it(tmp_path: Path) -> None:
    from alchemypose.cli import app

    video = tmp_path / "clip.mp4"
    video.write_bytes(b"")
    result = CliRunner().invoke(app, ["fit-body", str(video)])
    assert result.exit_code != 0 and "zju3dv/GVHMR" in result.output


def test_a_gpu_too_full_is_refused_before_gvhmr_touches_it_and_names_who_holds_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    install = _fake_install(tmp_path / "GVHMR", _WRITES_A_BODY, monkeypatch)
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"")
    monkeypatch.setattr(gv, "gpu_memory_gb", lambda: (0.9, 8.0))
    monkeypatch.setattr(gv, "gpu_users", lambda: "train.py (pid 7) 5.9 GB")
    started: list[object] = []
    monkeypatch.setattr(gv.subprocess, "Popen", lambda *a, **k: started.append(a))
    with pytest.raises(gv.GvhmrError, match=r"only 0.90 GB of the GPU's 8.0 GB is free.*--cpu.*train.py \(pid 7\)"):
        gv.fit(video, install=install, cpu=False)
    assert not started, "nothing was started"


def test_with_the_gpu_full_all_of_gvhmr_runs_on_the_cpu_with_the_gpu_hidden(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    install = _fake_install(tmp_path / "GVHMR", _WRITES_A_BODY, monkeypatch)
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"")
    monkeypatch.setattr(gv, "gpu_memory_gb", lambda: (1.17, 8.0))
    monkeypatch.setattr(gv, "gpu_users", lambda: "train.py (pid 7) 6.2 GB")
    runs: list[tuple[list[str], dict[str, str]]] = []
    real = gv.subprocess.Popen

    def popen(command: list[str], **kwargs: object) -> object:
        runs.append((command, kwargs["env"]))  # type: ignore[arg-type]
        return real(command, **kwargs)  # type: ignore[call-overload]

    monkeypatch.setattr(gv.subprocess, "Popen", popen)
    notes: list[str] = []
    assert gv.fit(video, install=install, on_note=notes.append).exists()
    command, env = runs[0]
    assert "--cpu" in command and "--images-on-cpu" not in command
    assert env["CUDA_VISIBLE_DEVICES"] == "", "the GPU hidden from it: nothing can reach the other program's"
    assert notes == ["only 1.17 GB of the GPU is free (using it: train.py (pid 7) 6.2 GB): all of GVHMR runs on "
                     "the CPU, the GPU untouched (several times slower)"]


def test_cpu_is_also_asked_for_by_name_on_any_machine(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    install = _fake_install(tmp_path / "GVHMR", _WRITES_A_BODY, monkeypatch)
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"")
    monkeypatch.setattr(gv, "gpu_memory_gb", lambda: (7.5, 8.0))
    commands: list[list[str]] = []
    real = gv.subprocess.Popen
    monkeypatch.setattr(gv.subprocess, "Popen",
                        lambda command, **k: (commands.append(command), real(command, **k))[1])
    from alchemypose.cli import app

    result = CliRunner().invoke(app, ["fit-body", str(video), "--gvhmr", str(install.folder), "--cpu"])
    assert result.exit_code == 0, result.output
    assert "--cpu" in commands[0]


def test_a_failure_the_runner_explains_is_reported_in_its_words(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    install = _fake_install(tmp_path / "GVHMR", """
        print("@@stage 3 7 2d pose", flush=True)
        print("@@error the GPU ran out of memory; close other programs using it and try again", flush=True)
        raise SystemExit(3)
    """, monkeypatch)
    monkeypatch.setattr(gv, "gpu_users", lambda: "")
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"")
    with pytest.raises(gv.GvhmrError, match="^the GPU ran out of memory; close other programs"):
        gv.fit(video, install=install)


def test_two_videos_of_the_same_name_do_not_share_gvhmrs_stages(tmp_path: Path) -> None:
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    one, two = tmp_path / "a" / "dance.mp4", tmp_path / "b" / "dance.mp4"
    one.write_bytes(b"1")
    two.write_bytes(b"22")
    assert gv._work_for(one) != gv._work_for(two)
    assert gv._work_for(one) == gv._work_for(one), "the same video finds its stages again"


def test_fit_body_takes_a_folder_skips_bodies_already_there_and_carries_on_past_a_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from alchemypose.cli import app

    _fake_install(tmp_path / "GVHMR", _WRITES_A_BODY, monkeypatch)
    clips = tmp_path / "clips"
    clips.mkdir()
    for name in ("a.mp4", "b.mp4", "c.mp4"):
        (clips / name).write_bytes(b"")
    (clips / "notes.txt").write_text("")
    np.savez(clips / "a.smplx.npz", x=np.zeros(1))                       # a has a body already
    real = gv.fit

    def fit(video: Path, *args: object, **kwargs: object) -> Path:
        if video.name == "b.mp4":
            raise gv.GvhmrError("no person found")
        return real(video, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(gv, "fit", fit)
    result = CliRunner().invoke(app, ["fit-body", str(clips), "--gvhmr", str(tmp_path / "GVHMR")])
    assert result.exit_code == 1, "one failed"
    assert "a.mp4: has a body already" in result.output and "b.mp4: failed: no person found" in result.output
    assert (clips / "c.smplx.npz").exists() and "1 fitted, 1 skipped, 1 failed" in result.output
    refused = CliRunner().invoke(app, ["fit-body", str(clips), "--out", str(tmp_path / "x.npz")])
    assert refused.exit_code != 0 and "--out names one file" in refused.output


@pytest.mark.parametrize(("free", "on_cpu"), [(7.5, False), (2.0, True), (None, False)])
def test_with_little_gpu_free_the_image_models_run_on_the_cpu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, free: float | None, on_cpu: bool
) -> None:
    install = _fake_install(tmp_path / "GVHMR", _WRITES_A_BODY, monkeypatch)
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"")
    monkeypatch.setattr(gv, "gpu_memory_gb", lambda: None if free is None else (free, 8.0))
    commands: list[list[str]] = []
    real = gv.subprocess.Popen

    def popen(command: list[str], **kwargs: object) -> object:
        commands.append(command)
        return real(command, **kwargs)  # type: ignore[call-overload]

    monkeypatch.setattr(gv.subprocess, "Popen", popen)
    heard: list[str] = []
    gv.fit(video, install=install, on_line=heard.append)
    assert ("--images-on-cpu" in commands[0]) == on_cpu
    assert any("run on the CPU" in h for h in heard) == on_cpu


def test_a_still_and_a_moving_camera_fit_do_not_share_a_prediction(tmp_path: Path) -> None:
    video = tmp_path / "dance.mp4"
    video.write_bytes(b"1")
    assert gv._work_for(video, moving_camera=False) != gv._work_for(video, moving_camera=True)


def test_a_failed_run_leaves_no_stage_behind_to_be_taken_for_done(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    install = _fake_install(tmp_path / "GVHMR", """
        import argparse, pathlib
        p = argparse.ArgumentParser(); p.add_argument("--work"); a, _ = p.parse_known_args()
        pathlib.Path(a.work, "clip").mkdir(parents=True)
        pathlib.Path(a.work, "clip", "0_input_video.mp4").write_bytes(b"")
        raise SystemExit("stopped half way")
    """, monkeypatch)
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"")
    with pytest.raises(gv.GvhmrError):
        gv.fit(video, install=install)
    assert not gv._work_for(video.resolve()).exists(), "the next fit starts afresh"


def test_a_linked_clip_gets_its_body_beside_the_link_the_user_opened(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    install = _fake_install(tmp_path / "GVHMR", _WRITES_A_BODY, monkeypatch)
    (tmp_path / "data").mkdir()
    (tmp_path / "clips").mkdir()
    (tmp_path / "data" / "walk.mp4").write_bytes(b"")
    link = tmp_path / "clips" / "walk.mp4"
    link.symlink_to(tmp_path / "data" / "walk.mp4")
    assert gv.fit(link, install=install) == tmp_path / "clips" / "walk.smplx.npz"
    assert not (tmp_path / "data" / "walk.smplx.npz").exists()


def test_awkward_video_names_reach_gvhmr_as_a_quoted_path_and_a_fixed_name() -> None:
    quoted = runner._quoted(Path("/tmp/a b/it's (1)/x=2,y/阿波"))
    assert quoted == "'/tmp/a b/it\\'s (1)/x=2,y/阿波'"


def test_frames_where_gvhmr_held_its_box_are_the_ones_it_did_not_see() -> None:
    rng = np.random.default_rng(3)
    boxes = rng.uniform(100, 500, (20, 4))
    boxes[15:] = boxes[14]                        # lost after frame 14: the box held to the end
    boxes[:4] = boxes[4]                          # and not yet found before frame 4
    boxes[9] = boxes[8]                           # one repeat alone: not taken for a loss
    tracked = runner.tracked_frames(boxes)
    assert list(np.flatnonzero(~tracked)) == [0, 1, 2, 3, 15, 16, 17, 18, 19]
    assert runner.tracked_frames(rng.uniform(0, 1, (30, 4))).all()
