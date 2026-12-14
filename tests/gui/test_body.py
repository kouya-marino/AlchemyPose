"""A fitted SMPL-X body in the window: aligned, drawn per frame, followed by the G1, dropped with its clip.

The SMPL-X model is a stand-in (``tests.support.smplx_stub``); none is shipped.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

from alchemypose.core.body_model import BodyModelError
from alchemypose.gui.body import FACING_VIEWER, fit_rotation, load_body
from tests.support.fakes import FakeFrameEngine
from tests.support.smplx_stub import write_model, write_motion

pytestmark = pytest.mark.gui


@pytest.fixture(autouse=True)
def _no_model_of_the_users(monkeypatch: pytest.MonkeyPatch) -> None:
    """Never find the developer's own SMPL-X model: these tests use the stand-in."""
    monkeypatch.delenv("ALCHEMYPOSE_SMPLX_MODEL", raising=False)
    monkeypatch.setattr("alchemypose.core.body_model.MODEL_PLACES", ())


@pytest.fixture(autouse=True)
def _private_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ALCHEMYPOSE_MODEL_DIR", str(tmp_path / "cache"))


def _turn(degrees: float, axis: int) -> np.ndarray:
    c, s = np.cos(np.radians(degrees)), np.sin(np.radians(degrees))
    i, j = [k for k in range(3) if k != axis]
    rotation = np.eye(3)
    rotation[i, i], rotation[i, j], rotation[j, i], rotation[j, j] = c, -s, s, c
    return rotation


def _bodies(frames: int = 20) -> np.ndarray:
    rng = np.random.default_rng(3)
    return rng.normal(0.0, 0.3, (frames, 133, 3))


def test_one_rotation_for_the_clip_is_recovered_and_its_miss_is_none() -> None:
    body = _bodies()
    turn = _turn(70.0, 2) @ _turn(-20.0, 0)
    fitted = fit_rotation(body, [b @ turn.T + 5.0 for b in body])        # anywhere: centred on the hips
    assert fitted is not None
    rotation, miss = fitted
    assert rotation == pytest.approx(turn, abs=1e-9) and miss == pytest.approx(0.0, abs=1e-9)


def test_a_mirror_image_is_not_fitted_by_a_reflection() -> None:
    body = _bodies()
    mirror = np.diag([-1.0, 1.0, 1.0])
    fitted = fit_rotation(body, [b @ mirror.T for b in body])
    assert fitted is not None
    rotation, miss = fitted
    assert np.linalg.det(rotation) == pytest.approx(1.0) and miss > 0.05, "a mirrored body shows as a miss"


def test_too_few_frames_in_common_fit_nothing() -> None:
    assert fit_rotation(_bodies(5), [None] * 5) is None


def test_a_body_at_another_frame_rate_is_refused(tmp_path: Path) -> None:
    model = write_model(tmp_path / "SMPLX_NEUTRAL.npz")
    with pytest.raises(BodyModelError, match="fps"):
        load_body(write_motion(tmp_path / "m.npz", fps=30.0), model, 24.0, [None] * 30)


def test_with_no_3d_to_fit_the_body_faces_the_viewer_and_stands_on_the_floor(tmp_path: Path) -> None:
    model = write_model(tmp_path / "SMPLX_NEUTRAL.npz")
    body = load_body(write_motion(tmp_path / "m.npz", frames=12, fps=12.0), model, 12.0, [None] * 12)
    assert body.fit_miss_m is None and body.to_view == pytest.approx(FACING_VIEWER @ body.to_world)
    mesh = body.mesh(3, anchor=(0.4, -0.2))
    assert mesh is not None and float(mesh[:, 2].min()) == pytest.approx(0.0, abs=1e-6)
    left, right = mesh[1], mesh[2]                                        # the hip joints are vertices 1 and 2
    assert (left + right)[:2] / 2 == pytest.approx([0.4, -0.2], abs=1e-6)
    assert left[0] > right[0], "facing the viewer: the body's left is on the viewer's right (+x)"
    assert body.mesh(12) is None


# ------------------------------------------------------------------- window


@pytest.fixture
def clip_file(tmp_path: Path) -> Path:
    pytest.importorskip("av")
    from tests.support.videos import write_video

    return write_video(tmp_path / "walk.mp4", frames=12, fps=12)


@pytest.fixture
def window(qtbot, reporter, tmp_path):  # type: ignore[no-untyped-def]
    from alchemypose.gui.main_window import MainWindow

    made = MainWindow(reporter=reporter, engine_factory=lambda: None, video_engine_factory=lambda: FakeFrameEngine())
    qtbot.addWidget(made)
    made.body_model_prompt = lambda _parent: write_model(tmp_path / "SMPLX_NEUTRAL.npz")
    return made


def _load(qtbot, window, motion: Path) -> None:  # type: ignore[no-untyped-def]
    window.body_motion_prompt = lambda _parent: motion
    window._load_body()
    qtbot.waitUntil(lambda: window.body.source is not None or "not loaded" in window.status, timeout=5000)


def test_a_body_needs_its_clip_open_first(window) -> None:  # type: ignore[no-untyped-def]
    window._load_body()
    assert "Open the video" in window.status and window.body.source is None


def test_a_loaded_body_is_drawn_at_the_frame_on_screen_and_dropped_with_its_clip(  # type: ignore[no-untyped-def]
    qtbot, window, clip_file, tmp_path
) -> None:
    window.open_path(clip_file)
    qtbot.waitUntil(lambda: window.video.result is not None, timeout=5000)
    _load(qtbot, window, write_motion(tmp_path / "smplx.npz", frames=10, fps=12.0))
    assert window.body.source is not None
    assert "10 of the clip's 12 frames" in window.status and "facing you" in window.status
    assert window.view3d.isVisibleTo(window) and window.view3d.last_body is not None
    window.transport.set_position(11)                                    # past the body's last frame
    assert window.view3d.last_body is None
    window.transport.set_position(4)
    assert window.view3d.last_body is not None
    window.body_show_action.setChecked(False)
    assert window.view3d.last_body is None
    window.body_show_action.setChecked(True)
    window.open_path(clip_file)                                          # another clip, or the same again
    assert window.body.source is None and window.view3d.last_body is None
    assert not window.body_follow_action.isEnabled()


def test_the_skeleton_in_3d_is_the_bodys_own_while_a_body_is_shown(  # type: ignore[no-untyped-def]
    qtbot, window, clip_file, tmp_path
) -> None:
    window.open_path(clip_file)
    qtbot.waitUntil(lambda: window.video.result is not None, timeout=5000)
    _load(qtbot, window, write_motion(tmp_path / "smplx.npz", frames=10, fps=12.0))
    body = window.body.source
    assert body is not None and window.body_skeleton_action.isEnabled()
    window.transport.set_position(4)
    drawn = window._result_3d().frames[0].people[0]
    assert np.array_equal(drawn.keypoints_3d, body.skeleton(4))
    hips = (drawn.keypoints_3d[11] + drawn.keypoints_3d[12]) / 2
    assert hips == pytest.approx([0.0, 0.0, 0.0], abs=1e-6), "about the hips, as the video's 3D is"
    window.body_skeleton_action.setChecked(False)
    assert window._result_3d() is window._result, "off: the video's own 3D"
    window.body_skeleton_action.setChecked(True)
    window.transport.set_position(11)                                   # past the body's last frame
    assert window._result_3d() is window._result


def test_a_body_at_the_wrong_frame_rate_is_not_loaded(qtbot, window, clip_file, tmp_path) -> None:  # type: ignore[no-untyped-def]
    window.open_path(clip_file)
    qtbot.waitUntil(lambda: window.video.result is not None, timeout=5000)
    _load(qtbot, window, write_motion(tmp_path / "smplx.npz", frames=12, fps=30.0))
    assert window.body.source is None and "Body not loaded" in window.status and "fps" in window.status


def test_the_g1_follows_the_body_and_its_export_names_it(  # type: ignore[no-untyped-def]
    qtbot, window, clip_file, tmp_path
) -> None:
    from alchemypose.robot import export
    from alchemypose.robot.retarget import Retargeter, RobotMotion
    from alchemypose.robot.urdf import load_urdf

    g1 = load_urdf(Path(__file__).resolve().parents[1] / "fixtures" / "unitree_g1" / "g1_29dof_rev_1_0.urdf")
    window.open_path(clip_file)
    qtbot.waitUntil(lambda: window.video.result is not None, timeout=5000)
    motion = write_motion(tmp_path / "smplx.npz", frames=12, fps=12.0)
    _load(qtbot, window, motion)
    calls: list[tuple[int, int, object]] = []
    window.robot.retarget = lambda frames, track, to_world=None: calls.append((len(frames), track, to_world))
    window.robot.robot = g1
    window.robot_action.blockSignals(True)
    window.robot_action.setChecked(True)
    window.robot_action.blockSignals(False)
    window.body_follow_action.setChecked(True)
    assert calls and calls[-1][:2] == (12, 0) and calls[-1][2] is not None, "the body's frames, its own world"
    count = 12
    q = np.zeros((count, 29))
    window.robot.dance = RobotMotion(
        g1.joint_names, np.arange(count) / 12.0, q, np.tile(np.eye(3), (count, 1, 1)),
        np.full(count, Retargeter(g1).sole_height(q[0], np.eye(3))), np.ones(count, dtype=bool), np.zeros(count),
        np.eye(3),
    )
    writer = window._g1_writer("g1.npz")
    assert writer is not None
    writer(tmp_path / "out.g1.npz")
    assert export.load_npz(tmp_path / "out.g1.npz").metadata["source"] == str(motion)


def test_a_body_saved_beside_the_clip_is_loaded_with_it(  # type: ignore[no-untyped-def]
    qtbot, window, clip_file, tmp_path, monkeypatch
) -> None:
    from alchemypose.gui.body import body_beside

    write_motion(clip_file.with_name("walk.smplx.npz"), frames=12, fps=12.0)
    assert body_beside(clip_file) == clip_file.with_name("walk.smplx.npz")
    monkeypatch.setenv("ALCHEMYPOSE_SMPLX_MODEL", str(write_model(tmp_path / "SMPLX_NEUTRAL.npz")))
    asked: list[bool] = []
    window.body_motion_prompt = lambda _parent: asked.append(True)  # type: ignore[assignment,func-returns-value]
    window.open_path(clip_file)
    qtbot.waitUntil(lambda: window.body.source is not None, timeout=5000)
    assert not asked and "found beside the clip" in window.status
    assert window.view3d.last_body is not None
    assert window.body_follow_action.isChecked() and "G1 follows it" in window.status, "followed by default"


def test_a_body_beside_the_clip_without_the_model_says_so(qtbot, window, clip_file) -> None:  # type: ignore[no-untyped-def]
    write_motion(clip_file.with_name("walk.smplx.npz"), frames=12, fps=12.0)
    window.open_path(clip_file)
    qtbot.waitUntil(lambda: "model was not found" in window.status, timeout=5000)
    assert window.body.source is None


def test_a_body_fitted_with_gvhmr_is_loaded_when_done(  # type: ignore[no-untyped-def]
    qtbot, window, clip_file, tmp_path, monkeypatch
) -> None:
    """Body → Fit: the user's GVHMR (here a stand-in) writes the body beside the clip, and the window loads it."""
    from alchemypose.inference import gvhmr

    monkeypatch.setenv("ALCHEMYPOSE_CONFIG_DIR", str(tmp_path / "config"))
    monkeypatch.setenv("ALCHEMYPOSE_SMPLX_MODEL", str(write_model(tmp_path / "SMPLX_NEUTRAL.npz")))
    monkeypatch.setattr(gvhmr, "find_install", lambda folder=None: gvhmr.Install(tmp_path, Path(sys.executable)))
    monkeypatch.setattr(gvhmr.Install, "missing", lambda self: [])

    def fake_fit(video, out=None, install=None, moving_camera=False, on_stage=None, cancel=None, on_line=None,  # type: ignore[no-untyped-def]
                 **_more):
        for i, name in enumerate(gvhmr.STAGES, 1):
            on_stage(gvhmr.Stage(i, len(gvhmr.STAGES), name))
        return write_motion(gvhmr.beside(video), frames=12, fps=12.0)

    monkeypatch.setattr(gvhmr, "fit", fake_fit)
    window._fit_body()
    assert "Open a video" in window.status
    window.open_path(clip_file)
    qtbot.waitUntil(lambda: window.video.result is not None, timeout=5000)
    window._fit_body()
    qtbot.waitUntil(lambda: window.body.source is not None, timeout=5000)
    assert window.body.source.path == clip_file.with_name("walk.smplx.npz")
    assert "found beside the clip" in window.status
    assert window.body_fit_action.text().startswith("Fit a body")
    window.replace_body_prompt = lambda _parent, _path: False                # asked before fitting over it
    window._fit_body()
    assert not window.fitter.running


def test_a_stopped_fit_reports_nothing_more(qtbot, monkeypatch, tmp_path) -> None:  # type: ignore[no-untyped-def]
    """What a stopped fit had already queued (a stage, its end) is dropped, so the bar is not brought back."""
    import threading

    from alchemypose.gui.body import BodyFitter
    from alchemypose.inference import gvhmr

    release = threading.Event()

    def slow_fit(video, out=None, install=None, moving_camera=False, on_stage=None, cancel=None, on_line=None,  # type: ignore[no-untyped-def]
                 **_more):
        release.wait(5)
        on_stage(gvhmr.Stage(4, 7, "features"))                     # arrives after Stop
        return tmp_path / "x.smplx.npz"

    monkeypatch.setattr(gvhmr, "fit", slow_fit)
    fitter = BodyFitter()
    heard: list[object] = []
    fitter.stage.connect(heard.append)
    fitter.done.connect(heard.append)
    fitter.fit(tmp_path / "x.mp4", gvhmr.Install(tmp_path, Path(sys.executable)))
    assert fitter.running
    fitter.stop()
    assert not fitter.running and fitter.stopping
    release.set()
    qtbot.waitUntil(lambda: not fitter.stopping, timeout=5000)
    qtbot.wait(50)
    assert heard == []


def test_a_folder_is_fitted_one_video_after_another_skipping_those_with_a_body(  # type: ignore[no-untyped-def]
    qtbot, window, tmp_path, monkeypatch
) -> None:
    from alchemypose.inference import gvhmr

    monkeypatch.setenv("ALCHEMYPOSE_CONFIG_DIR", str(tmp_path / "config"))
    monkeypatch.setattr(gvhmr, "find_install", lambda folder=None: gvhmr.Install(tmp_path, Path(sys.executable)))
    monkeypatch.setattr(gvhmr.Install, "missing", lambda self: [])
    clips = tmp_path / "clips"
    clips.mkdir()
    for name in ("a.mp4", "b.mp4", "c.mp4", "d.mp4"):
        (clips / name).write_bytes(b"")
    (clips / "notes.txt").write_text("not a video")
    write_motion(clips / "b.smplx.npz", frames=12, fps=12.0)              # b has its body already
    fitted: list[str] = []
    notes: list[str] = []

    def fake_fit(video, out=None, install=None, on_stage=None, cancel=None, on_note=None, **_more):  # type: ignore[no-untyped-def]
        fitted.append(video.name)
        on_note(f"note for {video.name}")
        on_stage(gvhmr.Stage(1, len(gvhmr.STAGES), "copy"))
        if video.name == "c.mp4":
            raise gvhmr.GvhmrError("GVHMR failed (exit 1): boom")
        return write_motion(gvhmr.beside(video), frames=12, fps=12.0)

    monkeypatch.setattr(gvhmr, "fit", fake_fit)
    window.fitter.noted.connect(notes.append)
    window.fit_folder_prompt = lambda _parent: clips
    window._fit_folder()
    assert window.body_fit_folder_action.text() == "Stop fitting the bodies"
    qtbot.waitUntil(lambda: "Bodies fitted" in window.status, timeout=10000)
    assert fitted == ["a.mp4", "c.mp4", "d.mp4"]
    assert window.status == "Bodies fitted: 2 fitted, 1 had one already, 1 failed."
    assert (clips / "a.smplx.npz").exists() and (clips / "d.smplx.npz").exists()
    assert notes == ["note for a.mp4", "note for c.mp4", "note for d.mp4"]
    assert window.body_fit_folder_action.text().startswith("Fit bodies")
    window._fit_folder()                                                   # again: only the one that failed
    qtbot.waitUntil(lambda: "Bodies fitted" in window.status, timeout=10000)
    assert fitted[3:] == ["c.mp4"] and window.status == "Bodies fitted: 0 fitted, 3 had one already, 1 failed."


def test_stopping_a_folder_fit_starts_no_more(qtbot, window, tmp_path, monkeypatch) -> None:  # type: ignore[no-untyped-def]

    from alchemypose.inference import gvhmr

    monkeypatch.setenv("ALCHEMYPOSE_CONFIG_DIR", str(tmp_path / "config"))
    monkeypatch.setattr(gvhmr, "find_install", lambda folder=None: gvhmr.Install(tmp_path, Path(sys.executable)))
    monkeypatch.setattr(gvhmr.Install, "missing", lambda self: [])
    clips = tmp_path / "clips"
    clips.mkdir()
    for name in ("a.mp4", "b.mp4", "c.mp4"):
        (clips / name).write_bytes(b"")
    started: list[str] = []

    def held_fit(video, cancel=None, **_more):  # type: ignore[no-untyped-def]
        started.append(video.name)
        cancel.wait(5)
        raise gvhmr.GvhmrError("stopped")

    monkeypatch.setattr(gvhmr, "fit", held_fit)
    window.fit_folder_prompt = lambda _parent: clips
    window._fit_folder()
    qtbot.waitUntil(lambda: started == ["a.mp4"], timeout=5000)
    window._fit_folder()                                                   # the same item stops it
    assert "2 more were not started" in window.status
    qtbot.waitUntil(lambda: not window.fitter.stopping, timeout=5000)
    qtbot.wait(100)
    assert started == ["a.mp4"]


def test_frames_the_fitter_lost_are_not_drawn_and_are_named(qtbot, window, clip_file, tmp_path) -> None:  # type: ignore[no-untyped-def]
    window.open_path(clip_file)
    qtbot.waitUntil(lambda: window.video.result is not None, timeout=5000)
    tracked = np.ones(12, dtype=bool)
    tracked[9:] = False
    _load(qtbot, window, write_motion(tmp_path / "smplx.npz", frames=12, fps=12.0, tracked=tracked))
    body = window.body.source
    assert body is not None and body.lost == [(9, 11)]
    assert "lost the dancer at 0.8–1.0 s: left out" in window.status
    assert body.mesh(4) is not None and body.mesh(10) is None and body.skeleton(10) is None
    assert body.frames[10].people == () and body.frames[4].people
