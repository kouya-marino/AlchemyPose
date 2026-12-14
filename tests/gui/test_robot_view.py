"""The G1 in the window, without OpenGL and without the network."""

from pathlib import Path

import numpy as np
import pytest

from alchemypose.robot.urdf import load_urdf

pytestmark = pytest.mark.gui

G1 = load_urdf(Path(__file__).resolve().parents[1] / "fixtures" / "unitree_g1" / "g1_29dof_rev_1_0.urdf")


def test_offscreen_the_robot_panel_explains_itself_and_still_records_poses(qtbot) -> None:  # type: ignore[no-untyped-def]
    from alchemypose.gui.view3d.robot import RobotView

    view = RobotView()
    qtbot.addWidget(view)
    assert not view.available
    view.load(G1, [])
    assert view.loaded
    view.set_pose(np.zeros(29), np.eye(3), 0.8)
    assert view.last_pose is not None


def test_the_dancer_and_the_targets_are_drawn_where_the_robot_stands(qtbot) -> None:  # type: ignore[no-untyped-def]
    from alchemypose.gui.view3d.robot import HUMAN_BONES, TARGET_BONES, RobotView

    view = RobotView()
    qtbot.addWidget(view)
    view.load(G1, [])
    human = np.full((133, 3), np.nan)
    human[5:17] = np.random.default_rng(0).normal(size=(12, 3)) * 0.2
    targets = {name: np.array([0.1, 0.0, 0.0]) for bone in TARGET_BONES for name in bone}
    targets["l_hand"] = np.full(3, np.nan)
    turned = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    view.set_pose(np.zeros(29), turned, 0.75, human=human, targets=targets)
    dancer, aimed = view.overlay_segments()
    body_only = sum(1 for a, b in HUMAN_BONES if a < 17 and b < 17)
    assert len(dancer) == 2 * body_only, "bones to the unseen feet are left out"
    assert len(aimed) == 2 * (len(TARGET_BONES) - 1), "the hand with no target is left out"
    assert aimed[0] == pytest.approx([0.0, 0.1, 0.75]), "turned and raised with the robot"
    view.human_box.setChecked(False)
    assert len(view.overlay_segments()[0]) == 0 and len(view.overlay_segments()[1]) > 0


def test_the_controller_puts_the_dancers_hips_between_the_robots_leg_anchors() -> None:
    from alchemypose.gui.robot import RobotController
    from alchemypose.robot.retarget import TARGET_NAMES, Retargeter, RobotMotion

    hips = Retargeter(G1).rest.hips
    controller = RobotController()
    human = np.zeros((1, 133, 3))
    human[0, 11], human[0, 12] = [0.0, 0.1, 0.0], [0.0, -0.1, 0.0]
    controller.motion = RobotMotion(
        G1.joint_names, np.zeros(1), np.zeros((1, 29)), np.eye(3)[None], np.full(1, 0.8), np.ones(1, dtype=bool),
        np.zeros(1), np.eye(3), targets=np.zeros((1, len(TARGET_NAMES), 3)), human=human,
    )
    controller._hips = hips
    dancer, targets = controller.overlay(0)
    assert dancer is not None and targets is not None
    assert (dancer[11] + dancer[12]) / 2 == pytest.approx((hips["l"] + hips["r"]) / 2)
    assert targets["l_hip"] == pytest.approx(hips["l"])


def test_link_transforms_place_the_pelvis_at_the_root_pose() -> None:
    from alchemypose.gui.view3d.robot import link_transforms

    turned = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    poses = link_transforms(G1, np.zeros(29), turned, 0.8)
    assert poses["pelvis"][:3, 3] == pytest.approx([0, 0, 0.8])
    assert poses["pelvis"][:3, :3] == pytest.approx(turned)


def test_baked_lighting_is_two_sided_and_shares_vertices() -> None:
    from alchemypose.gui.view3d.robot import lit_mesh

    up = [[0, 0, 0], [1, 0, 0], [0, 1, 0]]
    down = [[0, 0, 0], [0, 1, 0], [1, 0, 0]]           # same triangle, wound the other way
    vertices, faces, colours = lit_mesh(np.array([up, down], dtype=np.float32), (1.0, 1.0, 1.0, 1.0))
    assert len(vertices) == 3, "shared corners become one vertex"
    assert faces.shape == (2, 3)
    assert np.allclose(colours[0], colours[1])          # inward-wound faces are lit the same


def test_the_g1_toggle_switches_to_3d_and_loads_the_model(qtbot, reporter, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    from alchemypose.gui.main_window import MainWindow

    window = MainWindow(reporter=reporter, engine_factory=lambda: None)  # type: ignore[arg-type,return-value]
    qtbot.addWidget(window)
    window.show()
    asked: list[bool] = []
    monkeypatch.setattr(window.robot, "load_model", lambda: asked.append(True))
    window.robot_action.setChecked(True)
    assert window.preset == "3d"
    assert window.robot_view.isVisible()
    assert asked == [True]
    window.robot_action.setChecked(False)
    assert not window.robot_view.isVisible()


def test_a_motion_too_fast_for_the_limit_is_slowed_and_the_video_with_it(qtbot, reporter) -> None:  # type: ignore[no-untyped-def]
    from alchemypose.gui.main_window import MainWindow
    from alchemypose.robot.retarget import Retargeter, RobotMotion

    window = MainWindow(reporter=reporter, engine_factory=lambda: None)  # type: ignore[arg-type,return-value]
    qtbot.addWidget(window)
    window.robot_action.blockSignals(True)
    window.robot_action.setChecked(True)
    window.robot_action.blockSignals(False)
    window.robot.robot = G1
    window.robot_view.load(G1, [])
    count = 31
    q = np.zeros((count, 29))
    q[:, G1.index("left_elbow_joint")] = np.r_[np.zeros(15), np.linspace(0, 1.2, 4), np.full(12, 1.2)]
    retargeter = Retargeter(G1, trajectory_sigma=0.0)
    dance = RobotMotion(G1.joint_names, np.arange(count) / 30.0, q, np.tile(np.eye(3), (count, 1, 1)),
                        np.full(count, 0.8), np.ones(count, dtype=bool), np.zeros(count), np.eye(3))
    window.robot._retargeter = retargeter
    window.robot._hips = retargeter.rest.hips
    window.robot.set_timing(3.0, "local")                  # nothing to re-time yet
    from alchemypose.gui.robot import timed

    path = retargeter.dense_path(dance)
    window.robot._path = path
    window.robot._show(timed(path, retargeter, 3.0, "local"), dance)    # 0.4 rad a frame: 12 rad/s
    assert "too fast for 3 rad/s" in window.status and "slowed" in window.status
    shown, timeline = window.robot.motion, window.robot.timeline
    assert shown is not None and timeline is not None and len(timeline) == len(shown.q)
    steps = np.abs(np.diff(shown.q, axis=0)).max(axis=1) * 30.0
    assert steps.max() <= 3.0 * 1.01, "no joint faster than the limit"
    assert timeline[0] == 0 and timeline[-1] == count - 1 and np.all(np.diff(timeline) >= 0)
    assert window.robot_view.last_pose is not None
    local = len(shown.q)
    window.robot_view.stretch_box.setCurrentIndex(1)       # the whole clip, evenly
    assert window.robot.stretch == "even" and len(window.robot.motion.q) > local  # type: ignore[union-attr]
    window.robot_view.speed_box.setValue(0.0)              # the motors' budget only: within it as danced
    assert window.robot.max_speed is None and "within the motors' budget" in window.status


def test_g1_export_needs_a_motion_and_then_writes_a_reference(qtbot, reporter, tmp_path) -> None:  # type: ignore[no-untyped-def]
    from alchemypose.gui.main_window import MainWindow
    from alchemypose.robot import export
    from alchemypose.robot.retarget import Retargeter, RobotMotion

    window = MainWindow(reporter=reporter, engine_factory=lambda: None)  # type: ignore[arg-type,return-value]
    qtbot.addWidget(window)
    assert window._export_writer("g1.npz") is None
    count = 10
    q = np.zeros((count, 29))
    retargeter = Retargeter(G1)
    window.robot.robot = G1
    window.robot.dance = RobotMotion(
        G1.joint_names, np.arange(count) / 30.0, q, np.tile(np.eye(3), (count, 1, 1)),
        np.full(count, retargeter.sole_height(q[0], np.eye(3))), np.ones(count, dtype=bool), np.zeros(count), np.eye(3),
    )
    window._export_writer("g1.npz")(tmp_path / "m.npz")
    window._export_writer("g1.csv")(tmp_path / "m.csv")
    written = export.load_npz(tmp_path / "m.npz")
    assert int((~written.standing).sum()) == count, "every frame of the clip, plus standing up and back"
    assert written.standing[0] and written.standing[-1]
    assert np.loadtxt(tmp_path / "m.csv", delimiter=",").shape == (written.frames, 36)


def test_a_limit_changed_while_retargeting_applies_to_the_result() -> None:
    from alchemypose.gui.robot import RobotController, timed
    from alchemypose.robot.retarget import Retargeter, RobotMotion

    count = 31
    q = np.zeros((count, 29))
    q[:, G1.index("left_elbow_joint")] = np.r_[np.zeros(15), np.linspace(0, 1.2, 4), np.full(12, 1.2)]
    dance = RobotMotion(G1.joint_names, np.arange(count) / 30.0, q, np.tile(np.eye(3), (count, 1, 1)),
                        np.full(count, 0.8), np.ones(count, dtype=bool), np.zeros(count), np.eye(3))
    retargeter = Retargeter(G1, trajectory_sigma=0.0)
    path = retargeter.dense_path(dance)
    controller = RobotController()
    controller.robot = G1
    controller._generation = 1
    controller.max_speed = 1.0                              # changed after the run started at 3.0
    controller._on_retargeted(timed(path, retargeter, 3.0, "local"), (dance, path, 3.0, "local"), retargeter, 1)
    assert controller.motion is not None
    steps = np.abs(np.diff(controller.motion.q, axis=0)).max(axis=1) * 30.0
    assert steps.max() <= 1.0 * 1.01, "timed at the limit set now, not the one it started with"


def test_the_beyondmimic_export_asks_for_the_training_urdf_and_writes_its_bodies(qtbot, reporter, tmp_path) -> None:  # type: ignore[no-untyped-def]
    from alchemypose.gui.main_window import EXPORT_KINDS, MainWindow
    from alchemypose.robot.retarget import Retargeter, RobotMotion

    assert ("bm.npz" in [suffix for _label, suffix, _filter in EXPORT_KINDS])
    window = MainWindow(reporter=reporter, engine_factory=lambda: None)  # type: ignore[arg-type,return-value]
    qtbot.addWidget(window)
    count = 10
    q = np.zeros((count, 29))
    window.robot.robot = G1
    window.robot.dance = RobotMotion(
        G1.joint_names, np.arange(count) / 30.0, q, np.tile(np.eye(3), (count, 1, 1)),
        np.full(count, Retargeter(G1).sole_height(q[0], np.eye(3))), np.ones(count, dtype=bool), np.zeros(count),
        np.eye(3),
    )
    asked: list[bool] = []
    window.training_urdf_prompt = lambda _parent: asked.append(True)  # type: ignore[assignment,func-returns-value]
    window._export("bm.npz", "*.npz")
    assert asked == [True] and "Wrote" not in window.status, "cancelled: nothing written"
    urdf = Path(__file__).resolve().parents[1] / "fixtures" / "unitree_g1" / "g1_29dof_rev_1_0.urdf"
    out = tmp_path / "m.bm.npz"
    window.training_urdf_prompt = lambda _parent: urdf  # type: ignore[assignment]
    window.save_prompt.ask = lambda *_args: out  # type: ignore[method-assign]
    window._export("bm.npz", "*.npz")
    assert out.exists() and "Wrote" in window.status
    with np.load(out) as data:
        assert data["fps"].tolist() == [50] and data["body_quat_w"].shape[1:] == (30, 4)


def test_the_training_urdf_is_asked_once_then_remembered(qtbot, reporter, tmp_path) -> None:  # type: ignore[no-untyped-def]
    from alchemypose.gui.main_window import MainWindow
    from alchemypose.robot.retarget import Retargeter, RobotMotion

    urdf = Path(__file__).resolve().parents[1] / "fixtures" / "unitree_g1" / "g1_29dof_rev_1_0.urdf"
    asked: list[bool] = []

    def window() -> MainWindow:
        made = MainWindow(reporter=reporter, engine_factory=lambda: None)  # type: ignore[arg-type,return-value]
        qtbot.addWidget(made)
        count = 10
        q = np.zeros((count, 29))
        made.robot.robot = G1
        made.robot.dance = RobotMotion(
            G1.joint_names, np.arange(count) / 30.0, q, np.tile(np.eye(3), (count, 1, 1)),
            np.full(count, Retargeter(G1).sole_height(q[0], np.eye(3))), np.ones(count, dtype=bool),
            np.zeros(count), np.eye(3),
        )
        made.training_urdf_prompt = lambda _parent: asked.append(True) or urdf  # type: ignore[assignment,func-returns-value]
        return made

    first = window()
    first.save_prompt.ask = lambda *_args: tmp_path / "a.bm.npz"  # type: ignore[method-assign]
    first._export("bm.npz", "*.npz")
    assert asked == [True] and (tmp_path / "a.bm.npz").exists()
    later = window()                                       # another session: remembered, not asked
    later.save_prompt.ask = lambda *_args: tmp_path / "b.bm.npz"  # type: ignore[method-assign]
    later._export("bm.npz", "*.npz")
    assert asked == [True] and (tmp_path / "b.bm.npz").exists()


def test_a_urdf_that_is_not_a_training_robot_is_not_remembered(qtbot, reporter, tmp_path) -> None:  # type: ignore[no-untyped-def]
    from alchemypose import settings
    from alchemypose.gui.main_window import MainWindow

    window = MainWindow(reporter=reporter, engine_factory=lambda: None)  # type: ignore[arg-type,return-value]
    qtbot.addWidget(window)
    wrong = tmp_path / "arm.urdf"
    wrong.write_text('<robot name="arm"><link name="base"/></robot>')
    window.training_urdf_prompt = lambda _parent: wrong  # type: ignore[assignment]
    assert window._choose_training_urdf() is None
    assert settings.remembered(settings.TRAINING_URDF) is None


def test_the_lift_limit_box_retargets_once_it_has_settled(qtbot, reporter) -> None:  # type: ignore[no-untyped-def]
    from alchemypose.gui.main_window import MainWindow

    window = MainWindow(reporter=reporter, engine_factory=lambda: None)  # type: ignore[arg-type,return-value]
    qtbot.addWidget(window)
    asked: list[bool] = []
    window._retarget_current = lambda: asked.append(True)  # type: ignore[method-assign]
    window.robot_view.lift_box.setValue(20.0)
    window.robot_view.lift_box.setValue(25.0)                     # still changing: nothing yet
    assert not asked
    with qtbot.waitSignal(window.robot_view.lift_changed, timeout=3000):
        pass
    assert window.robot.max_lift == pytest.approx(0.25) and asked == [True], "one retarget, at the settled value"
    assert window.robot_view.lift_box.minimum() == 0.0, "0 keeps both soles on the floor"


def test_a_clip_retargeted_once_comes_back_from_disk_the_second_time(qtbot, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    from alchemypose.gui.robot import RobotController
    from alchemypose.robot.retarget import Retargeter
    from tests.unit.test_robot_retarget import _arm_clip

    frames = _arm_clip([(0.0, 0.2, -1.0)] * 6 + [(0.0, 0.2, 1.0)] * 6)
    solved: list[int] = []
    real = Retargeter.retarget

    def counted(self, *a, **k):  # type: ignore[no-untyped-def]
        solved.append(1)
        return real(self, *a, **k)

    monkeypatch.setattr(Retargeter, "retarget", counted)
    shown = []
    for _ in range(2):
        controller = RobotController()
        controller.robot = G1
        controller.motion_ready.connect(lambda dance, _report: shown.append(dance))
        controller.retarget(frames, 0)
        qtbot.waitUntil(lambda c=controller: c.motion is not None, timeout=60000)
    assert len(solved) == 1, "the second open read the retarget back"
    assert np.array_equal(shown[0].q, shown[1].q)
