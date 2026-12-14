"""The offline pass: every frame, in order, tracked, and cached."""

import threading
from pathlib import Path

import numpy as np
import pytest

from alchemypose.core.schema import PoseFrame
from alchemypose.inference import video as video_module
from alchemypose.inference.video import (
    AnalysisCancelled,
    analyse_video,
    boxes_from_frame,
    cached_analysis,
    load_cached,
)
from tests.support.fakes import FakeFrameEngine, FakeReader, walker


@pytest.fixture(autouse=True)
def _private_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Never write analyses into the real user cache."""
    monkeypatch.setenv("ALCHEMYPOSE_MODEL_DIR", str(tmp_path / "cache"))


def test_every_frame_is_analysed_in_order_with_its_own_index_and_time() -> None:
    result = analyse_video(FakeFrameEngine(), FakeReader(frames=12, fps=10.0))
    assert [f.frame_index for f in result.frames] == list(range(12))
    assert [f.timestamp_s for f in result.frames] == pytest.approx([i / 10.0 for i in range(12)])
    assert result.model == "fake-model"
    assert result.source == "fake.mp4"


def test_people_are_tracked_and_the_longest_present_is_track_zero() -> None:
    """The second person appears at frame 8 — first detected later, present less, so track 1."""
    result = analyse_video(FakeFrameEngine(second_from=8), FakeReader(frames=12))
    assert {p.track_id for p in result.frames[0].people} == {0}
    assert sorted(p.track_id for p in result.frames[10].people) == [0, 1]
    walker_ids = {f.people[0].track_id for f in result.frames}
    assert walker_ids == {0}


def test_progress_is_reported_after_every_frame() -> None:
    seen: list[tuple[int, int, int]] = []
    analyse_video(FakeFrameEngine(), FakeReader(frames=5), on_frame=lambda f, d, t: seen.append((f.frame_index, d, t)))
    assert seen == [(0, 1, 5), (1, 2, 5), (2, 3, 5), (3, 4, 5), (4, 5, 5)]


def test_det_interval_detects_every_nth_frame_and_crops_the_rest_from_the_last_pose() -> None:
    engine = FakeFrameEngine()
    analyse_video(engine, FakeReader(frames=7), det_interval=3)
    detected = [index for index, boxes in engine.calls if boxes is None]
    derived = [index for index, boxes in engine.calls if boxes is not None]
    assert detected == [0, 3, 6]
    assert derived == [1, 2, 4, 5]


def test_det_interval_one_runs_the_detector_on_every_frame() -> None:
    engine = FakeFrameEngine()
    analyse_video(engine, FakeReader(frames=4), det_interval=1)
    assert all(boxes is None for _index, boxes in engine.calls)


class _DetectingEngine(FakeFrameEngine):
    """A fake with its own ``detect``, which records the frame and thread each detection ran on."""

    def __init__(self, watch: bool = False) -> None:
        super().__init__()
        self.detections: list[tuple[int, str]] = []
        self.next_detected = threading.Event()
        self.watch = watch
        self.overlapped: list[bool] = []

    def detect(self, image: np.ndarray) -> list:  # type: ignore[type-arg]
        index = int(image[0, 0, 0])                              # FakeReader paints frame i with i
        self.detections.append((index, threading.current_thread().name))
        if index == 1:
            self.next_detected.set()
        return [((float(index), 0.0, 50.0, 80.0), 0.9)]

    def infer_frame(self, image, frame_index=0, timestamp_s=None, boxes=None):  # type: ignore[no-untyped-def]
        if self.watch and frame_index == 0:
            # Frame 1's detector should already be under way while frame 0 is posed.
            self.overlapped.append(self.next_detected.wait(timeout=2.0))
        return super().infer_frame(image, frame_index, timestamp_s, boxes)


def test_the_next_frames_detector_runs_on_a_worker_while_this_frame_is_posed() -> None:
    engine = _DetectingEngine(watch=True)
    analyse_video(engine, FakeReader(frames=4), det_interval=1)
    assert engine.overlapped == [True]
    assert [index for index, _thread in engine.detections] == [0, 1, 2, 3]
    assert [boxes for _index, boxes in engine.calls] == [[((float(i), 0.0, 50.0, 80.0), 0.9)] for i in range(4)]


def test_only_detector_frames_are_detected_ahead() -> None:
    engine = _DetectingEngine()
    result = analyse_video(engine, FakeReader(frames=7), det_interval=3)
    assert [index for index, _thread in engine.detections] == [0, 3, 6], "only the detector's own frames"
    assert all(thread.startswith("alchemypose-detect") for _index, thread in engine.detections)
    given = dict(engine.calls)
    assert given[3] == [((3.0, 0.0, 50.0, 80.0), 0.9)], "a detector frame is posed on its own detections"
    assert given[4] is not None and given[4] != given[3], "the frames between are cropped from the last pose"
    assert len(result.frames) == 7


def test_cancelling_leaves_no_detector_thread_behind() -> None:
    engine = _DetectingEngine()
    calls = iter([False, False, True])
    with pytest.raises(AnalysisCancelled):
        analyse_video(engine, FakeReader(frames=10), should_stop=lambda: next(calls))
    assert not [t for t in threading.enumerate() if t.name.startswith("alchemypose-detect")]


def test_a_derived_crop_contains_the_keypoints_with_margin() -> None:
    person = walker(0)
    frame = PoseFrame(0, 0.0, (320, 240), (person,))
    ((box, _score),) = boxes_from_frame(frame)
    xs, ys = person.keypoints[:, 0], person.keypoints[:, 1]
    assert box[0] < xs.min() and box[2] > xs.max()
    assert box[1] < ys.min() and box[3] <= 240.0                 # clipped to the frame


def test_should_stop_cancels_between_frames() -> None:
    engine = FakeFrameEngine()
    calls = iter([False, False, True])
    with pytest.raises(AnalysisCancelled):
        analyse_video(engine, FakeReader(frames=10), should_stop=lambda: next(calls))
    assert len(engine.calls) == 2


def test_a_bad_det_interval_is_refused() -> None:
    with pytest.raises(ValueError):
        analyse_video(FakeFrameEngine(), FakeReader(), det_interval=0)


def test_coordinates_are_stored_exactly_as_the_engine_returned_them() -> None:
    result = analyse_video(FakeFrameEngine(), FakeReader(frames=3))
    assert np.array_equal(result.frames[2].people[0].keypoints, walker(2).keypoints)


# ----------------------------------------------------------------------- cache


def _clip(tmp_path: Path) -> Path:
    path = tmp_path / "clip.mp4"
    path.write_bytes(b"stand-in: the key only reads the path, size and mtime")
    return path


def test_a_second_open_comes_from_the_cache_without_building_an_engine(tmp_path: Path) -> None:
    clip = _clip(tmp_path)
    built: list[FakeFrameEngine] = []

    def factory() -> FakeFrameEngine:
        built.append(FakeFrameEngine())
        return built[-1]

    first, cached_first = cached_analysis(clip, factory, FakeReader(frames=6), preset="lite")
    second, cached_second = cached_analysis(clip, factory, FakeReader(frames=6), preset="lite")
    assert (cached_first, cached_second) == (False, True)
    assert len(built) == 1
    assert len(second.frames) == 6
    assert np.allclose(second.frames[4].people[0].keypoints, first.frames[4].people[0].keypoints)
    assert second.frames[4].people[0].track_id == 0


def test_a_cached_analysis_from_before_still_figures_is_read_in_todays_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from dataclasses import replace

    from alchemypose.core.schema import PoseResult
    from alchemypose.core.topology import COCO_WHOLEBODY_133

    painting = walker(0, x0=400)
    frames = tuple(
        PoseFrame(i, i / 30, (640, 480), (
            replace(painting, keypoints=painting.keypoints + np.float32(0.2 * (i % 3)), track_id=0),
            replace(walker(i), track_id=1),
        ))
        for i in range(40)
    )
    old = PoseResult(topology=COCO_WHOLEBODY_133, frames=frames, source="clip.mp4", model="fake-model")
    monkeypatch.setattr(video_module, "load_cached", lambda *_a: old)
    result, cached = cached_analysis(_clip(tmp_path), FakeFrameEngine, FakeReader(frames=40), preset="lite")
    assert cached
    assert result.frames[20].people[1].track_id == 0      # the walker, not the painting, is person 1
    assert result.frames[20].people[0].track_id == 1


def test_a_different_preset_or_interval_is_a_different_analysis(tmp_path: Path) -> None:
    clip = _clip(tmp_path)
    cached_analysis(clip, FakeFrameEngine, FakeReader(frames=3), preset="lite")
    assert load_cached(clip, "lite", 1) is not None
    assert load_cached(clip, "performance", 1) is None
    assert load_cached(clip, "lite", 2) is None


def test_editing_the_file_invalidates_its_cached_analysis(tmp_path: Path) -> None:
    clip = _clip(tmp_path)
    cached_analysis(clip, FakeFrameEngine, FakeReader(frames=3), preset="lite")
    clip.write_bytes(b"a different video now, of a different length")
    assert load_cached(clip, "lite", 1) is None


def test_a_corrupt_cache_entry_is_a_miss_not_a_crash(tmp_path: Path) -> None:
    clip = _clip(tmp_path)
    target = video_module.analysis_cache_dir() / f"{video_module.analysis_key(clip, 'lite', 1)}.json"
    target.write_text("{ not json")
    assert load_cached(clip, "lite", 1) is None


def test_no_cache_means_no_file_written(tmp_path: Path) -> None:
    clip = _clip(tmp_path)
    cached_analysis(clip, FakeFrameEngine, FakeReader(frames=3), preset="lite", use_cache=False)
    assert not list(video_module.analysis_cache_dir().glob("*.json"))
