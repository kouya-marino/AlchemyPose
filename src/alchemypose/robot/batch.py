"""Many clips at once: analysed in turn on the GPU, retargeted side by side on the CPUs.

Retargeting one clip is one Python thread: each frame's solve starts from the
last frame's answer and is pulled towards it, so a clip cannot be split
without changing the result where the pieces meet, and numpy's small arrays
keep the GIL. On the development machine it used one core of 28. Clips are
independent, so a batch spreads them over processes.

The analysis is not spread: every process would load its own models into one
GPU (8 GB on the development laptop). Clips are analysed one after another in
the calling process, and each is handed to a worker as soon as its analysis is
done, so the GPU analyses the next clip while the CPUs retarget the last.
"""

from __future__ import annotations

import multiprocessing
from collections.abc import Callable, Iterable
from concurrent.futures import Future, ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from alchemypose.core.schema import PoseResult
from alchemypose.core.smoothing import smooth_frames
from alchemypose.errors import AlchemyPoseError
from alchemypose.robot import export
from alchemypose.robot.retarget import Retargeter
from alchemypose.robot.urdf import load_urdf

#: ``analyse(path)`` -> the clip's 3D analysis and its frame rate.
Analyse = Callable[[Path], tuple[PoseResult, float]]
#: ``on_done(clip, summary, error)``: exactly one of the two is set.
OnDone = Callable[[Path, str | None, str | None], None]


@dataclass(frozen=True)
class Options:
    """What ``alchemypose retarget`` takes for one clip, the same for every clip of a batch."""

    track: int = 0
    root: Literal["fixed", "planted"] = "fixed"
    hands: str = "inspire"
    max_lift: float = 0.15
    hand_gap: float = 0.03
    slowdown: float | Literal["auto"] = "auto"
    max_speed: float = 3.0               # 0: the motors' budget alone
    stretch: Literal["local", "even"] = "local"
    budget: float = 0.5
    stand: bool = True


def retarget_clip(result: PoseResult, fps: float, urdf: Path, out: Path, source: str, options: Options) -> str:
    """One analysed clip onto the G1, written to ``out`` as ``save_npz`` writes it. Returns a one-line summary.

    A module-level function taking only picklable arguments, so a worker
    process can run it.
    """
    retargeter = Retargeter(load_urdf(urdf), hands=options.hands, max_lift=options.max_lift,
                            hand_gap=options.hand_gap)
    motion = retargeter.retarget(smooth_frames(result.frames, fps), track_id=options.track)
    reference = export.build_reference(
        motion, retargeter, root=options.root, slowdown=options.slowdown, budget=options.budget,
        max_speed=options.max_speed if options.max_speed > 0 else None, stretch=options.stretch,
        source=source, stand=options.stand,
    )
    export.save_npz(reference, out)
    meta = reference.metadata
    return (f"{reference.frames} frames at {reference.fps:g} fps · peak {meta['peak_speed_rad_s']:.1f} rad/s · "
            f"slowed {meta['slowdown']:.2f}x")


def default_jobs(clips: int, cpus: int | None) -> int:
    """Half the cores (the other half is the GPU feeder, the OS and BLAS threads), never more than the clips."""
    return max(1, min(clips, (cpus or 2) // 2))


def run(
    clips: Iterable[tuple[Path, Path]],
    analyse: Analyse,
    urdf: Path,
    options: Options,
    jobs: int,
    on_done: OnDone,
) -> int:
    """Retarget each ``(video, output)`` pair, ``jobs`` at a time. Returns how many failed.

    A failing clip is reported through ``on_done`` and the rest go on. With
    one job everything runs here, in turn.
    """
    failures = 0

    def report(clip: Path, summary: str | None, error: str | None) -> None:
        nonlocal failures
        failures += error is not None
        on_done(clip, summary, error)

    if jobs <= 1:
        for clip, out in clips:
            try:
                result, fps = analyse(clip)
                report(clip, retarget_clip(result, fps, urdf, out, str(clip), options), None)
            except (AlchemyPoseError, ValueError, OSError) as exc:
                report(clip, None, str(exc))
        return failures

    # Spawned, not forked: this process has onnxruntime's threads (and maybe
    # CUDA) running by now, which a forked child would inherit half-way.
    with ProcessPoolExecutor(max_workers=jobs, mp_context=multiprocessing.get_context("spawn")) as pool:
        running: dict[Future[str], Path] = {}
        for clip, out in clips:
            try:
                result, fps = analyse(clip)
            except (AlchemyPoseError, ValueError, OSError) as exc:
                report(clip, None, str(exc))
                continue
            running[pool.submit(retarget_clip, result, fps, urdf, out, str(clip), options)] = clip
        for future in as_completed(running):
            try:
                report(running[future], future.result(), None)
            except Exception as exc:  # noqa: BLE001 - one clip's failure, whatever it is, must not stop the rest
                report(running[future], None, f"{type(exc).__name__}: {exc}")
    return failures
