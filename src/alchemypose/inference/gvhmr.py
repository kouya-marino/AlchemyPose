"""Fit an SMPL-X body to any video with the user's own GVHMR install, saved beside it.

GVHMR (Shen et al., SIGGRAPH Asia 2024, https://github.com/zju3dv/GVHMR) fits
SMPL-X to a video over time, in a world with gravity known. Its licence allows
educational, research and non-profit use only and its weights need the SMPL
and SMPL-X models, so it is never shipped or installed by AlchemyPose: the
user clones it, installs it in its own environment and downloads its weights
(see the README), and AlchemyPose runs it there as a separate process
(``gvhmr_runner.py``, with GVHMR's own Python). The body is written as
``<video stem>.smplx.npz`` beside the video, where the window and
``alchemypose retarget`` already look for one.

The install is found from ``ALCHEMYPOSE_GVHMR``, then the folder the window
remembers, then ``~/tools/GVHMR`` and ``~/GVHMR``. Its Python is
``.venv/bin/python`` inside it unless ``ALCHEMYPOSE_GVHMR_PYTHON`` names one
(a conda environment, say).
"""

from __future__ import annotations

import os
import subprocess
import sys
import threading
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from platformdirs import user_cache_dir

#: Where an install is looked for when nothing names one.
DEFAULT_PLACES = (Path("~/tools/GVHMR"), Path("~/GVHMR"))
#: What a usable install has, relative to its folder.
NEEDED = {
    "GVHMR's demo": "tools/demo/demo.py",
    "the GVHMR weights": "inputs/checkpoints/gvhmr/gvhmr_siga24_release.ckpt",
    "the HMR2 weights": "inputs/checkpoints/hmr2/epoch=10-step=25000.ckpt",
    "the ViTPose weights": "inputs/checkpoints/vitpose/vitpose-h-multi-coco.pth",
    "the YOLO weights": "inputs/checkpoints/yolo/yolov8x.pt",
    "your SMPL-X model": "inputs/checkpoints/body_models/smplx/SMPLX_NEUTRAL.npz",
}
RUNNER = Path(__file__).with_name("gvhmr_runner.py")
#: GPU memory a fit runs on the GPU whole with, GB: GVHMR's models one after
#: another (ViTPose-H, the HMR2 image features, GVHMR), the frames fed 16 at a
#: time (``gvhmr_runner``), so the same for any length of clip: 3.07 GB at the
#: peak on an RTX 4070 laptop, the CUDA context besides. A 1616-frame clip took
#: 4 minutes, a 4091-frame one 10.
MIN_FREE_GB = 3.8
#: With less than ``MIN_FREE_GB`` but this much free, the two large image models
#: run on the CPU instead (``images_on_cpu``) and the rest on the GPU: slower,
#: but it fits beside another program that holds most of the GPU. On an RTX 4070
#: laptop beside a 6 GB training run, the Awa Odori women's clip (1032 frames)
#: took 49 min this way, the GPU's share peaking at 0.55 GB (and the context).
LOW_FREE_GB = 1.2
#: The stages a fit reports, in order (the runner's).
STAGES = ("copy", "person", "2d pose", "features", "camera", "body", "save")


class GvhmrError(RuntimeError):
    """GVHMR is not installed where looked, or its run failed."""


@dataclass(frozen=True)
class Install:
    folder: Path
    python: Path

    def missing(self) -> list[str]:
        """What this install lacks, in words ('' list: ready)."""
        lacking = [f"{what} ({rel})" for what, rel in NEEDED.items() if not (self.folder / rel).is_file()]
        if not self.python.is_file():
            lacking.insert(0, f"its Python ({self.python})")
        return lacking


def _python_for(folder: Path) -> Path:
    named = os.environ.get("ALCHEMYPOSE_GVHMR_PYTHON", "")
    if named:
        return Path(named).expanduser()
    unix, windows = folder / ".venv" / "bin" / "python", folder / ".venv" / "Scripts" / "python.exe"
    return windows if sys.platform == "win32" and windows.is_file() else unix


def find_install(folder: Path | None = None) -> Install | None:
    """The GVHMR install at ``folder``, or the first one found (see the module's docstring)."""
    from alchemypose import settings

    if folder is not None:
        candidates = [folder]
    else:
        named = os.environ.get("ALCHEMYPOSE_GVHMR", "")
        candidates = [Path(named)] if named else []
        remembered = settings.remembered(settings.GVHMR)
        if remembered is not None:
            candidates.append(remembered)
        candidates += list(DEFAULT_PLACES)
    for candidate in candidates:
        path = candidate.expanduser()
        if (path / NEEDED["GVHMR's demo"]).is_file():
            return Install(path.resolve(), _python_for(path.resolve()))
    return None


def beside(video: Path) -> Path:
    """Where a video's fitted body goes: ``<stem>.smplx.npz`` next to it."""
    return video.with_name(video.stem + ".smplx.npz")


def work_folder() -> Path:
    """GVHMR's per-video stages (tracks, 2D poses, features), kept so a second run is quick."""
    return Path(user_cache_dir("alchemypose")) / "gvhmr"


def _work_for(video: Path, moving_camera: bool = False) -> Path:
    """The work folder for one video. GVHMR names its stages' folder after the video's name
    alone, so two clips called ``dance.mp4`` would share (and reuse) each other's tracks:
    each video gets its own, keyed by its path, size and time — and the camera
    mode, whose prediction is cached under the same name either way."""
    import hashlib

    stat = video.stat()
    mode = "moving" if moving_camera else "still"
    key = hashlib.sha256(f"{video}|{stat.st_size}|{stat.st_mtime_ns}|{mode}".encode()).hexdigest()[:12]
    return work_folder() / key


@dataclass(frozen=True)
class Stage:
    index: int
    count: int
    name: str


def fit(
    video: Path,
    out: Path | None = None,
    install: Install | None = None,
    moving_camera: bool = False,
    on_stage: Callable[[Stage], None] | None = None,
    cancel: threading.Event | None = None,
    on_line: Callable[[str], None] | None = None,
    images_on_cpu: bool | None = None,
    cpu: bool | None = None,
    on_note: Callable[[str], None] | None = None,
) -> Path:
    """Fit a body to ``video`` with GVHMR and save it (default: beside the video). Returns the path.

    Raises ``GvhmrError`` when there is no usable install, the run fails, or
    ``cancel`` is set (the process is stopped; nothing is written).
    ``images_on_cpu``: ``None`` decides from the GPU memory free (see
    ``LOW_FREE_GB``); ``on_note`` (else ``on_line``) hears which. ``cpu``: run all of it on the
    CPU with the GPU hidden; ``None`` does so when ``nvidia-smi`` says the GPU
    has less than ``LOW_FREE_GB`` free, ``False`` refuses then.
    """
    opened = Path(video).absolute()        # where the user put it (a link, say): the body goes beside that
    video = opened.resolve()
    if not video.is_file():
        raise GvhmrError(f"{video} not found")
    install = install or find_install()
    if install is None:
        raise GvhmrError(
            "GVHMR is not installed: clone https://github.com/zju3dv/GVHMR to ~/tools/GVHMR (or set "
            "ALCHEMYPOSE_GVHMR) and follow its install guide — see README, 'Fit a body with GVHMR'."
        )
    lacking = install.missing()
    if lacking:
        raise GvhmrError(f"GVHMR at {install.folder} is missing " + "; ".join(lacking))
    out = Path(out).absolute() if out is not None else beside(opened)
    work = _work_for(video, moving_camera)
    memory = gpu_memory_gb()
    tell = on_note or on_line
    if cpu is None:
        cpu = memory is not None and memory[0] < LOW_FREE_GB
        if cpu and memory is not None and tell is not None:
            users = gpu_users()
            tell(f"only {memory[0]:.2f} GB of the GPU is free" + (f" (using it: {users})" if users else "")
                 + ": all of GVHMR runs on the CPU, the GPU untouched (several times slower)")
    if cpu:
        return _run(install, video, out, work, ["--cpu", "--min-free-gb", "0"], {"CUDA_VISIBLE_DEVICES": ""},
                    moving_camera, on_stage, cancel, on_line)
    if images_on_cpu is None:
        images_on_cpu = memory is not None and LOW_FREE_GB <= memory[0] < MIN_FREE_GB
        if images_on_cpu and memory is not None and tell is not None:
            tell(f"only {memory[0]:.2f} GB of the GPU is free: the image models run on the CPU (slower)")
    need = LOW_FREE_GB if images_on_cpu else MIN_FREE_GB
    if memory is not None and memory[0] < need:
        # Checked here, from nvidia-smi, before GVHMR touches the GPU at all:
        # even its CUDA context (a few hundred MB) could push another
        # program that has the GPU nearly full into running out.
        users = gpu_users()
        raise GvhmrError(
            f"only {memory[0]:.2f} GB of the GPU's {memory[1]:.1f} GB is free, and GVHMR needs about "
            f"{need:.1f} GB; close other programs using it, or fit on the CPU (--cpu), and try again"
            + (f" (using it now: {users})" if users else "")
        )
    extra = ["--min-free-gb", str(need)] + (["--images-on-cpu"] if images_on_cpu else [])
    return _run(install, video, out, work, extra, {}, moving_camera, on_stage, cancel, on_line)


def _run(
    install: Install, video: Path, out: Path, work: Path, extra: list[str], env: dict[str, str],
    moving_camera: bool, on_stage: Callable[[Stage], None] | None, cancel: threading.Event | None,
    on_line: Callable[[str], None] | None,
) -> Path:
    """Run the runner in GVHMR's own Python and follow its protocol; the body's path, or ``GvhmrError``."""
    command = [str(install.python), str(RUNNER), "--video", str(video), "--out", str(out), "--work", str(work),
               *extra]
    if moving_camera:
        command.append("--moving-camera")
    process = subprocess.Popen(
        command, cwd=install.folder, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
        env={**os.environ, "PYTHONUNBUFFERED": "1", **env},
    )
    if cancel is not None:
        def watch() -> None:
            while process.poll() is None:
                if cancel.wait(0.5):
                    process.terminate()
                    return

        threading.Thread(target=watch, name="alchemypose-gvhmr-cancel", daemon=True).start()
    tail: list[str] = []
    done: Path | None = None
    problem = ""
    assert process.stdout is not None
    for raw in process.stdout:
        line = raw.rstrip("\n")
        if line.startswith("@@stage "):
            index, count, name = line.split(" ", 3)[1:]
            if on_stage is not None:
                on_stage(Stage(int(index), int(count), name))
        elif line.startswith("@@done "):
            done = Path(line[len("@@done "):])
        elif line.startswith("@@error "):
            problem = line[len("@@error "):]
        else:
            tail = (tail + [line])[-20:]
            if on_line is not None:
                on_line(line)
    code = process.wait()
    if code != 0 or (cancel is not None and cancel.is_set()):
        # A stage stopped or failed half way can leave a file that looks done
        # (GVHMR's own caches are written in place): start that video afresh.
        import shutil

        shutil.rmtree(work, ignore_errors=True)
    if cancel is not None and cancel.is_set():
        raise GvhmrError("stopped")
    if problem:
        users = gpu_users() if "GPU" in problem else ""
        raise GvhmrError(problem + (f" (using it now: {users})" if users else ""))
    if code != 0 or done is None:
        last = next((t for t in reversed(tail) if t.strip()), "no output")
        raise GvhmrError(f"GVHMR failed (exit {code}): {last}")
    return done


def gpu_users() -> str:
    """Who holds the GPU now, from ``nvidia-smi`` ('' if it cannot say): ``train.py (pid 12) 6.1 GB``."""
    try:
        found = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10, check=True,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return ""
    users = []
    for row in found.strip().splitlines():
        parts = [p.strip() for p in row.split(",")]
        if len(parts) == 3 and parts[2].isdigit():
            name = Path(parts[1]).name
            try:                                    # Linux: the script a Python is running says more
                args = Path(f"/proc/{parts[0]}/cmdline").read_bytes().split(b"\0")
                name = next((Path(a.decode()).name for a in args[1:] if a.endswith(b".py")), name)
            except OSError:
                pass
            users.append(f"{name} (pid {parts[0]}) {int(parts[2]) / 1024:.1f} GB")
    return ", ".join(users)


def gpu_memory_gb() -> tuple[float, float] | None:
    """``(free, total)`` GB on the first GPU, from ``nvidia-smi`` (``None`` if it cannot say)."""
    try:
        found = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.free,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10, check=True,
        ).stdout.strip().splitlines()
        free, total = (float(v) / 1024 for v in found[0].split(","))
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return None
    return free, total
