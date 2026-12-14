"""Fit SMPL-X to a video with GVHMR and save it as ``<name>.smplx.npz``: run by GVHMR's own Python.

This file is not imported by AlchemyPose: ``alchemypose.inference.gvhmr``
starts it with the interpreter of the user's GVHMR install, in that install's
folder (its configs name ``inputs/checkpoints/…`` relative to it). GVHMR is
the user's to download — its licence allows research and non-profit use only —
so nothing of it is shipped here; this script only calls it.

It runs GVHMR's demo pipeline up to the prediction (person track, ViTPose,
image features, camera motion unless the camera is still, then GVHMR) and
skips the demo's rendering. Each stage prints one line, ``@@stage <i> <n>
<name>``, for the caller's progress bar; the last line is ``@@done <path>``,
or ``@@error <message>`` for a failure the user can act on (a GPU too full).

GVHMR's world is y up; AlchemyPose's fitted bodies are z up (as PromptHMR's
are), so the world is turned by ``Y_UP_TO_Z_UP`` before saving. Turning the
world moves the root *joint*, which is the shaped body's rest pelvis plus
``transl``, so ``trans`` is re-derived from the pelvis, not just turned.

Only numpy is imported at the top, so the conversion can be tested without
GVHMR.
"""

from __future__ import annotations

import argparse
import contextlib
import os
import sys
from collections.abc import Iterator
from pathlib import Path

import numpy as np

#: x stays, y (GVHMR's up) becomes z, z becomes -y: a proper rotation.
Y_UP_TO_Z_UP = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])
STAGES = ("copy", "person", "2d pose", "features", "camera", "body", "save")


def _stage(i: int, name: str) -> None:
    print(f"@@stage {i} {len(STAGES)} {name}", flush=True)


def _quoted(path: Path) -> str:
    """``path`` as a quoted Hydra override value (spaces, brackets and quotes kept)."""
    return "'" + str(path).replace("\\", "\\\\").replace("'", "\\'") + "'"


def _error(message: str) -> int:
    print(f"@@error {message}", flush=True)
    return 3


@contextlib.contextmanager
def _on_cpu(torch: object, active: bool) -> Iterator[None]:
    """While active, ``.cuda()`` on a module or tensor leaves it where it is: GVHMR's image
    models hard-code the GPU, and this keeps them (and their inputs) on the CPU."""
    if not active:
        yield
        return
    module, tensor = torch.nn.Module, torch.Tensor  # type: ignore[attr-defined]
    saved = module.cuda, tensor.cuda
    module.cuda = lambda self, *a, **k: self
    tensor.cuda = lambda self, *a, **k: self
    try:
        yield
    finally:
        module.cuda, tensor.cuda = saved


def _cpu_only() -> None:
    """Run all of GVHMR on the CPU, the GPU hidden (``CUDA_VISIBLE_DEVICES`` empty).

    For when another program has the GPU full, or there is none. GVHMR assumes
    CUDA throughout — ``.cuda()`` on its models (one a Lightning module, with
    its own), ``device="cuda"`` on new tensors, its tracker told ``cuda``,
    checkpoints saved from the GPU, timers that synchronise it — so each is
    sent to the CPU here, before any of its code is imported. Several times
    slower than the GPU: about 9 s a frame on a 28-core laptop CPU
    another program was also using.
    """
    import torch  # type: ignore[import-not-found]
    import torch._dynamo  # type: ignore[import-not-found]  # noqa: F401 - before Event is replaced below
    import torchvision  # type: ignore[import-not-found]  # noqa: F401
    import ultralytics  # type: ignore[import-not-found]
    from lightning_fabric.utilities.device_dtype_mixin import (  # type: ignore[import-not-found]
        _DeviceDtypeModuleMixin,
    )

    cpu = torch.device("cpu")

    def here(device: object) -> object:
        return cpu if device is not None and "cuda" in str(device) else device

    class Event:
        def __init__(self, *_a: object, **_k: object) -> None:
            pass

        def record(self, *_a: object, **_k: object) -> None:
            pass

        def elapsed_time(self, _other: object) -> float:
            return 0.0

    cuda = torch.cuda
    cuda.is_available = lambda: True                       # the runner's own check; nothing reaches a GPU
    cuda.mem_get_info = lambda *_a: (64 * 2**30, 64 * 2**30)
    cuda.set_per_process_memory_fraction = lambda *_a, **_k: None
    cuda.synchronize = lambda *_a, **_k: None
    cuda.memory_allocated = lambda *_a, **_k: 0
    cuda.max_memory_allocated = lambda *_a, **_k: 0
    cuda.get_device_name = lambda *_a, **_k: "cpu"
    cuda.Event = Event
    for owner in (torch.nn.Module, torch.Tensor, _DeviceDtypeModuleMixin):
        owner.cuda = lambda self, *_a, **_k: self
    for owner in (torch.Tensor, torch.nn.Module):
        moved = owner.to

        def to(self: object, *a: object, _moved: object = moved, **k: object) -> object:
            a = tuple(here(x) if isinstance(x, (str, torch.device)) else x for x in a)
            if "device" in k:
                k["device"] = here(k["device"])
            return _moved(self, *a, **k)  # type: ignore[operator]

        owner.to = to
    for name in ("empty", "zeros", "ones", "randn", "rand", "tensor", "arange", "eye", "full", "linspace"):
        made = getattr(torch, name)

        def factory(*a: object, _made: object = made, **k: object) -> object:
            if "device" in k:
                k["device"] = here(k["device"])
            return _made(*a, **k)  # type: ignore[operator]

        setattr(torch, name, factory)
    load = torch.load
    torch.load = lambda f, *a, **k: load(f, *a[1:], **{**k, "map_location": "cpu"})
    track = ultralytics.YOLO.track
    ultralytics.YOLO.track = lambda self, *a, **k: track(self, *a, **{**k, "device": "cpu"})
    torch.set_num_threads(max(1, (os.cpu_count() or 2) - 2))


def rotations(axis_angle: np.ndarray) -> np.ndarray:
    """Rodrigues: ``(..., 3)`` axis-angle to ``(..., 3, 3)``."""
    angle = np.linalg.norm(axis_angle, axis=-1, keepdims=True)
    axis = axis_angle / np.maximum(angle, 1e-12)
    x, y, z = axis[..., 0], axis[..., 1], axis[..., 2]
    zero = np.zeros_like(x)
    k = np.stack([zero, -z, y, z, zero, -x, -y, x, zero], axis=-1).reshape(*axis.shape[:-1], 3, 3)
    s, c = np.sin(angle)[..., None], np.cos(angle)[..., None]
    return np.eye(3) + s * k + (1.0 - c) * (k @ k)


def axis_angles(matrices: np.ndarray) -> np.ndarray:
    """``(..., 3, 3)`` rotations to axis-angle, including turns near 180 degrees."""
    trace = np.trace(matrices, axis1=-2, axis2=-1)
    angle = np.arccos(np.clip((trace - 1.0) / 2.0, -1.0, 1.0))
    skew = np.stack([matrices[..., 2, 1] - matrices[..., 1, 2], matrices[..., 0, 2] - matrices[..., 2, 0],
                     matrices[..., 1, 0] - matrices[..., 0, 1]], axis=-1)
    sin = np.sin(angle)[..., None]
    out = np.where(sin > 1e-6, skew / (2.0 * np.maximum(sin, 1e-12)), 0.0) * angle[..., None]
    near_pi = angle > np.pi - 1e-3
    if np.any(near_pi):
        # sin ~ 0: the axis is the column of (R + I) / 2 with the largest diagonal.
        m = matrices[near_pi]
        sym = (m + np.eye(3)) / 2.0
        col = np.argmax(np.diagonal(sym, axis1=-2, axis2=-1), axis=-1)
        axis = sym[np.arange(len(m)), :, col]
        axis /= np.linalg.norm(axis, axis=-1, keepdims=True)
        out[near_pi] = axis * angle[near_pi][:, None]
    return out


def rest_pelvis(model_npz: Path, betas: np.ndarray) -> np.ndarray:
    """The shaped SMPL-X body's pelvis at rest, from the model file GVHMR uses."""
    with np.load(model_npz, allow_pickle=False) as data:
        shapes = min(len(betas), data["shapedirs"].shape[2])
        vertices = data["v_template"] + data["shapedirs"][:, :, :shapes] @ betas[:shapes]
        return np.asarray(data["J_regressor"][0] @ vertices, dtype=np.float64)


def to_alchemypose(params: dict[str, np.ndarray], fps: float, pelvis_of: object) -> dict[str, np.ndarray]:
    """GVHMR's ``smpl_params_global`` (numpy) to the arrays of a ``.smplx.npz``, z up.

    ``pelvis_of(betas)`` gives the shaped body's rest pelvis (``rest_pelvis``).
    """
    root = np.asarray(params["global_orient"], dtype=np.float64).reshape(-1, 3)
    body = np.asarray(params["body_pose"], dtype=np.float64).reshape(len(root), -1)[:, :63]
    transl = np.asarray(params["transl"], dtype=np.float64).reshape(-1, 3)
    betas = np.asarray(params["betas"], dtype=np.float64)
    betas = betas.reshape(-1, betas.shape[-1]).mean(axis=0)[:10]          # one body for the clip
    pelvis = np.asarray(pelvis_of(betas), dtype=np.float64)              # type: ignore[operator]
    turned = axis_angles(Y_UP_TO_Z_UP @ rotations(root))
    trans = (pelvis + transl) @ Y_UP_TO_Z_UP.T - pelvis
    return {
        "root_orient": turned.astype(np.float32),
        "pose_body": body.astype(np.float32),
        "betas": betas.astype(np.float32),
        "trans": trans.astype(np.float32),
        "gender": np.array("neutral"),
        "mocap_frame_rate": np.array(float(fps)),
        "source": np.array("GVHMR"),
    }


def tracked_frames(boxes: np.ndarray) -> np.ndarray:
    """``(T,)`` whether GVHMR saw its person in each frame, from its per-frame boxes ``(T, 4)``.

    GVHMR follows the one person it tracked longest; before that track starts
    and after it ends it holds the box still — the same numbers to the last
    digit, frame after frame, which no detected person ever gives. Those held
    frames are the ones it did not see (on a tutorial's outro, a grid of tiny
    dancers, from 118 s to the end; the last 11 frames of a clip the dancer
    walks out of). A box that only repeats once or twice is left alone.
    """
    boxes = np.asarray(boxes, dtype=np.float64).reshape(len(boxes), -1)
    tracked = np.ones(len(boxes), dtype=bool)
    if len(boxes) < 2:
        return tracked
    same = np.all(boxes[1:] == boxes[:-1], axis=1)          # frame i + 1 repeats frame i
    i = 0
    while i < len(same):
        if not same[i]:
            i += 1
            continue
        j = i
        while j < len(same) and same[j]:
            j += 1
        if j - i >= 2:                                      # three or more identical boxes in a row
            if i == 0:
                tracked[: j] = False                        # held back from the first sighting at frame j
            else:
                tracked[i + 1 : j + 1] = False              # held on from the last sighting at frame i
        i = j
    return tracked


def _video_fps(path: Path) -> float:
    import cv2

    capture = cv2.VideoCapture(str(path))
    try:
        fps = float(capture.get(cv2.CAP_PROP_FPS))
    finally:
        capture.release()
    if not fps > 0.0:
        raise SystemExit(f"cannot read the frame rate of {path}")
    return fps


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True, help="GVHMR's output folder (its cached stages)")
    parser.add_argument("--moving-camera", action="store_true", help="estimate the camera's turn (SimpleVO)")
    parser.add_argument("--min-free-gb", type=float, default=0.0, help="refuse to start with less GPU memory free")
    parser.add_argument("--images-on-cpu", action="store_true",
                        help="run the two large image models (ViTPose-H, HMR2's ViT-H) on the CPU: for a GPU "
                        "with little memory free, slower")
    parser.add_argument("--cpu", action="store_true",
                        help="run all of it on the CPU, the GPU hidden (CUDA_VISIBLE_DEVICES empty): for a GPU "
                        "another program has full, or none; several times slower")
    args = parser.parse_args(argv)
    if args.cpu:
        if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
            return _error("--cpu needs the GPU hidden: run with CUDA_VISIBLE_DEVICES set to nothing")
        _cpu_only()
        args.min_free_gb = 0.0
    try:
        return _run(args)
    except Exception as exc:
        if type(exc).__name__ == "OutOfMemoryError":           # torch.cuda.OutOfMemoryError
            return _error("the GPU ran out of memory; close other programs using it and try again")
        raise


def _run(args: argparse.Namespace) -> int:
    import torch

    if not torch.cuda.is_available():
        return _error("GVHMR's PyTorch sees no CUDA GPU: fit on the CPU instead (--cpu, several times slower)")
    free, total = (n / 2**30 for n in torch.cuda.mem_get_info())
    if free < args.min_free_gb:
        return _error(f"only {free:.2f} GB of the GPU's {total:.1f} GB is free, and GVHMR needs about "
                      f"{args.min_free_gb:.1f} GB; close other programs using it and try again")
    if args.images_on_cpu:
        # What is left goes to this process alone: running short, it fails
        # itself rather than the program that has the rest of the GPU.
        torch.cuda.set_per_process_memory_fraction(max(0.05, (free - 0.3) / total))
        torch.set_num_threads(max(1, min(16, (os.cpu_count() or 2) // 2)))
    from hydra import compose, initialize_config_module  # type: ignore[import-not-found]

    sys.argv = [sys.argv[0]]               # GVHMR's modules must not see our arguments
    import importlib.util

    from hmr4d.configs import register_store_gvhmr  # type: ignore[import-not-found]
    from hmr4d.utils.net_utils import detach_to_cpu  # type: ignore[import-not-found]
    from hmr4d.utils.video_io_utils import get_video_lwh, get_writer  # type: ignore[import-not-found]

    spec = importlib.util.spec_from_file_location("gvhmr_demo", Path("tools/demo/demo.py").resolve())
    assert spec is not None and spec.loader is not None, "not a GVHMR folder: no tools/demo/demo.py"
    demo = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(demo)

    video = args.video.resolve()
    with initialize_config_module(version_base="1.3", config_module="hmr4d.configs"):
        register_store_gvhmr()
        cfg = compose(config_name="demo", overrides=[
            # A fixed name: Hydra parses overrides, and a clip called
            # "dance (1)", "take=2" or 阿波踊り would not parse (the work
            # folder is the video's own already).
            "video_name=clip", f"static_cam={not args.moving_camera}", "verbose=False",
            "use_dpvo=False", f"output_root={_quoted(args.work.resolve())}",
        ])
    Path(cfg.output_dir).mkdir(parents=True, exist_ok=True)
    Path(cfg.preprocess_dir).mkdir(parents=True, exist_ok=True)

    _stage(1, "copy")
    copy = Path(cfg.video_path)
    if not copy.exists() or get_video_lwh(video)[0] != get_video_lwh(copy)[0]:
        # Every frame, renumbered (the count is what matters), turned upright
        # as the clip is shown — a phone's portrait clip is stored on its side
        # — and written under another name first, so a run stopped half way
        # leaves no half a video to be taken for the whole next time.
        import av

        partial = copy.with_name("partial_" + copy.name)
        writer = get_writer(partial, fps=30, crf=23)
        with av.open(str(video)) as container:
            for frame in container.decode(video=0):
                image = frame.to_ndarray(format="rgb24")
                turn = int(round(-float(getattr(frame, "rotation", 0) or 0) / 90.0)) % 4
                writer.write_frame(np.ascontiguousarray(np.rot90(image, -turn)) if turn else image)
        writer.close()
        partial.replace(copy)

    # GVHMR's own preprocessing caches each stage in the work folder; the
    # stages are announced as they are reached (person, 2D pose, features, camera).
    _stage(2, "person")
    real = {name: getattr(demo, name) for name in ("VitPoseExtractor", "Extractor", "SimpleVO")}

    def announced(cls: type, i: int, name: str, cpu: bool = False) -> type:
        class Announced(cls):
            def __init__(self, *a: object, **k: object) -> None:
                _stage(i, name)
                with _on_cpu(torch, cpu):
                    super().__init__(*a, **k)

            def extract(self, *a: object, **k: object) -> object:
                with _on_cpu(torch, cpu):
                    return super().extract(*a, **k)

            def extract_video_features(self, video_path: object, bbx_xys: object, img_ds: float = 0.5) -> object:
                if cpu:
                    with _on_cpu(torch, cpu):
                        return super().extract_video_features(video_path, bbx_xys, img_ds=img_ds)
                # GVHMR's own puts every frame of the clip on the GPU at once,
                # 0.75 MB each: 6 GB at the peak for a 4091-frame clip, and a
                # longer one would not fit at all. The same model, 16 at a time.
                from hmr4d.utils.preproc.vitfeat_extractor import get_batch  # type: ignore[import-not-found]

                imgs = video_path if isinstance(video_path, torch.Tensor) else get_batch(
                    video_path, bbx_xys, img_ds=img_ds)[0]
                features = []
                with torch.no_grad():
                    for j in range(0, len(imgs), 16):
                        out = self.extractor({"img": imgs[j : j + 16].cuda()})
                        features.append(out.detach().cpu())
                return torch.cat(features, dim=0).clone()
        return Announced

    for i, name, label in ((3, "VitPoseExtractor", "2d pose"), (4, "Extractor", "features"), (5, "SimpleVO", "camera")):
        setattr(demo, name, announced(real[name], i, label, cpu=args.images_on_cpu and name != "SimpleVO"))
    demo.run_preprocess(cfg)
    data = demo.load_data_dict(cfg)

    _stage(6, "body")
    results = Path(cfg.paths.hmr4d_results)
    if not results.exists():
        import hydra

        model = hydra.utils.instantiate(cfg.model, _recursive_=False)
        model.load_pretrained_model(cfg.ckpt_path)
        model = model.eval().cuda()
        with torch.no_grad():
            pred = detach_to_cpu(model.predict(data, static_cam=cfg.static_cam))
        torch.save(pred, results.with_name("partial_" + results.name))
        results.with_name("partial_" + results.name).replace(results)
    pred = torch.load(results)

    _stage(7, "save")
    params = {k: v.numpy() for k, v in pred["smpl_params_global"].items()}
    smplx_model = Path("inputs/checkpoints/body_models/smplx/SMPLX_NEUTRAL.npz")
    arrays = to_alchemypose(params, _video_fps(video), lambda betas: rest_pelvis(smplx_model, betas))
    boxes = torch.load(cfg.paths.bbx, map_location="cpu")["bbx_xyxy"]
    arrays["tracked"] = tracked_frames(boxes.numpy() if hasattr(boxes, "numpy") else np.asarray(boxes))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    partial = args.out.with_name(args.out.name + ".partial.npz")
    np.savez(partial, **arrays)  # type: ignore[arg-type]
    partial.replace(args.out)
    print(f"peak GPU memory {torch.cuda.max_memory_allocated() / 2**30:.2f} GB", flush=True)
    print(f"@@done {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
