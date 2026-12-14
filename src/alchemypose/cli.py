# src/alchemypose/cli.py
"""The command line. ``alchemypose`` is the app; the rest is for scripting."""

from __future__ import annotations

import sys
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING

import typer

from alchemypose import __version__
from alchemypose.errors import AlchemyPoseError
from alchemypose.inference import weights

if TYPE_CHECKING:  # imported for real only when a download actually starts
    from rich.progress import Progress, TaskID

app = typer.Typer(
    help="Whole-body human pose visualisation. With no command, opens the window.",
    # Deliberately *not* ``no_args_is_help=True``, and written out rather than
    # left to the default because the default is the whole mechanism. click
    # checks this flag in ``Group.parse_args``, which runs before
    # ``invoke_without_command`` is ever consulted, so with both set a bare
    # ``alchemypose`` prints the help and exits 2 and the callback below never
    # runs at all. Re-adding the flag would silently take the window away from
    # the bare command.
    no_args_is_help=False,
)
models_app = typer.Typer(help="Manage cached ONNX model files.")
app.add_typer(models_app, name="models")

#: Derived, never typed out. A hand-written copy is how ``--help`` ends up
#: advertising three presets while the rejection message names four.
_PRESET_HELP = " | ".join(weights.PRESETS)


def _stderr_is_a_terminal() -> bool:
    """Whether stderr is something a moving bar belongs on.

    Wrapped rather than inlined because every part of it can be untrue at once:
    ``sys.stderr`` is ``None`` under a windowed interpreter, closed by the time
    an atexit path runs, and a plain object with no ``isatty`` under some test
    harnesses. None of those are worth an exception on the way to deciding how
    to print a sentence.
    """
    stream = sys.stderr
    try:
        return stream is not None and bool(stream.isatty())
    except (AttributeError, ValueError):
        return False


class _DownloadFeedback:
    """Says what is being downloaded, on stderr, for as long as it takes.

    ``alchemypose image photo.jpg`` on a cold cache printed nothing at all
    until the result appeared, a few hundred megabytes and several minutes
    later — from the outside, indistinguishable from a command that had hung.
    This fills that silence, and is built to be invisible the rest of the time:

    * Nothing is constructed and nothing is printed until bytes actually start
      moving. ``weights.ensure`` calls back only once it has decided to fetch,
      so a warm cache — the common case, and the one that has to stay fast and
      quiet — gets exactly the output it always had: none.
    * Everything goes to **stderr**, so ``alchemypose image photo.jpg > out.json``
      still puts nothing but JSON in the file.
    * The bar is drawn only when stderr is a terminal. Piped or redirected, the
      same facts arrive as one plain sentence per model with not one escape
      sequence in it, because the other end of that pipe is usually a log.
      rich's own handling of a non-terminal console is no substitute, and was
      measured rather than assumed: it renders the bar once, in box-drawing
      characters, when the transfer is already *over* — the one moment at which
      the number has stopped being any use.
    """

    def __init__(self) -> None:
        self._interactive = _stderr_is_a_terminal()
        self._announced: set[str] = set()
        self._said_where = False
        self._bars: Progress | None = None
        self._tasks: dict[str, TaskID] = {}

    def for_model(self, key: str) -> Callable[[int, int], None]:
        """The ``progress=`` callable to hand ``weights.ensure(key)``.

        One per model, because the key is the half of the message ``ensure``
        does not pass on — the callback is told bytes, not which file they
        belong to.
        """

        def report(done: int, total: int) -> None:
            if key not in self._announced:
                self._announce(key, total)
            self._advance(key, done)

        return report

    def close(self) -> None:
        """Give the terminal back. A no-op when nothing was ever drawn.

        Called between models as well as at the end: a live region and any
        other writer sharing one terminal is how a line ends up half
        overwritten, and ``models fetch`` prints between downloads.
        """
        bars, self._bars = self._bars, None
        self._tasks.clear()  # a TaskID belongs to the Progress that issued it
        if bars is not None:
            bars.stop()

    # ----------------------------------------------------------------- detail

    def _announce(self, key: str, total: int) -> None:
        """The one line that has to arrive *before* the wait, not after it."""
        self._announced.add(key)
        if not self._said_where:
            # Where they land, and that this is not a per-run cost, are the two
            # questions the first sight of a 213 MB download raises. Once.
            self._said_where = True
            typer.echo(f"Model weights are downloaded once and kept in {weights.cache_dir()}.", err=True)

        headline = f"Downloading {key} ({weights.human_size(total)})"
        if not self._interactive:
            typer.echo(f"{headline} ...", err=True)
            return
        self._tasks[key] = self._open_bars().add_task(headline, total=total or None)

    def _advance(self, key: str, done: int) -> None:
        task = self._tasks.get(key)
        if task is not None and self._bars is not None:
            self._bars.update(task, completed=done)

    def _open_bars(self) -> Progress:
        """The rich import happens here, and so only on a cold cache.

        Every other invocation — ``--version``, a warm ``image``, a rejected
        preset — never touches this method, and so never pays for importing
        rich to decide it had nothing to draw.
        """
        if self._bars is None:
            from rich.console import Console
            from rich.progress import (
                BarColumn,
                Progress,
                TaskProgressColumn,
                TextColumn,
                TimeRemainingColumn,
                TransferSpeedColumn,
            )

            self._bars = Progress(
                TextColumn("{task.description}"),
                BarColumn(),
                TaskProgressColumn(),
                TransferSpeedColumn(),
                TimeRemainingColumn(),
                # A Console of its own, never ``rich.get_console()``: that one
                # is a process-wide singleton pointed at stdout, and stdout is
                # where the JSON goes. ``stderr=True`` re-reads ``sys.stderr``
                # on every write rather than capturing it now, which is what a
                # harness that swaps the stream out from under the command
                # needs.
                console=Console(stderr=True),
            )
            self._bars.start()
        return self._bars


@contextmanager
def _download_feedback() -> Iterator[_DownloadFeedback]:
    """Scope the terminal hand-over: however this ends, the bar is closed."""
    feedback = _DownloadFeedback()
    try:
        yield feedback
    finally:
        feedback.close()


def _fetch_weights(preset: str) -> None:
    """Put the preset's models on disk before anything slow and silent wants them.

    ``RTMWEngine`` calls ``weights.ensure`` itself and would do it without a
    word; fetching here first means the download happens in the one place that
    knows whether a terminal is watching. A model already cached costs one
    checksum and prints nothing, and the engine's own ``ensure`` a moment later
    costs a second one — a tenth of a second across the largest preset, against
    a download this exists to narrate.
    """
    with _download_feedback() as feedback:
        for key in weights.PRESETS[preset]:
            weights.ensure(key, progress=feedback.for_model(key))
            feedback.close()


def _fail(message: str) -> typer.Exit:
    """Print a one-line error and build the exit to raise.

    A mistyped flag is a user error, not a defect, and must never reach the
    terminal as a traceback.
    """
    typer.echo(f"Error: {message}", err=True)
    return typer.Exit(1)


def _checked_preset(preset: str) -> str:
    """Return ``preset`` if it names one, else exit with the valid choices.

    ``weights.PRESETS`` is the single source of truth, so a preset added there
    needs no second edit here — which an ``Enum`` on the option would have.
    ``_PRESET_HELP`` is built from the same dict, so ``--help`` and this message
    cannot come to name different sets.
    """
    if preset not in weights.PRESETS:
        raise _fail(f"unknown preset {preset!r}. Choose one of: {', '.join(weights.PRESETS)}.")
    return preset


def _checked_output(path: Path | None, flag: str) -> Path | None:
    """Reject an output path whose directory is missing, before anything runs.

    Inference costs seconds and a model download costs minutes; discovering the
    destination does not exist only once there is a result to write throws all
    of that away.
    """
    if path is not None and not path.parent.is_dir():
        raise _fail(f"{flag} directory {path.parent} does not exist.")
    return path


@app.command()
def gui() -> None:
    """Open the AlchemyPose window."""
    from alchemypose.gui.app import main

    raise typer.Exit(main())


def _version_and_exit(ctx: typer.Context, value: bool) -> bool:
    """Answer ``--version`` during parsing, before any command can run.

    ``is_eager`` is what makes it "during parsing": the version is printed and
    the process stops before the callback below gets as far as deciding whether
    to open a window, which matters now that deciding nothing is what opens one.

    ``resilient_parsing`` is set while click is computing a shell completion.
    Writing to stdout in that pass would put the version string into the list of
    completions the shell is reading.
    """
    if value and not ctx.resilient_parsing:
        typer.echo(__version__)
        raise typer.Exit()
    return value


@app.callback(invoke_without_command=True)
def _default(
    ctx: typer.Context,
    show_version: bool = typer.Option(
        False,
        "--version",
        "-V",
        help="Print the version and exit.",
        is_eager=True,
        callback=_version_and_exit,
    ),
    verbose: bool = typer.Option(
        False, "--verbose", "-v", help="Log each step (analysis, retarget, loading) with its timing to the terminal."
    ),
) -> None:
    """Open the window when no subcommand is given.

    ``alchemypose`` on its own is what a person types straight after
    ``pip install alchemypose``, and a page of help is not what they came for.
    ``invoke_without_command`` is what lets this run with no subcommand at all;
    the guard below is what stops it running *ahead* of one, because click
    invokes a group callback for every subcommand too. Without the guard,
    ``alchemypose image photo.jpg`` opens a window and never analyses the
    photograph at all — ``gui()`` exits with the window's status, and click
    never reaches the subcommand it already resolved. Measured on exactly that
    edit: exit code 43 from a stubbed window, and no output whatsoever.

    A mistyped subcommand does not reach here either, and that is click's doing
    rather than this function's: ``Group.invoke`` resolves the name and fails on
    an unknown one *before* it invokes the group callback, so
    ``alchemypose imagee`` exits 2 with a usage message instead of opening a
    window over a typo. ``tests/unit/test_cli.py`` pins that, because it is the
    part of this arrangement that a later refactor could quietly lose.

    ``gui()`` is called rather than reimplemented so the bare command and
    ``alchemypose gui`` cannot come to mean different things.
    """
    if verbose:
        import logging

        logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(message)s", datefmt="%H:%M:%S")
    if ctx.invoked_subcommand is not None:
        return
    gui()


@app.command()
def image(
    path: Path = typer.Argument(..., help="Image to analyse."),
    preset: str = typer.Option("performance", help=_PRESET_HELP),
    json_out: Path | None = typer.Option(None, "--json", help="Write the result here instead of stdout."),
    csv_out: Path | None = typer.Option(None, "--csv", help="Also write a flat CSV here."),
    gltf_out: Path | None = typer.Option(
        None, "--gltf", help="Also write person 1's 3D pose as a .glb (needs --preset 3d)."
    ),
) -> None:
    """Run pose estimation on one image and print the result as JSON."""
    preset = _checked_preset(preset)
    if not path.exists():
        raise _fail(f"{path} not found.")
    json_out = _checked_output(json_out, "--json")
    csv_out = _checked_output(csv_out, "--csv")
    gltf_out = _checked_output(gltf_out, "--gltf")
    _checked_gltf_preset(gltf_out, preset)

    from alchemypose.core.serialize import to_csv, to_json
    from alchemypose.inference.rtmw import RTMWEngine
    from alchemypose.media.image import load_image

    try:
        _fetch_weights(preset)
        result = RTMWEngine(preset=preset).infer(load_image(path), source=str(path))
    except AlchemyPoseError as exc:
        raise _fail(str(exc)) from exc

    payload = to_json(result)
    if json_out is not None:
        json_out.write_text(payload)
        typer.echo(f"Wrote {json_out}")
    else:
        typer.echo(payload)
    if csv_out is not None:
        csv_out.write_text(to_csv(result))
        typer.echo(f"Wrote {csv_out}")
    _write_gltf(result, gltf_out)


@app.command()
def video(
    path: Path = typer.Argument(..., help="Video to analyse."),
    preset: str = typer.Option("performance", help=_PRESET_HELP),
    json_out: Path | None = typer.Option(None, "--json", help="Write the result here instead of stdout."),
    csv_out: Path | None = typer.Option(None, "--csv", help="Also write a flat CSV here."),
    det_interval: int = typer.Option(
        1, "--det-interval", min=1, help="Run the person detector every N frames; crop the rest from the last pose."
    ),
    use_cache: bool = typer.Option(True, "--cache/--no-cache", help="Reuse an earlier analysis of the same file."),
    gltf_out: Path | None = typer.Option(
        None, "--gltf", help="Also write person 1's 3D motion as an animated .glb (needs --preset 3d)."
    ),
) -> None:
    """Run pose estimation on every frame of a video, tracking each person through it."""
    preset = _checked_preset(preset)
    if not path.exists():
        raise _fail(f"{path} not found.")
    json_out = _checked_output(json_out, "--json")
    csv_out = _checked_output(csv_out, "--csv")
    gltf_out = _checked_output(gltf_out, "--gltf")
    _checked_gltf_preset(gltf_out, preset)

    import time

    from alchemypose.core.serialize import to_csv, to_json
    from alchemypose.core.tracking import track_count
    from alchemypose.inference.rtmw import RTMWEngine
    from alchemypose.inference.video import cached_analysis
    from alchemypose.media.video import open_video

    started = time.perf_counter()
    interactive = _stderr_is_a_terminal()
    last_report = [0.0]

    def report(_frame: object, done: int, total: int) -> None:
        now = time.perf_counter()
        if done != total and now - last_report[0] < (0.2 if interactive else 5.0):
            return
        last_report[0] = now
        rate = done / max(now - started, 1e-6)
        line = f"Analysing {done}/{total} frames ({rate:.1f} fps)"
        typer.echo(f"\r{line}" if interactive else line, err=True, nl=not interactive)

    try:
        reader = open_video(path)
        try:
            _fetch_weights(preset)
            result, was_cached = cached_analysis(
                path,
                lambda: RTMWEngine(preset=preset),
                reader,
                preset=preset,
                det_interval=det_interval,
                use_cache=use_cache,
                on_frame=report,
            )
        finally:
            reader.close()
    except AlchemyPoseError as exc:
        raise _fail(str(exc)) from exc
    if interactive and not was_cached:
        typer.echo("", err=True)
    tracks = track_count(result.frames)
    how = "from cache" if was_cached else f"in {time.perf_counter() - started:.1f} s"
    noun = "person" if tracks == 1 else "people"
    typer.echo(f"{len(result.frames)} frames, {tracks} tracked {noun}, {how}", err=True)

    payload = to_json(result)
    if json_out is not None:
        json_out.write_text(payload)
        typer.echo(f"Wrote {json_out}")
    else:
        typer.echo(payload)
    if csv_out is not None:
        csv_out.write_text(to_csv(result))
        typer.echo(f"Wrote {csv_out}")
    _write_gltf(result, gltf_out)


@app.command()
def retarget(
    path: Path = typer.Argument(
        ..., help="Video to put on the Unitree G1, or SMPL-X motion (.npz, e.g. PromptHMR's) with --body-model."
    ),
    npz_out: Path | None = typer.Option(None, "--npz", help="Write the reference motion as .npz (named arrays)."),
    csv_out: Path | None = typer.Option(None, "--csv", help="Also write Unitree's 36-column CSV (quaternion xyzw)."),
    bm_out: Path | None = typer.Option(
        None, "--beyondmimic", help="Also write BeyondMimic's training .npz (for train.py --motion_file). "
        "Needs --training-urdf.",
    ),
    training_urdf: Path | None = typer.Option(
        None, "--training-urdf", help="The URDF the policy is trained on (e.g. the G1 with Inspire hands): "
        "its bodies and centres of mass are what --beyondmimic writes. Default: the one the window remembers, "
        "or ALCHEMYPOSE_TRAINING_URDF.",
    ),
    track: int = typer.Option(0, help="Which tracked person: 0 is whoever is on screen longest."),
    root: str = typer.Option("fixed", help="Root travel: fixed (none) or planted (estimated from the stance foot)."),
    slow: str = typer.Option("auto", help="Slow-down factor, or 'auto' to fit the speed limit (--max-speed)."),
    max_speed: float = typer.Option(
        3.0, "--max-speed", min=0.0,
        help="Speed limit for every joint, rad/s; where the dancer is faster the clip is slowed. 0: motors only.",
    ),
    stretch: str = typer.Option(
        "local", help="Slow only the moments too fast for the limit (local) or the whole clip evenly (even)."
    ),
    hands: str = typer.Option("inspire", help="The G1's hands, kept clear of its body: inspire or rubber."),
    max_lift: float = typer.Option(
        15.0, "--max-lift", min=0.0, max=100.0,
        help="How far one foot may lift above the other, cm: 15 for a real G1's balance; kicks may need 25; "
        "0 keeps both soles on the floor (steps become slides).",
    ),
    hand_gap: float = typer.Option(
        3.0, "--hand-gap", min=0.0, max=9.0,
        help="The gap kept between the two hands, cm, surface to surface: a margin for the robot's tracking "
        "error, not contact. 0: none.",
    ),
    loops: int = typer.Option(
        1, "--loops", min=1, max=200,
        help="Perform the dance this many times: its best-matching section repeated, blended at the seams; "
        "standing at the start and end once.",
    ),
    duration: str | None = typer.Option(
        None, "--duration", help="Loop to about this long instead of --loops: 10min, 3m30s, 90s.",
    ),
    budget: float = typer.Option(0.5, min=0.05, max=1.0, help="Share of each motor's rated speed a motion may use."),
    stand: bool = typer.Option(
        True, "--stand/--no-stand", help="Start from mjlab's standing pose and return to it (frames marked)."
    ),
    run_check: bool = typer.Option(
        False, "--check", help="Play the result through Unitree's MuJoCo model (sim extra)."
    ),
    start: float | None = typer.Option(
        None, "--start", min=0.0, help="Use the clip from this second (e.g. after an intro). Default: its start.",
    ),
    end: float | None = typer.Option(
        None, "--end", min=0.0, help="Use the clip up to this second (e.g. before an outro). Default: its end.",
    ),
    whole_clip: bool = typer.Option(
        False, "--whole-clip", help="Keep the frames a fitted body's fitter lost the dancer in (default: left out, "
        "like frames with no person).",
    ),
    use_cache: bool = typer.Option(True, "--cache/--no-cache", help="Reuse an earlier 3D analysis of the same file."),
    det_interval: int = typer.Option(
        1, "--det-interval", min=1,
        help="Run the person detector every N frames; crop the rest from the last pose. "
        "Faster analysis; 1 (every frame) is what the defaults were measured with.",
    ),
    body_model: Path | None = typer.Option(
        None, "--body-model",
        help="Your SMPL-X model (SMPLX_NEUTRAL.npz, or its folder), for an SMPL-X motion; found by itself "
        "in ALCHEMYPOSE_SMPLX_MODEL or ~/body_models/smplx/. Licensed by MPI: download it yourself.",
    ),
) -> None:
    """Retarget a video, or a fitted SMPL-X motion, onto the Unitree G1 and write reference motion.

    Kinematic reference only: for training and simulation, never for playing
    straight onto a robot.
    """
    if not path.exists():
        raise _fail(f"{path} not found.")
    smplx_input = path.suffix.lower() == ".npz"
    if smplx_input and body_model is None:
        from alchemypose.core.body_model import find_model

        body_model = find_model()
        if body_model is None:
            raise _fail(
                "an SMPL-X motion needs your SMPL-X model: --body-model PATH, ALCHEMYPOSE_SMPLX_MODEL, "
                "or SMPLX_NEUTRAL.npz in ~/body_models/smplx/ (downloaded from MPI yourself)."
            )
    if body_model is not None and not smplx_input:
        raise _fail("--body-model is for an SMPL-X motion (.npz); a video needs none.")
    if root not in ("fixed", "planted"):
        raise _fail("--root must be fixed or planted.")
    if stretch not in ("local", "even"):
        raise _fail("--stretch must be local or even.")
    if hands not in ("inspire", "rubber"):
        raise _fail("--hands must be inspire or rubber.")
    try:
        slowdown: float | str = "auto" if slow == "auto" else float(slow)
    except ValueError:
        raise _fail("--slow must be a number of at least 1, or auto.") from None
    if not isinstance(slowdown, str) and slowdown < 1.0:
        raise _fail("--slow must be at least 1 (it slows the motion down).")
    if root == "planted" and (loops > 1 or duration is not None):
        # Each pass would walk on from where the last ended: the robot would
        # wander across the floor, loop after loop.
        raise _fail("--loops and --duration need --root fixed: a planted root would drift with every loop.")
    duration_s: float | None = None
    if duration is not None:
        from alchemypose.robot.looping import parse_duration

        try:
            duration_s = parse_duration(duration)
        except ValueError as exc:
            raise _fail(str(exc)) from None
    if npz_out is None and csv_out is None and bm_out is None:
        raise _fail("nothing to write: give --npz, --csv and/or --beyondmimic.")
    if bm_out is not None and training_urdf is None:
        from alchemypose import settings

        # The one remembered from the window (or ALCHEMYPOSE_TRAINING_URDF).
        # No fallback to the pinned model: it has no Inspire hands, so its
        # centres of mass, and every hand velocity, would be silently wrong.
        training_urdf = settings.remembered(settings.TRAINING_URDF)
        if training_urdf is None:
            raise _fail(
                "--beyondmimic needs --training-urdf: the URDF the policy is trained on "
                "(or ALCHEMYPOSE_TRAINING_URDF, or choose it once in the window: Export → Training URDF…)."
            )
    if start is not None and end is not None and end <= start:
        raise _fail(f"--end ({end:g} s) must come after --start ({start:g} s).")
    npz_out = _checked_output(npz_out, "--npz")
    csv_out = _checked_output(csv_out, "--csv")
    bm_out = _checked_output(bm_out, "--beyondmimic")
    if bm_out is not None and training_urdf is not None:
        from alchemypose.robot.bodies import load_training_asset

        try:
            load_training_asset(training_urdf)               # refused now, before the analysis
        except AlchemyPoseError as exc:
            raise _fail(str(exc)) from exc

    import numpy as np

    from alchemypose.core.smoothing import smooth_frames
    from alchemypose.inference.rtmw import RTMWEngine
    from alchemypose.inference.video import cached_analysis
    from alchemypose.media.video import open_video
    from alchemypose.robot import assets, export
    from alchemypose.robot.retarget import Retargeter
    from alchemypose.robot.urdf import load_urdf

    try:
        if smplx_input and body_model is not None:
            from alchemypose.core.body_model import BodyModel, BodyMotion, facing_world, to_frames

            # A fitted body is in a gravity-aligned world already (z up), and
            # smooth: no keypoint smoothing, and no estimate of which way is up;
            # only turned so that it faces forward, as a video's dancer does.
            fitted = BodyMotion.load(path)
            if whole_clip:
                fitted = fitted.everywhere()
            for a, b in fitted.lost_spans():
                typer.echo(f"The fit lost the dancer at {a / fitted.fps:.2f}–{(b + 1) / fitted.fps:.2f} s "
                           f"(frames {a}–{b}; an outro, a cut, the dancer leaving): left out, as frames with "
                           "no person are; --whole-clip keeps them", err=True)
            model = BodyModel.load(body_model)
            frames, fps = to_frames(model, fitted), fitted.fps
            from alchemypose.core.body_model import pose, wholebody

            points = wholebody(model, pose(model, fitted))[0]
            to_world: np.ndarray | None = facing_world(points, fitted.tracked)
        else:
            reader = open_video(path)
            try:
                _fetch_weights("3d")
                result, _cached = cached_analysis(
                    path, lambda: RTMWEngine(preset="3d"), reader, preset="3d", det_interval=det_interval,
                    use_cache=use_cache,
                )
                fps = reader.info.fps
            finally:
                reader.close()
            frames, to_world = smooth_frames(result.frames, fps), None
        if start is not None or end is not None:
            from dataclasses import replace as _replace

            lo, hi = start if start is not None else 0.0, end if end is not None else float("inf")
            frames = tuple(f if lo <= (f.timestamp_s or f.frame_index / fps) <= hi else _replace(f, people=())
                           for f in frames)
            kept = [f for f in frames if f.people]
            if not kept:
                raise _fail(f"no frame with the person between {lo:g} s and {end if end is not None else 'the end'}.")
            typer.echo(f"Using {kept[0].timestamp_s:.2f}–{kept[-1].timestamp_s:.2f} s of the clip "
                       "(--start/--end)", err=True)
        robot_dir = assets.ensure_g1()
        robot = load_urdf(robot_dir / assets.URDF)
        retargeter = Retargeter(robot, hands=hands, max_lift=max_lift / 100.0, hand_gap=hand_gap / 100.0)
        motion = retargeter.retarget(frames, track_id=0 if smplx_input else track, to_world=to_world)
        reference = export.build_reference(
            motion, retargeter, root=root, slowdown=slowdown, budget=budget,  # type: ignore[arg-type]
            max_speed=max_speed if max_speed > 0 else None, stretch=stretch,  # type: ignore[arg-type]
            source=str(path), stand=stand, loops=loops, duration_s=duration_s,
        )
    except (AlchemyPoseError, ValueError) as exc:
        raise _fail(str(exc)) from exc

    meta = reference.metadata
    # Per clip frame: a slowed passage repeats its frames, and would count them many times.
    once = np.unique(np.floor(reference.clip_time * reference.fps + 1e-6), return_index=True)[1]
    miss = float(np.nanmedian(reference.error[once])) * 100
    typer.echo(
        f"{reference.frames} frames at {reference.fps:g} fps · median miss {miss:.1f} cm · "
        f"peak {meta['peak_speed_rad_s']:.1f} rad/s ({meta['peak_speed_joint']}) · "
        f"slowed {meta['slowdown']:.2f}x ({meta['stretch_mode']}, up to {meta['slowest']:.1f}x) · root {root}"
        + (f" · stands {meta['stand_lead_in_s']:.1f} s in, {meta['stand_lead_out_s']:.1f} s out" if stand else ""),
        err=True,
    )
    if meta.get("loop_window_s"):
        from alchemypose.robot.looping import LoopWindow

        start, end = meta["loop_window_s"]
        window = LoopWindow(int(round(start * reference.fps)), int(round(end * reference.fps)),
                            float(meta["loop_match_rad"]), reference.fps)
        typer.echo(window.describe(int(meta["loops"]), float(meta["duration_s"]),
                                   float(meta["stand_lead_in_s"]), float(meta["stand_lead_out_s"])), err=True)
    if meta.get("hand_gap_m"):
        typer.echo(f"hands at least {meta['min_hand_gap_m'] * 100:.1f} cm apart (gap {meta['hand_gap_m'] * 100:g} cm; "
                   f"{meta['hand_gap_frames_fixed']} clip frames moved, at most {meta['hand_gap_max_rad']:.2f} rad)",
                   err=True)
    if meta.get("unresolved_crossings"):
        times = ", ".join(f"{t:.2f} s" for t in meta.get("unresolved_crossing_times_s", []))
        typer.echo(f"WARNING: {meta['unresolved_crossings']} moment(s) where the robot's parts still pass through "
                   f"each other (up to {meta['unresolved_crossing_depth_m'] * 100:.1f} cm), at clip {times}", err=True)
    if npz_out is not None:
        export.save_npz(reference, npz_out)
        typer.echo(f"Wrote {npz_out}")
    if csv_out is not None:
        csv_out.write_text(export.unitree_csv(reference))
        typer.echo(f"Wrote {csv_out}")
        typer.echo(f"BeyondMimic: {export.beyondmimic_hint(csv_out, reference)}", err=True)
    if bm_out is not None and training_urdf is not None:
        try:
            export.save_beyondmimic_npz(reference, training_urdf, bm_out)
        except AlchemyPoseError as exc:
            raise _fail(str(exc)) from exc
        typer.echo(f"Wrote {bm_out}")
        typer.echo(f"BeyondMimic: train.py --motion_file {bm_out}", err=True)
    if run_check:
        try:
            from alchemypose.robot.simcheck import check
        except ImportError:
            raise _fail('--check needs MuJoCo: pip install "alchemypose[sim]"') from None
        typer.echo(check(reference, robot_dir / assets.MJCF, robot).summary(), err=True)


@app.command("retarget-batch")
def retarget_batch(
    paths: list[Path] = typer.Argument(..., help="Videos, or folders of them."),
    out_dir: Path = typer.Option(..., "--out", help="Folder for the results: <video name>.g1.npz each."),
    jobs: int = typer.Option(
        0, "--jobs", min=0, help="Clips retargeted at once, each in its own process. 0: half the CPU cores."
    ),
    track: int = typer.Option(0, help="Which tracked person in every clip: 0 is whoever is on screen longest."),
    root: str = typer.Option("fixed", help="Root travel: fixed (none) or planted (estimated from the stance foot)."),
    max_speed: float = typer.Option(
        3.0, "--max-speed", min=0.0,
        help="Speed limit for every joint, rad/s; where the dancer is faster the clip is slowed. 0: motors only.",
    ),
    stretch: str = typer.Option(
        "local", help="Slow only the moments too fast for the limit (local) or the whole clip evenly (even)."
    ),
    hands: str = typer.Option("inspire", help="The G1's hands, kept clear of its body: inspire or rubber."),
    max_lift: float = typer.Option(
        15.0, "--max-lift", min=0.0, max=100.0,
        help="How far one foot may lift above the other, cm: 15 for a real G1's balance; kicks may need 25; "
        "0 keeps both soles on the floor (steps become slides).",
    ),
    hand_gap: float = typer.Option(
        3.0, "--hand-gap", min=0.0, max=9.0,
        help="The gap kept between the two hands, cm, surface to surface: a margin for the robot's tracking "
        "error, not contact. 0: none.",
    ),
    budget: float = typer.Option(0.5, min=0.05, max=1.0, help="Share of each motor's rated speed a motion may use."),
    stand: bool = typer.Option(
        True, "--stand/--no-stand", help="Start from mjlab's standing pose and return to it (frames marked)."
    ),
    det_interval: int = typer.Option(
        1, "--det-interval", min=1, help="Run the person detector every N frames; crop the rest from the last pose."
    ),
    use_cache: bool = typer.Option(True, "--cache/--no-cache", help="Reuse earlier 3D analyses of the same files."),
) -> None:
    """Retarget many videos onto the G1: analysed in turn on the GPU, retargeted side by side.

    Writes what ``retarget --npz`` writes, one file per video, with the
    automatic slow-down; a clip that fails is reported and the rest go on.
    """
    if root not in ("fixed", "planted"):
        raise _fail("--root must be fixed or planted.")
    if stretch not in ("local", "even"):
        raise _fail("--stretch must be local or even.")
    if hands not in ("inspire", "rubber"):
        raise _fail("--hands must be inspire or rubber.")

    import os

    from alchemypose.media.video import is_video_path

    clips: list[Path] = []
    for path in paths:
        if path.is_dir():
            clips.extend(sorted(p for p in path.iterdir() if p.is_file() and is_video_path(p)))
        elif path.exists():
            clips.append(path)
        else:
            raise _fail(f"{path} not found.")
    if not clips:
        raise _fail("no videos to retarget.")
    stems = [clip.stem for clip in clips]
    clashes = sorted({stem for stem in stems if stems.count(stem) > 1})
    if clashes:
        raise _fail(f"two videos would write the same result: {', '.join(clashes)}. Rename one or run them apart.")
    out_dir.mkdir(parents=True, exist_ok=True)

    from alchemypose.core.schema import PoseResult
    from alchemypose.inference.rtmw import RTMWEngine
    from alchemypose.inference.video import FrameEngine, cached_analysis
    from alchemypose.media.video import open_video
    from alchemypose.robot import assets, batch

    engines: list[FrameEngine] = []

    def engine() -> FrameEngine:
        if not engines:                     # loaded once, on the first clip not already analysed
            engines.append(RTMWEngine(preset="3d"))
        return engines[0]

    def analyse(clip: Path) -> tuple[PoseResult, float]:
        reader = open_video(clip)
        try:
            result, _cached = cached_analysis(
                clip, engine, reader, preset="3d", det_interval=det_interval, use_cache=use_cache
            )
            return result, reader.info.fps
        finally:
            reader.close()

    def done(clip: Path, summary: str | None, error: str | None) -> None:
        if error is None:
            typer.echo(f"{clip.name} -> {out_dir / (clip.stem + '.g1.npz')} · {summary}")
        else:
            typer.echo(f"{clip.name}: failed: {error}", err=True)

    try:
        _fetch_weights("3d")
        urdf = assets.ensure_g1() / assets.URDF
    except AlchemyPoseError as exc:
        raise _fail(str(exc)) from exc
    options = batch.Options(
        track=track, root=root, hands=hands, max_lift=max_lift / 100.0, hand_gap=hand_gap / 100.0,  # type: ignore[arg-type]
        max_speed=max_speed, stretch=stretch,  # type: ignore[arg-type]
        budget=budget, stand=stand,
    )
    workers = jobs or batch.default_jobs(len(clips), os.cpu_count())
    pairs = [(clip, out_dir / f"{clip.stem}.g1.npz") for clip in clips]
    failures = batch.run(pairs, analyse, urdf, options, workers, done)
    typer.echo(f"{len(clips) - failures} of {len(clips)} clips retargeted ({workers} at a time)", err=True)
    if failures:
        raise typer.Exit(code=1)


@app.command("fit-body")
def fit_body(
    paths: list[Path] = typer.Argument(..., help="Videos, or folders of videos, to fit an SMPL-X body to."),
    out: Path | None = typer.Option(
        None, "--out", help="Where to write the body (one video only). Default: <video name>.smplx.npz beside "
        "each video, where the window and 'retarget' find it.",
    ),
    gvhmr: Path | None = typer.Option(
        None, "--gvhmr", help="Your GVHMR folder. Default: ALCHEMYPOSE_GVHMR, the one the window remembers, "
        "~/tools/GVHMR or ~/GVHMR.",
    ),
    moving_camera: bool = typer.Option(
        False, "--moving-camera", help="The camera turns during the clip: estimate its turn (slower). "
        "Default: a still camera, as dance videos mostly are.",
    ),
    force: bool = typer.Option(False, "--force", help="Replace a body already beside a video."),
    cpu: bool = typer.Option(
        False, "--cpu", help="Run all of GVHMR on the CPU, the GPU untouched (several times slower). Default: "
        "the CPU only when the GPU has less than 1.2 GB free.",
    ),
) -> None:
    """Fit an SMPL-X body to videos with your own GVHMR install (research use only; not shipped here).

    Each body is written beside its video, so 'alchemypose retarget' of the
    .smplx.npz and the window's Body menu use it. On a CUDA GPU with 3.8 GB
    free it runs there whole; with less, the image models run on the CPU;
    below 1.2 GB all of it runs on the CPU, the GPU hidden from it (about 9 s a
    frame), as --cpu asks for on any machine. A video that already has a body is
    skipped (--force to redo it); one that fails is reported and the rest
    carry on.
    """
    from alchemypose.inference import gvhmr as gv
    from alchemypose.media.video import is_video_path

    videos: list[Path] = []
    for path in paths:
        if path.is_dir():
            videos.extend(sorted(p for p in path.iterdir() if p.is_file() and is_video_path(p)))
        elif path.is_file():
            videos.append(path)
        else:
            raise _fail(f"{path} not found.")
    if not videos:
        raise _fail("no videos to fit.")
    if out is not None and len(videos) > 1:
        raise _fail("--out names one file: give one video, or leave it out to write each body beside its video.")
    install = gv.find_install(gvhmr)
    if install is None:
        where = gvhmr if gvhmr is not None else "~/tools/GVHMR"
        raise _fail(
            f"no GVHMR install at {where}: clone https://github.com/zju3dv/GVHMR there and follow its install "
            "guide (README: 'Fit a body with GVHMR'), or point --gvhmr at yours."
        )
    import time

    from alchemypose.core.body_model import BodyMotion

    failed = skipped = 0
    for number, video in enumerate(videos, 1):
        target = out if out is not None else gv.beside(video)
        head = f"[{number}/{len(videos)}] {video.name}" if len(videos) > 1 else video.name
        if target.exists() and not force:
            if len(videos) == 1:
                raise _fail(f"{target} already exists: --force to replace it.")
            typer.echo(f"{head}: has a body already ({target.name}), skipped; --force to redo it", err=True)
            skipped += 1
            continue
        started = time.perf_counter()

        def stage(s: object, started: float = started) -> None:
            assert isinstance(s, gv.Stage)
            typer.echo(f"  {s.index}/{s.count} {s.name} ({time.perf_counter() - started:.0f} s)", err=True)

        typer.echo(f"{head}: fitting with GVHMR at {install.folder}", err=True)
        try:
            written = gv.fit(video, target, install, moving_camera=moving_camera, on_stage=stage,
                             cpu=True if cpu else None, on_note=lambda m: typer.echo(f"  {m}", err=True))
        except gv.GvhmrError as exc:
            if len(videos) == 1:
                raise _fail(str(exc)) from exc
            typer.echo(f"{head}: failed: {exc}", err=True)
            failed += 1
            continue
        motion = BodyMotion.load(written)
        typer.echo(
            f"Wrote {written}: {motion.frames} frames at {motion.fps:g} fps, in {time.perf_counter() - started:.0f} s"
        )
    if len(videos) > 1:
        typer.echo(f"{len(videos) - failed - skipped} fitted, {skipped} skipped, {failed} failed", err=True)
    if failed:
        raise typer.Exit(code=1)


def _checked_gltf_preset(gltf_out: Path | None, preset: str) -> None:
    """Refuse ``--gltf`` up front on a preset with no depth head, before minutes of inference."""
    if gltf_out is not None and weights.REGISTRY[weights.PRESETS[preset][1]].z_range is None:
        raise _fail(f"--gltf needs 3D keypoints; preset {preset!r} has none. Use --preset 3d.")


def _write_gltf(result: object, gltf_out: Path | None) -> None:
    if gltf_out is None:
        return
    from alchemypose.core.gltf import NoMotion, skeleton_glb
    from alchemypose.core.schema import PoseResult

    assert isinstance(result, PoseResult)
    try:
        gltf_out.write_bytes(skeleton_glb(result, track_id=0))
    except NoMotion as exc:
        raise _fail(str(exc)) from exc
    typer.echo(f"Wrote {gltf_out}")


@models_app.command("list")
def models_list() -> None:
    """Show the presets, their models, and whether they are cached."""
    typer.echo(f"Cache: {weights.cache_dir()}")
    for preset, keys in weights.PRESETS.items():
        typer.echo(f"\n{preset}:")
        for key in keys:
            spec = weights.REGISTRY[key]
            state = "cached" if (weights.cache_dir() / spec.filename).exists() else "not downloaded"
            typer.echo(f"  {key:<22} {state}")


@models_app.command("fetch")
def models_fetch(preset: str = typer.Option("performance", help=_PRESET_HELP)) -> None:
    """Download a preset's models now, rather than on first use."""
    preset = _checked_preset(preset)
    with _download_feedback() as feedback:
        for key in weights.PRESETS[preset]:
            # Named on stdout whether or not it turns out to need fetching —
            # this is the command whose whole subject is the cache, so "nothing
            # to do for this one" is an answer, not noise. The size and the bar
            # come from the feedback on stderr, and only if bytes move.
            typer.echo(f"Fetching {key} ...")
            weights.ensure(key, progress=feedback.for_model(key))
            feedback.close()
    typer.echo("Done.")


@models_app.command("clear")
def models_clear() -> None:
    """Delete every cached model file."""
    removed = 0
    for file in weights.cache_dir().glob("*.onnx"):
        file.unlink()
        removed += 1
    typer.echo(f"Removed {removed} file(s).")


@app.command()
def version() -> None:
    """Print the version."""
    typer.echo(__version__)
