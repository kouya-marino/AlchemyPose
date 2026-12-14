# Versions

A curated overview of where AlchemyPose has been and where it is going.
`CHANGELOG.md` is the detailed log; this file is the map.

From v2 onward, every version is a branch → pull request → review → merge → tag,
and each one leaves the project working and independently publishable. v1 is the
exception: it was built directly on `main`, by agreement, because the repository was
one commit old and had no collaborators, so a feature branch would have merged into
an empty `main`.

**Every version that changes what a user can do updates `README.md` in the same
pull request.** The README is the PyPI project page, so deferring it means
publishing a description that is wrong. AlchemyFace shipped three releases with a
README describing a package it had stopped being, because the update was
scheduled for 1.0.0. That mistake is not worth repeating.

---

## Shipped

### v5.1.4 — only what was seen · 5.1.4 · 2026-12-15

GVHMR's fits record the frames it actually saw the dancer in, and the rest — an outro, a
dancer gone — is left out of the retarget; `retarget --start/--end` cut a clip to its
dance. BOOMPALA's twelve crossings were all its outro.

### v5.1.3 — a body with the GPU busy · 5.1.3 · 2026-12-14

`fit-body` runs GVHMR wholly on the CPU when another program has the GPU (or with
`--cpu`), instead of refusing, and the window fits every video in a folder.

### v5.1.2 — the dancer, not the wall · 5.1.2 · 2026-12-14

A painting on the wall is no longer a person to follow, a clip opened again shows its G1
at once from a retarget kept on disk, the skeleton drawn with a fitted body is the body's
own, face included, and the README opens on a dance.

### v5.1.1 — one more way round · 5.1.1 · 2026-12-11

Hands stuck on either side of each other get a last resort — longer steps, checked all
along — so the men's GVHMR body retargets with no crossing left.

### v5.1.0 — a body for any video · 5.1.0 · 2026-12-11

`fit-body` and a Body-menu item run the user's own GVHMR on any clip and save the
fitted SMPL-X body beside it, so every dance gets the steadier, fitted body the two
Awa Odori clips had from PromptHMR — on a GPU of its own, or beside another program
holding most of it, with the image models on the CPU.

### v5.0.1 — feet that can stay on the floor · 5.0.1 · 2026-12-11

The lift limit goes down to 0: both soles stay on the floor, a leg stepping round the
other allowed half a centimetre where it must; and two hand-gap fixes it brought out —
a stuck stretch tries narrower windows, and a slowed move to standing is checked again.

### v5.0.0 — hands apart, and loops · 5.0.0 · 2026-12-10

The hands are kept 3 cm apart (a setting) in everything exported — a margin for a real
robot's fingers, not a contact line — changing only the frames where they come close,
and saying so loudly where they cannot be; and a dance can be performed any number of
times, or for a set time, through its best-matching window, standing once at each end.

### v4.8.0 — feet as a dance needs them · 4.8.0 · 2026-12-10

A sole on the floor is held within 5° of level and a raised foot follows the dancer;
how high a foot may lift is a setting (15 cm by default, more for a dance with kicks);
a foot held up at the top of a kick is no longer taken as planted; and a body found
beside its clip is the one the G1 follows.

### v4.7.0 — the fitted body in the window · 4.7.0 · 2026-12-10

A fitted SMPL-X body can be loaded beside its clip and is drawn in the 3D panel over
the video's own skeleton, so the two reconstructions can be compared frame by frame;
the G1 can follow either. And a G1 made from SMPL-X now faces forward.

### v4.6.0 — from a fitted body · 4.6.0 · 2026-12-10

The G1 can be retargeted from SMPL-X — a body fitted to the video over time by a model
such as PromptHMR — instead of from the video's frame-by-frame 3D: steadier depth, a
deeper crouch where the dancer crouches, hands that meet where theirs do. The SMPL-X
model stays the user's own download. Showing that body in the window comes next.

### v4.5.0 — legs that stay apart and bend forward · 4.5.0 · 2026-12-10

The G1's legs are kept out of each other, and a hip turns its leg no further than a
person's, so a foot misread toes backwards no longer winds the leg round and locks the
knee straight. Measured on Awa Odori clips, where both had gone wrong.

### v4.4.1 — three times faster, to the bit · 4.4.1 · 2026-12-10

The same files, made faster: the retarget solver does its arithmetic in fewer and
cheaper calls (3× on the reference clip, every output array identical), the analysis
runs the next frame's detector alongside this frame's pose model, and
`retarget-batch` retargets many clips in parallel processes.

### v4.4.0 — straight to BeyondMimic · 4.4.0 · 2026-12-10

The retargeted G1 motion can now be written as BeyondMimic's training file — every
body's pose and velocity for the robot the policy is trained on — with numpy, instead
of through Isaac Sim, and matches what BeyondMimic's own converter writes.

### v4.3.1 — feet judged at the dancer's size in the moment · 4.3.1 · 2026-12-08

Whether a foot is planted is now judged against how big the dancer is on screen at
that moment, not across the whole clip, so walking towards or away from the camera
no longer makes feet look slower or faster than they are.

### v4.3.0 — at the robot's pace, clear of itself, on steady feet · 4.3.0 · 2026-12-08

A speed limit for every joint (3.0 rad/s by default) decides how long a clip
takes: the motion is stretched wherever the dancer is faster, and the video slows
with it. The poses between frames are kept clear too. The arms, with Inspire hands,
are kept out of the whole body and of each other, and the soles stay within 10° of
level with neither foot more than 15 cm up.

### v4.2.0 — standing at both ends, and the target beside the dancer · 4.2.0 · 2026-12-08

The G1 now stands up into a clip and returns to standing after it — mjlab's
standing pose, minimum-jerk moves inside the speed budget — in the window and in
the training reference, where the added frames are marked. And the robot panel
draws two skeletons over the robot: the dancer as seen, and the targets the
solver aimed at, so a limb that could not follow is visible as a gap.

### v4.1.2 — the arms stay out of the body · 4.1.2 · 2026-11-30

The G1's arm went through its own chest when the dancer swung an arm across
theirs: on its shorter arms and deeper chest the dancer's directions point into
it, and the arm targets, which turn with the waist, gave the waist a phantom pull
that swung the torso away from the dancer's. The forearms and hands are now kept
out of the torso, hips and thighs, the torso follows the dancer's turn, and an arm
joint is held to about half its motor's speed (43% peak on the clip, from 45%).

### v4.1.1 — a mirrored turn, and flat feet · 4.1.1 · 2026-11-30

Two bugs seen on the reference clip. RTMW3D sometimes reads a side-on turn in
mirror, which put an arm reaching across the chest behind the back, for the 3D
skeleton and the G1 alike; the feet, whose direction across the image needs no
depth, now settle it, carried across the frames where the model flickers. And the
G1's planted soles slanted a median 22°; a planted foot is now held level, by the
whole leg when the ankle runs out of roll (0.1°).

### v4.1 — reference motion to train from · 4.1.0 · 2026-11-27

`alchemypose retarget` writes a clip as G1 reference motion — a named `.npz` and
Unitree's CSV — with the root estimated and labelled as such, slowed to the motors'
budget, and checked kinematically through Unitree's own MuJoCo model. The file
formats were read off Unitree's published data and confirmed by playing that data
through their MJCF, not written from memory.

It also corrects 4.0.0's retarget, found by a test the round trip could not run: a
neutral human. The robot's outward-slanting rest limbs made it knock-kneed, which is
what had pinned its ankles — not the dancer's stance, as 4.0.0's README said.

### v4 — the Unitree G1 · 4.0.0 · 2026-11-27

**Status: shipped in 4.0.0.** The same motion on Unitree's 29-joint G1, beside the
clip and its 3D skeleton. The model is fetched at runtime from a pinned commit
and verified per file; forward kinematics agree with MuJoCo. Retargeting matches
bone directions on the robot's own proportions, inside its limits, and checks
the result against its motors' speed.

What getting it right took, recorded because each was found the hard way on the
reference clip: a regularisation weight that was a bias rather than a smoother
(15.6 cm off a pose the robot can make); an elbow that travels past straight,
where the solver found a hyperextended mimic and snapped out of it at 36 rad/s;
a wrist point that was not rigid on the forearm; foot points from two
independent directions that a rigid foot cannot meet at once; targets blinking
at a hard confidence cut-off; and a three-frame tracking glitch only a trajectory
filter removes. Each spike frame was attributed before anything was changed.

`core/h36m.py` still has no caller: the retargeting reads COCO-WholeBody directly,
which carries the toes, heels and hand landmarks H36M-17 lacks.

### v3 — 3D · 3.0.0 · 2026-11-27

**Status: shipped in 3.0.0.** RTMW3D runs as the `3d` preset, `keypoints_3d` is
filled with a metric, root-relative skeleton, an orbitable panel shows it beside
the picture, and glTF exports it. What the plan below got right: the topology
really is identical, and the layer tree, presets and selection carried over
untouched. What it did not say: MMPose publishes RTMW3D only as a PyTorch
checkpoint, so the weights are a pinned third-party ONNX export of it; the depth
decoding had to be checked against real frames, because rtmlib's differs; and
the depth alone is not a 3D skeleton — the pixel offsets need a metric scale,
which `core.lifting` recovers from the torso. `core/h36m.py` still has no caller;
the G1 retargeting in v4 is where it gets one.


**What it is.** RTMW3D in place of RTMW, `keypoints_3d` and `space_3d` populated,
and an orbitable skeleton beside the image — the same pose, seen from somewhere
the camera was not.

**Why it exists.** It is the point of choosing this model family.

**Why it is cheap.** RTMW3D emits the **same 133-keypoint topology** with a third
coordinate. Not a similar skeleton, not a remapping: the same indices, in the same
order, with a z. So the layer panel, the render groups, the presets, `group_of`,
the side-colour convention, the selection and solo logic and the confidence
threshold all carry over unchanged, and the new work is the viewport rather than
the model of what is being drawn. `keypoints_3d` and `space_3d` are already on
`PersonPose`, and `Space` already names `CAMERA_M` and `ROOT_REL`. `core/h36m.py`
ships in v1 with nothing calling it: it maps COCO-WholeBody to H36M-17, synthesising
pelvis, thorax, spine and head, and every 2D→3D lifting model plugs in at exactly
that seam. It is 93 lines, most of them the reasoning written down beside
the constants, and putting it in v1 forced the coordinate conventions to be settled
while they were free to change: 2D is source-image pixels with the origin top-left
and y down; 3D will be camera-space, right-handed, metres, OpenCV convention,
converted to y-up only at glTF export.

`pyqtgraph` and `PyOpenGL` are already declared as the optional `threed` extra.
Qt3D is deprecated and QtQuick3D and QtGraphs are commercial-or-GPLv3, so neither
can ever be imported here without relicensing the distributed application.

---

### v2 — video · 2.0.0 · 2026-11-27

**Status: shipped in 2.0.0.** Video opens, analyses in
the background with a disk cache, plays in real time and scrubs by frame index;
people are tracked and smoothed at draw time; the webcam runs live; and
`alchemypose video` does the same headless. One design decision went the other way
from the plan below: scrubbing does *not* run on the latest-request-wins worker.
The worker drops frames by design, and playback beside a 3D skeleton and a robot
needs every one, so a clip gets an offline pass that analyses each frame once and
playback reads from that. The worker keeps its policy for stills and the webcam,
where dropping a stale frame is the right call. Measured on Linux with an RTX 4070
laptop GPU: the 300-frame reference clip analyses in 22 s on `performance`.

**What it is.** Open a video instead of a photograph: a scrubber under the canvas,
the overlay redrawn per frame, `track_id` populated so a person keeps their
identity across frames, and temporal smoothing so the skeleton stops shivering.
Webcam arrives with the same work.

**Why it exists.** A still image proves the model; a video is what makes a pose
tool useful and what makes it look like anything in a screen recording. It is also
where the interface question v1 is built around — *what do you show, out of 133
points per person* — stops being a nicety, because a face-full of dots flickering
frame to frame is unreadable in a way a still never is.

**Why it is cheap.** The result schema was written for it and has been carrying the
empty seats since its first commit. `PersonPose.track_id` is already there,
serialised as `null` on every person in every export v1 has ever written — so
filling it in changes no schema, no reader and no file format. `PoseFrame` already
carries `frame_index` and `timestamp_s`, which are 0 and `None` for a still, and
`PoseResult.frames` is already a tuple that happens to have one element rather than
a single frame. The worker is already latest-request-wins, which *is* scrub
semantics: a new frame supersedes any queued frame that has not started. The layer
tree, the presets, the confidence slider and the export functions all take a
`PoseResult` and neither know nor care how many frames are in it. Reading frames is
the one genuinely new dependency — PyAV, for frame-accurate seeking, which is part
of why the project targets Python 3.12 rather than 3.10.

The per-model peak scale matters more here than it did in v1. Per-image score
normalisation was rejected partly because it would make a keypoint's confidence
depend on who else is in the frame, and flicker frame to frame in exactly this
version.

### v1.1 — the v1 leftovers · 1.1.0 · 2026-11-27

No new capability: the open items `todo.md` carried out of 1.0.0, closed. Tests
that can fail now guard the detector's person filter, its defensive NMS and the
confidence-cue calibration (each seen red against its own revert); the README's
facts are tested; the photograph dims on selection and new results draw in; a
peakless keypoint lands on the image origin; the peak scale moved onto
`ModelSpec`. The window was opened on Linux for the first time, and the README
gained its screenshot.

### v1 — single image · 1.0.0 · 2026-09-03

A photograph goes in; every person in it comes back with 133 keypoints, drawn as
an interactive skeleton whose parts can be shown, hidden, isolated and inspected.

**What it contains**

- **`core/`** — `PersonPose` / `PoseFrame` / `PoseResult`, the COCO-WholeBody 133
  topology (133 named keypoints, 127 edges, 14 render groups), nine presets, JSON
  and CSV serialisation, and the COCO→H36M-17 mapping. No Qt, no onnxruntime.
- **`inference/`** — YOLOX detection on the CPU execution provider, RTMW pose on
  CoreML, vendored SimCC decoding, and a weight cache with SHA-256 verification.
  No PyTorch anywhere in the stack. The provider split is forced, not chosen —
  though not for the obvious reason: ONNX Runtime's CoreML provider *loads* the
  YOLOX graph quite happily and only fails on the first `run()`, with a rank
  mismatch inside the partition holding the graph's baked-in NMS. Sessions are
  therefore proved with a throwaway run on zeros, not merely constructed.
- **A worker thread with no Qt in it**, adapted to signals by a single bridge, on
  latest-request-wins — the policy that matters for v2 scrubbing.
- **The window** — dark canvas with zoom and pan, gradient bones under
  constant-size joints, a tri-state layer tree that is the single source of truth
  for visibility, preset chips, person chips, a confidence slider, a hover
  inspector and a person's-left/right legend. Click to emphasise, double-click or
  `Shift+H` to solo, `Esc` / `Alt+H` to restore.
- **A CLI that never touches Qt** — `alchemypose image`, `models list|fetch|clear`
  — under a bare `alchemypose` that opens the window when it is given nothing to do.
- **Face level of detail** — the 68 face points resolve from contours, to
  contours coloured per region, to the individual points, on thresholds of 80 px
  and 200 px of face measured *on screen* rather than in the photograph. The
  canvas announces every change of scale and the overlay rebuilds only when one
  of the two thresholds is crossed. The **Face** chip magnifies the face on the
  same canvas, which is what a face mode would have been for.
- **Export** — keypoints as JSON or CSV, the overlay as a PNG rendered from the
  scene at the source photograph's own resolution, so it is the same file
  whatever the zoom and the window size happen to be.
- **A wheel** — the package and `py.typed`, no weights and no fixtures.

**Verified: what was actually run, and what came back.** Everything in this list
was measured on the release tree rather than carried over from a draft. The
machine is one Apple M5 laptop — macOS 26.6.2, Python 3.12.7, onnxruntime 1.29.0,
PySide6 6.11.2, numpy 2.5.2 — and the runner is `ubuntu-latest`, which has no
weights and no display.

- **492 tests pass here**, with cached weights and CoreML in play: 303 unit, 179
  GUI, 10 integration. On a machine with no weights the same command reports
  **480 passed, 12 skipped** — those 12 are the `models`-marked tests, 2 in
  `tests/unit` and 10 in `tests/integration`, which check for the files and skip
  rather than downloading them. `ruff check src tests main.py` passes; `mypy`
  reports no issues across 38 source files, and `mypy main.py` no issues in 1.
  Treat the total as a reading rather than a constant — it moves whenever a test
  is added.

  The GUI tests do not need `QT_QPA_PLATFORM` on the command line, which older
  wording here implied. `tests/gui/conftest.py` sets it itself, at import, before a
  widget can exist, so a bare `pytest` runs them headless too; passing it explicitly
  is belt and braces and is what the CI step does.

- **CI has run six times and passed six times**, every one a push to `main`. The
  workflow went in with `e9aebc2` and GitHub registered and ran it on that push.

  | Run | Commit | Started (UTC) | Result | Duration |
  |---|---|---|---|---|
  | 33684801971 | `e9aebc2` | 2026-09-02 21:22 | success | 55s |
  | 33685597889 | `88a659e` | 2026-09-02 21:31 | success | 1m 02s |
  | 33700786465 | `51aba8a` | 2026-09-03 00:44 | success | 58s |
  | 33735124492 | `03a701f` | 2026-09-03 08:45 | success | 1m 01s |
  | 33738463693 | `4ba3cdb` | 2026-09-03 09:22 | success | 59s |
  | 33751784998 | `f3d42ab` | 2026-09-03 11:49 | success | 1m 03s |

  Read out of the most recent log rather than off the tick: `ruff check` clean;
  `mypy` "Success: no issues found in 38 source files" and then the same for
  `main.py`; `pytest tests/unit` 289 passed and 2 skipped; `pytest tests/gui` 179
  passed; the weights-only step 10 skipped. The probe step ahead of the GUI tests
  printed `Qt 6.11.2 on platform offscreen`. That is the line that settles the one
  part of the workflow which was reasoning rather than observation: the list of
  Linux system libraries the PySide6 wheel links against was read out of the
  wheel's ELF headers, and a runner has now loaded the offscreen plugin with
  exactly that list installed and nothing more. `ci.yml` was last edited in
  `4ba3cdb`, and the last two runs are on that revision or later, so the workflow
  as it stands is the workflow that has been through a runner.

- **The CLI produces real output.** `alchemypose image
  tests/integration/fixtures/two_people.jpg --preset performance` finds 3 people in
  a 982×670 photograph and writes a 400-line CSV — one header plus 399 rows,
  3 × 133 — and a JSON document carrying `track_id: null` and `keypoints_3d: null`
  on every person, which is the v2/v3 seam sitting there doing nothing on purpose.
  The same image on `--preset lite` finds 2.

- **Confidence is a real 0–1 quantity.** On `performance` the fixture's 399 scores
  run min 0.094, median 0.490, max 0.858, and the drawn keypoint count falls
  399 · 335 · 247 · 153 · 28 · 0 as the threshold moves 0.0 · 0.2 · 0.4 · 0.6 ·
  0.8 · 0.9. Before the peak-scale fix the same scores ran up to 8.576 and the
  slider hid two of them across its whole range.

- **Timings, measured warm on that fixture** — median of 15 runs each, after three
  warm-up passes, in one process.

  | Preset | People found | Detection | Pose, per person | End to end |
  |---|---|---|---|---|
  | `lite` | 2 | 7.6 ms | 4.5 ms | 16.9 ms |
  | `balanced` | 3 | 15.3 ms | 14.2 ms | 57.9 ms |
  | `performance` | 3 | 42.1 ms | 24.5 ms | 113.9 ms |

  Those are warm numbers on purpose. In a fresh process, opening the models costs
  1.1 s on `lite` and 2.9 s on `performance` before the first inference — session
  creation, the CoreML compile, and the throwaway run that proves the provider can
  execute the graph — and the first inference itself is then about 25% slower than
  the ones after it (20.8 ms against 16.3 ms on `lite`, 132.2 ms against 107.9 ms
  on `performance`).

- **The library half is genuinely headless.** `import alchemypose` loads zero
  `PySide6` modules, asserted by a subprocess test; running the full engine in a
  subprocess also loads zero, checked again for this release.

- **The founding use case draws correctly.** "Right hand and left leg" renders 22
  bones with the thigh attached; every render group renders connected, with zero
  isolated dots.

- **Six model files, 464 MB, downloaded and hash-verified for real** — 63 MB for
  `lite`, 148 MB for `balanced`, 253 MB for `performance`, which is what the three
  presets cost on disk and what they add up to.

- **The artefact is what it claims to be.** Built from the release tree, the wheel
  is 79 KB over 45 entries — the 38 source files, `py.typed` and the dist-info —
  with no `.onnx`, `.jpg` or `.png` anywhere in it, and the sdist is 74 KB with no
  tests and no fixtures. `twine check` passes on both.

**What v1 does not have.** The half of the project that needs real weights has
only ever been exercised on the machine above: CI downloads nothing, so every
`models`-marked test skips on a runner, and CoreML, the timings and the score
distributions are single-machine facts. The window has never been opened on
Windows or on Linux — the GUI suite runs headless on a runner, which proves the
widgets construct and behave, not that the thing looks right on a desktop. Three
fixes have no test that can detect them being undone: the opacity recalibration,
the detector's person-class filter and its defensive `nms()` call, all recorded in
`todo.md`. The README has no screenshot, which is a strange omission on a page
about a visual tool. Nothing is video and nothing is 3D.

---

## Planned

Nothing is planned beyond 4.1. The open questions in `todo.md` are the candidates.

## Decisions that shaped v1

| | Alternative | Chosen, and why |
|---|---|---|
| Pose model | Ultralytics YOLO-pose | **RTMW**, Apache-2.0. Ultralytics is AGPL-3.0, which extends to weights, and offers 17 body points — no face, no hands |
| Bindings | PyQt6 | **PySide6_Essentials**, LGPL and dynamically loaded. Its macOS wheel is 106 MB against 423 MB for Essentials plus Addons |
| SimCC decoding | depend on `rtmlib` | **vendored**, 116 lines. `rtmlib` pulls in both `opencv-python` and `opencv-contrib-python`, whose bundled Qt plugins conflict with PySide6 |
| Render groups | a partition of the 133 indices | **a cover** — limbs own their anchor joint, or a selected leg draws as a shin |
| Keypoint scores | the raw SimCC peak, as the references ship it | **divided by a measured per-model peak scale**, so a 0–1 threshold means something |
| Execution providers | CoreML for everything | **CPU for the detector, CoreML for the pose model** — forced; CoreML loads the YOLOX graph and then fails the first `run()` on it |
| Weights | vendored in the wheel | **fetched at runtime, SHA-256 verified**, following AlchemyFace |
| Bare `alchemypose` | print the help | **open the window** — it is what someone types first, and every subcommand still reaches its own command |
| Editing keypoints | in scope | **out** — the moment a joint can be dragged this becomes a second AlchemyAnnotate |
