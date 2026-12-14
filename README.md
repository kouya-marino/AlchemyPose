# AlchemyPose

[![PyPI](https://img.shields.io/badge/PyPI-v5.1.4-blue.svg)](https://pypi.org/project/alchemypose/)
[![Python 3.12 | 3.13 | 3.14](https://img.shields.io/badge/python-3.12%20%7C%203.13%20%7C%203.14-blue.svg)](https://www.python.org/)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](https://opensource.org/licenses/MIT)

Whole-body human pose over an image — **a typed Python library and a PySide6 desktop
application**, built on [RTMW](https://github.com/open-mmlab/mmpose/tree/main/projects/rtmpose)
and [YOLOX](https://github.com/open-mmlab/mmpose/tree/main/projects/rtmpose) through
ONNX Runtime.

Drop in a photograph. Every person in it gets 133 keypoints — body, feet, face and
both hands — and you choose what to look at: the whole skeleton, one hand, the left
leg, the face on its own.

![The AlchemyPose window playing a street-dance clip: the dancer with her keypoints drawn on the video, her fitted SMPL-X body in 3D, and the Unitree G1 dancing the same moves](https://raw.githubusercontent.com/kouya-marino/AlchemyPose/main/assets/demo.gif)

> **5.1.4 — photographs, video, webcam, 3D and the Unitree G1.** `pip install alchemypose`, type
> `alchemypose`, and the window opens. Every person in the photograph you drop in
> comes back with 133 keypoints on a zoomable canvas, driven by a layer tree, preset
> chips and a confidence slider. The face resolves from contours to individual points
> as it grows on screen, and the Export menu writes the keypoints as JSON or CSV and
> the overlay as a PNG. Open a clip instead and every frame is analysed once in the
> background, each person tracked through it, while it already plays and scrubs; or
> switch on the webcam for live pose — see [Video and webcam](#video-and-webcam). The
> CLI produces the same results with no window at all. Pick the **3D** preset and
> every keypoint gains a depth, shown as an orbitable skeleton beside the picture and
> exportable as animated glTF — see [In 3D](#in-3d). Switch on **G1** and Unitree's
> 29-joint humanoid performs the same motion beside it — see
> [On a Unitree G1](#on-a-unitree-g1) — and `alchemypose retarget` writes that motion
> as reference data to train a G1 policy from — see
> [Training a G1 policy from a video](#training-a-g1-policy-from-a-video).

## A dance, start to finish

One 22-second street-dance clip, through everything the window does with it. (The clips
on this page are from [Mixkit](https://mixkit.co/free-stock-video/dance/), used under its
free licence; they are not part of this repository.)

**1 · Open the clip.** Every frame is analysed in the background while it already
plays, and each person is tracked through it. Each gets 133 keypoints — body, feet, both
hands and the face — and the chips and the layer tree on the right choose what is drawn.
The painted face on the wall is found as a figure too, but it never moves, so it is
left out: it gets no person chip and the G1 never follows it.

![Frame 308 of the clip: the dancer with both arms overhead, her body, hands and face keypoints drawn on the video, and the layer tree on the right](https://raw.githubusercontent.com/kouya-marino/AlchemyPose/main/assets/demo-2d.jpg)

**2 · Fit a body.** *Body → Fit a body to this clip with GVHMR…* fits an SMPL-X body to
the whole clip with your own [GVHMR](https://github.com/zju3dv/GVHMR) install, saves it
beside the video as `<clip name>.smplx.npz`, and draws it in the 3D panel with its own
skeleton on it, face and fingers included. A body fitted over time keeps its bones'
lengths and holds poses a single frame cannot, such as both hands overhead. See *Fit a body with GVHMR*
under [On a Unitree G1](#on-a-unitree-g1).

![The same frame with the 3D preset: the video on the left and, in the 3D panel, the fitted SMPL-X body with both arms overhead over the skeleton](https://raw.githubusercontent.com/kouya-marino/AlchemyPose/main/assets/demo-body.jpg)

**3 · Put it on a G1.** Switch on **G1** and Unitree's 29-joint humanoid dances it,
retargeted from the body, inside its joint limits and clear of itself, at a speed a real
G1 could keep. From the body, this clip's 21.9 s become 85.8 s at 3 rad/s, the robot's
points 2.5 cm from their targets (median), and no step passes a hand through the other;
from the video's own 3D they were 232.9 s and six such steps. The retarget is kept on
disk, so opening the clip again shows the G1 at once. See
[On a Unitree G1](#on-a-unitree-g1).

![The same frame with the G1 on: the video, the body in 3D, and the G1 raising its arms the same way](https://raw.githubusercontent.com/kouya-marino/AlchemyPose/main/assets/demo-g1.jpg)

**4 · Export it.** *Export → G1 motion for BeyondMimic (.npz)…* writes the reference
motion to train a policy from; *G1 motion (.npz)* and *G1 motion as Unitree CSV* are
beside it. Without the window, the same in two commands:

```console
$ alchemypose fit-body dance.mp4             # writes dance.smplx.npz beside it
$ alchemypose retarget dance.smplx.npz --npz dance.g1.npz \
      --beyondmimic dance.bm.npz --training-urdf your_g1.urdf
```

See [Training a G1 policy from a video](#training-a-g1-policy-from-a-video).

The same steps on another dancer, filmed in a garage. From his body, 13.6 s become 31.3 s
and the robot's points are 1.1 cm from their targets (median):

![A second clip: a man dancing hip hop in a parking garage, his fitted body in 3D, and the G1 following him](https://raw.githubusercontent.com/kouya-marino/AlchemyPose/main/assets/demo-garage.jpg)

---

## Why

Most pose demos give you 17 body keypoints and a stick figure. AlchemyPose is built
around the thing that is actually hard once you have 133 of them: **deciding what to
show.** Face landmarks alone outnumber every other part combined, so the interface
is as much of the problem as the model.

It also stays light. No PyTorch, no MediaPipe, no `ultralytics` — the whole inference
path is ONNX Runtime, OpenCV and numpy, and the model files are fetched once at
runtime rather than shipped in the wheel.

---

## Install

```bash
pip install alchemypose
alchemypose
```

The second line opens the window: `alchemypose` on its own is the application.
`alchemypose --version` prints `5.1.4`, and the subcommands further down do the same
work with no window at all.

Long jobs — a clip's analysis, the G1's retarget, loading the G1 or a fitted body — show
a progress bar at the right of the status bar, with frames done and roughly how long is
left. `alchemypose --verbose` (or `-v`) also logs each step and how long it took to the
terminal it was started from:

```console
$ alchemypose -v
13:04:50  Analysing the clip (3D) ...
13:04:53  Analysing the clip (3D): 128/1272 frames (10%), 2.8 s
...
13:05:20  Analysing the clip (3D): done in 30.1 s · 1272 frames
13:05:21  Loading the body from smplx_track_2.npz: done in 0.6 s · 1257 frames, fit 19.8 cm RMS
```

From source instead, if you have access to the repository:

```bash
git clone https://github.com/kouya-marino/AlchemyPose.git
cd AlchemyPose
python3 -m venv .venv && source .venv/bin/activate   # 3.12, 3.13 or 3.14
pip install -e ".[dev]"
```

**Python 3.12 or newer.** `requires-python` is `>=3.12` — a floor with no ceiling.
The floor is there because the *development* toolchain needs it: numpy ships type
stubs written in 3.12 syntax, which mypy cannot parse under 3.11. That is a reason
for a floor and not for a ceiling, so there is no upper bound; every dependency here
already supports 3.13 and 3.14. The suite has been run in full on 3.12 and on 3.14,
and CI runs it on 3.12, 3.13 and 3.14 on every push.

**Install weight, stated honestly.** The package itself is tiny — a 79 KB wheel of
pure Python — but two things behind it are not. `PySide6_Essentials` is a 106 MB
download on macOS, whose wheel is a universal binary, and 55 to 76 MB on Linux and
Windows; installed, it takes 328 MB on disk here. And the default model preset
fetches 253 MB of ONNX weights the first time you run inference — 235 MB over the
wire, since upstream ships them zipped. Both are one-time. The `lite` preset is
63 MB if you would rather trade accuracy for footprint.

On a bare Linux box the PySide6 wheel also needs a handful of system libraries it
links against but does not carry: `libegl1`, `libgl1`, `libx11-6`, `libxkbcommon0`,
`libfontconfig1`, `libdbus-1-3` and glib. The CI workflow installs exactly that set
and nothing more, and a runner has since loaded Qt's offscreen plugin with it.

---

## The keypoint schema

COCO-WholeBody 133, in contiguous index ranges that map directly onto the interface:

| Part | Indices | Count |
|---|---|---|
| Body | 0–16 | 17 |
| Feet | 17–22 | 6 |
| Face | 23–90 | 68 (dlib-68 order) |
| Left hand | 91–111 | 21 |
| Right hand | 112–132 | 21 |

Those ranges are grouped again into the 14 parts the UI exposes — `torso_head`,
`left_arm`, `right_leg`, `face_eyes`, `left_hand` and so on — joined by 127 edges.

The groups deliberately **overlap on anchor joints**: `left_arm` owns the shoulder
even though `torso_head` does too. Without that, asking for "just the left leg" draws
a shin — the thigh needs the hip, and a bone is only drawn when both of its endpoints
are visible.

```python
from alchemypose.core.presets import selection_for
from alchemypose.core.topology import COCO_WHOLEBODY_133 as topology

selection = selection_for("hands")          # or full_body, upper, lower, left_side, face …
bones = [e for e in topology.edges if selection.is_edge_visible(e)]
```

---

## Using it

### The window

```bash
alchemypose
```

That is the whole of it: no subcommand, no arguments. (`alchemypose gui` does the
same thing explicitly, and `python -m alchemypose gui` works too.)

![The AlchemyPose window: two people on a 1935 street photograph, each drawn as a full-body skeleton, with the layer tree and preset chips on the right](https://raw.githubusercontent.com/kouya-marino/AlchemyPose/main/assets/screenshot.png)

`Cmd+O` opens an image — `Ctrl+O` on Windows and Linux, since the action takes Qt's
standard Open sequence. The photograph appears immediately and inference runs on a
worker thread, so the window never freezes; the skeleton lands when the model is done.
`Ctrl`+wheel zooms under the cursor (a bare wheel scrolls the view), and the middle
button drags to pan.

Everything on the right decides what is drawn. The layer tree is the single source
of truth — a two-level, tri-state list of render groups — and the preset chips above
it (Full, Upper, Lower, Left, Right, Hands, Face, All, None) simply set its check
states, so a chip lights up whenever the tree happens to equal it, including when you
got there by hand. With more than one person, the numbered chips in the toolbar
narrow everything to one subject.

On the canvas, clicking a joint emphasises its group and fades the rest; double-click
(or `Shift+H`) solos it and hides everything else; `Esc` or `Alt+H` puts it back.
Hovering reads the keypoint's name, confidence and group into the inspector.

Zooming into a face changes what is drawn on it and not merely how large it is.
Below about 80 pixels of face on screen it is drawn as contours in a single grey;
above that the brows, eyes, nose and lips take their own colours; and only above
about 200 pixels — where adjacent points are finally far enough apart to aim at —
are the 68 individual keypoints drawn at all. Sixty-eight dots on a thumbnail are a
smudge, whereas the contours through them read as a face at any size. The **Face**
chip zooms to the face as well as selecting it, which is what spares the window a
separate face mode.

### Getting it back out

The **Export** menu writes the keypoints as JSON or CSV, and the overlay as a PNG.
The PNG renders the scene rather than the widget, so it arrives at the photograph's
own resolution and is the same file whatever the zoom, the scroll position or the
shape of the window. A PNG needs only an open photograph; the two data formats need
a result. When there is nothing to write yet it says so in the status bar rather
than opening a dialog on an empty canvas.

### Video and webcam

**Open** takes a video as readily as a photograph — MP4, MOV, MKV, WebM, anything
FFmpeg reads. Frame 0 appears at once, a transport strip appears under the canvas,
and every frame is analysed in the background while the clip already plays: frames
that are done draw their skeleton, frames that are not draw the picture alone. When
it finishes, each person has a `track_id`, numbered by how much of the clip they are
in, so **P1** is whoever is on screen longest and the person chips mean the same
person on every frame. Passers-by seen for a handful of frames keep their tracks in
the data but do not get a chip.

*Since 5.1.2*, nor does a figure that never moves: a face painted on a wall, a poster, a
statue. Whatever is found as a person but keeps its body keypoints within 8% of its height
in the picture for the whole clip is numbered after everyone who moves, gets no chip,
and is never the person the G1 follows; the JSON export lists its id under
`still_tracks`, and its keypoints stay in the data. On the clips to hand the dancers'
joints range 15–44% of their height (the Awa Odori women, the calmest dance, 15%) and a
painted face 4–5%. The only person in a clip is never counted still, however still they
stand. A slight pan does not hide it — on a second clip of the same court, the camera
drifting so that the mural moves 10% of its height, its keypoints still span 5% and it is
still left out — but a camera that pans further moves a painting too, and then it keeps
its chip as before.
An analysis cached by an earlier version is put in this order as it is read.

`Space` plays and pauses, `←` / `→` step a frame, and the slider *is* the frame
index. Playback follows the wall clock rather than counting ticks, so a clip plays
in real time even when a 1080p frame takes longer than a frame's worth of time to
draw — it skips frames rather than slowing down.

**Smooth** steadies the skeleton between frames with a 1€ filter. It is applied when
drawing and nowhere else: the stored result, and therefore every JSON and CSV
export, is exactly what the model said frame by frame. Turning it off is free.

An analysis is cached on disk, keyed on the file's path, size and modification time
and on the preset, so reopening the same clip is a JSON read, not another pass
through the models. In video mode the Export menu writes the whole clip — every
frame, every person, raw — and the PNG is the frame on screen.

**Webcam** turns on live pose from the default camera. Each frame is drawn together
with its own pose — the frame is held until its result returns — so the skeleton
never trails the picture; when the model is slower than the camera, the display
runs at the model's rate instead.

Frame-accurate seeking uses PyAV, the `video` extra (`pip install
"alchemypose[video]"`). Without it, OpenCV — already a dependency — reads the same
files and seeks as accurately as the container's index allows, which is exact for
playing through and approximate for jumping around.

### In 3D

Pick **3D** in the toolbar's preset box and every person also gets a depth for each
of the 133 keypoints, from RTMW3D — the same keypoints in the same order, plus z. A
3D panel opens between the picture and the controls: an orbitable skeleton (drag to
orbit, middle-drag to pan, wheel to zoom) standing on a floor grid, drawn under
exactly the canvas's rules, so the layer tree, the presets, the person chips and the
confidence slider decide what appears in both, and the person's left is the same
green. In a video it plays in step with the clip, smoothed like the 2D overlay.

![The window with the 3D preset: the 1935 street photograph on the left, and on the right each person's skeleton in 3D standing on a grid](https://raw.githubusercontent.com/kouya-marino/AlchemyPose/main/assets/screenshot-3d.png)

What the 3D is, precisely: metres, relative to the midpoint of the hips, in the
camera's axes (x right, y down, z away from the lens). RTMW3D gives the depth in
metres directly; the pixel offsets become metres by assuming a 0.5 m shoulder-to-hip
length and solving for the scale with the torso's own depth extent, so a body leaning
at the camera is not mistaken for a distant one. That makes every person adult-sized —
the far pedestrian above is as tall as the two women — and it makes the *directions*
of the bones trustworthy, which is what anything downstream needs. Where a person
stands in the world, and how far they travel, a single camera does not say, and this
does not guess.

On the reference dance clip the lifted skeleton holds up: left and right limbs agree
to a millimetre on median (upper arms 0.284 m and 0.283 m, thighs 0.416 m each),
forearm 0.25 m, shin 0.41 m, nose to ankle 1.51 m, and a bone's length varies 5–23%
from frame to frame.

**Export → 3D motion as glTF** writes the chosen person (or person 1) as an animated
`.glb`: a node per keypoint, named, with its motion sampled at the clip's timestamps,
and the bones as a line mesh skinned to those nodes, so it plays back as a skeleton in
Blender or any glTF viewer. glTF is y-up, so the axes are converted at that boundary
and nowhere else. The reference clip's file passes the Khronos glTF validator with no
errors and no warnings. From the shell: `alchemypose video clip.mp4 --preset 3d --gltf
clip.glb`.

The 3D view uses pyqtgraph over PyOpenGL — the `threed` extra, `pip install
"alchemypose[threed]"`. Without it, or on a machine with no display, the panel says so
instead of drawing.

### On a Unitree G1

Switch on **G1** in the toolbar and a third panel shows Unitree's 29-joint G1
humanoid performing the same motion — beside the clip and its 3D skeleton, in step
with every frame, from Unitree's own model and meshes. It needs depth, so it turns the
3D preset on if it is off.

A clip's G1 starts standing and ends standing: before the first frame it holds a
standing pose for half a second and moves smoothly into the dancer's first pose, and
after the last frame it moves back and holds again. The timeline grows by those moves,
the picture holds the clip's first or last frame meanwhile, and the time reads *G1
standing up* or *G1 back to standing*. The standing pose is the one
[mjlab](https://github.com/mujocolab/mjlab) starts every G1 from (`KNEES_BENT_KEYFRAME`:
knees 0.669 rad, elbows 0.6). Each move follows a minimum-jerk curve, timed so that no
joint passes the speed limit below, and lasts at least a second — on the reference clip,
1.5 s in and 2.2 s out with the holds. On the way, each frame is kept within the same
limits as the dance — soles level, arms clear — and slowed where that needs it. The moves are in joint space: if the dance starts
in a wider stance, the feet slide to it rather than step.

**At the robot's own pace.** A dancer's arm swings at 15–30 rad/s; a G1 run safely
moves far slower. So the clip is played at the speed the robot could actually keep:
**Speed** above the panel (default 3.0 rad/s, every joint — a conservative
limit for a real G1, whose motors are rated at 20–37 rad/s — and never more than half a
motor's rated speed) stretches the clip wherever
the dancer is faster, and the video slows with it, so what plays side by side is the
robot's real timing. *where fast* (the default) slows only where needed, easing in and
out over a quarter-second; *whole clip* slows it evenly, which keeps its rhythm and can
make it many times longer. The time label shows both clocks — the clip's and the
G1's — and how slowly the clip runs there. Set the limit to 0 (*motors*) for half of
each motor's rated speed only. Changing it re-times the motion at once, without
retargeting again. On the reference clip, 3.0 rad/s makes the 10 s dance 26.6 s (6.1× at
its slowest moment); evenly, 61 s.

*Since 5.1.2* a retarget is kept on disk, in `retargets/` in the cache folder, keyed on
exactly what it was made from: the person's keypoints on every frame, the fitted body if
the G1 follows one, the lift and hand-gap settings and this version. Opening the same
clip again reads it back, so the G1 is there in seconds rather than minutes (a 526-frame
clip: 10 s instead of 215 on a CPU); anything different is a new key and is retargeted.
What is kept is the motion before its timing, so the speed limit, loops and standing up
still apply at once. The files are plain arrays (no pickle), and an unreadable one is
simply made again.

Slowed down, the robot no longer jumps from one video frame to the next: it passes
through every pose in between, and a straight line between two poses can take an arm
through its own body. So steps between frames are split into poses no more than 0.05
rad apart, each kept clear of the body and the other arm, before the timing. Where no
smooth way round is found the step stays a straight line, and the export counts it
(`unresolved_crossings`; 1 step on the reference clip, 34 on a 28 s dance tutorial).

Two skeletons can be drawn over the robot, each with its own toggle above the panel.
**Dancer** (grey) is the 3D skeleton as the camera saw it, at the dancer's own size,
hips placed on the robot's; a dancer taller than the 1.3 m G1 reaches below its feet.
**Target** (orange) is where the robot was asked to put each point — the dancer's limb
directions rebuilt on the G1's own limb lengths, which is what the solver aims at.
Where the robot's limb is not on the orange line, it could not get there: a joint
limit, its own body in the way, or the speed limit.

![The window with the G1 on: the 1935 photograph, the first woman's 3D skeleton, and the Unitree G1 holding the same pose](https://raw.githubusercontent.com/kouya-marino/AlchemyPose/main/assets/screenshot-g1.png)

**What it does.** Each frame's 3D skeleton becomes the G1's 29 joint angles. Not by
copying positions — a dancer and a 1.3 m robot have different limbs — but by
directions: every human limb is rebuilt on the robot's own link lengths, from its own
hips and shoulders, and the robot's knees, ankles, feet, shoulders, elbows, wrists and
hands are solved onto those targets inside its joint limits. Rigid end segments are
matched as frames — the torso by its up and across axes, each foot by its heel-to-toe
line and the two edges of its sole, hung from the robot's own ankle so they set its
angle and nothing else. A foot that is still in the video is planted — still measured
in the dancer's torso lengths at that moment, so a dancer walking towards or away from
the camera is judged the same near and far: its sole is held level, and the hip and knee help when the ankle runs out of roll, so in a wide stance
the robot stands a little narrower rather than on the edge of its foot. (A single
photograph has no motion to tell a planted foot by, so there the foot keeps the
model's angle.) The robot's own body is in the way of some of a dancer's moves — its
chest is 15 cm deep and its arms short — so each arm (shoulder, upper arm, forearm and
hand, as spheres) is kept out of its torso, head, hips and thighs and out of the other
arm, a hand against the body by turning its wrist, two arms against each other by both.
The legs are kept out of each other too (thighs, shins and feet, as spheres), moved
apart at the hips, and a dancer's knees that cross are asked for no closer than the
robot's can be. Each hip turns its leg no further than a person's — 60° out, 45° in —
though the G1's turns 158°.
The hands are sized as the **Inspire RH56DFQ** many G1s carry (fingers open, fitted to
the collision meshes of Unitree's own Inspire-hand model: 26 cm from the wrist, thumb
standing 12 cm off the palm) — far longer than the rubber stub the drawn model ends in;
`--hands rubber` uses the stub. **The feet** are held steady for a real robot: a sole
on the floor within 5° of level, and neither foot more than 15 cm above the other
(`--max-lift CM`, or *Lift* in the G1 panel: a dance with kicks may want 25, and 0 keeps
both soles on the floor). A raised
foot balances nothing, so its angle follows the dancer's: the 5° limit eases away as it
rises 3 to 8 cm above the other foot. The torso's facing goes into the pelvis; the joint
angles are relative to it.

**How well, on the reference dance clip** (300 frames, Linux): the robot's points land
a median 2.9 cm from their targets, in about 30 s for the clip. A perfectly neutral
human — arms and legs hanging straight — comes out as the robot's own neutral pose,
within 3 mm. As danced, the fastest joint (the left shoulder's pitch) peaks at 15 rad/s,
five times the 3.0 rad/s limit, so the robot's version runs 26.6 s. Where the dancer's
foot is planted, the G1's sole is level to a median 0.1°, and no sole on the floor tilts
past 5°.

*Changed in 5.0.1:* the lift limit goes down to 0 (it stopped at 5 cm in the window and
2 cm on the command line): both soles stay on the floor, level within 2 mm, so steps
become slides and kicks stay down — the steadiest a real G1 can be. Where a leg has to
swing round the other between two frames and cannot on the floor, that one moment may
lift the foot by 0.5, 1 or 2 cm, the least that works, and the file says when
(`foot_lift_slack_s`, `foot_lift_slack_m`). On four Awa Odori exports at 0 cm the feet
stayed within 0.18-0.37 cm of each other on three, and within 1 cm for one frame on the
women's video (its right leg stepping round the left, 0.5 cm allowed, at 2.9 s); soles
within 4.5°; no crossings, the hands at least 3.01 cm apart; slowed 1.88-5.54× instead
of 1.73-4.27× at 15 cm. Two fixes came with it, for any limit: a stretch the hands
cannot get round tries narrower and wider windows of the shoulder-first opening, one
stretch at a time, and a move to or from standing is checked again after it is slowed
(the women's lead-out had passed one hand 2.3 cm through the other at 0 cm). Every
array of every 15 cm export measured is as it was in 5.0.0.

*Changed in 5.0.0:* the hands are kept 3 cm apart, surface to surface (`--hand-gap CM`,
or *Hands* in the G1 panel; 0 for none) — a margin for a real robot's tracking error,
so that the Inspire fingers do not collide, where the arms were kept only off each other's
contact line. Only frames whose hands come within 10 cm change, faded in and out, the
shoulders doing most of it; see [Hands apart, and loops](#hands-apart-and-loops).

*Changed in 4.8.0:* the feet rule (10° for every sole until now) is 5° for a sole on the
floor and none for a raised one, and the lift limit is a setting. On the women's Awa
Odori clip the old rule held the kicking foot at its limit in 58% of frames and the foot
on the floor never. Across seven exports (five videos, two SMPL-X bodies), the steepest
sole on the floor went from 8.9-9.5° to 4.4-4.5° (one in-between frame of one clip, in an
unresolved crossing, at 7.5°); a raised foot now follows the dancer, which costs speed
(the women's SMPL-X export is slowed 1.61× instead of 1.37×; the men's 1.37× instead of
1.22×). With `--max-lift 25` her kick reaches 21.7 cm instead of 14.4. From a fitted
body, a foot more than 5 cm above the other is never taken as planted (7% of her kicks
were), and a body found beside its clip is now followed by the G1 by default.

*Corrected in 4.5.0:* two Awa Odori tutorial clips (men's and women's, 53 s and 43 s)
showed what 4.4 did with the legs. Nothing kept them out of each other: in the women's
"knees inward" step the knees and thighs went up to 8 cm into each other in 37% of
frames, the men's in 9%. And on the men's clip, a lifted foot read toes backwards at
13.6 s turned the right hip round to its 158° limit over ten frames; the knee, no
longer able to bend forwards, stayed locked straight for most of the rest of the clip
while the dancer's was bent. Hip yaw is now held to a person's range, a leg stuck at a
knee or yaw limit is solved again from rest (as the shoulders already were), and the
legs are kept apart. Exported and checked in MuJoCo with Unitree's Inspire-hand model:

| clip | frames with legs touching, 4.4 → 4.5 | knee locked straight (clip frames), 4.4 → 4.5 | slowed to 3 rad/s, 4.4 → 4.5 |
|---|---|---|---|
| Awa Odori, men's | 210 → 0 | 28% → 2.6% | 1.66× → 1.66× |
| Awa Odori, women's | 818 → 0 | 0% → 0.2% | 1.90× → 2.01× |

On the three street-dance clips the legs never touched. The arms are not what this
changes, but they move with it: frames touching 26 → 39, 194 → 164 and 101 → 116, the
same moments as before. Where an arm reaches across the chest, which arm pose the solve
keeps can flip with any small change elsewhere; on the reference clip the hip-yaw limit
alone does it.

*Corrected in 4.1.2:* through 4.1.1 the G1's left arm went through its own chest as the
dancer swung an arm across theirs, at 5.3–6.1 s — elbow and forearm up to 10 cm inside
the torso, the hand in the hip. Two causes. The dancer's arm directions, rebuilt on the
G1's shorter arms, point into its deeper chest, and nothing kept the arm out. And the
arm's targets hang from the robot's own shoulder, so they turn with its waist, but the
solver treated them as fixed — an arm that could not reach yawed the torso towards its
target, carrying the target with it; at 5.67 s the robot's chest faced 68° away from
the dancer's. The arms are now kept out of the body, and the torso follows the dancer's
turn to within a few degrees.

*Corrected in 4.1.1:* through 4.1.0 the G1's planted soles slanted — a median 22° on
this clip, toes down and rolled. The model's foot keypoints put the toes about 9° under
the heel on a flat foot, and the robot copied it; nothing set the foot's roll at all,
because heel and toe lie on one line; and the solver dropped any correction that fell
to a joint already at its limit, so in a wide stance the hip never helped the ankle.
And from 5.5 s, where the dancer turns side-on and swings her left arm across her
chest, RTMW3D read the turn in mirror — chest facing the wrong way, the arm behind her
back — and the robot followed. A side-on body looks the same in one image turned
either way; the feet settle it, since which way the toes point across the image needs
no depth. Where the torso faces one way and both feet clearly the other, a twist no
pose makes, the shoulders' depths are swapped back, each arm moving with its shoulder,
and the correction is carried across the frames in between where the model flickers.

*Corrected in 4.1.0:* 4.0.0 said here that the ankle roll sat at its limit "for most of
the clip" because of the dancer's wide stance. The stance was not the cause. The
retarget started each leg and arm at the hip and shoulder joints, but the G1's rest
thighs and upper arms slant outwards, so a human limb hanging straight down pulled the
robot's inwards — a neutral human came out knock-kneed, ankles 0.11 m apart against
0.24 m at rest. 4.1.0 starts each limb from a point above the robot's rest knee or
elbow, and the pinning fell from 85% of frames to the figure above.

**Too fast for the robot?** Every retarget is checked against the speed limit, and
the status bar says which joint peaks how fast and how long the clip becomes at the
robot's pace. The check measures exactly the trajectory that is played, after its
light zero-phase smoothing, so a fast moment is never averaged away.

**Measured in 4.3.0**, on three clips with Unitree's Inspire-hand model in MuJoCo
(kinematics; pairs of links two joints apart or fewer, or already touching at the
standing pose, left out; the dance alone). 4.2.0 is counted at the video's frames, 4.3.0
at every pose the slowed robot passes through, grouped by the video frame it falls in —
the stricter count:

| clip | 4.2.0: frames touching (deeper than 1 cm) | 4.3.0: frames touching (deeper than 1 cm) |
|---|---|---|
| reference, 300 frames | 78 (63) | 14 (4) |
| dance tutorial, 845 | 343 (183) | 51 (31) |
| third clip, 1307 | 297 (187) | 74 (9) |

The standing moves touch nothing. No joint passes 3.0 rad/s; no sole passes 10° (4.2.0:
up to 39°, 27° and 85°); no foot lifts more than 10.5 cm above the other. What is left
is mostly the upper arm grazing the chest by about a centimetre, and the unresolved
crossings above, where an arm goes through the body for a moment — up to 10 cm on the
tutorial clip. The `--check` below is a different count: Unitree's MJCF with its rubber
hands, every robot frame, and pairs next to each other at the shoulder included.

**What it is not.** This is kinematics: joint angles, not torques; nothing here knows
the robot's mass, balance or contact forces, and nothing connects to a robot. A pose
the G1 can be put in is not always one it can hold — training a policy in simulation is
what makes a motion balanceable. The next section writes the file for that.

### Training a G1 policy from a video

`alchemypose retarget` turns a clip into *reference motion*: the per-frame target a
motion-tracking policy is trained to follow in simulation (DeepMimic-style, as in
BeyondMimic, ASAP or Isaac Lab's tracking tasks).

```console
$ alchemypose retarget dance.mp4 --npz dance_g1.npz --csv dance_g1.csv --check
910 frames at 30 fps · median miss 2.9 cm · peak 3.0 rad/s (left_wrist_roll_joint) · slowed 2.67x (local, up to 6.1x) · root fixed · stands 1.5 s in, 2.2 s out
Wrote dance_g1.npz
Wrote dance_g1.csv
BeyondMimic: python scripts/csv_to_npz.py --input_file dance_g1.csv --input_fps 30 --output_name dance_g1 --headless
910 frames played through MuJoCo (kinematics only)
  link positions vs this package's FK: worst 0.001 mm
  lowest point: -0.2 cm; frames >1 cm under the floor: 0
  frames with self-contact: 76 (e.g. right_shoulder_roll_link / torso_link)
  joint samples outside the MJCF's ranges: 0
```

It runs the `3d` analysis (cached), the same smoothing and retarget as the window, and
then builds the reference. The Export menu writes the same two files from the G1 on
screen.

**The two files.** The `.npz` is the native one, every array named — `joint_names`
beside `joint_pos`, `quat_order` (`"wxyz"`) beside `root_quat` — with `fps`, `times`,
`root_pos`, `joint_vel`, `root_lin_vel`, `root_ang_vel`, left/right foot `contacts`, an
`interpolated` mask, a `standing` mask, `clip_time` (the moment of the video each
frame shows — slower than `times` where the motion was slowed), the per-frame
retarget miss, and a JSON
`metadata` record of everything that made it (the pinned URDF and its SHA-256, the root mode, the
slow-down, the speed limit, the hands, unresolved crossings, units, and which parts
are estimates). The `.csv` is
Unitree's own layout for retargeted G1 motion, which BeyondMimic converts directly: no
header, 36 columns — root position, root quaternion **x y z w**, then the 29 joints in
the URDF's order. MuJoCo wants the same 36 numbers with the quaternion **w x y z**;
both orders were checked rather than assumed — Unitree's published dance data, read in
this layout and played through their MJCF, stands on the floor (ankles at 5 cm), and
read in the other order hangs upside down (ankles at 1.5 m).

**Standing at both ends.** Like the window, the file starts and ends in mjlab's
standing pose, which is where a policy trained in mjlab starts: the half-second hold
and the move are added before the first frame and after the last, and marked `True` in
`standing` so a trainer can drop them. The clip's own frames are unchanged. Leave them
out with `--no-stand`.

<a id="hands-apart-and-loops"></a>**Hands apart, and loops.** The hands are kept at least `--hand-gap` (3 cm) apart,
surface to surface, in every exported frame — the clip's, those between them, the moves
to and from standing, the loops' seams. That gap is a margin for the robot, which tracks
a motion to within a few centimetres: trained on hands that touch, a policy puts a real
G1's Inspire fingers into each other. Each clip frame closer than the gap gets the least
arm change that opens it, shoulder roll and yaw first, shared between both arms,
smoothed over time and faded in from 10 cm apart; a frame whose hands were further apart
than that is exactly as it was. On the women's Awa Odori video (default settings) the
hands come no closer than 3.1 cm, and 9.4 cm by the points 10-20 cm along each hand
(2.1 cm before), with no crossing left (21 in 4.8.0, where the arms passed through each
other); 861 of 1032 frames moved, the median 0.045 rad,
the most 0.72 rad (a right shoulder, around 29.4 s, where the lifted 3D swaps the hands'
places in one frame). It costs time: the arms now go round each other where they used
to pass through, so the dance is slowed more — 3.84× instead of 2.25×. Where the hands still cannot be kept apart
(two of the other tutorial clips: "Catch Catch", "This & That"), the command says so with
the clip times, as does the status bar, and the metadata records them. *Since 5.1.1* a
stretch still stuck after every retry, whose straight line really does pass through,
gets one more way round: steps up to 0.5 rad (`CROSSING_JUMP_LAST_RAD`) where 0.2 was the
rule, each checked all along rather than at its middle, the hands opened to either side
— the speed limit slows the robot through a long step, which is better than a hand
through the other. It freed one of Catch Catch's sixteen, and the file names those
moments (`crossing_long_steps_s`); everything it does not touch is as it was. (It also
freed the men's clip's GVHMR crossing at 52.8 s — which 5.1.4 found to be in frames GVHMR
had lost the dancer in, now left out altogether.)

`--loops 3` performs the dance three times: a window of it whose end matches its start
best (in pose and velocity, at least 30% of the dance) is repeated, cross-faded over
half a second at each seam, standing once at each end. `--duration 10min` picks the
number of loops that comes closest. Both print the result:

```console
$ alchemypose retarget awa-odori-women.mp4 --loops 3 --beyondmimic women_x3_bm.npz
...
loop 3x: 83.4 s window, total 5 min 37 s incl. 2.5 s stand-in, 2.6 s stand-out
```

On that clip the looped file is exactly the dance plus two windows long, and no joint
steps further at a seam (0.032 rad) than it does in the dance itself (0.125). *Loops* in
the G1 panel does the same, and the window plays it. The metadata has `hand_gap_m`,
`min_hand_gap_m`, `hand_gap_frames_fixed`, `hand_gap_max_rad` and the same per joint,
`loops`, `loop_window_s`, `loop_match_rad` and `duration_s`.

**Slower, to fit the robot.** `--slow auto` (the default) slows the motion as in the
window: no joint faster than `--max-speed` (default 3.0 rad/s; 0 for the motors'
budget alone) or `--budget` (default 0.5) of its rated speed, only where needed
(`--stretch local`) or evenly (`--stretch even`); `--slow 1.5` slows it by a set factor
instead. Velocities are differences of the final, slowed trajectory, and the reported
peak is measured on exactly that. The window's export uses the window's limit.
A dance slowed several times over is not a balance-checked motion: that is still the
trainer's job.

**For BeyondMimic, directly.** BeyondMimic trains from a `.npz` of every body's
world pose and velocity, which its own `csv_to_npz.py` gets by playing the CSV through
Isaac Sim. `--beyondmimic` writes that file itself, with numpy, ready for
`train.py --motion_file`:

```console
$ alchemypose retarget dance.mp4 --beyondmimic dance_bm.npz --training-urdf main_inspire.urdf
```

It takes the same final motion as the CSV (slowed, standing at both ends), resamples it
to 50 Hz by `csv_to_npz.py`'s own rule — in float64, with a true slerp for the root —
and writes `fps` (`[50]`), `joint_pos` and `joint_vel` in **Isaac Lab's joint order**,
and for the 30 bodies in **Isaac's body order** `body_pos_w` (link frames),
`body_quat_w` (w x y z), `body_lin_vel_w` (each body's *centre of mass*) and
`body_ang_vel_w`, computed as PhysX propagates a joint-space state, with `joint_names`,
`body_names` and a JSON `metadata` the trainer ignores. Against BeyondMimic's own output
for a 918-frame clip, on the same 50 Hz inputs, the poses agree to 0.8 µm and the
velocities to 5e-6 m/s and 7e-6 rad/s; from the CSV end to end, to a median of 1e-6, the
largest differences (0.02 m/s, 0.08 rad/s) being BeyondMimic's own float32 resampling.
The Export menu has it too (*G1 motion for BeyondMimic (.npz)…*). It asks for the URDF
the first time and remembers it, as the command line's `--training-urdf` default too
(*Export → Training URDF for BeyondMimic…* changes it; `ALCHEMYPOSE_TRAINING_URDF`
overrides it). The file is pointed at, never copied: it is yours, and it is not shipped
here. Remembered choices are in `settings.json` in your config folder
(`~/.config/alchemypose` on Linux).

Two limits. The file belongs to one training asset: the body order and the centres of
mass come from the URDF given with `--training-urdf` — for a G1 with Inspire hands, each
wrist-yaw body's centre of mass is 11 cm out along the hand — and its SHA-256 is in
`metadata`. There is no default: the pinned model has no hands, and its hand velocities
would be silently wrong. And it is still a kinematic reference — balance, self-contact
and the root estimate are what they are above, and it is never for playing straight onto
a robot.

**From a fitted body (SMPL-X).** RTMW3D reads each frame's depth on its own, and on
hard clips it guesses: on an Awa Odori tutorial its lifted shins ran from 19 to 42 cm,
and the women's hands, pressed together overhead, came out 28 cm apart. Video models
that fit a body over time — PromptHMR, GVHMR — keep the bones' lengths and read depth
far more steadily, and write SMPL-X parameters. `retarget` takes those too, in place of
the video:

```console
$ alchemypose retarget smplx.npz --body-model ~/body_models/smplx --npz dance_g1.npz
```

`--body-model` can be left out once the model is where it is looked for: the file (or
folder) named by `ALCHEMYPOSE_SMPLX_MODEL`, `body_models/smplx/SMPLX_NEUTRAL.npz` in the
folder you work in, or `~/body_models/smplx/SMPLX_NEUTRAL.npz`. Nothing is ever
downloaded. In a clone of this repository, `body_models/` (a folder or a link to one) and
every `.npz` and `.pkl` are ignored by git, and the package is built from `src/` alone,
so a model kept there can be neither committed by accident nor published.

The file is the `smplx.npz` PromptHMR's pipeline writes (`root_orient`, `pose_body`,
`betas`, `trans`, `mocap_frame_rate`; one person, a gravity-aligned world with z up).
`--body-model` is the SMPL-X model itself — `SMPLX_NEUTRAL.npz`, or its folder — which
MPI licenses for non-commercial research and does not let anyone redistribute, so it is
not part of this package: register at smpl-x.is.tue.mpg.de and download it yourself.
Its plain arrays are read with numpy, pickle never enabled (the `.pkl` twin is refused);
the joints and the toes and heels come from this package's own forward kinematics, and
nothing imports the `smplx` package, which carries the same licence. Everything after
that is the same retarget, slow-down and files as from a video, BeyondMimic's included;
a planted foot is judged by its speed in the world rather than in an image. The body's
world has gravity on z but its own idea of forward, so it is turned about the vertical
until the dancer's median facing is forward, as a video's is (4.6.0 did not, and its G1
faced wherever the fit's x axis pointed: 163° away on the men's clip). The retargeted
file says nothing about the frame the motion starts at: PromptHMR's starts at the
video's first.

Measured on the two Awa Odori clips, the same G1 retarget from each source, exported at
3 rad/s and checked in MuJoCo with the Inspire-hand model:

| clip | from the video (RTMW3D) | from PromptHMR's SMPL-X |
|---|---|---|
| men's: median miss · knees bent (median) · slowed · frames touching | 4.0 cm · 51° · 1.66× · 0 | 2.3 cm · 80° · 1.22× · 0 |
| women's: median miss · slowed · frames touching | 5.1 cm · 2.01× · 24 | 1.6 cm · 1.37× · 2 |

The men's deep, knees-out crouch comes through, and the women's hands meet overhead.
Retargeted by GMR from the same SMPL-X, those hands go through each other in half the
frames; here they stop at contact.

**In the window.** A body saved beside its clip as `<clip name>.smplx.npz` (a file, or a
link to PromptHMR's) is loaded with it, once the clip's analysis is in: open `dance.mp4`
with `dance.smplx.npz` next to it and the body is there. Otherwise, with the clip the
body was fitted to open, *Body → Load SMPL-X body for this clip…* asks for the motion file — and for your model only if it is in none of
the places above, then once a session. The body is
drawn in the 3D panel at the frame on screen, see-through, over the skeleton the video
gave — turned onto it by one rotation for the whole clip, fitted on the frames both
have, so what still differs is the difference between the two reconstructions (the
status bar gives the fit's miss; with no 3D in the clip, the body simply faces you).
*G1 follows the body* retargets the robot from it instead of from the video's 3D, and
the G1 exports then name the body's file as their source. A body at another frame rate
than the clip is refused, and it is dropped when another file is opened. The mesh is
drawn only: it is in no export.

*Since 5.1.2* the skeleton drawn with a body is the body's own: its joints, and its head,
fingertips and the face's 68 points from the mesh, on the mesh at every frame. The
video's own 3D, read a frame at a time, slips on hard frames: on the street-dance clip
above its shins ran from 0.20 to 0.56 m, and with her arms overhead it tilted them
29–42° towards the camera, so its face landed on the body's chest. *Body → Skeleton from
the body* turns it off to compare the two. The face points need the landmark arrays MPI's
`SMPLX_NEUTRAL.npz` carries; the retarget reads the same points as before, without them.

**Fit a body with GVHMR.** A clip with no fitted body beside it can have one made
here, by [GVHMR](https://github.com/zju3dv/GVHMR) (Shen et al., SIGGRAPH Asia 2024), which
fits SMPL-X to a video over time with gravity known:

```console
$ alchemypose fit-body dance.mp4             # writes dance.smplx.npz beside it
$ alchemypose fit-body clips/                # every video in the folder; ones with a body are skipped
```

or, in the window, *Body → Fit a body to this clip with GVHMR…*, which runs in the
background with a progress bar (the same item stops it) and loads the body when done.
*Since 5.1.3*, *Body → Fit bodies to every video in a folder…* does the same for each
video in a folder that has no body beside it yet, one after another, and says at the end
how many it fitted, skipped and could not fit; the same item stops the rest.
GVHMR is not part of this package and is never installed by it: its licence allows
educational, research and non-profit use only, and it needs your own SMPL and SMPL-X
models. Install it yourself, in its own environment, and AlchemyPose runs it there as a
separate process:

```console
$ git clone https://github.com/zju3dv/GVHMR ~/tools/GVHMR && cd ~/tools/GVHMR
$ python3.10 -m venv .venv && .venv/bin/pip install numpy==1.23.5 setuptools wheel
$ .venv/bin/pip install --no-build-isolation chumpy      # an old package that cannot build isolated
$ .venv/bin/pip install -r requirements.txt && .venv/bin/pip install -e .
$ mkdir -p inputs/checkpoints && ln -s ~/body_models inputs/checkpoints/body_models
```

then download its four checkpoints from the Google Drive folder its install guide
links (`gvhmr/`, `hmr2/`, `vitpose/`, `yolo/`; about 5.5 GB; Drive refuses anonymous
downloads when a file is popular, so a signed-in browser is the reliable way) into
`inputs/checkpoints/`. The install is found at `~/tools/GVHMR` or `~/GVHMR`, or named by
`--gvhmr`, `ALCHEMYPOSE_GVHMR` or the folder the window asked for once; its Python is
`.venv/bin/python` inside it unless `ALCHEMYPOSE_GVHMR_PYTHON` names another (a conda
environment, say). It needs a CUDA GPU. With 3.8 GB free it runs there whole, for a
clip of any length (on an RTX 4070 laptop: a 1616-frame clip in 4 minutes, a 4091-frame
one in 10, peaking at 3.1 GB); with
less — another program training on it, say — its two large image models (ViTPose-H and
HMR2's ViT-H) run on the CPU instead and the rest on what the GPU has left, capped so
that if anything runs short it is the fit, not the other program. *Since 5.1.3*, below
1.2 GB all of GVHMR runs on the CPU with the GPU hidden from it (`CUDA_VISIBLE_DEVICES`
empty), so nothing it does can reach the other program's memory, and the status says
which program holds the GPU; `fit-body --cpu` asks for this on any machine, with or
without an NVIDIA GPU. It is several times slower — about 9 s a frame on a 28-core
laptop CPU that a training run was also using (a 326-frame clip in 49 minutes) — but it
runs. (5.1.2 refused below 1.2 GB.) All of this is checked with
`nvidia-smi` before GVHMR touches the GPU. GVHMR's world is y up; the body is turned z up,
as PromptHMR's are, so everything above reads it the same way. The camera is taken as
still (`--moving-camera` estimates its turn). Each video's intermediate steps are kept
in the cache, so a second fit of the same file is quick.

Measured on an RTX 4070 laptop that a 6 GB training run was holding, so with the image
models on the CPU: the Awa Odori women's clip (1032 frames) took 49 minutes and YENA's
*Catch Catch* (845) 40, the GPU's share peaking at 0.55 GB, the training never short.
Catch Catch is where a fitted body pays most: retargeted from it, the G1 is slowed 2.44×
instead of 7.04×, 3 in-between crossings stay unresolved instead of 15, and 60 frames
touch in MuJoCo instead of 173. On the men's clip the GVHMR body has all 1272 frames
(PromptHMR's 1257), of which GVHMR saw the dancer in 1261, and is closer to the video's
own 3D (16.8 cm against 19.8 RMS). On the women's clip GVHMR's body and PromptHMR's are
equally close to the video's own 3D (17.8 and 16.5 cm RMS after one rotation) and
retarget alike (1.1 and 1.3 cm median miss); GVHMR's floor is flatter (4.5° against
13.6°), PromptHMR's hands come closer where hers meet overhead (19 cm apart, median,
against 31), and GVHMR's feet drift up 3 mm a second, which the retarget, putting the
sole on the floor each frame, does not see.

*Since 5.1.4* a body records which frames GVHMR saw the dancer in (`tracked`). GVHMR
follows the one person it tracked longest, and before that track starts and after it ends
it holds the box still — to the last digit, frame after frame, which no detected person
gives — while it goes on fitting a body to whatever is in it. On LE SSERAFIM's *BOOMPALA*
tutorial that is the outro, from 118.1 s: four tiny dancers in a grid under a banner, and
a body with wrists turning 1.3 rad in a frame. Those frames are now left out of the
retarget, as video frames with no person always were: at either end of the clip they are
cut from the export, and between frames that were seen they are filled in. *BOOMPALA*
went from 12 unresolved crossings to none, and from slowed 2.14× to 1.19×; the Awa Odori
men's clip, which ends with 11 such frames, from 2.47× to 1.85×, no crossing either way.
`retarget` and the window say where the fit lost the dancer; `retarget --whole-clip`
keeps those frames. A body fitted before 5.1.4 has no record: `fit-body --force` writes
it again from GVHMR's cached stages in under a minute, the motion itself unchanged.

`retarget --start 4.5 --end 120` uses that part of the clip only (seconds), from a video
or a body: frames outside it are treated as frames with no person, so the export is cut
to it — for an intro or an outro that is not part of the dance.

**Many clips at once.** `retarget-batch` writes what `retarget --npz` writes, one
`<video name>.g1.npz` per clip, for every video given or found in the folders given:

```console
$ alchemypose retarget-batch clips/ --out g1/ --jobs 4
```

The clips are analysed one after another, so only one model is ever on the GPU, and
each is retargeted in its own process as soon as its analysis is done, `--jobs` at a
time (default: half the CPU cores). A clip that fails is reported and the rest carry
on; the exit code says whether any failed. It takes the same options as `retarget`.

**How long it takes.** On an RTX 4070 laptop, the `3d` analysis runs at about 24 ms a
frame (the person detector for the next frame runs while the pose model reads this
one), once per clip; after that it is cached. The retarget, which runs every time,
takes about 37 ms a clip frame on one CPU core: 11 s for the 10-second reference clip
(9 s before 4.5.0 began checking the legs against each other).
`--det-interval 2` runs the detector on every other frame and crops the rest from the
frame before, about 13% faster again; it is off by default because it changes the
analysis.

**The root is the estimate.** One camera gives joint angles well and the body's place
in the world badly. The pelvis height puts the lowest sole corner on the floor; its
orientation is its heading only (a monocular pelvis has no trustworthy pitch or roll).
Travel is `--root fixed` (the default: none — right for dancing on the spot) or
`--root planted`, which holds the stance foot still and moves the body accordingly, so
steps carry it across the floor; that cannot represent a jump, and the file says
"estimated" next to it.

**`--check`** plays the file through Unitree's own MuJoCo model (the `sim` extra,
`pip install "alchemypose[sim]"`): MuJoCo's link positions against this package's
forward kinematics (the proof the conventions are right), the lowest point, frames
with the robot's own parts touching, and joints outside their ranges. The forearms and
hands are kept out of the body; the 22 frames left here are the upper arm meeting the
torso at the shoulder, up to 3 cm into MuJoCo's convex hulls. Unitree's own published
dance shows 75 in 600 frames with the same model; what is left is the trainer's to
resolve.

This is a kinematic reference for training and simulation. It is never to be streamed
to a robot's motors: it knows nothing of balance, and a real G1 would fall.

**The model.** `g1_29dof_rev_1_0` from [unitree_ros](https://github.com/unitreerobotics/unitree_ros)
(BSD-3-Clause, © Unitree Robotics), pinned to one commit, fetched once at runtime — the
URDF, its MuJoCo twin and the 35 meshes it draws, 19 MB — and verified file by file,
like the pose models. Nothing of it is in the wheel. The forward kinematics agree with
MuJoCo's to 10⁻¹⁵ m on that URDF, and to half a micrometre on Unitree's own MJCF. If
your G1 reports a newer `mode_machine` (the `mode_11`–`mode_16` models), joint names,
order and limits are the same; only the wrist geometry differs.

### On an NVIDIA GPU

Video is where speed matters: the analysis runs the models once per frame. ONNX
Runtime's CUDA build is used automatically when it is installed in place of the
default one:

```bash
pip uninstall -y onnxruntime onnxruntime-gpu
pip install "onnxruntime-gpu[cuda,cudnn]"
```

Run both lines again after any `pip install -U alchemypose`. The two builds install
the same `onnxruntime` package, and upgrading AlchemyPose reinstalls the CPU one,
which then shadows the GPU build: CUDA disappears and everything quietly runs on the
CPU. AlchemyPose logs a warning naming this fix when it sees both installed and no
CUDA.

Both the detector and the pose model then run on the GPU, each proved by one
throwaway inference first and demoted to the CPU if that fails. Measured on an RTX
4070 laptop GPU, Linux: YOLOX-s 12 ms and RTMW-l 14 ms per run, against roughly
850 ms per frame for the pair on that machine's CPU — a ten-second 1080p dance clip
(300 frames) analysed on `performance` in 22 s rather than four minutes.

### One image, from the shell

```console
$ alchemypose image tests/integration/fixtures/two_people.jpg --preset lite --json /tmp/out.json
Wrote /tmp/out.json
```

That path is the test fixture in the source tree — a public-domain 1935 photograph of
two people — so substitute any photograph of your own and the numbers below become
yours. ONNX Runtime also writes a few `[W:onnxruntime:…]` lines to stderr while it
builds a session, about unused initializers and how much of the graph CoreML took;
they are notices, not errors, and stdout carries only the line above.

Without `--json` the result goes to stdout; `--csv` also writes the flat
`frame,person,keypoint_index,keypoint_name,x,y,score,track` form (`track` is empty for a still). The JSON carries the
topology inline, so a result stays readable years later without this package:

```console
$ python - <<'PY'
import json
import numpy as np
r = json.load(open("/tmp/out.json"))
frame = r["frames"][0]
print(r["model"], frame["image_size"], len(frame["people"]), "people")
for i, p in enumerate(frame["people"]):
    s = np.array(p["scores"])
    print(f"person {i}: {len(p['keypoints'])} keypoints, confidence {s.min():.2f}-{s.max():.2f} (median {np.median(s):.2f})")
PY
rtmw_m_256x192 [982, 670] 2 people
person 0: 133 keypoints, confidence 0.56-1.00 (median 0.94)
person 1: 133 keypoints, confidence 0.61-1.00 (median 0.90)
```

Weights are fetched on first use. To pay for that up front:

```console
$ alchemypose models fetch --preset lite
Fetching yolox_nano ...
Fetching rtmw_m_256x192 ...
Done.

$ alchemypose models list
Cache: /Users/you/Library/Caches/alchemypose

lite:
  yolox_nano             cached
  rtmw_m_256x192         cached

balanced:
  yolox_tiny             cached
  dwpose_l_384x288       cached

performance:
  yolox_s                cached
  rtmw_l_384x288         cached
```

### A video, from the shell

```console
$ alchemypose video dance.mp4 --preset performance --json dance.json --csv dance.csv
Analysing 300/300 frames (14.8 fps)
300 frames, 7 tracked people, in 21.8 s
Wrote dance.json
Wrote dance.csv
```

The JSON is the same document as for a photograph with more than one frame in it,
each frame carrying its `frame_index` and `timestamp_s` and each person its
`track_id`; the CSV's last column is the track. Seven tracks there is one dancer,
present in all 300 frames as track 0, and six one-to-three-frame detections of people
in the far background. `--det-interval N` runs the detector every N frames and crops
the frames between from the previous pose, which is cheaper and fine for a clip with
one person in it; `--no-cache` forces a fresh analysis.

### What a score means

Every keypoint carries a confidence in `[0, 1]`, and it means the same thing whichever
preset produced it. That took work: the RTMPose-family graphs end in a bare `MatMul`
— no softmax, no sigmoid — so the raw SimCC peak is a logit whose height depends on
the model's training temperature. Measured on real output, a confident peak reaches
about 1.0 on RTMW-m and DWPose-l but an order of magnitude more on RTMW-l — 8.576 was
the highest of the fixture's 399 — which made a fixed 0..1 threshold meaningless
across presets and inert on the default one. Each pose model's `ModelSpec.peak_scale`
records the divisor, 1.0 for the first two and 10.0 for RTMW-l, and decoding divides it out and
clips to [0, 1]. It is a monotone confidence, not a calibrated probability — nothing
in the training objective makes it one.

The window's slider filters on exactly that number and starts at **0.30**. Below it a
keypoint is not drawn at all; from there the drawing fades in, reaching full opacity
at 0.55, and a bone whose weaker end is under 0.25 is drawn dashed. Those three
numbers were calibrated against measured score distributions, not chosen by eye.

---

## Models

Weights are downloaded on first use into the platform cache directory
(`~/Library/Caches/alchemypose` on macOS, `~/.cache/alchemypose` on Linux; override
with `ALCHEMYPOSE_MODEL_DIR`) and verified against a recorded SHA-256. Nothing is
vendored in the repository or the wheel.

| Preset | Detector + pose model | On disk | Detection | Pose model, per person |
|---|---|---|---|---|
| `lite` | YOLOX-nano + RTMW-m 256×192 | 63 MB | 8 ms | 4 ms |
| `balanced` | YOLOX-tiny + DWPose-l 384×288 | 148 MB | 15 ms | 14 ms |
| `performance` *(default)* | YOLOX-s + RTMW-l 384×288 | 253 MB | 42 ms | 25 ms |
| `3d` | YOLOX-s + RTMW3D-x 384×288 | 387 MB | 12 ms¹ | 16 ms¹ |

¹ The `3d` row was measured on Linux with an RTX 4070 laptop GPU (CUDA), not on the
M5 like the rows above, so its timings are not comparable with theirs. On that
machine's CPU provider the same two models take 400 ms (YOLOX-s, per frame) and
610 ms (RTMW3D-x, per person) — about five minutes for a ten-second, one-person clip.

Sizes are the extracted `.onnx` files as they sit in the cache, in binary megabytes —
the figures `ls -lh` and `du -h` print — so the three rows add up to the 464 MB all six
files occupy together. Upstream ships them inside zips, so the transfer itself is
slightly smaller (59 / 138 / 235 MB).

The timings are medians of fifteen warm runs on one 982×670 photograph on an M5, with
the split described below — the detector on the CPU provider, the pose model on
CoreML. Detection is per frame whatever the head count; the pose column is per
detected person. End to end that photograph takes 17 ms on `lite` (2 people found),
58 ms on `balanced` and 114 ms on `performance` (3 people found). Opening the models
costs another 1–3 seconds once per process, before the first inference.

The person detector runs on the CPU execution provider and the pose model on CoreML.
That split is not a tuning choice, though the reason is narrower than "CoreML cannot
load that graph". It loads it — the session is created and reports both providers —
and then raises a rank mismatch on the first `run()`, inside the partition holding
YOLOX's baked-in NMS. Sessions are therefore proved with one throwaway inference on
zeros and demoted to CPU if it fails.

All model weights are Apache-2.0, from the MMPose project.

---

## Architecture

Layers, with the Qt boundary enforced by a test:

```
core/        topology · schema · presets · serialization · H36M mapping ·
             tracking · smoothing · metric 3D lifting · glTF
             no Qt, no onnxruntime — pure data, testable anywhere

media/       reading an image as upright BGR, EXIF applied · reading a video
             by frame index (PyAV, or OpenCV), rotation applied

inference/   ONNX sessions · YOLOX detection · SimCC decoding · weight cache ·
             the worker thread · the offline video pass and its cache —
             no Qt, so it is testable headless

robot/       the Unitree G1: pinned, verified assets · URDF and forward
             kinematics · binary STL · retargeting and the speed check ·
             reference-motion export · the MuJoCo check — no Qt, no OpenGL

gui/         PySide6: canvas · layer tree · preset and person chips ·
             confidence slider · inspector · transport · video and webcam modes ·
             the 3D panel and the G1 panel (pyqtgraph; their geometry is
             built without OpenGL)
```

`import alchemypose` pulls in no Qt at all — the application class resolves lazily —
so the library half runs headless, in CI, and on a machine with no display. The
inference worker is plain `threading`; `gui/bridge.py` is the only place it meets Qt,
and it does so by emitting signals, so nothing on a worker thread ever touches a
widget.

One result structure serves every phase. `PersonPose` carried `track_id` and
`keypoints_3d` fields from the first commit; video filled `track_id` without a schema
change, and 3D will fill the other the same way.

Two policies, on purpose. The worker is latest-request-wins: right for a still and
for the webcam, where a frame nobody is looking at any more is worth dropping. A clip
is the opposite — playback beside a 3D skeleton needs every frame — so video has its
own offline pass that analyses each frame once, in order, and playback then reads the
result by `frame_index` and never waits on a model.

---

## Roadmap

**v1 — single image.** Shipped in 1.0.0; its leftovers closed in 1.1.0.

- [x] COCO-WholeBody 133 topology, render groups, presets
- [x] Result schema with reserved video/3D slots
- [x] JSON and CSV serialization
- [x] COCO → H36M-17 mapping (the seam 3D lifting plugs into)
- [x] Model registry with cached, checksum-verified downloads
- [x] ONNX sessions with the CPU/CoreML provider split
- [x] SimCC decoding and top-down affine cropping
- [x] YOLOX detector and the assembled pose engine
- [x] Inference worker and CLI
- [x] Canvas, layer tree, preset chips, selection
- [x] Confidence: honest 0..1 scores, threshold slider, fade and dashed bones
- [x] Face level of detail
- [x] Export from the window

**v2 — video.** Shipped in 2.0.0.

- [x] Video reading by frame index — PyAV (frame-accurate) or OpenCV — rotation applied
- [x] Offline pass over every frame, cached on disk; play and scrub while it runs
- [x] `track_id` populated: IoU tracking, renumbered by presence
- [x] 1€ smoothing at draw time; stored coordinates stay raw
- [x] Webcam, through the latest-request-wins worker
- [x] `alchemypose video` on the command line
- [x] CUDA, when `onnxruntime-gpu` is installed

**v3 — 3D.** Shipped in 3.0.0.

- [x] RTMW3D as the `3d` preset: the same 133 keypoints plus a depth head
- [x] `keypoints_3d` populated: metric, root-relative, OpenCV axes
- [x] The orbitable 3D panel, on the `threed` extra (never QtQuick3D or QtGraphs)
- [x] Animated, skinned glTF export, y-up at the boundary only

**v4 — the Unitree G1.** Shipped in 4.0.0.

- [x] Unitree's G1 model, pinned and verified, with forward kinematics checked against MuJoCo
- [x] Retargeting onto its 29 joints, inside its limits, with the speed check
- [x] The robot beside the clip and its 3D skeleton, in step, with playback speed

**v4.1 — a robot-motion export to train from.** Shipped in 4.1.0.

- [x] `alchemypose retarget`: `.npz` (named arrays) and Unitree's CSV, from a video
- [x] Root height, heading and optional planted travel, each labelled as an estimate
- [x] Slow-down to fit the motors, with velocities from the final trajectory
- [x] A MuJoCo kinematic check against Unitree's own model (the `sim` extra)

---

## Development

```bash
pytest                        # the whole suite; the GUI half runs headless by itself
pytest tests/unit -q          # core and inference; no display needed
ruff check src tests main.py
mypy
mypy main.py
QT_QPA_PLATFORM=offscreen pytest tests/gui -m gui
pytest tests/integration -m models    # skipped unless weights are cached
ALCHEMYPOSE_BM_GOLDEN=/path/to/golden pytest -m golden   # BeyondMimic export vs Isaac's output
ALCHEMYPOSE_SMPLX_MODEL=/path/to/SMPLX_NEUTRAL.npz pytest tests/unit/test_body_model.py   # your SMPL-X model
```

At the time of writing that is 903 tests. On a machine with the weights cached they
all pass, bar the two that need CoreML and skip anywhere else — measured on Linux,
901 passed and 2 skipped, with `ALCHEMYPOSE_BM_GOLDEN` and `ALCHEMYPOSE_SMPLX_MODEL` set. Two are marked `golden`:
they compare the BeyondMimic export with what BeyondMimic's own converter wrote in
Isaac Lab, from files that are not in this repository; without that variable they skip. Two more check the foot, head,
face and fingertip points on MPI's SMPL-X model itself, which is not in this repository either, when
`ALCHEMYPOSE_SMPLX_MODEL` points at your copy. Twelve are marked `models` — two in `tests/unit`, ten in
`tests/integration` — and check the cache rather than downloading anything, and one
README test compares the stated download size against the cached files, so without
weights (and without the golden files or the SMPL-X model) the same Linux run reports 884 passed and 19
skipped (the extra two of the fifteen weight-dependent ones parse the
cached G1 meshes and play a motion through MuJoCo, which needs them). The robot tests need no network: the G1's URDF is a test fixture,
with Unitree's licence beside it, and MuJoCo's link poses for it are recorded there. The video tests encode
their own clips with PyAV (a `dev` dependency) and never touch a file on disk beyond
`tmp_path`. `main.py` sits outside `src/`, so neither
`ruff check src tests` nor a bare `mypy` reaches it; it needs naming, which is why it
appears twice above.

**`ruff format` is deliberately not used.** The project gates on `ruff check`, and the
formatter would collapse the column-aligned trailing comments the code relies on to
read as tables — the `Space` members, the `PersonPose` fields, the detector's test
rows — into single-space comments. That alignment is doing work, so the formatter is
not, and CI does not run it.

The GUI tests need a Qt platform plugin, not a display: `offscreen` renders into a
buffer, so there is no xvfb anywhere in this project. They do not need that variable
on the command line, though — `tests/gui/conftest.py` sets it itself, at import,
before any widget can be constructed, so a bare `pytest` runs them headless too.
Setting it explicitly is belt and braces, and it is what the CI step does.

CI (`.github/workflows/ci.yml`) runs the test suite on **Python 3.12, 3.13 and 3.14**
— the whole of what `requires-python = ">=3.12"` now claims — and runs `ruff` and
`mypy` exactly once, in a job of their own. Both are static analysers configured
against fixed targets (`target-version = "py312"`, `python_version = "3.12"`), so
they return the same answer whichever interpreter invokes them; three copies of one
answer is not a broader gate, only a longer log. The tests are the part that actually
varies by interpreter, so the tests are the part that gets the matrix.

Nothing on a runner ever downloads weights, so the `models`-marked tests never
actually execute there. They skip, which is a green tick meaning *not exercised*
rather than *passed*.

**It has run, and it passed** — though on the single-interpreter shape this workflow
had until 1.0.0, so read the numbers below as 3.12's. Six runs so far, every one a
push to `main` and every one successful, each finishing in about a minute on
`ubuntu-latest`. The most recent reported `ruff` clean, `mypy` with no issues across
38 source files and then across `main.py`, 289 passed and 2 skipped in `tests/unit`,
179 passed in `tests/gui`, and 10 skipped in the weights-only step. It also printed
`Qt 6.11.2 on platform offscreen`, which is the line worth having: the list of Linux
system libraries further up was derived by reading the PySide6 wheel's ELF headers
rather than by watching a runner install them, and a runner has now loaded the
offscreen plugin with exactly that list present and nothing more.

**The 3.13 and 3.14 legs are new, and have not had a push to run on yet.** What has
been measured for the widened range is local: the full suite under Python 3.14.7, in
a clean virtualenv built from the released dependency set, with the package installed
from a source tree of its own so that nothing resolved back to the development
checkout — 511 passed, 0 skipped, `pytest` exit status 0. Weights were present, so
the twelve `models` tests ran against the real ONNX graphs rather than skipping.
`ruff` and `mypy` were run under 3.14 as well and returned exactly what they return
under 3.12, which is the measurement behind giving them one job instead of three. The
same tree's 1.0.0 wheel installs and runs on 3.14; built with the old `<3.13` ceiling
it does not, and pip says so — `requires a different Python: 3.14.7 not in
'<3.13,>=3.12'` — which is what the ceiling was doing to everyone on a current
interpreter. 3.13 is the gap: no 3.13 interpreter exists on the machine these numbers
were taken on, so that leg is claimed by the matrix and not yet by a run.

What that tick does not cover is the half of the project that needs weights. CoreML,
the timings and the score distributions on this page have only ever been measured on
one Apple-silicon machine.

**The suite used to pass and then abort. It no longer does.** It would die during
interpreter shutdown — `libc++abi: terminating due to uncaught exception of type
std::__1::system_error: recursive_mutex lock failed: Invalid argument`, exit status
134, printed *after* the summary line had gone by. The cause was onnxruntime's
telemetry client, which uploads on a thread of its own; at exit the teardown of its
log manager frees a mutex an in-flight upload then tries to lock. `tests/conftest.py`
now sets `ORT_DISABLE_TELEMETRY=1` before anything imports onnxruntime, which is the
only moment the setting is read. Measured here over 40 runs per arm, interleaved:
0 aborts with it, 4 without.

Run the suite as `pytest -q > out 2>&1; rc=$?` and read `rc` anyway. A pipeline such
as `pytest -q | tail -1` reports the exit status of `tail`, so it would have hidden
that abort entirely for as long as it lasted, and it will hide the next one.

### Releasing

A release is a tag. Pushing `v1.0.0` runs `.github/workflows/publish.yml`, which
re-runs every gate above on the tagged commit and then uploads to PyPI through
trusted publishing, so no API token exists anywhere in this repository. It is the one
irreversible thing here: PyPI never allows re-uploading a version, and yanking a
release does not give its number back. So the tag is spent only after the artefacts
themselves have been read — the tag is matched against the version in
`src/alchemypose/__init__.py`, then against the metadata inside the built wheel and
sdist; the wheel's `Requires-Python` is compared against the one in `pyproject.toml`,
because the string pip enforces is the one baked into the artefact and a wrong range
published there cannot be edited afterwards, only yanked; both archives are searched
for weights, `test-data/`, `docs/` and the test suite; the wheel is checked for a
top-level `main`, because `main.py` is a checkout convenience and not ours to install
into anyone's `site-packages`; and the wheel is installed into a throwaway virtualenv
where each entry point is run and asked its version. That first check reads the attribute with `ast`, the way setuptools'
`attr:` does, rather than reading `project.version` — with the version declared once
and exposed through `dynamic = ["version"]`, that key does not exist here.

The PyPI and Python badges at the top of this file are **static and version-pinned**,
not the dynamic `shields.io/pypi/…` kind. Those proved unreliable: PyPI's JSON API
serves a stale `info.version` for some time after an upload, shields.io caches
whatever it read for three hours, and GitHub's image proxy then caches shields. The
three compound, and the badge showed a version four releases behind. A pinned badge
cannot be stale — and the release fails if either badge stops agreeing with what the
package declares, so it cannot be forgotten either. The Python badge is held to the
whole `Programming Language :: Python ::` classifier list rather than just to the
`requires-python` floor: now that it names a range, checking only its first number
would wave the rest of it through.

---

## Licence

MIT — see the `LICENSE` file in the source distribution.

Model weights are Apache-2.0 from [MMPose](https://github.com/open-mmlab/mmpose)
and are downloaded at runtime, not redistributed here. The Unitree G1 model is
BSD-3-Clause, © Unitree Robotics, from
[unitree_ros](https://github.com/unitreerobotics/unitree_ros); it is downloaded at
runtime, and its URDF alone is copied into `tests/fixtures/unitree_g1/` with that
licence beside it.

[GVHMR](https://github.com/zju3dv/GVHMR) (© Zhejiang University, educational, research and
non-profit use only) is not in this package and is never downloaded by it: `fit-body`
runs the copy you install yourself. Nor are the SMPL and SMPL-X models (© MPI, licensed
for non-commercial research): you download them from MPI and point at them.

The dance clips in this page's pictures are from [Mixkit](https://mixkit.co), under the
Mixkit Stock Video Free License; the videos themselves are not in this repository.
