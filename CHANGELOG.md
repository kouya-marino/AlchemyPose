# Changelog

All notable changes to this project are documented here.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project follows [Semantic Versioning](https://semver.org/).

## [Unreleased]

Nothing yet.

## [5.1.4] — 2026-12-15

What GVHMR did not see is left out, and a clip can be cut to its dance.

### Added

- **`fit-body` records which frames GVHMR saw the dancer in** (`tracked` in the
  `.smplx.npz`). GVHMR holds its person's box still, to the last digit, before its track
  starts and after it ends, and goes on fitting a body there; those held frames are the
  ones it did not see (`gvhmr_runner.tracked_frames`, three or more identical boxes in a
  row). On every clip fitted so far it finds only BOOMPALA's outro (frames 3544–4090,
  from 118.1 s: four tiny dancers in a grid) and the last 11 frames of the Awa Odori men's
  clip (from 52.5 s, the dancer leaving).
- **Those frames have no person** (`BodyMotion.tracked`, `to_frames`): the retarget holds
  the pose there, the export cuts them at either end and fills them in between, as for a
  video; the body's facing and its turn onto the video's 3D are fitted without them, and
  the window does not draw the body there. `retarget` and the window name the lost
  stretches; `retarget --whole-clip` keeps them. `fit-body --force` re-writes a body
  fitted before from GVHMR's cached stages in under a minute, its motion unchanged.
- **`retarget --start/--end`** (seconds) use part of a clip, from a video or a body.

### Measured

BOOMPALA from its GVHMR body: 12 unresolved crossings → 0, slowed 2.14× → 1.19×. The men's
Awa Odori clip from its GVHMR body: 0 → 0, slowed 2.47× → 1.85×, the 5.1.1 last resort no
longer needed there (its 52.8 s crossing was in the lost frames). Bodies without lost
frames, and PromptHMR's (which have no record), retarget as before.

## [5.1.3] — 2026-12-14

A body can be fitted while another program has the GPU, and a folder of clips from the window.

### Added

- **`fit-body` runs all of GVHMR on the CPU** when `nvidia-smi` says less than 1.2 GB of
  the GPU is free, instead of refusing; `--cpu` asks for it on any machine. The GPU is
  hidden from GVHMR (`CUDA_VISIBLE_DEVICES` empty), so nothing it does can reach another
  program's memory; the runner sends GVHMR's CUDA-only calls (`.cuda()` on its models, a
  Lightning module's own, `device="cuda"`, its tracker's device, checkpoints saved from
  the GPU, its timers) to the CPU before importing it. Several times slower: about 9 s a frame on a laptop CPU a training run was also
  using (a 326-frame clip in 49 minutes), plus some 4 minutes to load the models. The window says why it went to the CPU, and who holds the GPU.
- **Body → Fit bodies to every video in a folder…** fits each video in a folder that has
  no body beside it, one after another, carries on past a failure, and says at the end
  how many it fitted, skipped and could not fit; the same item stops the rest.

### Changed

- GPU memory in `fit-body`'s messages has two decimals: "only 1.17 GB free … needs about
  1.2 GB", where 5.1.2 said "only 1.2 GB free … needs about 1.2 GB".
- A GVHMR whose PyTorch sees no CUDA GPU says to fit on the CPU.

### Measured

Still figures under a slight pan: on the second Mixkit clip of the same court (51304) the
camera drifts so that the mural moves 10% of its height; its keypoints span 5% (in both presets) and it is
still left out, the dancer's 34%. No rule change.

## [5.1.2] — 2026-12-14

The dancer, not the wall; the G1 at once on a second open; the skeleton on the body.

### Added

- **Still figures are left out.** A face painted on a wall, a poster or a statue is found
  as a person and is in every frame, so it could take a chip, or even be **P1** and be
  what the G1 followed. A track whose body keypoints stay within `STILL_SPREAD` (8%) of
  its height in the picture for the whole clip is now numbered after everyone who moves,
  gets no chip and is never followed; the JSON export lists it under `still_tracks`. On
  every clip analysed so far only the mural on the new demo clip is caught: dancers move
  15–44% of their height, the mural 4–5%. The only person in a clip is never still, and a
  panning camera keeps a painting's chip, as before. Cached analyses are reordered as they
  are read.
- **Retargets are kept on disk** (`robot/cache.py`, `retargets/` in the cache folder),
  keyed on a hash of exactly what the retarget reads: the person's keypoints on every
  frame, the body's world rotation, lift, hand gap, joints and version. The same clip
  opened again shows its G1 in seconds: 10 s instead of 215 for a 526-frame clip on a
  CPU. The dance and its dense path are kept, before timing; plain `.npz`, no pickle,
  written atomically, an unreadable file a miss. Read back, the motion and its
  BeyondMimic export are identical to a fresh one, array for array.
- **The skeleton drawn with a fitted body is the body's own**, with the head, the
  fingertips and the face's 68 points from the mesh (`body_model.display_points`, the
  landmarks from the model file). The video's 3D slips on hard frames, and the skeleton's
  face could sit on the mesh's chest; *Body → Skeleton from the body* turns it off. The
  retarget reads the same points as before.
- **The README opens on a dance**: one street-dance clip from Mixkit, from its keypoints
  to its fitted body to the G1, as pictures and a GIF, and a second dancer. The clips are
  not in the repository.

### Measured

The demo clip (526 frames) retargeted from its GVHMR body: slowed to 85.8 s from 21.9 s
at 3 rad/s, 2.5 cm median miss, no unresolved crossing; from its video's own 3D, 232.9 s
and six crossings.

## [5.1.1] — 2026-12-11

One more way round for hands that could not get past each other.

### Fixed

- **A stretch still stuck after every retry**, whose straight line really passes a
  hand through the other or into the body, now gets a last resort: the ways round tried
  again with the hands opened to either side and as wide again, accepting steps up to
  `CROSSING_JUMP_LAST_RAD` (0.5 rad, where the rule is 0.2), each checked all along
  rather than at its middle. The speed limit slows the robot through a long step. It
  runs after the retries, so what they do is unchanged, and only where the straight line
  crosses (a straight line already clear stays). The moments are named in both files'
  metadata (`crossing_long_steps_s`).
- **A long clip no longer runs the GPU out of memory in `fit-body`.** GVHMR's HMR2
  feature step put every frame of the clip on the GPU at once, 0.75 MB each: a
  4091-frame clip peaked at 6.01 GB, and a 3-minute one would not have fitted in 8.
  The runner now feeds that model 16 frames at a time, as GVHMR's ViTPose step already
  did: the same features to the bit, and a whole fit peaks at 3.07 GB for any length.
  `MIN_FREE_GB` is 3.8 from that (was 4).

### Measured

The men's Awa Odori clip fitted by GVHMR: 0 unresolved crossings, the hands 3.07 cm
apart at least, nothing touching (5.1.0: one, the arms swapping at 52.8 s, one hand 4.1 cm
into the other). Catch Catch from its video: 15 unresolved instead of 16, slowed 7.04×
instead of 6.38×. This & That from its video, the women's and Catch Catch's GVHMR bodies,
and every array of the four Awa Odori and reference exports: as in 5.1.0.

## [5.1.0] — 2026-12-11

A body for any video: fitted here, by GVHMR, with the user's own install.

### Added

- **`alchemypose fit-body VIDEO|FOLDER…`** and *Body → Fit a body to this clip with GVHMR…*:
  run the user's own [GVHMR](https://github.com/zju3dv/GVHMR) install on a clip and
  write `<name>.smplx.npz` beside it, where the window and `retarget` already look; the
  window loads it when done. GVHMR is never shipped or installed by this package (its
  licence: educational, research and non-profit use only); `inference/gvhmr.py` finds
  it (`--gvhmr`, `ALCHEMYPOSE_GVHMR`, the folder the window remembers, `~/tools/GVHMR`,
  `~/GVHMR`) and runs `inference/gvhmr_runner.py` with its Python, as a separate process
  that reports its seven stages. GVHMR's y-up world is turned z up, the root's
  translation re-derived about the shaped body's pelvis. Folders are fitted video by
  video; a video with a body already is skipped (`--force`), one that fails is reported
  and the rest carry on. `--moving-camera` estimates the camera's turn.
- **The GPU is checked first**, with `nvidia-smi`, before GVHMR touches it: with 4 GB free
  it runs whole on the GPU; with less (another program training, say) ViTPose-H and the
  HMR2 image model run on the CPU and the rest on what is left, the fit capped so that it
  runs short rather than the other program; below 1.2 GB it does not start and names
  the program that holds the GPU. A GPU that runs out mid-fit is said in those words.
- **Stage progress** in the window (`JobProgress.stage`), never over the clip's own
  analysis; the same menu item stops a fit, and what a stopped fit had queued is dropped.

### Robustness

Each video's GVHMR stages are cached by its path, size, time and camera mode (GVHMR
names them after the file alone, so two `dance.mp4`s would have shared them); a run that
fails or is stopped leaves no half-written stage behind; the copy GVHMR reads is turned
upright as the clip is shown (a phone's portrait clip is stored on its side); a clip
named with spaces, `=`, brackets or in any script reaches GVHMR's config parser under a
fixed name; and a linked clip's body is written beside the link that was opened.

### Measured

RTX 4070 laptop beside a 6 GB training run (image models on the CPU): the Awa Odori
women's clip, 1032 frames, 49 min; YENA's *Catch Catch*, 845 frames, 40 min; the GPU's
share at most 0.55 GB, the training unharmed. Catch Catch retargeted from the GVHMR body
against from the video's 3D: slowed 2.44× against 6.38×, unresolved crossings 3 against
16, frames touching 60 against 174. The women's clip from GVHMR against PromptHMR:
17.8 against 16.5 cm RMS from the video's 3D after one rotation, retarget miss 1.1
against 1.3 cm, floor 4.5° against 13.6° from level, hands 31 against 19 cm apart
(median; hers meet overhead), and one unresolved crossing (the left hand at the hip in
the last second, 1.6 cm), where PromptHMR's has none.

## [5.0.1] — 2026-12-11

Feet that can stay on the floor.

### Changed

- **The lift limit goes down to 0** (`--max-lift 0`, `Retargeter(max_lift=0)`; the *Lift*
  box in the G1 panel stopped at 5 cm, the command line at 2): both soles stay on the
  floor, level within `FOOT_LEVEL_M` (2 mm). Below `FOOT_LIFT_PUSH_GAP_M` the push starts
  as soon as one foot is higher at all. Steps become slides and kicks stay down.
- **A leg that must swing round the other** between two clip frames, with no way round
  on the floor, may lift its foot by the least of `FOOT_LIFT_SLACK_M` (0.5, 1, 2 cm) that
  finds one, for that stretch alone, and only under a 2 cm limit. The `.g1.npz` and
  `.bm.npz` metadata name those moments (`foot_lift_slack_s`, `foot_lift_slack_m`) and
  the `.bm.npz` now carries `foot_lift_max_m` too.

### Fixed

- **A stretch the hands could not get round** after the 0.25 s shoulder-first retry now
  tries it alone over 0.15, 0.1, 0.05 and 0.4 s (`HAND_GAP_RETRY_MORE_S`), keeping the first
  that leaves fewer stretches stuck. At 0 cm, the reference clip's 0.25 s window freed
  5.67 s but stuck 5.37 s; 0.15 s frees it alone. The 0.25 s pass runs first, as before,
  so every export it already resolved is unchanged.
- **A move to or from standing slowed through the other hand.** The moves are kept
  apart and then slowed, and slowing samples in straight lines between poses: at the end
  of the women's Awa Odori video, with the feet held level, one sample passed a hand
  2.3 cm through the other. The slowed move is now checked (`Retargeter.hands_too_close`),
  kept apart again and slowed again, up to `STAND_HAND_ROUNDS` times; a move with no
  sample too close is exactly as it was.

### Measured

Four Awa Odori exports at 3 rad/s, 0 cm against 15 cm: the women's and men's videos,
the women's SMPL-X body and the reference clip. At 0 cm the feet stay within 0.18, 0.28
and 0.37 cm of each other on three; on the women's video within 1 cm, for one frame, as
its right leg steps round the left at 2.9 s (0.5 cm allowed). Soles within 4.5°. No
unresolved crossings, the hands at least 3.01 cm apart, nothing touching in MuJoCo but
the reference clip's upper arm against the torso mesh (36 frames, 48 at 15 cm). Slowed
1.95×, 1.88×, 3.71× and 5.54× (1.89×, 1.73×, 3.84× and 4.27× at 15 cm). Every array of all
four 15 cm exports is identical to 5.0.0's.

## [5.0.0] — 2026-12-10

The hands kept apart for a real robot, and a dance performed as many times as wanted.

### Added

- **A hand gap** (`Retargeter(hand_gap=…)`, `retarget` and `retarget-batch --hand-gap CM`,
  default 3; *Hands* in the G1 panel; 0 turns it off). The least distance kept between
  the two hands, surface to surface (`HAND_SPHERES`: the Inspire fingers to 26 cm): a
  margin for the robot's tracking error so that its fingers do not collide, not the
  1.5 cm contact line (`CLEARANCE_M`), which still keeps the arms off the body.
  `keep_hands_apart` gives each clip frame closer than the gap the least arm change that
  opens it — shoulder roll and yaw first, the elbow and shoulder pitch at twice their
  cost, the wrist least (`HAND_GAP_COSTS`), on both arms — smoothed over time and faded
  in from 10 cm (`HAND_GAP_NEAR_M`), so a frame whose hands were further apart is
  exactly as it was. No constant offset. The poses between clip frames keep it too
  (`settle_path`), as do the moves to and from standing (opened sideways first when a
  clip begins or ends with the hands together) and any pose the slowing makes between
  two others. Where no way from one clip frame to the next can be found (once, on the
  women's Awa Odori video, where the lifted 3D swaps the hands' places in a frame), the
  arms around it, over half a second, are opened shoulder-first and wider, and that
  stretch made again. What cannot be fixed is said loudly: a WARNING in the CLI and the
  status bar, with the clip times.
- **Loops** (`robot/looping.py`; `retarget --loops N` or `--duration 10min`, *Loops* in
  the G1 panel). The window `[A, B)` of the slowed dance whose end best matches its
  start — `max |q_B - q_A| + 3 · max |dq_B - dq_A|` over the joints, plus the heading's
  turn, at least 30% of the dance — is repeated with a 0.5 s cosine cross-fade at each
  seam; nothing is cut, so the length is exactly the dance plus `N - 1` windows.
  Standing is added once, at each end, after. A window whose seam steps a joint further
  than the dance itself does, or brings the hands closer than the gap or anything into
  contact, gives way to the next. `--duration` picks the number of loops that comes
  closest. The CLI and the G1 panel say, e.g., `loop 3x: 83.4 s window, total 5 min 37 s
  incl. 2.5 s stand-in, 2.6 s stand-out`; the window plays the looped performance (the
  video jumps back at each seam, "loop seam" in the transport). `--root planted` is
  refused with loops.
- **Export metadata** (`.g1.npz` and BeyondMimic `.bm.npz`): `hand_gap_m`,
  `min_hand_gap_m` (achieved, surface to surface), `hand_gap_frames_fixed`,
  `hand_gap_max_rad`, `hand_gap_max_rad_per_joint`, `hand_gap_max_joint`,
  `hand_gap_max_time_s`, `hand_gap_max_span_s` (when the largest correction fades in
  and out), `hand_gap_widened_s`, `crossings_before_hand_gap`,
  `unresolved_crossing_times_s`; `loops`, `loop_window_s`, `loop_match_rad`,
  `duration_s`. The `.bm.npz` carries `stand_lead_in_s` and `stand_lead_out_s` again.

### Changed

- **On the women's Awa Odori video** (default settings): the hands come no closer than
  3.09 cm (spheres) and 9.4 cm by the points 10-20 cm along each `wrist_yaw_link`
  (2.1 cm in 4.7.0's export), with no unresolved crossing (21 in 4.8.0, up to 6 cm
  deep) and no part touching by the Inspire meshes; 861 clip frames moved, the median
  0.045 rad, nine in ten under 0.16, the most 0.72 rad (the right shoulder's yaw around 29.4 s, where the lifted
  3D swaps the hands). Frames whose hands were more than 10 cm apart are unchanged.
  On her fitted SMPL-X body: 3.0 cm, 10.3 cm, none unresolved (2 in 4.8.0), the median
  0.044 rad, at most 0.33 rad (0.81 rad on one shoulder's roll in a first version).
- **It costs speed:** keeping the hands apart moves the arms, and where 4.8.0 let them
  pass through each other they now go round, which takes time (for a third of a second
  at 28.3 s of the women's video, 60× slower than the clip) — the women's video 2.25× → 3.84×, her SMPL-X body 1.61× → 1.89×, the
  reference clip 2.71× → 4.27×, the men's SMPL-X body 1.37× → 1.60×.
- `--hand-gap 0` exports exactly what 4.8.0 did (every array of the `.g1.npz` and the
  CSV, checked on the women's SMPL-X body).

### Known limits

- Two other tutorial clips keep crossings the gap cannot resolve, reported as above:
  "Catch Catch" 16, "This & That" 4 (both lifted 3D with hands passing through each
  other between frames).
- The arm spheres are coarser than the meshes: on the reference clip the left upper arm
  touches the torso mesh by up to 8 mm for a moment (5.9-6.0 s) the spheres see as
  clear; without the gap it was 31 mm.

## [4.8.0] — 2026-12-10

The feet as a dance needs them: a sole on the floor held level, a raised foot free.

### Changed

- **Sole tilt: 5° for a foot on the floor, none for a raised one** (was 10° for every
  sole). `FOOT_TILT_MAX_DEG` 5, pushed from `FOOT_TILT_PUSH_DEG` 3.5; `tilt_allowance`
  eases the limit away with a cosine as a foot rises from `FOOT_RAISED_FROM_M` (3 cm)
  to `FOOT_RAISED_FREE_M` (8 cm) above the other, so its angle cannot jump as it leaves
  the floor. On the women's Awa Odori clip the 10° rule held the kicking foot at its
  limit in 58% of frames, the foot on the floor never. Across seven exports the steepest
  sole on the floor went from 8.9-9.5° to 4.4-4.5° (one in-between frame inside an
  unresolved crossing, which is never settled, at 7.5°). A raised foot now follows the
  dancer, and the motion is slowed more for it: 1.37× → 1.61× (women's SMPL-X), 1.22× →
  1.37× (men's SMPL-X), 2.01× → 2.25× (women's video).
- **A body found beside its clip is followed by the G1** (*G1 follows the body* ticked
  for it; untick it for the video's own 3D).

### Added

- **The foot-lift limit is a setting:** `Retargeter(max_lift=…)`, `retarget` and
  `retarget-batch --max-lift CM` (default 15), and *Lift* in the G1 panel, which
  retargets once the value has settled. The export's `foot_lift_max_m` records it, and
  `foot_tilt_applies_to` the tilt rule. With 25 cm the women's kick reaches 21.7 cm
  (14.4 cm at 15).

### Fixed

- **A raised foot held still was planted** (fitted bodies): at the top of a kick a foot
  is still but held up, and planted it was levelled as if it stood (7% of the women's
  kick frames). In a world with z up, a foot more than `PLANT_RAISED_M` (5 cm) above the
  other is never planted (0%).

## [4.7.0] — 2026-12-10

The fitted body in the window, and a G1 that faces forward from it.

### Added

- **Body menu.** *Load SMPL-X body for this clip…* (the motion, and once a session the
  user's SMPL-X model), *Show the body in 3D*, *G1 follows the body*, *Remove the body*.
  The body is drawn in the 3D panel at the clip frame on screen, see-through, with
  two-sided lighting baked into its vertex colours, over the skeleton of the person the
  G1 follows. It is turned onto the video's 3D by one proper rotation for the clip
  (`gui.body.fit_rotation`, fitted on shoulders to ankles, hips centred; the RMS miss is
  in the status bar: 19.8 and 16.5 cm on the two Awa Odori clips, most of it RTMW3D's own
  depth); with no 3D to fit, it faces the viewer. Refused at another frame rate; dropped
  when a file is opened or the webcam starts. Following it retargets the G1 from the body
  (track 0, its own world), and the window's G1 exports then give the body's file as
  their `source`.
- **The training URDF is asked for once and remembered** (`alchemypose.settings`: a
  `settings.json` of paths in the user's config folder, `ALCHEMYPOSE_CONFIG_DIR` to move
  it). The BeyondMimic export asks the first time, checks the file is a training robot,
  and then just saves; *Export → Training URDF for BeyondMimic…* changes it,
  `ALCHEMYPOSE_TRAINING_URDF` overrides it, and `retarget --beyondmimic` uses it when
  `--training-urdf` is left out. A SMPL-X model chosen in the window is remembered the
  same way. The files are pointed at, never copied into the package. The tests get a
  settings folder of their own each.
- **A body saved beside its clip is loaded with it**: `dance.smplx.npz` next to
  `dance.mp4` (a file or a link), once the analysis is in, with no dialog when the
  model is found; the status bar says it was found beside the clip, or that the model
  was not found.
- **A progress bar for long jobs** (`gui.progress.JobProgress`): the clip's analysis, the
  G1's retarget, loading the G1 or a body, at the right of the status bar, with frames
  done, percent and time left; until now the analysis showed only a small
  "analysing n/N" beside the transport.
- **`alchemypose --verbose` / `-v`**: each of those steps logged to the terminal at each
  tenth and at the end, with its time.
- **The SMPL-X model is found by itself** (`core.body_model.find_model`): the file or
  folder named by `ALCHEMYPOSE_SMPLX_MODEL`, `body_models/smplx/` in the working folder,
  or `~/body_models/smplx/SMPLX_NEUTRAL.npz`. `retarget --body-model` is then optional,
  and the window asks only if it is in none of them. `.gitignore` now ignores
  `/body_models` (folder or link) and `*.pkl`, so a model kept in the repository is never
  committed; the package was already built from `src/` alone (checked: no model file in
  the wheel or the sdist).
- `core.body_model.skin_frame`: one frame's mesh by blended joint matrices, 0.6 ms for
  SMPL-X's 10,475 vertices, the same as `skin`.
- `gui.view3d.geometry.hips_at`, `Skeleton3DView.set_body` / `last_body`,
  `RobotController.retarget(..., to_world=...)`.

### Fixed

- **4.6.0's SMPL-X G1 faced wherever the fit's x axis pointed** — 163° from forward on the
  men's Awa Odori clip, 135° on the women's. The body's world is now turned about the
  vertical so that its median facing is forward (`core.body_model.facing_world`), as a
  video's is; root yaw from SMPL-X is now −0.8° and −3.2° against 1.6° and −16.6° from
  the video. The joint angles are the same to float rounding (a median of 4e-9 rad; 58
  of 1032 frames of the women's clip settle an arm on a different near-equal solution).

## [4.6.0] — 2026-12-10

A fitted SMPL-X body as the source, in place of the video's own 3D.

### Added

- **`alchemypose retarget smplx.npz --body-model PATH`**: the G1 retarget, slow-down
  and every output (`--npz`, `--csv`, `--beyondmimic`) from SMPL-X parameters, such as
  the `smplx.npz` PromptHMR's pipeline writes. `--body-model` is the user's own
  `SMPLX_NEUTRAL.npz` (or its folder): MPI's licence forbids redistributing it, so it is
  not in the package, and nothing imports the `smplx` package (same licence).
- **`core.body_model`**: `BodyModel.load` reads the model's plain arrays with
  `allow_pickle=False` and refuses the `.pkl`; `BodyMotion.load`; `pose` (forward
  kinematics), `skin` (linear blend skinning, no pose correctives), `wholebody` (55
  joints and six foot vertices onto COCO-WholeBody: body, feet, hand roots and finger
  joints scored 1, face and fingertips 0) and `to_frames`.
- **`Space.WORLD_M`** (metres, gravity-aligned, z up). `foot_plant` measures such a
  person's feet by their speed in the world, in torso lengths, instead of in the image.
- **`Retargeter.retarget(..., to_world=...)`**: a source already in a gravity-aligned
  world passes its rotation instead of having up estimated (a dancer leaning forward all
  clip tilts the estimate).
- Tests on a synthetic stand-in model (SMPL-X's joint tree, a made-up T-pose), and one
  on the real model when `ALCHEMYPOSE_SMPLX_MODEL` points at it.

### Measured

On two Awa Odori tutorial clips, from RTMW3D → from PromptHMR's SMPL-X, exported at
3 rad/s, MuJoCo with the Inspire-hand model: men's median miss 4.0 → 2.3 cm, knees
bent 51° → 80° (GMR from the same SMPL-X: 78°), slowed 1.66× → 1.22×, frames touching
0 → 0; women's miss 5.1 → 1.6 cm, slowed 2.01× → 1.37×, frames touching 24 → 2. Each
joint correlates with GMR's same-side joint (0.95–1.00 for hip pitch, knee, shoulder
pitch and roll), not the other side's. From a video, every output is identical to
4.5.0's (three clips).

## [4.5.0] — 2026-12-10

The G1's legs: kept out of each other, and never wound round.

### Fixed

- **A leg wound round at the hip.** The G1's hip yaw turns 158° each way. On an Awa
  Odori clip, a lifted foot read toes backwards (heel-to-toe 116–150° from forward at
  13–14 s) turned the right hip round to that limit over ten frames; the knee, no longer
  able to bend forwards, stayed locked at −5° for most of the remaining 40 s while the
  dancer's was bent. The retarget now holds hip yaw to a person's range
  (`HIP_YAW_OUT_DEG` 60, `HIP_YAW_IN_DEG` 45; the SMPL-X fit of the same clip stays
  within 36), and a frame whose knee or hip yaw is at a limit is solved again from the
  legs at rest, keeping the legs only if clearly closer — as the shoulders already were.
  Knee locked straight: 28% → 2.6% of the men's clip, 9% → 2.6% of a street-dance clip.
- **Legs through each other.** Nothing kept them apart: in the women's "knees inward"
  step the knees and thighs went up to 8.4 cm into each other in 37% of frames.
  `LEG_SPHERES` (thigh, shin and foot, fitted to the leg meshes) are now kept apart,
  left from right, pushed along the pelvis's left-right axis by hip pitch and roll only
  (along the line between the spheres the push turned round once a knee passed the
  other's centre and drove the legs on through each other; with the knee free to help, a
  leg escaped by folding to 110° for a frame). And knee and ankle targets that cross are
  opened sideways to the gap the robot's legs keep (`LEG_TARGET_GAP_M`): a crossing
  target left in place was reached by turning the thighs out, feet in. Exported and
  checked in MuJoCo with the Inspire-hand model, frames with the legs touching:
  210 → 0 (men's clip), 818 → 0 (women's).

### Changed

- `Retargeter.intrusion(q, legs=False)`: the arms, as before; `legs=True` counts a leg
  against the other leg as well. The arm decisions use the arms alone.
- Arm contacts move with the legs where an arm reaches across the chest (frames touching
  on three street-dance clips: 26 → 39, 194 → 164, 101 → 116); the reference clip is
  slowed 2.88× instead of 2.70× to reach 3 rad/s.

## [4.4.1] — 2026-12-10

Faster, with the same output, and many clips at once.

### Changed

- **Retargeting is 3× faster, to the bit.** The solver called numpy's `cross` 720,000
  times on the 300-frame reference clip, at ~18 µs of argument handling each: half its
  time. Its 3-vector products, the Jacobian rows, the keep-out rows and forward
  kinematics now do the same arithmetic in the same order in fewer, cheaper calls
  (constants per joint precomputed; row sums in the order a 1-D dot sums them, since
  BLAS rounds differently). Reference clip: 28.2 s → 9.2 s; a 1032-frame clip
  151 s → 62 s. Every array of the `.npz`, the CSV and the BeyondMimic file is
  identical to 4.4.0's.
- **All frames at once** where frames are independent: `Robot.forward_batch`,
  `Retargeter.sole_heights`, the export's soles, and `robot.bodies.body_states`
  (3.0 s → 0.05 s for 1529 frames), bit-identical per frame.
- **Analysis overlaps the detector with the pose model.** The next frame's people are
  found on a worker thread while the pose model reads this frame (onnxruntime releases
  the GIL): 28.0 → 23.5 ms a frame on an RTX 4070 laptop, every keypoint the same.

### Added

- **`alchemypose retarget-batch VIDEOS|FOLDERS --out DIR [--jobs N]`**: one
  `<name>.g1.npz` per clip. Analysed one at a time on the GPU, retargeted in parallel
  processes; a failing clip is reported and the rest go on (exit code 1 at the end).
- **`--det-interval N`** on `retarget`: the detector every N frames, the others cropped
  from the frame before (opt-in, since it changes the analysis; 2 is a further ~13%).

### Fixed

- The 4.4.0 entries here and in `versions.md` gave the release date as 2026-12-08; it
  was released on 2026-12-10.

## [4.4.0] — 2026-12-10

The G1 reference can be written as BeyondMimic's training file directly, with no
Isaac Sim step.

### Added

- **BeyondMimic's training `.npz`, with numpy.** `export.beyondmimic_arrays(reference,
  training_urdf)` and `export.save_beyondmimic_npz(...)` write what BeyondMimic's
  `train.py --motion_file` reads: `fps` (int64 `[50]`), `joint_pos` / `joint_vel` in
  Isaac Lab's joint order, and for its 30 bodies `body_pos_w` (link frames),
  `body_quat_w` (w x y z), `body_lin_vel_w` (centres of mass) and `body_ang_vel_w`,
  float32 — plus `joint_names`, `body_names` and a JSON `metadata` (source, input fps,
  slow-down, root mode, the training URDF's name and SHA-256, the resampled `standing`
  mask). Resampled to 50 Hz by `csv_to_npz.py`'s rule in float64 with a true slerp;
  body velocities as PhysX propagates them, the root's linear velocity applied at the
  pelvis's centre of mass. New module `robot.bodies` (Isaac orders, merged centres of
  mass, Shepperd's quaternion, SO(3) rates, body states).
- **CLI:** `alchemypose retarget --beyondmimic PATH --training-urdf PATH`.
  `--beyondmimic` needs `--training-urdf`; there is no fallback to the pinned model,
  which has no Inspire hands. A URDF missing any Isaac joint or body is refused before
  the analysis runs (`TrainingAssetError`).
- **Window:** *Export → G1 motion for BeyondMimic (.npz)…* asks for the training URDF
  each time (the app has no settings store), then where to save.
- **Tests** against BeyondMimic's own output (marker `golden`, files from
  `ALCHEMYPOSE_BM_GOLDEN`, skipped without it; the files are not in this repository),
  and fixture-free ones: the joint permutation, the frame count, a still pose, a root
  spinning about z, a root travelling and turning about all three axes, a refused URDF.

### Measured

Against BeyondMimic's converter in Isaac Lab 2.3.2 / Isaac Sim 5.1, on a 918-frame
clip (1529 frames at 50 Hz). On its own 50 Hz inputs, max error: joint_vel 1.7e-7 rad/s,
body_pos_w 7.9e-7 m, body_quat_w 2.5e-6, body_lin_vel_w 4.7e-6 m/s, body_ang_vel_w
7.0e-6 rad/s. End to end from the CSV, max / median: joint_pos 6.2e-6 / 4.5e-8 rad,
joint_vel 2.2e-4 / 1.9e-6 rad/s, body_pos_w 8.6e-4 / 8.2e-8 m, body_quat_w 3.2e-3 /
8.9e-7, body_lin_vel_w 2.2e-2 / 1.3e-6 m/s, body_ang_vel_w 8.0e-2 / 5.1e-6 rad/s — the
maxima are BeyondMimic's float32 resampling, which this does not copy.

## [4.3.1] — 2026-12-08

### Fixed

- **A dancer's distance from the camera no longer changes which feet count as
  planted.** `foot_plant` measured a foot's speed on screen in the clip's *median*
  torso length, so a dancer far from the camera — small on screen — had feet that
  read slower than they were, and a stepping foot could be taken as planted (held
  flat and still); near the camera, the opposite. It now uses the dancer's torso
  length at that moment, averaged over a quarter second either side
  (`PLANT_SCALE_S`). The robot's limbs were never affected: they take only the
  dancer's directions, laid on the G1's own fixed lengths.

### Measured

On the three clips, where the dancer's size on screen varies ±7–23%: planting
changes on 8 of 300 frames of the reference clip and none of the others; frames
touching 14 → 11 of 300 on the reference clip, 51 of 845 and 74 → 71 of 1307 on the
others; speed, soles and feet unchanged (3.0 rad/s, ≤ 9.6°, ≤ 10.5 cm).

## [4.3.0] — 2026-12-08

The G1 now moves at a speed a real robot could keep, and the clip slows to match;
its arms and Inspire hands are kept out of its whole body and of each other; and
its feet stay steady.

### Added

- **A speed limit, and the clip at the robot's pace.** One limit for every joint
  (default 3.0 rad/s, never more than half a motor's rated speed). Wherever the
  dancer moves faster, the clip is stretched until no joint is over the limit, and
  in the window the video is slowed with it: the timeline is the robot's, and the
  time label shows the clip's clock, the G1's, and how slowly the clip runs there.
  *Where fast* (default) stretches only where needed, eased over a quarter second;
  *whole clip* stretches evenly. The limit and the choice sit above
  the robot panel; changing them re-times at once. New module `robot.timing`
  (`speed_caps`, `fit_speed`, `stretch_motion`, `clip_frames`).
- **The poses between frames.** Slowed, the robot passes through every pose
  between two video frames, and a straight line between them can take an arm
  through the body. `Retargeter.dense_path` splits steps larger than 0.05 rad and
  keeps each in-between pose clear, in order; a step it cannot resolve stays
  straight and is counted.
- **Inspire hands.** The hands kept clear are the Inspire RH56DFQ (fingers open,
  fitted to Unitree's own Inspire-hand collision meshes at the pinned commit), 26 cm
  from the wrist with the thumb out; `Retargeter(hands="rubber")` /
  `--hands rubber` for the stub hand.
- **The whole arm, the head and the other arm.** The shoulder, upper arm, forearm
  and hand are kept out of the torso, the head, the hip joints, hips and thighs, and
  out of the other arm (both arms make way). `Retargeter.settle` does it for a
  finished pose; `clear_of_body` is kept as its old name.
- **Steady feet.** Each sole within 10° of level, neither foot more than 15 cm above
  the other (`FOOT_TILT_MAX_DEG`, `FOOT_LIFT_MAX_M`); the ankle levels first, the
  leg (never hip yaw) where the ankle is at its limit. The standing moves keep it
  too.
- **CLI:** `alchemypose retarget --max-speed 3.0 --stretch local|even --hands
  inspire|rubber`.
- **Export:** `clip_time` per frame (the moment of the video shown); metadata
  `max_speed_rad_s`, `stretch_mode`, `slowest`, `peak_speed_rad_s`, `hands`,
  `foot_tilt_max_deg`, `foot_lift_max_m`, `unresolved_crossings`,
  `unresolved_crossing_depth_m`. Files from before 4.3.0 load with `clip_time` =
  `times`.

### Changed

- `build_reference(slowdown="auto")` now fits the speed limit (`max_speed`, default
  3.0 rad/s) as well as the motor budget, locally by default (`stretch="local"`).
  The window's export uses the window's limit.
- The robot's motion in the window, and the default export, are 2.7–4.1× longer than
  the dance on the three clips measured, at 3.0 rad/s. `--max-speed 0` keeps the
  clip's pace (motor budget only).
- `speed_report` takes `max_speed`; `SpeedReport` gains `allowed` and `max_speed`.
- `robot.stand`'s moves take `max_speed` and a `settle` function; they are kept
  within the same limits as the dance and slowed where that needs it.
- The transport no longer suggests a slower playback rate: the timeline itself is
  slowed.
- The CLI's median miss is per clip frame, not per (repeated) robot frame.

### Measured

On three clips, dance alone, with Unitree's Inspire-hand model in MuJoCo (4.2.0 at
its frames; 4.3.0 at every pose passed through, by video frame): frames touching
78 → 14 of 300 (deeper than 1 cm: 63 → 4) on the reference clip, 343 → 51 of 845
(183 → 31) on a dance tutorial, 297 → 74 of 1307 (187 → 9) on a third; none in the
standing moves. Peak joint speed 3.0 rad/s; soles within 10° (from up to 39°, 27°
and 85°); feet lift at most 10.5 cm. Median miss per clip frame 2.9, 4.6 and 3.2 cm
(from 2.75, 4.53, 3.09). Still open: the upper arm grazing the chest by about 1 cm,
and unresolved crossings — 1, 34 and 10 steps, up to 10 cm deep for a moment on the
tutorial clip.

## [4.2.0] — 2026-12-08

The G1 starts standing and ends standing, and the robot panel can show what the
robot was asked to do beside what the dancer did.

### Added

- **A stand-up into the clip and a return out of it.** Before the first frame the
  G1 holds mjlab's standing pose (`KNEES_BENT_KEYFRAME`, the pose mjlab starts
  every G1 from) for 0.5 s and moves into the dancer's first pose; after the last
  frame it moves back and holds again. Each move follows a minimum-jerk curve
  (still at both ends), timed so no joint passes half its rated speed — the
  dance's own budget — and lasts at least 1 s. In the window the timeline grows
  by those moves and the picture holds the first or last frame; the time label
  says *G1 standing up* / *G1 back to standing*. Frames before the person is
  first seen hold the first solved pose instead of the all-zero one. New module
  `robot.stand`.
- **The same in the export.** `build_reference(stand=True)` (and `alchemypose
  retarget`, unless `--no-stand`) adds the moves to the reference, marks them in
  a new `standing` array in the `.npz`, and records the pose, its source and the
  lead-in/out lengths in `metadata`. The clip's frames are unchanged. Files
  written before 4.2.0 read with no standing frames. The window's export writes
  the dance as retargeted, with the export's own stand-up, never the display copy.
- **Dancer and target skeletons over the robot.** Two toggles above the robot
  panel: the dancer's 3D skeleton as seen (grey, at their own size, hips on the
  robot's) and the targets the solve aimed each robot point at (orange — the
  dancer's directions on the G1's limb lengths). A robot limb off its orange line
  could not get there. `RobotMotion` gains `targets` and `human`, recorded per
  frame by `Retargeter.retarget` and carried through smoothing, retiming and
  trimming.

### Measured on the reference clip

- Moves: 1.5 s in and 1.5 s out (0.5 s hold + the 1 s minimum: the G1's motors
  are fast enough that no move needed longer). No self-contact during them; the
  joint change where a move meets the clip is at most 0.03 rad per frame against
  a median 0.1 within the dance.
- The clip itself is as in 4.1.2: median miss 2.7 cm, peak 43% of motor speed,
  22 frames of upper-arm-at-shoulder contact in MuJoCo, 0 range violations.

### Known limits

- The moves are kinematic and in joint space. When the dance starts or ends in a
  stance wider than standing, the feet slide to it (up to 9 cm on the reference
  clip's return) rather than step.
- The target skeleton is what the solve aimed at before the trajectory was
  smoothed and pushed clear of the body, so a small gap between the orange line
  and the robot can be the smoothing, not a miss.
- The dancer skeleton is drawn at the dancer's size, so a taller dancer's feet
  sit below the floor.

## [4.1.2] — 2026-11-30

The G1's arm no longer goes through its own body. Reported on the reference
clip: at 5.3–6.1 s, as the dancer swings their left arm across their chest, the
G1's left elbow and forearm sank up to 10 cm into its torso and its hand into
its hip (49 frames with an arm inside the body, 37 of them by over 1 cm,
measured with Unitree's MuJoCo model and the visual-only rubber hands made
solid). Now none. A clip is analysed again on first open, as on every version
change; the analysis itself is unchanged.

### Fixed

- **The arms are kept out of the body.** On the G1's shorter arms and 15 cm-deep
  chest, the dancer's arm directions point *into* it: the elbow's own target lay
  5 cm inside the torso at 5.7–5.9 s, and nothing kept it out. The torso,
  pelvis, hips and thighs are now rounded boxes fitted to the collision meshes
  (`BODY_SHAPES`), each forearm and hand a chain of spheres (`ARM_SPHERES`), and
  a sphere within 1.5 cm of the body is pushed away by its arm's joints,
  fading in before contact. A hand is pushed by its wrist alone, as for its
  target: by the whole arm, a hand turned to the chest swung the arm round
  behind the back. A frame takes up to 40 iterations while an arm is still in
  (12 otherwise), and after the trajectory smoothing any frame it left in —
  averaging two clear poses can pass through the body — is moved out by the
  least change of the arm's joints (`Retargeter.clear_of_body`).
- **The torso follows the dancer's turn.** The elbow and wrist targets hang from
  the robot's current shoulder, so they turn with its waist, but the solver
  levered the waist's effect on them from the waist joint, as if the targets
  stood still. An arm that could not reach its target yawed the torso towards
  it, carrying the target along: at 5.67 s the G1's chest faced +13° against
  the dancer's −55°, and swung 37° in the next frame. The lever is now the arm's
  anchor; every target's Jacobian is checked against finite differences of its
  own miss. The robot's torso now tracks the dancer's to within a few degrees
  through the turn, and the G1's left wrist is in front of its torso by 7–28 cm
  through the move, where 4.1.1 had it 1–3 cm ahead of the torso's *centre* —
  inside the chest, whose front is 8.4 cm ahead of it. (4.1.1's "in front"
  count measured against the centre.)
- **An arm joint is held to half its motor's rated speed** from frame to frame
  (`ARM_SPEED_LIMIT`, `limit_speed`), held back and catching up; a frame
  without the person holds the pose as held back. An arm kept out of the body
  cannot take the short way through it, and on the clip a shoulder twist blocked
  behind the chest unwound in a single frame, at 46–61% of motor speed,
  depending on the keep-out settings. Smoothing averages neighbouring frames and
  cannot make a step larger, but the final push out of the body comes after
  both and can: 51% at one clearance setting below.
- A random test pose for the round-trip retarget test is now drawn clear of the
  robot's body; one seed had both elbows through the torso, which no G1 can do.

### Measured on the reference clip

Through the product's smoothing, against 4.1.1: forearms and hands in the body
in 0 frames (49); MuJoCo self-contact frames 22 (67), all the upper arm meeting
the torso at the shoulder, up to 3.1 cm into the convex hulls; median miss
2.75 cm (2.66), 95th percentile 7.95 cm (7.83); fastest joint 43% of motor
speed (45%); planted soles unchanged (0.1° median). The arm stayed out of the
body, and within the speed budget, across keep-out clearances of 0.8–1.5 cm and
weights of 20–100, except a 51% wrist-pitch peak at 1.8 cm; at 2 cm the wrist
slips behind the torso for three frames, so the clearance is not to be raised
on its own. The retarget takes about 25% longer.

### Known limits

- The upper arm near the shoulder is not kept out of the torso (above).
- The arms are not kept apart from each other, nor the legs; none touched on
  the clip.
- From 5.0 s to 5.6 s the G1's left arm still holds a shoulder twist (yaw near
  −2.5 rad, elbow straight), carried in from frames where the wrist was barely
  seen; it now unwinds as the arm crosses, rather than after.
- The hips still keep RTMW3D's mirrored depth order through the turn (4.1.1).
  With the torso now following the dancer, the waist turns up to 85° against
  the mirrored pelvis there (53° in 4.1.1, when the torso lagged); the exported
  root yaw is still off by as much.
- The 4.1.1 limits on feet, panning cameras and photographs are unchanged.

## [4.1.1] — 2026-11-30

Two retarget bugs reported on the reference clip, both fixed. A clip analysed
by 4.1.0 is analysed again on first open (the cache is keyed on the version, and
the turn correction is part of the analysis).

### Fixed

- **A turn read in mirror no longer puts a forward arm behind the back.** At
  5.5–6.0 s the dancer turns side-on and swings her left arm across her chest;
  RTMW3D placed her left shoulder 0.5 m *behind* the right — the turn mirrored,
  flickering to the right reading for single frames — so the 3D skeleton's arm,
  and the G1's, went behind her back. A side-on body looks the same in one image
  whichever way it turned, but which way the toes point across the image needs
  no depth. New `core.lifting.unmirror_turns`, run over each tracked person after
  a video's analysis (and per person, per frame, for a photograph or the
  webcam): where the
  torso faces one way and both feet point the other — a twist of 70° or more,
  past any pose; an ordinary 40° counter-twist is left alone — the shoulders
  swap depth about their midpoint and each arm and hand moves with its
  shoulder; the head, hips and legs are untouched. The correction is carried up
  to 0.2 s into neighbouring frames that keep the same mirrored reading, which
  covers the frames where the feet cannot judge. On the clip it acts on frames
  162–181 and nowhere else. Through the move the skeleton's left wrist is in
  front of the chest in 16 frames of 16 (4 in 4.1.0), and the G1's in front of
  its torso in 16 (1 in 4.1.0) — see the known limits for how far.
- **The G1's arm no longer stays wound up after reaching past its range.** With
  the arm now correctly across the chest — further than the G1's shoulder roll
  goes — the solver, starting each frame from the last, pinned the shoulder at
  its limits and stayed there for over a second after her arm came down. When a
  shoulder joint is at a limit, the frame is also solved from the arms at rest,
  and that answer kept if clearly closer (by 15% and 1 cm; taken whenever merely
  closer, it flipped between near-equal poses at 64% of motor speed).
- **Feet planted on the floor are flat.** The G1's soles slanted wherever the
  dancer stood — a median 22° on the clip, over 5° in 98% of planted frames;
  now 0.1°, and 3%. Causes, in the order found: nothing set the foot's roll
  (heel and toe lie on one line; two sole-edge points now do); its pitch copied
  the model's foot keypoints, which put the toes about 9° under the heel on a
  flat foot — that slope is now measured on the clip's planted feet and taken
  out of every foot (`foot_bias`), and a moving foot's pitch is capped at 30°
  (pointing at the camera mid-step, the lifted foot asked for up to 87°); the
  foot's points hung from the human's ankle, so wherever the robot's ankle could
  not be exactly there the foot turned to make up the distance — they now hang
  from the robot's ankle and set only its angle; and a foot that is still in the
  image (`foot_plant`, from 2D speed — under a low camera the nearer foot always
  lifts lower, so height cannot tell) is held level by the whole leg, so a
  stance wider than the ankle's ±15° of roll narrows a little instead of
  standing the robot on the edge of its foot.
- **The solver no longer loses a correction to a joint at its limit.** Each
  step was solved as if there were no limits and clipped afterwards, so a
  correction given to a joint already at its limit was discarded and no other
  joint took it up — why a wide-stance sole stayed tilted at any weight. Leg
  joints a limit stops are now taken out and the step solved again. Not the
  arms: freed the same way, an arm past the shoulder-roll limit detoured
  overhead.
- The retarget's reported miss counts only what is asked for (a planted foot's
  heading is not): 2.7 cm median on the clip.

### Known limits

Measured on the reference clip, through the same keypoint smoothing as the
window and `alchemypose retarget`:

- From 5.1 s to 5.9 s the G1's left arm holds a twist (shoulder yaw near
  −2.4 rad, elbow straight) carried in from frames where the wrist was barely
  seen; 4.1.0 had it too. Its wrist is now in front of its torso through the
  move (16 frames of 16, against 1), but only 1–3 cm, where the dancer's
  reaches 10–28 cm. Re-solving on a twisted shoulder shortened it but added a
  56% speed spike, so it waits for a twist-aware arm solve.
- The hips keep RTMW3D's depth order through a mirrored turn, so the pelvis
  faces the old way for about half a second and the waist twists ~50° to make
  up the chest; the exported root yaw is off by as much there.
- A planted sole is level, but not always down: 24% of planted samples hover
  more than 2 cm (33% in 4.1.0), where the two legs lift to different lengths.
- A foot is planted by its speed in the image, so a panning camera unplants it.
- A photograph has no motion to tell a planted foot by, and too few feet to
  measure the bias, so a single image's G1 keeps the model's foot angle.
- A foot mid-step near the floor still tilts with the dancer's foot as the model
  reads it (capped at 30°), and the export's smoothed root height lets such a
  toe dip up to 1 cm under the floor (MuJoCo check: −1.0 cm, at 0.8 s).

## [4.1.0] — 2026-11-27

v4.1 — reference motion to train a G1 policy from, and a corrected retarget.

### Added

- **`alchemypose retarget`**: video → `3d` analysis → G1 retarget → reference
  motion, as a named-array `.npz` and as Unitree's 36-column CSV (quaternion
  xyzw, URDF joint order), with BeyondMimic's conversion command printed beside
  it. The Export menu writes the same from the G1 on screen.
- **`robot.export`**: trimming to the frames the person is in, interior gaps
  interpolated and flagged; root height on the floor, heading-only orientation,
  and `fixed` or `planted` travel, each labelled as an estimate; slow-down to a
  speed budget; velocities from the final trajectory; foot contacts; a metadata
  record of everything that made the file. Both quaternion orders were checked
  against Unitree's own published data through their MuJoCo model.
- **`robot.simcheck`** and the `sim` extra (MuJoCo): plays a reference through
  Unitree's MJCF kinematically and reports FK agreement, the lowest point,
  self-contacts and range violations (`--check`).

### Fixed

- **A neutral human no longer comes out knock-kneed.** Limbs started at the hip
  and shoulder joints, but the G1's rest thighs and upper arms slant outwards, so
  a straight human limb pulled the robot's inwards: ankles 0.11 m apart against
  0.24 m at rest, ankle roll pinned at its limit. Limbs now start from points
  above the rest knee and elbow. On the reference clip, ankle-roll pinning fell
  from 85% of frames to 17–38%; the 4.0.0 README blamed the dancer's stance,
  which was wrong, and is corrected.
- **A hand or foot target moves only its own joints.** A hand the regularised
  wrists cannot point dragged the whole arm instead — 13° of forearm error on a
  pose the robot can make.
- **The floor height uses all four sole corners.** With the ankle rolled, the
  sole's edge dips below its centreline; MuJoCo put a centreline estimate 4.3 cm
  under the floor.

## [4.0.0] — 2026-11-27

v4 — the Unitree G1. A major version for a new package (`alchemypose.robot`) and
a new panel; nothing earlier moved.

### Added

- **`alchemypose.robot`**, Qt-free: Unitree's `g1_29dof_rev_1_0` model (BSD-3)
  pinned to one `unitree_ros` commit and fetched at runtime with a SHA-256 per
  file; a URDF reader and forward kinematics that agree with MuJoCo's to
  10⁻¹⁵ m; a binary STL reader.
- **Retargeting** (`robot.retarget`): each human limb rebuilt on the robot's own
  link lengths, the torso and feet matched as rigid frames, solved by damped
  least squares inside the joint limits, warm-started per frame, with targets
  that fade in with confidence. The elbow is stopped at straight (the G1's
  travels past it, and the solver found a mimic there); shoulder twist is held
  as the human arm straightens; the pelvis heading is 1€-smoothed; the joint
  trajectories get a 50 ms zero-phase low-pass. On the reference clip: median
  2.9 cm from target, fastest joint at 43% of its rated speed.
- **A speed check** against the URDF's velocity limits, and `retime` to slow a
  motion until it fits.
- **The G1 panel** beside the 3D skeleton, posed in step with playback, from
  Unitree's meshes with lighting baked in; a **G1** toolbar toggle; a playback
  **speed** box that drops to a rate the robot can follow.

## [3.0.0] — 2026-11-27

v3 — 3D. A major version because `PersonPose.keypoints_3d` is now filled and the
models table gained a preset; nothing a 2.x reader used moved.

### Added

- **The `3d` preset: YOLOX-s + RTMW3D-x.** The same 133 keypoints in the same order,
  plus a depth head. The weights are a third-party ONNX export of MMPose's
  Apache-2.0 checkpoint, pinned to a commit and verified by SHA-256 like the rest.
  Depth is decoded exactly as MMPose's `SimCC3DLabel` does — checked by the
  predicted root landing at 0.00 ± 0.01 m on real frames — not as rtmlib does.
- **`keypoints_3d` is populated** (`core.lifting`): metres, root-relative, OpenCV
  axes. Pixel offsets become metres from a 0.5 m shoulder-to-hip assumption solved
  against the torso's own depth extent, so a lean towards the camera is not read as
  distance.
- **An orbitable 3D panel** beside the picture, drawn under the canvas's own
  selection, threshold and colour rules, playing in step with video. pyqtgraph over
  PyOpenGL (the `threed` extra); a sentence instead where there is no OpenGL.
- **A preset box in the toolbar**, which re-runs whatever is open with the new
  models.
- **glTF export** (`core.gltf`): one person's motion as an animated `.glb` — a node
  per keypoint plus a line mesh skinned to them — from the Export menu or
  `--gltf` on `alchemypose image` and `alchemypose video`. Validated by the Khronos
  glTF validator with no errors or warnings.
- **A warning when the CPU onnxruntime build shadows the GPU one** — which is what
  any `pip install -U alchemypose` after switching does, silently moving everything
  back to the CPU.

## [2.0.0] — 2026-11-27

v2 — video and webcam. A major version because the CSV gained a column and the
result now carries tracked, multi-frame data; nothing a 1.x reader indexed moved.

### Added

- **Video.** Open a clip instead of a photograph: frame 0 appears at once and every
  frame is analysed in the background (`inference.video.analyse_video`) while it
  already plays and scrubs. A transport strip under the canvas plays, pauses and
  scrubs by frame index; `Space`, `←` and `→` do the same from the keyboard.
  Playback follows the wall clock, skipping rather than slowing when a frame takes
  too long to draw.
- **`track_id` is populated.** Greedy IoU tracking over the keypoints' own extent
  (`core.tracking`), renumbered at the end so track 0 is whoever is in the most
  frames. In video mode index `i` is track `i` on every frame, so person chips mean
  the same person throughout; tracks seen in under 5% of the clip keep their data
  but get no chip.
- **Temporal smoothing at draw time** (`core.smoothing`, the 1€ filter), behind a
  Smooth toggle. Stored results and exports stay raw.
- **Analyses are cached** on disk, keyed on the file's path, size, modification
  time, preset and detector interval, so reopening a clip skips the models.
- **Webcam**, through the latest-request-wins worker, each frame drawn with its own
  pose.
- **`alchemypose video`**, with `--det-interval` and `--cache/--no-cache`.
- **CUDA.** With `onnxruntime-gpu` installed in place of `onnxruntime`, the detector
  and the pose model run on the GPU, proved by a run on zeros like CoreML sessions.
- **The `video` extra** (PyAV) for frame-accurate seeking; OpenCV is the fallback.

### Changed

- **The CSV gains a `track` column**, last, so every v1 column keeps its position.
- **Converting a frame for display is about 8× faster** (`Format_BGR888` instead of
  reversing channels in numpy: 23 ms → 3 ms on a 1080×1920 frame), which is what
  lets 1080p playback keep up.

## [1.1.0] — 2026-11-27

The open items left over from v1, closed before video starts.

### Added

- **Tests for the three fixes nothing could detect being undone.** The detector's
  person-class filter and its defensive `nms()` call each have a unit test over
  hand-built `(dets, labels)` rows, and the confidence cues have a test against
  a recorded score distribution (`tests/gui/fixtures/two_people_scores.json`), so
  it needs no weights. Each was run against its own revert and went red.
- **`tests/unit/test_readme.py`.** The install and launch commands, the
  models-table row for the engine's real default preset, each preset's pose
  model, the first-run download size (checked against the files when they are
  cached) and the model licence.
- **A screenshot in the README**, taken from the window running on Linux.

### Changed

- **The photograph dims when a group is selected or soloed**, and comes back when
  the selection is cleared. `set_image_dimmed` existed and was tested; nothing
  called it.
- **A new result draws in, torso first.** `animate_in` existed and was tested;
  nothing called it. Any press on the canvas now finishes the animation first,
  because Qt leaves fully transparent items out of its hit test and a click in
  the first 400 ms would otherwise miss.
- **The SimCC peak scale lives on `ModelSpec`** as `peak_scale`, beside
  `input_size` and everything else that describes a model. `rtmw.PEAK_SCALE` is
  now derived from the registry rather than a second table.

### Fixed

- **A keypoint with no SimCC peak lands on the image origin**, as its zeroed
  position claims, rather than on the top-left corner of the person's crop. It
  is score 0 and never drawn, but exports carried the crop corner.

## [1.0.0] — 2026-09-03

The first release, and the whole of v1: a photograph goes in, and every person
in it comes back with 133 COCO-WholeBody keypoints on a canvas whose parts can
be shown, hidden, isolated and inspected. Everything below shipped in it, so
this entry is also the entire history of the project — every commit to date sits
on `main`, from the scaffold to here.

The layering was deliberate and is enforced rather than intended. `core/` —
topology, schema, presets, serialisation, the H36M mapping — imports neither Qt
nor onnxruntime. `inference/` imports no Qt, and is driven end to end by a CLI
that runs in a process with zero Qt modules loaded. Qt appears only under `gui/`.
The point was that the window would have nothing left to prove but itself.

It earned its keep in an unexpected direction. The two worst defects below are
*inference* defects, and neither produced an error, an exception or a failing
test. Both were found by rendering the output and looking at it — which is the
defect class the whole test strategy cannot catch, and worth saying plainly. One
of the two never reached a commit, which is why it is recorded under Notes rather
than Fixed: nothing in this repository was ever broken by it.

### Added

- **`alchemypose.core` — the data model, importing neither Qt nor onnxruntime.**
  `PersonPose` / `PoseFrame` / `PoseResult`, the COCO-WholeBody 133 topology
  (133 named keypoints, 127 edges, 14 render groups), nine named presets, JSON
  and CSV serialisation, and a COCO→H36M-17 mapping. All 133 keypoints are
  always stored; visibility is a `KeypointSelection` applied at render time and
  never filters the data. Coordinates are kept as raw source-image pixels beside
  `image_size`, never pre-normalised.

  `core/h36m.py` ships with nothing calling it. It exists so that the coordinate
  conventions — 2D in source pixels, origin top-left, y down; 3D to be
  camera-space, right-handed, metres, OpenCV convention — are settled now, while
  changing them is free. Its neck joint interpolates a quarter of the way from
  the thorax toward the nose rather than half, because the midpoint lands at chin
  level; the reasoning is recorded in the source so the constant is not later
  mistaken for a measurement.

- **`alchemypose.inference` — ONNX Runtime only, no PyTorch.** YOLOX person
  detection, RTMW pose estimation, vendored SimCC decoding and top-down affine
  cropping, and a weight registry that downloads on first use into
  `~/Library/Caches/alchemypose` and verifies a recorded SHA-256. Nothing is
  vendored in the repository or the wheel. Every openmmlab artefact turns out to
  be a zip, so the recorded hash is of the *extracted* `.onnx`, and a download is
  verified before it is published into the cache rather than after.

  The detector runs on the CPU execution provider and the pose model on CoreML.
  That is not a tuning preference, and the reason is narrower than "CoreML cannot
  load that graph". It loads it: `InferenceSession` returns normally for all three
  YOLOX exports and `get_providers()` reports CoreML ahead of CPU. The failure
  comes on the first `run()`, inside the partition holding the graph's baked-in
  NMS — a `GetStaticOutputShape` rank mismatch between a CoreML static shape of
  `{1,1,1,3549,3549}` and an inferred `{1,3549}`. So the split is genuinely forced,
  and what has to be guarded against is an *execution* failure rather than a load
  failure: a CoreML session is proved with one throwaway inference on zeros before
  it is handed back, and demoted to CPU if that raises.

- **`inference/worker.py`** — a plain `threading.Thread` over a `queue.Queue`
  with latest-request-wins semantics, and no Qt import anywhere in it, so it is
  tested headless. `gui/bridge.py` is the only adapter between it and Qt signals.

- **`alchemypose` CLI** — the bare command, plus `gui`, `image`,
  `models list|fetch|clear`, `version` and `--version`. Typing `alchemypose` with
  no subcommand opens the window, because that is what someone types straight
  after installing it and a page of help is not what they came for; a subcommand,
  and a *mistyped* subcommand, both still reach the command they named.
  `alchemypose image photo.jpg --preset performance --json out.json --csv out.csv`
  runs the whole pipeline with no display and no Qt in the process.

- **The desktop window.** A dark `QGraphicsView` canvas with zoom and pan, the
  skeleton drawn as gradient bones under constant-size joints, a tri-state layer
  tree, preset chips, person chips, a confidence slider, a hover inspector and a
  left/right legend.

  **The layer tree is the single source of truth for what is visible.** Preset
  chips *write* to the tree; canvas gestures *write* to the tree; the overlay only
  ever mirrors what the tree reports back. Nothing changes what is drawn without
  the tree reflecting it. The legend says "person's left", not "left", because
  image-left is the opposite.

- **Selection and solo are separate gestures**, following Blender rather than the
  annotation tools: a click emphasises a group and dims the rest, a double-click
  or `Shift+H` hides everything else, and `Esc` / `Alt+H` restores. Solo records
  the tree state it replaced so there is something to return to.

- **Face level of detail, driven by the face's size on screen rather than in the
  photograph.** Sixty-eight dots at fit-to-window are not detail, they are a grey
  smudge with a jaw around it, so `gui/canvas/lod.py` picks one of three
  renderings from the longest on-screen edge of the largest drawn face:
  `CONTOURS` below 80 px, `REGIONS` from 80 px, `POINTS` from 200 px. The
  contours are drawn at every level — it is the individual keypoint items that
  are skipped below `POINTS`, which is also the only level where they are worth
  making hoverable, since at 200 px across adjacent dlib-68 points sit about
  8–12 px apart against the 11 px hit radius a joint claims. From `REGIONS` up,
  jaw, brows, nose, eyes and lips take their own colours in place of the theme's
  single face grey, in hues chosen to avoid the green and orange the legend
  reserves for the person's left and right.

  `PoseCanvas` gained `zoom_changed`, emitted from `zoom_by`, `fit_to_window` and
  `zoom_to_rect`, and the overlay rebuilds only when a zoom actually crosses one
  of the two thresholds — a rebuild is every item in the scene, and a wheel event
  arrives dozens of times a second. A face with no extent at all is treated as
  unmeasured rather than small and keeps its points: contours through coincident
  points are zero-length strokes, so thinning there would leave nothing at all.
  `lod.py` imports no Qt, so the thresholds are tested without a widget.

  The **Face** chip also calls `zoom_to_rect` on the face bounds, so it delivers
  the magnification a separate face mode would have given, on the same canvas and
  with no second viewport. Clicking it in the seconds before a detection returns
  is harmless: the bounds are empty then, and `zoom_to_rect` ignores an empty
  rectangle.

- **Export, as three plain functions under an Export menu.** `gui/export.py`
  offers `export_json`, `export_csv` and `export_png`, each taking what it needs
  and a path — no dialog, no window, no status bar — which is what lets the whole
  of export be tested without a modal. The PNG renders the **scene**, not the
  widget: rendering the widget would bake in the zoom, the scroll position, the
  window's aspect ratio and the empty canvas either side of a portrait, whereas
  the scene is the photograph plus the overlay in image-pixel coordinates, so
  1:1 gives back the source image's own resolution and the same file whatever
  the view is doing.

  Nothing that can go wrong in an export is a bug — there may be no result yet,
  the user may cancel, the folder they typed may not exist, the image may be too
  large to allocate — so each of those ends as a sentence in the status bar or a
  reported error rather than a traceback. A PNG needs only a photograph; JSON and
  CSV need a result. The suggested filename follows the photograph's own stem.
  The save dialog sits behind a `SavePrompt` protocol and is injected, for the
  same reason `Reporter` is: no test opens one.

- **`track_id`, `keypoints_3d` and `space_3d` exist on `PersonPose` from the first
  commit of the schema (`3c6d490`), unpopulated**, as do `PoseFrame.frame_index`
  and `timestamp_s`. They cost nothing now and they are what makes v2 and v3
  additive instead of a schema migration. See `versions.md`.

- **Packaging, so the thing can be installed rather than cloned.** A wheel and an
  sdist that carry the package and `py.typed` and nothing else: measured on the
  1.0.0 artefacts, the wheel is 79 KB across 45 entries with no `.onnx`, `.jpg`
  or `.png` in it, and the sdist is 74 KB with no tests and no fixtures. The
  version has one home — `alchemypose.__version__`, read out of the source by
  setuptools' `attr:` without importing anything — so `pip show`, `alchemypose
  --version` and the package cannot disagree. `twine check` passes on both files.

- **A README that describes what exists**, and a CI workflow. The README covers the
  window and its gestures, the CLI with transcripts taken from real runs, and what a
  confidence score means; its timing table says what it measures — the pose model
  alone, per detected person, with the detector's per-frame cost stated separately —
  rather than leaving the reader to guess. CI runs ruff, mypy, the unit tests, the
  GUI suite under `QT_QPA_PLATFORM=offscreen`, and last the weights-only tests that
  have nothing to run on a runner and say so. Python 3.12 only. No step on a runner
  downloads weights, so a push can never pull the 464 MB of ONNX files; the cache
  check inside the `models`-marked tests is the backstop, not the guarantee.

  **That workflow has run, and it passed.** It went in with `e9aebc2` and GitHub
  registered it on that same push. Six runs have completed, all pushes to `main`,
  all successful — `e9aebc2` (55s), `88a659e` (62s), `51aba8a` (58s), `03a701f`
  (61s), `4ba3cdb` (59s) and `f3d42ab` (63s), on `ubuntu-latest`. `ci.yml` was last
  edited in `4ba3cdb`, and two of those runs are on it or later, so the workflow as
  it stands is the workflow that has been exercised. The last run logged `ruff`
  clean, `mypy` reporting no issues across 38 source files and then across `main.py`,
  289 passed and 2 skipped in `tests/unit`, 179 passed in `tests/gui`, and 10 skipped
  in the weights-only step — 480 tests as of that commit, fewer than the local totals
  below, because tests have been added since. The probe step ahead of the GUI tests
  printed `Qt 6.11.2 on platform offscreen`. That last line is the one that mattered:
  the list of system libraries the PySide6 wheel links against was derived by reading
  the wheel's ELF headers, and it was reasoning rather than observation until a runner
  loaded the offscreen plugin with exactly that list installed and nothing more.

  One thing it still cannot speak to. CI never touches the weights, so CoreML, the
  timings and every score distribution recorded here remain single-machine facts,
  measured on one Apple-silicon laptop. Separately, the README still has no
  screenshot, on a project whose stated goal is that it look striking in one.

### Fixed

- **Render groups were a strict partition, so selecting one limb drew only its
  distal segment.** A bone is drawn only when both of its endpoints are visible.
  With `left_leg` owning exactly the knee and the ankle, "show me the left leg"
  drew the shin and nothing else — the thigh needs the hip, and the hip lived in
  `torso_head`. `left_foot` was worse: all three of its bones originate at the
  ankle, so it rendered as three isolated dots and zero bones. And no edge
  connected either wrist to its hand root, so the hands were detached from the
  arms even in the show-everything view.

  Groups are now a **cover, not a partition**: each limb and extremity owns its
  proximal anchor joint (`left_arm` 5, 7, 9; `left_leg` 11, 13, 15; `left_foot`
  15, 17, 18, 19, and the mirrors), and two connector edges join wrist 9 → 91 and
  wrist 10 → 112. Edge count 125 → 127. The use case the whole interface is built
  around — show only the right hand and the left leg — went from 21 bones with a
  floating shin to 22 with the thigh attached. `group_of` gained an explicit
  priority order so a shared joint resolves to the limb, which is why a shoulder
  reads as person's-left green rather than midline cyan.

  The fix broke something on the way in, which is worth recording: the broad
  groups (`upper`, `lower`, `left_side`, `right_side`) are built by concatenating
  render groups, and that union was sorted but not deduplicated. Harmless while
  the groups were disjoint; the moment they overlapped it emitted the shoulders
  and ankles twice. Caught before the fix was accepted, not after.

- **The exported YOLOX graph is not the head that was assumed.** It bakes in a
  class-aware `NonMaxSuppression` followed by a `TopK`, and emits `dets (1, N, 5)`
  as xyxy + score in letterboxed pixel space plus `labels (1, N)` — not the raw
  cx/cy/w/h/objectness output a first guess reaches for, and nothing to decode
  from anchors or grids. `N` is whatever the baked-in `TopK` leaves behind:
  the graph declares it as a dynamic dimension (`Gatherdets_dim_1`) and it moves
  with the image and with the export — 39 rows for `yolox_nano` on the fixture at
  416×416, 12 for `yolox_tiny`, 10 for `yolox_s` at 640×640, and 1 for an all-zeros
  input. It is not a count of real objects either, so most rows are near-zero-score
  padding dropped by the score threshold. The hand-rolled `nms()` written for it was
  solving an already-solved problem; it stays as a tested, public helper used
  defensively in case a future export does not suppress duplicates itself, but it
  is not on the hot path. Unlike most detectors, YOLOX also genuinely does want
  raw BGR with no normalisation — verified against the graph, not assumed.

- **SimCC peaks are unnormalised, so the confidence slider did nothing.**
  `KLDiscretLoss` trains `log_softmax(pred * beta)` against
  `softmax(target * label_beta)`, and softmax is shift-invariant, so a confident
  peak converges on roughly `label_beta / beta` raw units above background —
  about 1 for the beta=10 models and about 10 for RTMW-l. On the integration
  fixture with the `performance` preset, scores ran min 0.938, median 4.898, max
  8.576, and the 0–1 slider hid **2 keypoints out of 399 across its entire
  range**. The default 0.3 threshold was hiding nothing at all.

  This is not a missing step relative to the references — it is a defect the
  references share. MMPose's `get_simcc_maximum` applies no softmax by default,
  and rtmlib ships `kpt_thr=0.43` on the very same RTMW-l weights, where it is
  just as inert. Softmax was tried and rejected (peak probability ~0.005 at
  temperature 1 for the beta=10 models — flat), as was MMPose's visibility recipe
  (median 0.9975: a presence flag, not a confidence) and per-image normalisation
  (it would inflate a garbage frame to 1.0 and flicker between v2 video frames).

  Scores are now divided by a **measured per-model peak scale** and clipped to
  [0, 1] — 10.0 for `rtmw_l_384x288`, 1.0 for the others. An unregistered pose
  model raises rather than silently assuming 1.0, since a silent default is how
  this went unnoticed. Keypoint positions are bit-identical before and after
  (`np.array_equal` across all five people on both models); only the scores moved.
  Re-measured for this release on the same fixture, the `performance` preset's 399
  scores run min 0.094, median 0.490, max 0.858, and the same sweep draws 399, 335,
  247, 153, 28 and 0 keypoints at thresholds 0.0, 0.2, 0.4, 0.6, 0.8 and 0.9.

  The scale table rests on measurement rather than on published configs, and one
  reason is recorded rather than hidden: RTMW-m's config says `beta=1`, but the
  shipped ONNX — a DWPose-style distillation — behaves as `beta=10`. The config is
  not the recipe that produced those weights.

- **`PoseCanvas.set_image` called `scene.clear()`, destroying items the overlay
  still held.** The next selection change raised
  `libshiboken: Internal C++ object (KeypointItem) already deleted`. It had been
  unreachable only because nothing called `set_image` yet; wiring up the Open
  action is exactly what makes it reachable. The canvas now emits `scene_cleared`
  immediately *before* wiping the scene, and the overlay drops its item lists
  without calling `removeItem` — the scene is about to delete them itself, and
  doing both is a double free.

  Dropping the items was not sufficient. The overlay's cached `PoseResult` still
  belonged to the previous photograph, so a layer toggle in the window between
  opening image B and B's inference returning redrew **image A's skeleton over
  image B**. `_forget_items` now clears the result too, and a regression test
  asserts zero items in that window rather than 42.

  Two competing dimming mechanisms were collapsed in the same change. The
  selection controller had been writing opacity onto items directly from outside
  the overlay, which any rebuild then silently discarded; a single
  `PoseOverlay.set_emphasis` now owns it, and every item's opacity is derived from
  the overlay's own fields, so a rebuild *reproduces* the visual state instead of
  forgetting it.

- **The person chips were being discarded by the layer tree.** `SelectionController`
  wrote the tree's raw selection straight to the overlay, so soloing a group while
  one person was selected quietly put everybody back on screen while the chip still
  claimed one. Visibility now has exactly one writer: the controller writes to the
  tree and stops there, the tree announces, and the window composes both halves —
  which groups, and which person — in `_effective_selection` before anything reaches
  the canvas.

- **mypy had been checking nothing.** `[tool.mypy] python_version` was `"3.11"`
  while the installed numpy 2.5.2 ships stubs written with PEP 695 syntax, so
  mypy aborted on the stubs before it reached a single project file. Every "mypy
  clean" claim before that point was a no-op run. The virtualenv, `requires-python`,
  the ruff target and the mypy target now all say 3.12. Dropping 3.11 costs
  nothing — PyAV, which v2 needs, requires ≥3.11 anyway.

  It then took until the GUI package existed for mypy to actually go green: a
  `TYPE_CHECKING` forward reference to `alchemypose.gui.app` had been erroring
  since the project scaffold, and for most of that time nobody could see it.

- Smaller, but real: `_extract_onnx` leaked a file descriptor on one error path —
  `mkstemp` hands back a raw fd, and it was only adopted by the *second* of two
  context managers, so an `archive.open` failure in the first left it open for the
  life of the process. Introduced by an earlier fix in the same function, which is
  the usual way.

### Notes

- **492 tests, all of them passing**, measured on the release tree with weights
  cached. 313 run with no display at all (303 unit, 10 integration); 179 are the
  GUI suite, which sets `QT_QPA_PLATFORM=offscreen` for itself in
  `tests/gui/conftest.py` rather than requiring it on the command line; 12 of the
  492 additionally need cached weights, and on a machine without them the run is
  480 passed and 12 skipped. `ruff check src tests main.py` is clean, and `mypy`
  reports zero errors across the 38 source files and then across `main.py`, which
  needs naming separately because it sits outside `src/`. The total is a reading
  taken at the release, not a fixed property — it climbs as tests are added.
- **The suite used to pass and then abort, and that is now fixed.** Every test would
  report green, the run would print its pass line, and then the process would die
  during interpreter shutdown with `libc++abi: terminating due to uncaught exception
  of type std::__1::system_error: recursive_mutex lock failed: Invalid argument`,
  leaving pytest with exit status 134 — a teardown fault rather than a failing
  assertion, but a red build to anything that reads an exit code, which is every CI
  system there is.

  The cause is onnxruntime's telemetry client. Its POSIX build batches events and
  uploads them over HTTP on a thread of its own, and the static destructor that tears
  the log manager down at exit frees a `recursive_mutex` that an upload still in
  flight then locks; the lock fails with `EINVAL`, libc++ turns that into an uncaught
  `std::system_error`, and the process takes SIGABRT. That makes it a race against a
  network round-trip, which explains both the intermittency and why no single test
  directory ever reproduced it: the upload does not leave until about nine and a half
  seconds after the first `import onnxruntime`, and a short run has exited before then.
  A whole-suite run lands squarely in that window.

  The delay is observed rather than inferred. Watching a bare
  `import onnxruntime; sleep` process with `lsof -a -p <pid> -i` shows it open exactly
  one outbound socket — a single TCP connection to port 443 on an address registered
  to Microsoft Corporation — first visible 9.5 to 9.6 seconds after the import, on
  every one of four runs. With `ORT_DISABLE_TELEMETRY=1` set, the same process opens
  no socket at all in twenty-five seconds, on every one of three runs. So the
  variable does not merely quieten the logging; it stops the connection being made.

  `tests/conftest.py` sets `ORT_DISABLE_TELEMETRY=1` at import, ahead of every test
  module and therefore ahead of the first `import onnxruntime`, which is the only
  point at which onnxruntime reads it (commit `f1dd076`). It uses `setdefault`, so a
  run that wants telemetry back can ask for it in the environment.
  `onnxruntime.disable_telemetry_events()` is not a substitute: it stops later events
  being logged but leaves the manager and its uploader running.

  Measured interleaved, 40 runs per arm against trees identical but for that one
  line: **0 aborts with the variable set, 4 without.** Pooling that with every
  earlier sample taken in this project — 1 in 12, 1 in 20, 2 in 28, 3 in 19, and the
  5 in 40 recorded on `f1dd076` — gives 16 aborts in 159 untreated runs, about one
  in ten, against 0 in 80 treated ones. The headline figure this entry used to carry,
  roughly two runs in ten, came from the nineteen-run sample alone and was high. The
  rate moves with machine load and network latency, so the durable claim is the
  contrast, not the percentage: frequent enough to matter, and now absent. Measure
  any run as `pytest -q > out 2>&1; rc=$?` in any case — `pytest -q | tail -1`
  reports `tail`'s status and hides an abort completely.
- **The import boundary is enforced, not just intended.** A subprocess test
  asserts that `import alchemypose` loads zero `PySide6` modules, and running the
  full engine headless was measured at 0 Qt modules loaded. `core/` imports
  neither Qt nor onnxruntime.
- **RTMW nearly shipped fed with raw 0–255 BGR, and nothing would have said so.**
  Not a fix — there is no bad revision to bisect to, because the first commit of
  `rtmw.py` already normalises correctly — but the trap is real enough to record.
  The exported graph has no `Sub`/`Div` ahead of its first convolution, which
  reads like "wants raw pixels". It does not: it wants ImageNet mean/std
  normalisation in **RGB** order. The first draft handed it the raw BGR array
  straight from OpenCV, and got no error, no warning, and 133 confident, in-range
  keypoints in anatomically impossible positions — hips above shoulders on a
  photograph of two people standing up. Nothing in the pipeline could tell. It
  was caught by drawing the overlay and looking at it, before the file was
  committed, and the next graph exported this way will look exactly as innocent.

  The regression test came later and could not use the integration fixture: the
  only one is a monochrome 1935 archival photograph, on which a BGR/RGB swap is
  arithmetically a no-op — the three channels are identical to the last unit.
  It uses synthetic pixels with three distinct channel values, and its expected
  numbers are independent literals rather than the normalisation formula
  re-implemented from the test's own constants — an earlier draft did exactly
  that, and a wrong constant would have cancelled out on both sides and passed.

- The opacity constants shipped wrong for a while and are worth flagging.
  `DASH_BELOW = 0.5` and `FULL_OPACITY_ABOVE = 0.8` were chosen while scores were
  unbounded logits, so against honest confidences they dashed 84% of the default
  preset's bones — 51 of the 61 it draws on the fixture — and let not one of them
  reach full opacity. A cue that applies to everything is not a cue. They are now
  0.25 and 0.55, calibrated against measured score distributions on both models,
  and the source says to re-measure rather than re-tune by eye if the score
  pipeline changes again.
- **Fixes are checked by reverting them and confirming the new test goes red, and
  the record of which ones is worth keeping honest.** Two tests were found unable
  to fail: the channel-order guard described above, which was rewritten, and one
  that asserted a preset chip toggles itself — disproved with a standalone script
  (a checkable `QToolButton` does toggle itself on click) and deleted rather than
  kept as a false assertion.

  The peak-scale fix was the one the claim did not cover. Dropping
  `PEAK_SCALE["rtmw_l_384x288"]` back to 1.0 left the whole integration suite
  green while the confidence slider went inert again, because the only assertions
  within reach were that scores land in `[0, 1]` — which the clip satisfies — and
  that *some* threshold keeps a strict subset, which 397 scores pinned at exactly
  1.0 also satisfies. Both guards were rebuilt around the *shape* of the
  distribution rather than its bounds: the unit tests push each model's recorded
  raw peak range back through the real decoder and require the resulting
  confidences to stay spread out at both ends, and the integration tests pin,
  per preset, where the median sits, how much survives each of several
  thresholds, and how much of the 0–1 range does useful filtering.

  Every row below was re-measured against the release tree rather than quoted from
  an earlier draft: one edit to the shipped source, the whole suite run after it,
  the source put back:

  | Undone in the shipped source | Tests that go red |
  |---|---|
  | `PEAK_SCALE["rtmw_l_384x288"]` → 1.0 | 7 (5 of them need no weights) |
  | `normalise_crop` fed BGR instead of RGB | 5 |
  | `_effective_selection` stops narrowing to the chosen person | 3 |
  | `letterbox` pads with 0 instead of 114 | 3 |
  | `DASH_BELOW` → 0.5 and `FULL_OPACITY_ABOVE` → 0.8 | **0** |
  | `YoloxDetector._parse` stops filtering on the person class | **0** |
  | `YoloxDetector.detect` skips its defensive `nms()` call | **0** |

  The three zeros are the honest part of the table. The opacity constants have no
  guard because `tests/gui/test_polish.py` builds its expectations *out of* the
  constants under test, so it pins the way `confidence_opacity` interpolates
  between them and slides along with whatever the endpoints happen to be. The two
  detector rows are a gap of a different kind: `_parse` and `detect` are exercised
  — `tests/unit/test_rtmw_wiring.py` drives the real detector over stubbed
  sessions — but every stub emits class-0 rows that do not overlap, so neither the
  class filter nor the suppression has anything to do. All three are carried as
  open items in `todo.md`. The accurate form of the claim, then: reverting is the
  habit here, seven of this release's behaviours have been through it rather than
  all of them, and it has found three that no test can detect.
- Two assumptions written down before the code was run turned out to be wrong, and
  both were caught by running it: an error-recovery test that failed 100 times out of
  100 because two back-to-back submissions meant the second always superseded the
  first (latest-wins working exactly as designed, the test wrong), and an assertion
  about typer's stdout and stderr that does not hold under typer 0.27.2, which has no
  click dependency and keeps the streams separate.
- Six model files, 464 MB, are cached locally and SHA-256 verified. The
  integration fixture is a 1935 Farm Security Administration photograph by Ben
  Shahn, a US government work in the public domain, with its provenance recorded
  in `tests/integration/fixtures/NOTICE.md`.
- v1 was built directly on `main` rather than on a branch, by agreement: the
  repository was one commit old and had no collaborators, so a feature branch would
  have merged into an empty `main`. From v2 the branch-and-pull-request convention in
  `todo.md` applies.

[Unreleased]: https://github.com/kouya-marino/AlchemyPose/compare/v4.8.0...HEAD
[4.8.0]: https://github.com/kouya-marino/AlchemyPose/compare/v4.7.0...v4.8.0
[4.7.0]: https://github.com/kouya-marino/AlchemyPose/compare/v4.6.0...v4.7.0
[4.6.0]: https://github.com/kouya-marino/AlchemyPose/compare/v4.5.0...v4.6.0
[4.5.0]: https://github.com/kouya-marino/AlchemyPose/compare/v4.4.1...v4.5.0
[4.4.1]: https://github.com/kouya-marino/AlchemyPose/compare/v4.4.0...v4.4.1
[4.4.0]: https://github.com/kouya-marino/AlchemyPose/compare/v4.3.1...v4.4.0
[4.3.1]: https://github.com/kouya-marino/AlchemyPose/compare/v4.3.0...v4.3.1
[4.3.0]: https://github.com/kouya-marino/AlchemyPose/compare/v4.2.0...v4.3.0
[4.2.0]: https://github.com/kouya-marino/AlchemyPose/compare/v4.1.2...v4.2.0
[4.1.2]: https://github.com/kouya-marino/AlchemyPose/compare/v4.1.1...v4.1.2
[4.1.1]: https://github.com/kouya-marino/AlchemyPose/compare/v4.1.0...v4.1.1
[4.1.0]: https://github.com/kouya-marino/AlchemyPose/compare/v4.0.0...v4.1.0
[4.0.0]: https://github.com/kouya-marino/AlchemyPose/compare/v3.0.0...v4.0.0
[3.0.0]: https://github.com/kouya-marino/AlchemyPose/compare/v2.0.0...v3.0.0
[2.0.0]: https://github.com/kouya-marino/AlchemyPose/compare/v1.1.0...v2.0.0
[1.1.0]: https://github.com/kouya-marino/AlchemyPose/compare/v1.0.0...v1.1.0
[1.0.0]: https://github.com/kouya-marino/AlchemyPose/releases/tag/v1.0.0
