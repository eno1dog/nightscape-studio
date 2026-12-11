# Nightscape Studio

A Mac-native astrophotography studio for nightscapes: stack deep-sky frames or
build long star trails, then perfect the result in a full non-destructive
developer and export a still, a numbered sequence or a movie.

Nightscape Studio keeps the Sequator-style workflow it grew from — star
alignment, dark/flat calibration, sigma clipping, freeze ground, align only,
light-pollution removal, HDR, star enhancement, merge pixels and time-lapse —
and adds StarStaX-style trail blending, automatic satellite-trail removal,
per-frame sky-background normalisation and a Lightroom-shaped Develop
workspace.

![Nightscape Studio](assets/screenshot.png)

---

## Get the project

```sh
git clone https://github.com/eno1dog/nightscape-studio.git
cd nightscape-studio
```

Then continue with Quick start; `setup.sh` creates the local environment.

---

## Quick start

1. **Double-click `Nightscape Studio.command`** (or run `./setup.sh` then
   `.venv/bin/python -m milkyway_stacker`). On first run the launcher creates
   the local Python environment and installs the dependencies. `tools/build_app.py`
   wraps the same launcher in a double-clickable `.app` if you want one.
2. Drag **light frames** onto the gallery. RAW files from most cameras
   (NEF, CR2/CR3, ARW, RAF, RW2, DNG, …), 8/16-bit PNG, TIFF and JPEG all work.
3. *(Optional)* add **dark frames** and **flat frames** in the left column.
4. Pick **Milky Way**, **Deep sky** or **Star trails** in the Stack inspector.
5. Press **Preview** for a fast low-resolution check, then **Stack**.
6. The **Develop** workspace opens with the finished stack. Adjust light,
   colour, detail, effects, levels, curves, rotation and crop.
7. Press **Export…** for a 16-bit TIFF, JPEG or PNG; a numbered image sequence;
   or an H.264 / HEVC / ProRes movie.

Not sure where to start? Press **Sample** in the top bar to load a built-in
demo nightscape (36 lights and 3 darks generated on the spot).

> If macOS blocks the app the first time, right-click it and choose **Open**, or
> allow it in **System Settings → Privacy & Security**.

---

## Requirements

- macOS 14.4 or newer on Apple silicon (developed and tested on macOS 26;
  older versions are untested)
- Python 3.10–3.12
- ~2 GB free disk space for the Python environment
- Optional: **ffmpeg** for movie export (`brew install ffmpeg`). Without it,
  still sequences and images export normally.

The `.app` is arm64-only (there is no universal or Intel build) and is ad-hoc
signed, so Gatekeeper will still report an unidentified developer; use
right-click **Open** as described above. The bundle launches the interpreter in
this folder's `.venv`, so it is a local convenience, not a self-contained
redistributable — clone the project, run `setup.sh`, and build it in place.

The one-time setup installs:

| Package | Purpose |
| --- | --- |
| PySide6 | Native Qt interface |
| NumPy, SciPy | Array maths, star matching and alignment |
| OpenCV (headless) | Resizing, warping, segmentation helpers |
| rawpy / LibRaw | Camera RAW decoding |
| tifffile, Pillow | 16-bit TIFF, PNG and JPEG I/O |

### Manual setup

```sh
cd "nightscape-studio"
./setup.sh

# or step by step
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python tools/make_icon.py
.venv/bin/python tools/build_app.py
```

Launch from a terminal:

```sh
.venv/bin/python -m milkyway_stacker
```

---

## The two workspaces

### Stack

The left column is the **gallery** — a thumbnail filmstrip with drag-and-drop
reordering, a chosen **base frame**, add/remove/sort, and drag & drop from
Finder. Below it, **Bias / Darks / Flats** tabs hold the optional calibration
frames and show their counts; each list accepts files dropped straight onto it.

The center canvas shows the base frame or the finished stack. The toolbar gives
you fit/1:1 zoom, a **compare** mode, the sky/foreground overlay, the streak
brush, crop and a neutral-pick eyedropper.

The right-hand inspector collects:

| Group | Controls |
| --- | --- |
| Stack | **Deep sky / Star trails**, method, sigma clip |
| Trails | six blend modes, comet tails, tail length, fade, align trail frames, gap filling (auto length, sensitivity, amount), auto sky/foreground, overlay, streak brush |
| Align + sky | alignment model (rotation / lens / complex / off), sky region editor, reduce dynamic noise, remove satellite trails, normalise sky background, unify exposure, weight by sky noise, homogenize flats |
| Enhance | auto brightness, HDR tone mapping, light-pollution removal (deep / uneven) with strength and IAA, star light enhancement, merge pixels |
| Output | export defaults (format, colour space), **time-lapse sequence** (frames/step, moving or fixed sky, automatic movie, frame rate) |

**Methods**: *Select best pixels* (three-pass sigma clipping) is the default for
deep-sky work; *Accumulation* averages frames; *Freeze ground* stacks the sky
while taking the landscape from the three consecutive frames nearest the
middle of the sequence (a median over the whole sequence would average every
position a wind-blown branch visited and leave a ghosted double edge); *Align
only* exports aligned linear 16-bit TIFFs into a folder you choose when you
press Stack.

### Develop

Develop is non-destructive and always works on a proxy preview, with full
resolution applied only at export. Controls are grouped into:

- **Presets** — Neutral, Milky Way, Star Trails, Deep Sky. A finished stack
  selects the preset that matches its mode (Star Trails after a trail stack,
  Milky Way after a Milky Way stack) unless you already edited Develop. Milky
  Way and Deep Sky start from an automatic STF stretch measured on the sky
  itself, so one preset works across very different exposures.
- **Target** — whole image, sky or foreground, with a feather radius and mask
  editing. Sky and foreground each keep independent adjustments.
- **Light** — exposure, contrast, highlights, shadows, whites, blacks.
- **Colour** — temperature, tint, saturation, vibrance, neutralize-sky and
  pick-neutral eyedropper.
- **Pre-processing** (linear, before the stretch) — subtract sky gradient,
  balance from the stars, neutral sky colour, remove green cast, repair star
  cores, Richardson-Lucy **deconvolution** with a PSF radius, and the **linear
  stretch** slider (asinh, 0-100) or the Deep Sky **Auto stretch** STF.
  Deconvolution is applied at full resolution on export; the proxy preview
  necessarily shows only a small part of it.
- **Detail** — clarity, denoise, sharpen (display-space, after the stretch).
- **Effects** — vignette, grain.
- **Levels** — black point, white point, midtone gamma.
- **Curve** — an editable RGB tone curve.
- **Geometry** — rotation and a canvas crop marquee (applied at full size on
  export).

A live histogram, undo/redo history, and the canvas **Split / Before** compare
mode make the editor feel like a dedicated raw developer. Edits debounce while
you drag, so the preview stays responsive.

---

## Star trails

Star trails is a first-class mode, not a side effect of stacking:

- Frames are used **as shot** by default — no alignment — which is what a fixed
  tripod needs. *Align trail frames* is there for creative motion effects.
- Six blend modes: **Lighten**, **Darken**, **Average**, **Add**, **Multiply**,
  **Subtract**.
- **Comet tails** with tail length and fade direction (end / start / both).
- **Gap filling** bridges the gaps between star positions. *Detect gap length*
  uses one frame of measured star displacement, which closes the gap a dropped
  frame leaves without reaching into the space between neighbouring trails;
  raise the length by hand for burst captures with longer holes. Sensitivity
  and amount control how much is filled. The trail mask splits sky from trails with Otsu when a dense field
  puts more than a third of the sky above the sensitivity level, so long
  exposures still get filled instead of silently skipping the pass. Both ends
  of a bridge must match in colour, and the hole must be *much* darker than
  both ends: a hole that is only slightly darker is the lit sky between two
  arcs, and filling it turns a dense field into a grey veil of filaments.
- **Auto sky / foreground** separates the landscape from the sky with a
  temporal-median test: the median frame is compared against a sky level taken
  from the top of the frame, and only regions that reach down to the bottom
  quarter are kept as ground, with thin branches grown back out of the trunk.
  Detection runs on a 2400 px copy and the boundary is then refined against
  that frame with a guided filter, so the mask follows individual branches at
  full resolution instead of being a soft blob. Bright dusk foregrounds are
  detected too (the polarity flips), and a frame with no real horizon step — a
  sky-only shot, or a plain light-pollution gradient — is treated as all sky
  instead of freezing a smeared copy of the stars onto itself. The overlay
  button shows the result, and manual sky-region edits always override it.
- **Streak removal**: brush over an aircraft or satellite trail on the canvas,
  then stack again. The painted region is repaired from the other frames.
  Or turn on **Remove satellite trails** and the stack finds thin lines that
  cross one frame and replaces them from the neighbouring frames automatically;
  the detection runs on a 1600 px copy and the mask is applied at full
  resolution. It is deliberately off by default and is not used for star
  trails or a time-lapse.
- **Sky-background normalisation**: turn on **Normalise sky background** to
  match each frame's dark-sky level and gradient to the reference before
  clipping. It is measured on a 16 × 12 grid of the aligned, ~1000 px frame;
  rejected tiles are diffused from their neighbours and the smooth correction
  is clamped to 3 % of full scale and feathered out of the foreground. It is
  still-stack only — not star trails, Align only or a time-lapse — and off by
  default.

---

## Time-lapse

A nightscape is usually shot as a sequence, not as one long exposure. Turn on
**Time-lapse sequence** in the Output group and choose how many frames make one
step. The stack then runs a sliding window over the frames: frame 1 is the stack
of frames 1..N, frame 2 is 2..N+1, and so on, so every step keeps the whole
stack's noise advantage while the scene moves.

- **Sky per step — Moving sky (core time-lapse).** Each step is aligned around
  its *own* centre frame, so the Milky Way keeps its natural rotation and the
  core crosses the frame exactly as it did on the night. This is the mode that
  makes a real time-lapse; the old behaviour (warping every step onto one global
  base) froze the sky and only changed the noise.
- **Sky per step — Fixed field.** Every step is warped onto the reference frame,
  so the stars stay still and only the integrated content changes. Useful for a
  clean star-field sequence.
- **Locked foreground.** When the sky mask finds a landscape, one foreground
  plate is built once from the frames nearest the reference frame and reused for
  every step, in both *Freeze ground* and *Select* stacking. The landscape plate
  is therefore bit-identical from frame to frame instead of shimmering as each
  window picks a slightly different three-frame median. The final display pass
  (adaptive denoise and sharpen) still sees a different sky each step, so saved
  frames can differ by a few tenths of a percent at isolated pixels — far below
  a visible flicker.
- **One develop profile.** The sky background is fitted once on the reference
  frame, and one STF stretch is measured on the prepared reference data and
  applied to every step; a small sky-only gain then matches each window to the
  reference level. Without this, re-fitting a low-order background or
  re-measuring the stretch per window makes the whole sequence pump by several
  percent even when nothing in the scene changed — and a locked foreground
  flickers with it.
- **Clean edges.** A moving-sky sequence re-references frames onto different
  window centres; the tiny rotation leaves a different black sliver in each
  corner. The job measures the worst-case corner shift once and trims that many
  pixels from every step, so the movie has one stable rectangle.
- **Per-step saves and resume.** Each step is written atomically as soon as it
  finishes. A `<stem>_timelapse.json` manifest records the settings fingerprint
  and the completed step numbers; running the same job again skips the steps
  that are already on disk. A cancelled job loses at most the step in flight.
- **Movie.** With **Encode movie when done** on, the saved steps are assembled
  into an H.264 MP4 beside them at the chosen frame rate and the saved frame
  size — no proxy downscale. If `ffmpeg` is not installed the still sequence is
  still saved and the log says so.

The same path runs from the terminal:

```bash
.venv/bin/python tools/stack_folder.py ~/Pictures/MilkyWay \
    --mode milky --timelapse 3 --fps 24 --out _runs/mw_timelapse
```

`--timelapse-sky moving|fixed` selects the sky behaviour and `--no-video` keeps
just the numbered frames. The job prints one line per saved step and a final
summary with the movie path.

---

## Export

The **Export…** dialog offers three destinations:

- **Image** — one finished frame as 16-bit TIFF, 8-bit TIFF, JPEG or PNG, with
  quality, resize percentage and sRGB or linear output. Linear can also be
  written as a scene-linear float FITS master.
- **Sequence** — a numbered still sequence written to a folder. For star trails
  the sequence is the trail build-up; for deep-sky it is the source frames, with
  the current develop edits baked in.
- **Video** — H.264 or HEVC MP4, or ProRes MOV, with frame rate and resolution.
  Uses the system **ffmpeg**; if it is missing, the dialog explains how to
  install it and still-sequence export remains available.

The finished image is rendered at full resolution. Sequence frames keep the
source resolution (use the Resize control to scale them); a movie renders at its
chosen 1080p or 720p delivery size, or at source resolution for 4K.

---

## Recipes and legacy sessions

**File → Save Recipe…** writes a small `.nsp` JSON file containing the file
lists, base frame, sky mask, every stack option, every develop option and the
export settings. **Open Recipe…** restores the whole session; missing files are
reported before stacking.

Old `.mws.json` sessions from Milky Way Stacker open through the same command —
their `settings` block is read as stack options.

---

## Help everywhere

Every control has a small **ⓘ** button. Hovering shows a one-line explanation;
clicking pins a detail card. The **Help** toggle in the top bar (and
**View → Show Help Buttons**) hides or shows every ⓘ at once — useful for
screen recording or a cleaner workspace.

The hint bar above the canvas also flags common situations (too few frames, no
darks/flats, unmarked horizon, missing ffmpeg) with a one-click action.

**Frame report** in the action bar opens a sortable table of every light frame:
detected stars, brightness, measured sky σ, integration weight, alignment
residual, status and the reason a frame was skipped. It answers the two
questions a finished stack raises — which frames were dropped, and why two
used frames counted differently — without reading the log.

---

## Interface and shortcuts

The window is designed to stay out of the photograph's way: graphite rails, a
single sand accent, and collapsible inspector sections. The **Stack** and
**Develop** workspaces share one canvas, so moving between them never changes
the picture under your cursor.

- **Canvas keys.** `Space` shows the image before the develop edits, `F` fits,
  `Z` (or `1`) shows 100%, `+`/`−` zoom, arrows pan (Shift for fine steps), and
  `Esc` leaves the active tool. `C` starts a crop, `K` picks a neutral sky
  patch, and `B` arms the streak brush in trails mode. Pinch to zoom works on a
  trackpad, and right-clicking the image offers the same commands.
- **Clipping warning.** `View → Clipping Warning` (or `J` in Develop) paints
  blown highlights red and crushed shadows blue. It is display-only.
- **Reopen Last Session** restores the light, dark, flat and bias lists and the
  chosen base frame after a restart.
- **Keyboard Shortcuts** in the Help menu (⌘/ or Ctrl+/) lists every binding.
- **Frame report** can also be opened from **View**, and exports to CSV or the
  clipboard.
- Hovering any control shows the same wording as its ⓘ card, and every
  icon-only button has a screen-reader name.

The full audit — measured layout pressure, contrast ratios, tooltips and a
comparison with PixInsight, Siril, Astro Pixel Processor, Sequator and
StarStaX — is in [`docs/UI_AUDIT.md`](docs/UI_AUDIT.md). Re-run the structural
checks with `PYTHONPATH=. QT_QPA_PLATFORM=offscreen .venv/bin/python
tools/audit_ui.py`.

---

## Calibration and alignment

- **Darks** should match the light frames' exposure, ISO and sensor temperature.
  4–16 frames are plenty; they remove hot pixels and fixed-pattern noise.
- **Flats** should be shot through the same lens at the same focus and aperture.
  They are averaged, optionally homogenized, and divided out to correct
  vignetting and dust shadows.
- **Alignment** is detected and solved in-house: star detection, triangle
  matching and RANSAC. **Rotation** is the default and is the right model for a
  fixed tripod: it solves the true rotation of the sky about the lens axis
  through an intrinsic matrix (`K R K⁻¹`) with a fitted focal length, which
  stays sub-pixel even when the field turns several degrees over the sequence.
  **Similarity** is a rotation/scale/shift fit for tracked mounts, **lens** adds
  a radial `k1` term for very wide glass, **complex** is a full homography for
  irregular distortion, and **off** trusts a locked-off camera.
- **Plate solutions.** A FITS frame that carries a `TAN` world-coordinate
  solution is read (CD matrix, CDELT/PC/CROTA, CRPIX/CRVAL, CUNIT) and used to
  predict where each reference star should land before matching starts. That
  turns a sparse field from a coin flip into a one-pass fit, and a frame that
  still fails is retried from its nearest aligned neighbour. The toggle lives
  in **Align + sky → Use FITS plate solution**; frames without a header simply
  use normal star matching. A stacked FITS export carries the reference frame's
  solution (scaled to the output grid) and a `HISTORY` record, so the result can
  be opened in an astrometry-aware tool.
- Every alignment reports its residual; frames whose star match is too weak are
  skipped and counted instead of silently dragging the stack.
- **Frame weighting** is optional and off by default. Each frame's sky noise is
  measured from row differences (a gradient or a star field cannot inflate it),
  and the integration weights it by `1/σ²` with a 16:1 cap. The same weight
  also compares star FWHM, so a soft or slightly trailed frame counts less
  instead of blurring the stack. Fixed-exposure sequences come out the same;
  on a synthetic mixed-exposure night the weighted mean lands within 4 % of the
  theoretical optimum and beats the plain mean by about 7 %, and one frame four
  times noisier no longer drags the average. All three integration methods use
  it, and the per-frame range is logged.
- The **sky region** can be a horizon boundary, a boundary with a soft gradient,
  or an irregular brush mask. Everything outside it is excluded from alignment
  and kept sharp in Freeze ground. Manual masks override automatic
  segmentation.

### Narrowband combination

**File → Combine Narrowband Masters…** (Ctrl+Shift+N) turns Hα, OIII and SII stacks
into one linear colour image. Give it linear 16-bit TIFF or FITS masters; the
channels are star-aligned onto Hα (a filter wheel shifts the field and
refocusing changes the scale), each channel's sky is levelled to Hα, and the
filters are mapped through HOO, SHO (Hubble) or HSO. Alignment and balance are
logged, and the result opens in Develop exactly like a stack. The reference
channel is never rescaled, so the final brightness stays anchored to Hα.

---

## Memory and performance

- Stacks stream: two passes over the frames, tiles in RAM, group means and a
  group median instead of a full cube, so a 200-frame full-resolution stack
  never holds every aligned frame at once.
- When the estimated image set exceeds roughly 40 % of physical memory, decoded
  frames go to a temporary disk cache automatically (`mws_cache_*`) and the
  second pass reads them back instead of re-decoding.
- **Preview** decodes half-size copies of at most a handful of evenly spaced
  frames and never writes output. It is the fastest way to check alignment,
  exposure and the sky mask.
- Develop renders a proxy and debounces slider changes. The calibration stages
  (background, deconvolution, star balance, sky neutralisation, SCNR,
  star-core repair) are cached between slider moves, so a Light or Colour drag
  costs about 0.35 s at 1400 px instead of 0.7 s; the full-resolution render
  happens once at export.
- Measured on an M-series laptop (16 GB): 65 full-resolution 9504 × 6336 frames
  through Deep sky + Freeze ground take about 3.4 minutes at 9.0 GB peak RSS,
  and all 192 frames of the turning set about 9.5 minutes at 7.4 GB. Star
  trails skips alignment, so the same 65 frames blend in about 3 minutes and
  192 frames in under 7. A 16-frame 4656 × 3520 FITS sequence with bias, darks
  and a plate solution stacks in 33 s at 4.4 GB. A 6-frame 6000 × 4000 RAW
  stack typically finishes well under a minute; complex distortion and gap
  filling are the slower options.

---

## Verified on real frames

The Milky Way homework set from
[photographingspace.com](https://www.photographingspace.com/mw-homework-gallery/)
— 11 Canon 5D Mark III CR2 frames, 24 mm at f/2.8, ISO 6400, 15 s, fixed
tripod — stacks unedited through Milky Way + Freeze ground:

| Measurement | Result |
| --- | --- |
| Frames | 11 of 11 used, 600 stars detected per frame |
| Alignment | rotation model, 0.20–0.32 px RMS |
| Sky noise | 0.0026 → 0.00086 (3.0× lower; √11 = 3.3×) |
| Output | 5796 × 3870, full-resolution stack in 72 s, 16-bit TIFF |
| Time-lapse | 9 sliding-window steps, sky level spread 0.96 % (0.0016), 24 fps MP4 |
| Segmentation | no horizon in the frame, correctly reported as all sky |

The corners of that set carry a red/magenta cast in the RAW frames themselves —
the lens vignettes heavily wide open and no flats were supplied. Add flats (or
crop) and the background evens out; the stack is not the cause.

The full terminal log, the per-frame table, the before/after image and the
reason each fix exists are in
[docs/EXAMPLE_REAL_DATA.md](docs/EXAMPLE_REAL_DATA.md).

---

## Project layout

```
milkyway_stacker/
  align.py         star alignment: similarity, homography, radial lens model
  calibration.py   master bias / dark / flat, hot pixels and stuck lines
  config.py        settings models and UI labels
  deconv.py        Richardson-Lucy deconvolution and PSF / FWHM helpers
  develop.py       non-destructive developer, presets, histogram, white balance
  enhance.py       auto brightness, HDR, light-pollution removal, star boost
  export.py        image / sequence / video writers and ffmpeg bridge
  fileio.py        atomic file writes
  fitsio.py        FITS image and header read / write
  imageops.py      colour conversion, preview stretch, resizing
  mask.py          sky masks and session serialisation
  output.py        stacked-result writers (TIFF / JPEG / PNG / FITS)
  tifftags.py      TIFF transfer-curve tags for linear masters
  wcs.py           FITS world coordinates (TAN) and plate-solution seeding
  pipeline.py      end-to-end job orchestration
  rawio.py         RAW / TIFF / FITS / PNG / JPEG decoding
  recipe.py        .nsp recipes and legacy .mws.json sessions
  samples.py       built-in demo nightscape generator
  segmentation.py  automatic sky / foreground separation
  sequence.py      trail build-up and source-frame generators
  stack.py         accumulation, sigma clipping, freeze, trail delegation
  stars.py         star detection
  trails.py        trail blends, comet tails, gap fill, automatic trail removal
  localnorm.py     per-frame sky-background (gradient) normalisation
  ui/              Qt interface (gallery, canvas, inspectors, help, export)
tests/
  test_core.py     alignment and stacking unit tests
  test_pipeline.py end-to-end disk-based pipeline test
  test_trails.py   trail blends, segmentation, gaps and streaks
  test_trails_gap.py  gap detection and filling, automatic satellite removal
  test_develop.py  developer maths, presets and white balance
  test_export.py   still, sequence, video and sample generation
  test_quality.py  star detection screening (margin, empty frames)
  test_stack_stream.py  streaming stack and memmap cache
  test_align_rotation.py  fixed-tripod rotation model
  test_dso.py      calibration, FITS, deconvolution and star-balance tests
  test_output.py   output encoding (TIFF / JPEG / PNG / FITS) tests
  test_wcs.py      FITS WCS parsing, scaling and seeded alignment tests
  test_weighting.py  inverse-variance frame weighting
  test_localnorm.py  sky-gradient matching, flux and foreground preservation
  test_narrowband.py  HOO/SHO/HSO combination and channel registration
  test_timelapse.py  moving / fixed sky, foreground lock, resume, tone
  test_ui.py       offscreen GUI tests
  test_ui_audit.py  loupe mapping, crop overlay, control gating
  test_export_audit.py  trail borders, sequence cleanup, CLI roles, comet tail
  test_io_audit.py  FITS/TIFF shapes, recipe safety, atomic writes, caps
tools/
  bench_core.py    A/B runner: stack, score and develop one frame set
  bench_dso.py     calibrated FITS sequence runner (public-data regression)
  stack_folder.py  headless stack of a folder, with per-frame report
  score_stack.py   star FWHM / elongation / satellite-streak scoring
  compare_runs.py  markdown comparison table from finished runs
  render_master.py re-develop a saved linear master at full resolution
  audit_ui.py      headless layout, tooltip and accessible-name audit
  run_ab.sh        sequential A/B passes for both frame sets
  make_icon.py     renders assets/AppIcon.icns
  build_app.py     builds the double-clickable .app bundle
  launcher.c       tiny native bundle launcher
docs/
  AUDIT.md         full audit verdicts and evidence
  ROADMAP.md       prioritised next work, verified claims and non-goals
  EXAMPLE_REAL_DATA.md  a full run on 11 real CR2 frames, with the log
  UI_AUDIT.md      headless layout audit notes
```

### Running the tests

```sh
.venv/bin/python tests/test_core.py
.venv/bin/python tests/test_pipeline.py
.venv/bin/python tests/test_trails.py
.venv/bin/python tests/test_trails_gap.py
.venv/bin/python tests/test_develop.py
.venv/bin/python tests/test_export.py
.venv/bin/python tests/test_quality.py
.venv/bin/python tests/test_stack_stream.py
.venv/bin/python tests/test_align_rotation.py
.venv/bin/python tests/test_dso.py
.venv/bin/python tests/test_output.py
.venv/bin/python tests/test_wcs.py
.venv/bin/python tests/test_weighting.py
.venv/bin/python tests/test_narrowband.py
.venv/bin/python tests/test_timelapse.py
QT_QPA_PLATFORM=offscreen .venv/bin/python tests/test_ui.py
QT_QPA_PLATFORM=offscreen .venv/bin/python tests/test_ui_audit.py
.venv/bin/python tests/test_export_audit.py
.venv/bin/python tests/test_io_audit.py
.venv/bin/python -m pyflakes milkyway_stacker tests tools
```

### Stacking a folder from the terminal

`tools/stack_folder.py` is the command-line twin of the Stack button. It
classifies lights, darks, flats and bias frames (by subfolder or filename),
runs the same pipeline the app runs, prints one row per frame (stars, align
residual, status), measures the sky noise before and after, and writes a
developed PNG, a 16-bit TIFF and a single-frame-vs-stack comparison:

```sh
PYTHONPATH=. .venv/bin/python tools/stack_folder.py ~/Pictures/MilkyWay \
    --mode milky --preview

PYTHONPATH=. .venv/bin/python tools/stack_folder.py ~/Pictures/M31 \
    --mode stars --darks ~/Pictures/M31/darks --out _runs/m31
```

Inputs are never modified; outputs go to a new `_runs/` folder unless `--out`
says otherwise. Add `--remove-streaks` to strip satellite or aircraft trails
from a still stack automatically (it is not used for time-lapse or trails).
Add `--normalize-background` to match each frame's sky gradient and dark level
to the reference before clipping (still stacks only).

### Benchmarking a real frame set

`tools/bench_core.py` runs one complete job (align, stack, segment, score,
develop) and writes `stack_linear.tif`, `sky_alpha.tif`, `develop_full.jpg`,
`score.json`, `summary.json` and `run.log` into an output folder:

```sh
PYTHONPATH=. .venv/bin/python tools/bench_core.py \
    --src "/path/to/frames" --out _runs/bench/my_run \
    --mode stars --method freeze --review-dim 2000

PYTHONPATH=. .venv/bin/python tools/compare_runs.py \
    --run old-core=_runs/bench/old_core \
    --run new-core=_runs/bench/new_core --out _runs/bench/compare.md
```

For a scientific sequence use `tools/bench_dso.py`. It takes a folder of FITS
lights plus optional bias / dark / flat folders, stacks at native resolution,
writes a scene-linear float32 master that keeps the base frame's plate solution
and records frame counts, timings and background statistics:

```sh
PYTHONPATH=. .venv/bin/python tools/bench_dso.py \
    --src _runs/data/bath_m51/red --darks _runs/data/bath_m51/darks \
    --bias _runs/data/bath_m51/bias --out _runs/bench/m51
```

`tools/run_ab.sh [start-step] [review|full]` chains the four deliverable runs
(deep sky and trails, on the core and trail frame sets) plus the baseline passes
without ever holding two full-resolution stacks in memory at once.

---

## Troubleshooting

**“Nightscape Studio needs setup”** — run `./setup.sh` in the project folder.
It creates `.venv` and installs the dependencies.

**A RAW file will not open** — make sure the camera model is supported by the
installed LibRaw. Convert to DNG with Adobe DNG Converter as a fallback.

**The result is soft or doubled** — check the preview first. If stars are
trailed, the frames were probably shot without a tripod or the exposure was too
long. If alignment fails on very few stars, try **Distortion → Complex**, add
more frames, or mark a sky region that excludes the landscape.

**Video export is unavailable** — install ffmpeg with Homebrew:

```sh
brew install ffmpeg
```

Then reopen the Export dialog. Image and sequence export do not need it.

**Colours look flat** — try a Develop preset, enable **Auto brightness** and
**HDR tone mapping** in Stack, or use **Neutralize sky** in Develop. For editing
elsewhere, export linear TIFF and stretch it in your editor.

**The app is slow** — preview is intentionally low-resolution. Full stacks are
CPU-bound; close other heavy apps and prefer **Distortion → Off** or **Lens**
over **Complex** unless you need it.

**I want a cleaner screen** — turn off the Help toggle to hide every ⓘ button.

---

## Roadmap: deep-sky track

Nightscape Studio stacks deep-sky frames with the same engine: star alignment,
sigma clipping, calibrated masters and a linear develop chain. The track below
is ordered by dependency. Items marked **done** are implemented and covered by
`tests/test_dso.py`; the rest are deliberately not half-built.

| # | Item | Status | What it adds |
|---|------|--------|--------------|
| DSO-0 | **Calibration engine** | done | Master bias, dark and flat built with a two-pass kappa-sigma clip (a cosmic ray in one frame cannot leak into the master), exposure/temperature matching, a hot-pixel map derived from the dark, cosmetic correction, and a scaled dark that survives a temperature change between sessions. |
| DSO-1 | **Linear processing** | done | Star-measured white balance (works when the Milky Way fills the frame), a 2-D polynomial background fit with chroma flattening, an STF preview stretch that clips nothing at the top, and an asinh linear stretch. |
| DSO-1b | **Deconvolution** | done | Richardson-Lucy with a Gaussian PSF, applied only to linear data, with iteration and PSF-radius controls. FWHM reduction is asserted on a synthetic star and flux is preserved. |
| DSO-2 | **Registration quality** | partial | FITS plate solutions (TAN) are read and used to seed star matching, so a sparse or widely rotated field aligns on the first pass; a frame that still fails is retried from its nearest aligned neighbour. Missing: SIP distortion terms, a mosaic canvas larger than one frame, and explicit meridian-flip handling. |
| DSO-3 | **Multi-session integration** | partial | Frames are weighted by inverse sky noise (1/σ² from row differences, so a gradient cannot fake the measurement) and by star FWHM, so soft focus is down-weighted too; both are capped at 16:1 and the per-frame multiplier is reported. A dark-sky level match can be enabled before clipping. Still missing: transparency (flux) scaling and drizzle for undersampled rigs. |
| DSO-4 | **Narrowband** | partial | **File → Combine Narrowband Masters…** reads Hα/OIII/SII masters, star-aligns them (filter wheels shift the field and refocusing changes the scale), levels each sky to Hα, and maps the filters onto RGB with HOO, SHO or HSO. Still missing: continuum subtraction (needs a matching broadband channel) and a filter-wheel shift model that also corrects rotation. |
| DSO-5 | **Rejection tuned for DSO** | partial | Sigma clipping rejects cosmic rays, and the opt-in satellite-trail pass finds long one-frame transients before clipping. The optional weighting also folds in star size, and an opt-in local normalisation matches each frame's sky background before clipping. Still missing: a per-frame weight map instead of one scalar. |
| DSO-6 | **Sensor defects in linear data** | partial | Hot pixels are mapped from the master dark and repaired with a 3×3 median; whole stuck columns and rows are detected separately and rebuilt by interpolating their clean neighbours (a median cannot fix a one-pixel-wide line). Still missing: adaptive debanding and amp-glow modelling. |
| DSO-7 | **Export and interchange** | done | FITS read/write (8/16/32-bit, BZERO, WCS keywords preserved), 32-bit float FITS output, the reference plate solution written into a stacked FITS, linear 16-bit TIFF with a linear transfer tag, and a linear JPG/PNG refusal so a tone curve cannot be faked by the format. |

The gating question for the remaining items was data, not code. Calibration is
proven on synthetic ground truth (known bias, dark current, defect positions, a
known star PSF) *and* on a public plate-solved set: the University of Bath
observatory M51 release (16 LRGB lights, bias and darks, ZWO ASI1600MM Pro),
downloaded by hand into `_runs/data/bath_m51` and stacked with
`tools/bench_dso.py`. That run exercises the real header path (16/16 frames
carry a TAN solution), a 30 s dark scaled to 32 s lights, and writes a
float32 master that keeps the base frame's WCS. Mosaic canvases, SIP
distortion and drizzle still need a solved multi-panel set before they are
worth building.

## Scope

Nightscape Studio deliberately focuses on stacking and developing a single
nightscape. It does not do panorama stitching, layer compositing, generative
fill or star removal, library cataloguing, or Windows/Linux builds.

---

Built with Python, NumPy, SciPy, OpenCV, rawpy and PySide6.
Inspired by Sequator and StarStaX, with a Mac-first interface and a full
non-destructive developer.
