# Nightscape Studio

A Mac-native astrophotography studio for nightscapes: stack deep-sky frames or
build long star trails, then perfect the result in a full non-destructive
developer and export a still, a numbered sequence or a movie.

Nightscape Studio keeps the Sequator-style workflow it grew from — star
alignment, dark/flat calibration, sigma clipping, freeze ground, align only,
light-pollution removal, HDR, star enhancement, merge pixels and time-lapse —
and adds StarStaX-style trail blending plus a Lightroom-shaped Develop
workspace.

![Nightscape Studio](assets/screenshot.png)

---

## Quick start

1. **Double-click `Nightscape Studio.app`** (or `Nightscape Studio.command`).
   On first launch the app offers to run `setup.sh`, which creates the local
   Python environment and installs the dependencies.
2. Drag **light frames** onto the gallery. RAW files from most cameras
   (NEF, CR2/CR3, ARW, RAF, RW2, DNG, …), 8/16-bit PNG, TIFF and JPEG all work.
3. *(Optional)* add **dark frames** and **flat frames** in the left column.
4. Pick **Deep sky** or **Star trails** in the Stack inspector.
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

- macOS 12 or newer (tested on macOS 26 / Apple silicon)
- Python 3.10–3.12
- ~2 GB free disk space for the Python environment
- Optional: **ffmpeg** for movie export (`brew install ffmpeg`). Without it,
  still sequences and images export normally.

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
cd "milkyway stacker"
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
Finder. Dark and flat frame lists sit below it.

The center canvas shows the base frame or the finished stack. The toolbar gives
you fit/1:1 zoom, a **compare** mode, the sky/foreground overlay, the streak
brush, crop and a neutral-pick eyedropper.

The right-hand inspector collects:

| Group | Controls |
| --- | --- |
| Stack | **Deep sky / Star trails**, method, sigma clip |
| Trails | six blend modes, comet tails, tail length, fade, align trail frames, gap filling (auto length, sensitivity, amount), auto sky/foreground, overlay, streak brush |
| Align + sky | distortion model (off / lens / complex), sky region editor, reduce dynamic noise, unify exposure, homogenize flats |
| Enhance | auto brightness, HDR tone mapping, light-pollution removal (deep / uneven) with strength and IAA, star light enhancement, merge pixels |
| Output | direct-write format and colour space for time-lapse / align-only jobs |

**Methods**: *Select best pixels* (three-pass sigma clipping) is the default for
deep-sky work; *Accumulation* averages frames; *Freeze ground* keeps the base
frame's landscape sharp while stacking the sky; *Align only* exports aligned
linear 16-bit TIFFs into a folder you choose when you press Stack.

### Develop

Develop is non-destructive and always works on a proxy preview, with full
resolution applied only at export. Controls are grouped into:

- **Presets** — Neutral, Milky Way, Star Trails, Deep Sky.
- **Target** — whole image, sky or foreground, with a feather radius and mask
  editing. Sky and foreground each keep independent adjustments.
- **Light** — exposure, contrast, highlights, shadows, whites, blacks.
- **Colour** — temperature, tint, saturation, vibrance, neutralize-sky and
  pick-neutral eyedropper.
- **Detail** — clarity, denoise, sharpen.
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
  measures inter-frame star displacement automatically; sensitivity and amount
  control how much is filled.
- **Auto sky / foreground** separates the landscape from the sky using temporal
  variance and edge refinement. The overlay button shows the result, and manual
  sky-region edits always override it.
- **Streak removal**: brush over an aircraft or satellite trail on the canvas,
  then stack again. The painted region is repaired from the other frames.

---

## Export

The **Export…** dialog offers three destinations:

- **Image** — one finished frame as 16-bit TIFF, 8-bit TIFF, JPEG or PNG, with
  quality, resize percentage and sRGB / Adobe RGB / linear output.
- **Sequence** — a numbered still sequence written to a folder. For star trails
  the sequence is the trail build-up; for deep-sky it is the source frames, with
  the current develop edits baked in.
- **Video** — H.264 or HEVC MP4, or ProRes MOV, with frame rate and resolution.
  Uses the system **ffmpeg**; if it is missing, the dialog explains how to
  install it and still-sequence export remains available.

The finished image is rendered at full resolution. Sequence and movie frames
render at up to 2560 px (sequence) or 1920 px (video) on the long edge to keep
encoding practical.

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

---

## Calibration and alignment

- **Darks** should match the light frames' exposure, ISO and sensor temperature.
  4–16 frames are plenty; they remove hot pixels and fixed-pattern noise.
- **Flats** should be shot through the same lens at the same focus and aperture.
  They are averaged, optionally homogenized, and divided out to correct
  vignetting and dust shadows.
- **Alignment** is detected and solved in-house: star detection, triangle
  matching and RANSAC. Similarity (rotation + scale + translation) is the
  default; homography handles complex perspective; a radial `k1` fit handles
  ordinary wide lenses.
- The **sky region** can be a horizon boundary, a boundary with a soft gradient,
  or an irregular brush mask. Everything outside it is excluded from alignment
  and kept sharp in Freeze ground. Manual masks override automatic
  segmentation.

---

## Memory and performance

- Full-resolution frames are processed in tiles, so very large stacks do not
  need to fit in RAM at once.
- When the estimated image set exceeds roughly 40 % of physical memory, frames
  are written to a temporary disk cache automatically.
- **Preview** decodes half-size copies of at most a handful of evenly spaced
  frames and never writes output. It is the fastest way to check alignment,
  exposure and the sky mask.
- Develop renders a proxy and debounces slider changes; the full-resolution
  render happens once at export.
- A 6-frame 6000 × 4000 RAW stack typically finishes well under a minute on
  Apple silicon. Complex distortion, auto segmentation and gap filling are the
  slower options.

---

## Project layout

```
milkyway_stacker/
  align.py         star alignment: similarity, homography, radial lens model
  calibration.py   master dark / flat construction and application
  config.py        settings models and UI labels
  develop.py       non-destructive developer, presets, histogram, white balance
  enhance.py       auto brightness, HDR, light-pollution removal, star boost
  export.py        image / sequence / video writers and ffmpeg bridge
  imageops.py      colour conversion, preview stretch, resizing
  mask.py          sky masks and session serialisation
  output.py        direct 16-bit TIFF / JPEG writing
  pipeline.py      end-to-end job orchestration
  rawio.py         RAW / TIFF / PNG / JPEG decoding
  recipe.py        .nsp recipes and legacy .mws.json sessions
  samples.py       built-in demo nightscape generator
  segmentation.py  automatic sky / foreground separation
  sequence.py      trail build-up and source-frame generators
  stack.py         accumulation, sigma clipping, freeze, trail delegation
  stars.py         star detection
  trails.py        six trail blends, comet tails, gap fill, streak removal
  ui/              Qt interface (gallery, canvas, inspectors, help, export)
tests/
  test_core.py     alignment and stacking unit tests
  test_pipeline.py end-to-end disk-based pipeline test
  test_trails.py   trail blends, segmentation, gaps and streaks
  test_develop.py  developer maths, presets and white balance
  test_export.py   still, sequence, video and sample generation
  test_ui.py       offscreen GUI tests
tools/
  make_icon.py     renders assets/AppIcon.icns
  build_app.py     builds the double-clickable .app bundle
  launcher.c       tiny native bundle launcher
```

### Running the tests

```sh
.venv/bin/python tests/test_core.py
.venv/bin/python tests/test_pipeline.py
.venv/bin/python tests/test_trails.py
.venv/bin/python tests/test_develop.py
.venv/bin/python tests/test_export.py
QT_QPA_PLATFORM=offscreen .venv/bin/python tests/test_ui.py
.venv/bin/python -m pyflakes milkyway_stacker tests tools
```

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

## Scope

Nightscape Studio deliberately focuses on stacking and developing a single
nightscape. It does not do panorama stitching, layer compositing, generative
fill or star removal, library cataloguing, or Windows/Linux builds.

---

Built with Python, NumPy, SciPy, OpenCV, rawpy and PySide6.
Inspired by Sequator and StarStaX, with a Mac-first interface and a full
non-destructive developer.
