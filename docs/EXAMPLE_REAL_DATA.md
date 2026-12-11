# Worked example: 11 real Milky Way frames

A complete run on real camera files, kept as the reference case for the
pipeline. The frames are the free Milky Way homework set from
[photographingspace.com](https://www.photographingspace.com/mw-homework-gallery/):
11 Canon 5D Mark III `.CR2` files shot at 24 mm, f/2.8, ISO 6400, 15 s on a
fixed tripod — no darks, no flats, no tracking, a strong light-pollution
gradient, and no horizon in the frame.

This is deliberately the awkward case. A tracked deep-sky sequence is easier:
every frame has the same composition and no landscape. These frames rotate by
about 0.8° across the set and the sky gets brighter toward the bottom of the
frame, which is exactly where the segmenter used to invent a foreground.

![Single 15 s frame above, stack of 11 frames below](../assets/example_single_vs_stack.jpg)

*Top: one 15 s frame. Bottom: all 11 frames stacked and developed with the
Milky Way preset. Both images use the same preset and the same output size.*

## The command

```sh
PYTHONPATH=. .venv/bin/python tools/stack_folder.py _runs/mw_homework/raw \
    --mode milky --out _runs/mw_homework/full
```

This run leaves satellite-trail removal off, which is the default. The frames
contain no airplane or satellite track, so adding `--remove-streaks` (or
turning on **Remove satellite trails** in the app) reports nothing to remove
and produces the same stack.

Sky-background normalisation is opt-in too, and for the same reason: these
frames come from one dark session, so their dark levels already agree. Measured
on a five-frame, half-resolution average of these frames, each correction is
0.02–0.04 % of full scale and the linear stack moves by 3.1 × 10⁻⁵ RMS (max
1.0 × 10⁻⁴) — well under one 8-bit level (3.9 × 10⁻³). The final display can
still shift by a fraction of a percent because auto brightness and HDR
re-measure the (now very slightly different) sky, and a handful of star-core
pixels can flip a sigma-clipping decision. It matters for a twilight gradient
or a mixed-brightness sequence; the controlled-gradient check on these same
frames is written to `_runs/localnorm_real/report.txt`.

## The log

```
Nightscape Studio · headless stack
  source  _runs/mw_homework/raw
  scene   milky · freeze · full resolution
  frames  11 light
  output  _runs/mw_homework/full

  [ 12%] Loading frame 1/11 · CSM30799.CR2
  [ 22%] Loading frame 6/11 · CSM30804.CR2
  [ 32%] Loading frame 11/11 · CSM30809.CR2
  · No foreground found; treating the whole frame as sky.
  [ 42%] Finding stars 7/11
  · Detected 600 stars in the base image.
  [ 52%] Aligning frame 7/11
  · Frame 1: rotation, 507 stars, RMS 0.32px, scale 0.9999, rot -0.50°, f 7914px
  · Frame 2: rotation, 517 stars, RMS 0.30px, scale 1.0000, rot -0.44°, f 6942px
  · Frame 3: rotation, 513 stars, RMS 0.28px, scale 0.9999, rot -0.33°, f 7891px
  · Frame 4: rotation, 523 stars, RMS 0.24px, scale 1.0001, rot -0.12°, f 15536px
  · Frame 5: rotation, 532 stars, RMS 0.20px, scale 1.0000, rot -0.06°, f 14353px
  · Frame 7: rotation, 530 stars, RMS 0.24px, scale 1.0000, rot +0.06°, f 7785px
  · Frame 8: rotation, 532 stars, RMS 0.23px, scale 0.9999, rot +0.12°, f 4556px
  · Frame 9: rotation, 523 stars, RMS 0.26px, scale 0.9999, rot +0.18°, f 3442px
  · Frame 10: rotation, 526 stars, RMS 0.28px, scale 0.9999, rot +0.24°, f 4636px
  · Frame 11: rotation, 526 stars, RMS 0.30px, scale 0.9999, rot +0.30°, f 2885px
  [ 62%] Integrating frame 4/11 (pass 1)
  [ 72%] Integrating frame 2/11 (pass 2)
  [ 84%] Enhancing…
  · Applying HDR tone mapping.
  · Matching brightness.
  · Timing: load 4 s · segment 1 s · detect 1 s · align 2 s · stack 8 s · develop 1 s · total 18 s
  [100%] Done.

Per-frame report
   #  stars   rms px  status     name
   1    600     0.32  used       CSM30799.CR2
   2    600     0.30  used       CSM30800.CR2
   3    600     0.28  used       CSM30801.CR2
   4    600     0.24  used       CSM30802.CR2
   5    600     0.20  used       CSM30803.CR2
   6    600        —  used       CSM30804.CR2
   7    600     0.24  used       CSM30805.CR2
   8    600     0.23  used       CSM30806.CR2
   9    600     0.26  used       CSM30807.CR2
  10    600     0.28  used       CSM30808.CR2
  11    600     0.30  used       CSM30809.CR2

Summary
  used        11/11 frames
  source      raw · rotation alignment
  quality     checked 11, skipped 0, warned 0
  timing      load 4s · segment 1s · detect 1s · align 2s · stack 8s · develop 1s · total 18s
  sky noise   single 0.00262 → stack 0.00086 (3.0× lower; √N = 3.3×)
  size        5796×3870 px
```

Frame 6 is the reference frame, so it has no residual of its own (`—`).

## What the numbers mean

**Alignment.** The rotation model recovers a smooth −0.50° → +0.30° sweep at
0.20–0.32 px RMS across 500+ matched stars per frame. Scale stays within
0.0001 of unity, which is the correct answer for a fixed lens.

**Noise.** `sky noise` is measured on the linear data with a vertical
pixel-difference MAD, so gradients and the Milky Way band do not count as
noise. 11 frames should give √11 = 3.3×; the run gets 3.0×. The remaining 10 %
is the interpolation of the rotated frames, which correlates neighbouring
pixels.

**Tone.** The developed 16-bit master spans p1 0.084, median 0.174, p99 0.518,
max 0.99. 2.47 % of the frame sits above 0.4 (the band and the star field),
0.000 % is clipped at either end.

**Segmentation.** The bottom strip is within a few percent of the sky level, so
the frame is correctly reported as all sky and no ground plate is built.

## The time-lapse pass

The same 11 frames also exercise the sequence mode. Three-frame windows give
nine steps:

```sh
PYTHONPATH=. .venv/bin/python tools/stack_folder.py _runs/mw_homework/raw \
    --mode milky --timelapse 3 --out _runs/mw_timelapse
```

Each step is a full three-frame stack, then developed with the reference
frame's background model and one shared stretch. The measured result:

| Measurement | Result |
| --- | --- |
| Steps | 9, sliding window over 11 frames |
| Edges | 22 px trimmed so every rotated step covers the same rectangle |
| Sky pitch | median 0.1686–0.1702, spread 0.0016 (0.96 % relative) |
| Sky colour | R/G 1.040–1.048, B/G 0.927–0.937 |
| Timing | 189 s total: 97 s stacking, 83 s developing |
| Movie | `raw_timelapse.mp4`, 9 frames at 24 fps, 5752 × 3826, 21.8 MB |

The spread fell from **6.1 %** with a per-window background and a per-window
stretch to **0.96 %** here — about 0.014 stop, far below the ~1 % where a
sequence starts to shimmer. Most of what is left is real sky change, not
processing: the colour ratios and the band position move with the frames.

The same command with `--timelapse-sky fixed` pins the stars instead. On these
frames the band's brightest row stays within 0.0003 of the frame height
(compared with 0.0081 for the moving-sky run), the sky spread is 0.43 %, and no
edge trim is needed because every step shares one reference.

Resume is checked by running the identical command again: it reports
`Resuming the time-lapse: 9 of 9 frames are already saved`, re-renders only the
final step (so the job still returns a preview and a develop source) and
finishes in 41 s of stacking/developing instead of 180 s.

This set has no landscape, so the locked-foreground path is covered by the
synthetic test instead: a textured band is pasted into the bottom quarter of
every frame, and the test asserts the saved foreground is identical across
steps, for both *Freeze ground* and *Select* (peak difference under 0.3 % after
the 16-bit quantisation of the whole-frame display stages).

## What this run fixed

The first pass on this data looked wrong, and the numbers said why. Each item
below was a real bug, not a tuning preference.

| Symptom | Cause | Fix |
| --- | --- | --- |
| Stack looked noisier than one frame (display-space sky noise 0.0055 vs 0.0041) | Develop started from the HDR + auto-brightened stack and stretched it a second time | `StackResult.linear_image` keeps the untouched stack; Develop, the 1:1 loupe and export read from it |
| 17 % of the frame marked "foreground" and an unaligned plate blended into the sky | The light-pollution gradient (bottom within 8 % of the sky level) seeded a false ground mask | A horizon that steps by less than 25 % of the sky level is not a landscape; the frame is all sky |
| Stack took 11 s and mixed in a blurred copy of the stars | `freeze` always built the ground plate | The plate is skipped when the mask is all sky (stack time → 8 s) |
| Flat grey result: sky spanned only 0.148–0.249, 0.14 % above 0.4 | The Milky Way preset used fixed levels tuned on the synthetic demo | The preset starts from the STF auto stretch measured **on the sky mask**, then clips the black point (sky → 0.084–0.518, 2.47 % above 0.4) |
| ~10 % magenta cast (centre r/g 1.12) | SCNR ran after sky neutralisation and undid it | SCNR first, background balance last (centre r/g → 1.02) |

One thing this run does **not** fix, because it is in the data: the corners
carry a red/blue cast (corner r/g ≈ 1.8 in the raw frame, ≈ 1.2 in the centre).
That is the 24 mm lens's uncorrected vignetting at f/2.8. Supply flats, or crop.

## Reproducing it

The raw frames are not committed — they are the photographer's. Download the
set from the link above, then:

```sh
mkdir -p _runs/mw_homework
curl -L -o _runs/mw_homework/11x_raw.zip \
  "https://www.photographingspace.com/downloads/11x_ISO6400_f2.8_15s_5DMkIII_raw.zip"
unzip -q _runs/mw_homework/11x_raw.zip -d _runs/mw_homework

PYTHONPATH=. .venv/bin/python tools/stack_folder.py _runs/mw_homework/raw \
    --mode milky --out _runs/mw_homework/full
```

Every artefact in this document is regenerated by that command:
`compare.png`, `stack_preview.png`, `single_frame.png`, the 16-bit
`stack_develop.tiff`, and `report.json` with the per-frame rows, timings and
settings.
