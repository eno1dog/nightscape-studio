# Audit response — Nightscape Studio

Date: 2026-12-10
Baseline audited: `2c7390a` ("Add locked-foreground time-lapse with per-step saves and resume")
Response verified on: working tree after this pass (19 test files, pyflakes clean)

This is the point-by-point response to the full audit. It records what was fixed,
what was only partly fixed, what was deliberately deferred, and the claims we
believe are wrong. Every fixed behavioural defect has a regression test or a
reproducible build/CLI check; the evidence column names it. No images were
viewed during this work, and the real photos were only read.

Verdict key:

- **FIXED** — reproduced, changed, and covered by a regression test.
- **PARTIAL** — the actionable defect is fixed; a residual limitation is documented.
- **DEFERRED** — valid, but a refactor or distribution change beyond this pass.
- **WRONG** — the claim did not reproduce; evidence is given below.

Summary: **2/2 critical, 7/7 high and 24/24 medium findings fixed.** Of the seven
security notes, five are fixed, one is partial, and one (privacy of the
time-lapse manifest) is wrong as stated — though the underlying concern did
apply to the separate `report.json` and is fixed there. The test and
documentation findings are fixed except for pytest/CI wiring, which is deferred.

---

## Critical

### C1 — Moving-sky time-lapse mis-registered the base frame — FIXED

The diagnosis was correct. `Alignment.relative_to()` composed the right matrix
but copied `kind="identity"`, and three warp paths trusted the label instead of
the matrix. The base frame was therefore composited unwarped in every window it
did not centre.

Changes:

- `Alignment.kind_for_matrix()` derives the label from the composed matrix.
- `Alignment.relative_to()` uses it instead of copying `kind`.
- `Alignment.is_identity()` checks the matrix (`np.allclose(H, I)` plus zero
  radial term and no `inner`), not the label.
- Every warp fast path now calls `is_identity()` (`stack.py`, `pipeline.py`,
  time-lapse composition).

Regression test: `tests/test_timelapse.py` composes a base frame against a
transform fitted to a shifted reference and asserts the composed matrix is
actually applied — the case the old test could not see because it compared a
transform with itself.

### C2 — Temperature slider round-trip was exactly 2× — FIXED

Reproduced: write 40, read back 80. Both sides now use `75 * log2(wb_r / wb_b)`
(`milkyway_stacker/ui/develop_panel.py`, `_refresh_temp_tint` and `_set_wb`).
`tests/test_ui.py` writes a value, refreshes the panel, and asserts the slider
reads back the same number.

---

## High

| ID | Finding | Verdict | Change and evidence |
| --- | --- | --- | --- |
| H1 | 1:1 loupe inspected proxy coordinates as full-resolution pixels | FIXED | `_display_to_source()` maps the displayed rectangle back to source pixels for **both** axes, including the non-rotation branch that previously skipped the proxy→source scale. Test maps the centre of a 2000×1500 image and the top-left of a right-half crop, both to (1000, 750). |
| H2 | ffmpeg stderr pipe could deadlock the worker | FIXED | stderr now goes to `tempfile.TemporaryFile()` (`export.py`, `encode_video`), so the encoder can never block on a full pipe; the log is read after the write loop. Cancel is still checked between frames. |
| H3 | Movie gap-fill measured total sequence displacement | FIXED | `sequence.iter_trail_buildup` keeps the unwarped frame and passes `[previous, raw]` — two consecutive frames — to `estimate_gap_length`. The still stack already did this. |
| H4 | CLI classified frames by folder-name substring | FIXED | `_role_word()` requires the folder's whole name (after splitting), so "Dark Sky Park" is a place, not a dark-frame folder; filename role words still win. `tests/test_export_audit.py` covers both. |
| H5 | Session restore re-targeted the base frame by index | FIXED | The session stores the base path; `_apply_base_path()` resolves it by path, falls back to the index only when the path is gone, and logs which happened. Test covers both branches. |
| H6 | Homebrew ffmpeg invisible to Finder-launched apps | FIXED | `export.FFMPEG_CANDIDATES` probes `/opt/homebrew/bin/ffmpeg`, `/usr/local/bin/ffmpeg`, then `PATH`. `ffmpeg_path()` is the single probe used by the app and the CLI. |
| H7 | Bundle could not run on the macOS versions it advertised | FIXED (with documented residual) | The launcher is compiled with `-mmacosx-version-min=12.0` (verified `minos 12.0`); the plist floor is now **14.4**, the real minimum of the bundled Qt frameworks (`LC_BUILD_VERSION minos 14.4`, even though the wheel tag says `macosx_14_0`); README matches. `codesign` return codes and `--verify` are checked, and the build prints the Gatekeeper warning. The arm64-only, ad-hoc-signed, Gatekeeper-rejected and in-place (symlink to `.venv`) nature is now stated in the README as a local-development bundle, not a redistributable. See "Residual limitations". |

---

## Medium

| ID | Finding | Verdict | Change and evidence |
| --- | --- | --- | --- |
| M1 | Resume manifest ignored its version and inset | FIXED | `_TIMELAPSE_VERSION = 2`; resume compares version **and** inset (hardened `_as_int`). The fingerprint drops 12 keys that cannot change a rendered frame and keeps the code version. Test changes each inert setting and asserts reuse, then changes a real setting and asserts a re-render. |
| M2 | Enhance/frame-weight/colour controls were enabled but inert in time-lapse | FIXED | `StackPanel._update_enabled()` disables LP+HDR+auto-brightness+star boost+merge+frame weight+colour while time-lapse is on, and shows the `tl_note` explaining that the Develop profile replaces them. Test toggles time-lapse on and off and checks every control. Controls are disabled rather than implemented because `render_develop(preprocessed=True)` must use one measured profile; per-step enhancement is the pumping the feature exists to prevent. |
| M3 | Per-step save errors escaped as raw `OSError` | FIXED | Each `save_image()` is wrapped; failures become `PipelineError` with the frame number and original message. |
| M4 | A 3-frame master had no outlier rejection | FIXED | For exactly three usable frames, `calibration._combine` returns the per-pixel median (`sum − min − max`) instead of a mean-centred clip; four or more keep kappa-sigma. Test puts a cosmic ray in one frame and a dead pixel in another and asserts both are rejected. |
| M5 | Multiply blend left white warp borders | FIXED | `stack_trails` writes black where `tile_cnt == 0`, matching every other blend. Test shifts a frame by 32 px and asserts the uncovered border is black and invalid. |
| M6 | Sequence export deleted another project's numbered frames | FIXED | `save_sequence()` never deletes leftovers; it reports them through `log`/`warnings` and returns the exact list it wrote, which the encoder consumes. Test plants a foreign `Nightscape_00007.png` and asserts it survives a shorter re-run. |
| M7 | `(1, H, W)` FITS/TIFF cubes were sliced to `(1, H, 3)` | FIXED | `fitsio._to_rgb_planes()` and `rawio._normalise_planes()` squeeze a leading singleton plane, accept `(H, W, 1..4)` and `(3/4, H, W)`, and reject ambiguous shapes. Tests round-trip values, not just shapes. |
| M8 | Recipe loader coerced bad types and crashed raw | FIXED | `recipe.py` validates paths (`_path_list`), integers (`_int_field`), rejects non-finite numbers recursively, wraps every failure as `RecipeError` with the file path, and saves through `atomic_write`. Test round-trips a recipe and feeds six malformed payloads. |
| M9 | Radial inverse was a fixed 6-iteration fixed point | FIXED | Newton iteration (12 steps, early exit) with a fold clamp for barrel distortion. Round-trip error is < 1e-6 px for `k1` in `{-0.05, -0.20, -0.28, +0.15}`; beyond the fold it returns finite coordinates instead of flying to a corner. |
| M10 | Non-finite WCS keywords crashed later in stacking | FIXED | `wcs._float()` raises `WcsError` for NaN/Inf; `from_header()` checks NAXIS and returns `None`; `homography()` catches projection/linalg failures and drops non-finite points. Test feeds inf/nan into CRVAL, CRPIX, CD, CDELT, PC, CROTA and NAXIS. |
| M11 | Worker closure read Qt widgets off the GUI thread | FIXED | Before the export closure is created, the GUI thread collects `export_settings`, `develop`, `_export_mask()`, `stack_panel.collect()` and `gallery.paths()`; the worker only touches plain data. |
| M12 | Cancel during star detection joined every submitted task | FIXED | `_detect_all` uses an explicit pool and, on cancel, calls `shutdown(wait=False, cancel_futures=True)`: queued detections are dropped. Detections already running cannot be interrupted inside NumPy/OpenCV and finish on their own threads; the wait is now bounded by the worker count, not the frame count. |
| M13 | Stale crop overlay painted over a new image | FIXED | `ImageCanvas.set_images()` clears `_crop` as well as the drag anchors. Test sets a crop, replaces the image, and asserts it is gone. |
| M14 | Sky overlay rasterised at full stack resolution | FIXED | `_update_overlay()` renders at most 1400 px via `resize_to_max()` before `segmentation_overlay()`. |
| M15 | Float FITS/TIFF gain followed the per-frame peak | FIXED | `rawio._float_scale()` uses a subsampled 99.9th percentile: ≤1.001 → ×65535, ≤65535 → ADU untouched, >65535 → scale to 65535. FITS 8-bit is deterministically ×257. Test adds a 100.0 outlier and asserts only that pixel changes. |
| M16 | Richardson–Lucy flattened the darkest ~1 % | FIXED | Pedestal is now the dataset minimum (clamped ≥ 0), not the 1st percentile, so all samples stay non-negative and shadow noise survives. Test asserts the darkest 1 % keeps >50 % of its unique values and std while FWHM still shrinks. The auditor's reproduction was confirmed before the change. |
| M17 | `_as_rgb` clipped integer input to white | FIXED | Integer dtypes are normalised by `np.iinfo(dtype).max` before clipping; a uint16 3000 becomes ≈0.0458, not 1.0. Test covers uint8 and uint16. |
| M18 | Deconvolution PSF not rescaled for `max_dim` | FIXED | `render_develop()` computes `sigma_scale = resized_width / source_width` after the proxy resize and passes it to `_linear_preprocess()`, which scales the PSF. |
| M19 | Failed shared background fit reverted silently | FIXED | The time-lapse path logs a warning naming the consequence (per-step fits, possible pulsing) when `fit_background()` returns `None`. |
| M20 | `bench_dso.py` wrote the enhanced image as a linear master | FIXED | The bench now sets `mode="stars"` and `auto_segment=False`, writes `result.linear_image` (falling back to `result.image` only if absent), reports `mode`, and develops from the same linear master. |
| M21 | `--trail-blend` choices disagreed with the engine | FIXED | argparse choices are generated from `TRAIL_BLENDS`, so "screen" is rejected up front and "subtract" is accepted. Test checks every engine blend parses and every invalid one exits. |
| M22 | Thumbnail pool and cache grew across gallery resets | FIXED | `gallery.py` stamps tasks with a generation counter, drops results from older generations, prunes removed paths, and clears `_thumbs` on reset. |
| M23 | Right-drag permanently flipped the streak brush to erase | FIXED | Erase is a gesture-local `_erase_gesture` flag; `_paint_mode` is untouched and the toolbar keeps saying "Streaks". Test right-drags, asserts the mode is unchanged, then left-drags and asserts painting still works. |
| M24 | Inset always ≥2 and the border test was vacuous | FIXED | `_timelapse_inset()` returns 0 when the worst corner shift is < 0.5 px; the clamp is corrected. `_read_sequence()` no longer double-crops. The test inspects the saved frame shape and a border ring instead of asserting `inset > 0`. |

---

## Security assessment

| # | Finding | Verdict | Change and evidence |
| --- | --- | --- | --- |
| 1 | Predictable `.part` temp, non-exclusive open, symlink-follow truncation | FIXED | `atomic_write()` uses `tempfile.mkstemp()` (`O_EXCL`) in the destination directory, never deletes a pre-existing sibling, fsyncs the file before `os.replace` and the directory after, and preserves an existing file's mode (umask default for new files). `part_path()` is randomised. Test plants a symlink at the old predictable path and asserts the victim is untouched; a failed write leaves no temp. |
| 2 | `Recipe.save` and the manifest bypassed `atomic_write` | FIXED | `Recipe.save()` and `pipeline._write_timelapse_manifest()` both use `atomic_write`; the manifest is written with an explicit flush+fsync inside the context. Tests cover recipe atomic save and manifest `.part` cleanup. |
| 3 | FITS header scanner unbounded and quadratic | FIXED | `MAX_HEADER_BYTES = 1 MiB`; each new block is searched once, and a header without END raises `FitsError`. Test feeds 3 MiB through a counting reader and asserts ≤ cap + one block was read. |
| 4 | No dimension caps before allocation | FIXED | `MAX_IMAGE_PIXELS = 300 M` in `fitsio.py`, enforced by `read_fits`, `_skip_hdu` and `rawio._check_pixel_count`. TIFF uses the tifffile IFD before decode; PNG/JPEG are also bounded by Pillow's own bomb check (stricter). Test rejects a 1,000,000² FITS and a crafted PNG before decode, accepts 200 MP TIFF, rejects 400 MP. |
| 5 | Untrusted CRVAL crash | FIXED | Same fix as M10. |
| 6 | PATH resolution of ffmpeg and build tools; no `--require-hashes` | PARTIAL | ffmpeg now probes Homebrew paths (H6). `build_app.py` still uses `shutil.which()` for clang/codesign, which is correct for a command-line build step. The requirements are exactly pinned but not hash-pinned; adding hashes needs the wheel hashes for the pinned set and is left to the packaging pass. |
| 7 | Timelapse manifest stores absolute paths of every input frame | WRONG (concern fixed one file over) | The manifest contains exactly `version`, `fingerprint`, `frames` (a count), `groups`, `sky`, `inset`, `fps`, `completed` and `video` (the output path). Input paths are **hashed** into `fingerprint` and never written; the hash is a one-way digest. The claim about the manifest is therefore false. The privacy concern did reproduce in the *separate* `report.json`: it stored absolute paths for lights/darks/flats/bias and the source folder. It now records the source folder name and basenames only (`_provenance_names()`), so sharing the output folder no longer discloses the directory layout. Test: `test_report_provenance_is_share_safe`. |

---

## Test suite findings

- **Time-lapse guarantees untested — FIXED.** Added resume-after-cancel,
  fingerprint/version invalidation, a real movie encode checked with `ffprobe`,
  saved-border inspection, and manifest `.part` cleanup. The saved-foreground
  check now separates the bit-identical linear plate from the display pass; the
  README no longer calls the *saved frames* bit-identical.
- **Silent passes — FIXED.** `RecipeError` handling now has `else: raise`, the
  `_quick_start` call is asserted, and the frame-report filter is tested with
  synthetic rows.
- **`test_timelapse.py` leaked temp dirs and was missing from the README —
  FIXED.** `_tempdir()` registers an `atexit` cleanup; the file is listed with
  the other tests.
- **No pytest/CI wiring — DEFERRED.** The suite is deliberately script-style
  (`main()` functions, some parse arguments), so plain `pytest` collection would
  error. Converting it is a separate mechanical change; the documented runner is
  the per-file command in the README.
- **README drift — FIXED.** The nonexistent "atomic-write tests" are now real
  (`test_io_audit.py`); `test_quality.py` is described as star-detection
  screening, which is what it tests.

---

## Documentation accuracy

- **"macOS 12 or newer" — FIXED.** Launcher requires 12.0, Qt requires 14.4;
  the plist and README now say 14.4. The bundle is documented as arm64-only,
  ad-hoc signed, Gatekeeper-rejected (right-click Open) and in-place.
- **"bit-identical" foreground — FIXED (wording).** The README now says the
  *linear landscape plate* is bit-identical, and explains that the final
  denoise/sharpen pass can move a few isolated pixels by a few tenths of a
  percent each step.
- **"scene-linear float32 master" from `bench_dso` — FIXED.** It writes
  `result.linear_image`, sets deep-sky mode and disables segmentation.
- **Help drift — FIXED.** "View ▸ Show Help Buttons" is the documented action;
  the shortcut description no longer claims to be a complete key list.
- **Gap-length slider — FIXED.** The slider is now 3–101 px, matching
  `fill_gaps`; its reset default is 21, the engine's "detect automatically"
  sentinel (12 used to disable auto detection silently). `validate()` range-checks
  gap sensitivity, gap amount and trail tail too.

The 98–101 help-topic spot check found two misleading topics; both named items
were corrected. We did not re-audit all help text line by line in this pass.

---

## Architecture and maintainability

- **Config drift — FIXED.** `gap_length` default (21), slider range (3–101),
  engine clamp (3–101) and validation (3–101) now agree; the missing range
  checks were added.
- **`main_window.py` god object — DEFERRED.** The 9-module split is a large
  mechanical refactor. Behaviour is now covered by the offscreen tests, so the
  split can be done safely later; doing it in the same pass as the audit fixes
  would make the diff unreviewable.
- **Time-lapse block should be `timelapse.py` — DEFERRED.** Same reason.
- **Duplicated blend logic — PARTIAL.** The comet weights are now shared
  (`trails.comet_weights()`), so the still stack and the movie use the same head,
  tail length and 0.02 floor. The other duplication (sRGB inverse, DLT, path
  expansion, `_check_cancel`) remains.
- **Dead code — PARTIAL.** `Alignment.scaled`, `estimate_translation`,
  `run_app`, `zoom_changed`, `canvas.set_crop`, `_clipped_mean`,
  `_valid_count`, the `DISTORTION` dicts, the `bad_pixels` plumbing and
  `EnhancementProfile` are still present. None affects behaviour; removing them
  is deferred to avoid churn in the audit diff. (`Wcs.scaled` is a separate,
  used method and was never part of this list.)
- **241 lazy attributes / error taxonomy — PARTIAL.** Cancellation is no longer
  inferred from message text: calibration now raises `InterruptedError` like the
  sequence, trails and export code, and the pipeline classifies by exception
  type. The remaining taxonomy cleanup is deferred.
- **One auditor-refuted finding accepted.** We agree that
  `calibration.cosmetic_correct` does not mutate in place; `astype` copies.

### Pushback: "subtract semantics already disagree"

The audit lists the still and movie subtract blends as divergent. They are not:
the still stack computes `first − Σ(rest)` and clips once, the movie subtracts
frame by frame and clips each step. Because the accumulator only decreases,
clipping early and clipping at the end produce the same non-negative result.
The observable divergence was the comet floor: the movie decayed the
accumulator per step (`0.02` floor applied only to each decay factor), so old
frames could fade below the still stack's 2 % floor. That is now shared code and
has a regression test.

### Pushback: M12 severity

The audit says cancel "waits for all submitted tasks". That was true and worth
fixing for a 100-frame job, but it cannot be made instantaneous: detections
already inside OpenCV/NumPy cannot be interrupted. After the fix, queued work is
cancelled and at most `workers` in-flight frames finish. The guarantee is
"bounded wait", not "zero wait"; the audit's severity was fair, the wording
slightly stronger than the achievable fix.

---

## Verification performed

- All 19 test files pass:
  `test_core`, `test_pipeline`, `test_trails`, `test_trails_gap`,
  `test_develop`, `test_export`, `test_quality`, `test_stack_stream`,
  `test_align_rotation`, `test_dso`, `test_output`, `test_wcs`,
  `test_weighting`, `test_narrowband`, `test_timelapse`, `test_ui`,
  `test_ui_audit`, `test_export_audit`, `test_io_audit`.
- `pyflakes milkyway_stacker tests tools` is clean.
- The app bundle was rebuilt: `LSMinimumSystemVersion 14.4`, launcher
  `minos 12.0`, codesign failure surfaced as the expected Gatekeeper warning.
- Real-data time-lapse: 11 Canon CR2 frames, `--mode milky --timelapse 3`,
  9 groups, `sky: moving`, `inset: 22`, manifest version 2. A second run with
  the same arguments resumed all nine completed steps and only re-encoded
  (~95 s wall, versus 186 s cold). The nine frames were pixel-identical to the
  pre-refactor run; only the TIFF container metadata differs.
- New tests specifically cover the two bugs found while reviewing the audit
  fixes: the gap slider now stops at 101 px, and the movie comet tail matches
  the still stack's 0.02 floor (a 40-frame comparison to 1/255).

## Residual limitations (not audit findings)

Still absent or partial, and not claimed as fixed: mosaic canvas, SIP
evaluation, meridian-flip handling, drizzle, continuum subtraction, local
background normalisation, FWHM-weighted rejection, localisation/light theme,
pytest/CI wiring, hash-pinned requirements, and Developer ID notarisation. The
`.app` remains an in-place developer bundle, not a self-contained download.
