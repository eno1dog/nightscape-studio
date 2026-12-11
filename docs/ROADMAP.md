# Roadmap — what to build next, and what not to build

Date: 2026-12-11
Baseline: `a612451` (20 test files green, `pyflakes`/`compileall` clean)

This roadmap synthesises five independent research passes over the same HEAD:
astro-imaging methods, remaining code gaps, performance and memory, robustness
fuzzing, and the editing workflow. Every claim below was re-checked against the
current working tree; findings that were already fixed or simply wrong are
listed at the end rather than carried forward as work.

Effort: **S** ≤ 2 days, **M** 3–10 days, **L** > 2 weeks. Extra RAM is peak
memory above the existing group planes, quoted for a 60 MP frame
(9504 × 6336, 723 MB float32 RGB). The 22 MP measurements in the performance
pass scale by 2.72.

---

## Landed in this pass

| Change | Commit | Evidence |
| --- | --- | --- |
| Frame weights include star FWHM, so soft focus is down-weighted | `f4dce6a` | `test_weighting.py` (Gaussian width, 4:1 clamp) |
| Time-lapse fingerprint covers input size and mtime; resume no longer trusts edited pixels | `f9c7745` | `test_timelapse.py` (`test_edited_input_re_renders_the_sequence`) |
| Stale time-lapse cleanup removes only files the previous manifest recorded | `f9c7745` | `test_timelapse.py` (`test_stale_cleanup_only_touches_recorded_outputs`) |
| Corrupt `completed` values re-render instead of aborting | `f9c7745` | `test_timelapse.py` (`test_corrupt_manifest_completion_is_recovered`) |
| Recipe numbers are type-checked and named; malformed FITS/TIFF errors carry the path | `6266522` | `test_io_audit.py`, `test_export_audit.py` |
| CLI file names and calibration-only folders are classified safely; `--out` output is not re-scanned | `6266522` | `test_export_audit.py` (`test_cli_scan_ignores_its_own_outputs`) |
| Clear All confirms and drops the stale recipe association; inert Format/Colour disabled; help and tour match behaviour | `a497f91` | `test_ui.py`, `test_ui_audit.py` |
| FITS exports the untouched linear plate and carries the reference WCS | `a05991e`, `3f5475d` | `test_output.py`, `test_wcs.py` |
| Frame plus working-plane memory budget decides the disk cache | `aa63bb2` | `test_pipeline.py` (`test_memmap_budget_includes_working_planes`) |
| Automatic satellite/aircraft trail detection and removal, opt-in | `12218ee` | `test_trails_gap.py` (`test_auto_streak_detection`), `test_pipeline.py` (`test_auto_streaks_are_removed`) |
| The implicit middle-frame alignment base is marked with ★ | `67cadbc` | `test_ui.py` |

The audit itself is in [`AUDIT.md`](AUDIT.md); the UI-specific pass is in
[`UI_AUDIT.md`](UI_AUDIT.md).

---

## Priority table

Ordered by user value per unit of risk. “State” is what exists at `a612451`.

| # | Improvement | Why it matters | Where it lands | Effort | Numerical risk | Extra RAM | State | Test plan |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | **Memory budget that includes the stack working set** | A 60 MP, 19 frame select stack can hold ~6.9 GB of frames plus ~8 GB of group planes in 16 GB. The old check compared frames alone with 40 % of RAM, so memmap started only at n ≥ 20. | `pipeline._load_arrays`, `estimate_stack` | S–M | Low (more disk cache is slower, not wrong) | −4 to −6 GB peak | **Done** in `aa63bb2` | Synthetic 60 MP decision table in `test_pipeline.py`; `test_memmap_cache_cleanup` still forces the disk path |
| 2 | **Local background normalisation** | Twilight gradients, moonlit vs dark sky and multi-session transparency differ across the frame. Sigma clipping then treats the gradient as signal, and mosaic panels seam. | New `localnorm.py`; `pipeline.run_job`; `stack._stack_accumulate`/`_stack_select`/`_stack_freeze` | M | Medium (nebulosity fitted as sky, tile seams) | <100 MB | **Done** in `a612451` | `test_localnorm.py`: gradient slope > 99 % lower, star flux within 1 %, half-frame step < 1/255; identity on identical frames; a nebula core and its contrast survive; foreground stays untouched; band-row sampling is asserted |
| 3 | **Transient detection and a meteor composite** | Satellites are routine and meteors are the thing nightscape users want. Detection and automatic removal are now in; preserving a meteor as a composite is not. | `trails.detect_streaks` / `replace_streaks`; `transients.py` for the composite | M | Medium (star chains, diffraction spikes, satellite vs meteor) | <100 MB (ROI composite) | Detection + removal landed; classification and composite not started | Detection at a 1600 px cap on real frames finds no clean-frame lines; an injected track is removed; meteor composite still needs a test |
| 4 | **Holy-grail exposure matching / deflicker** | `unify_exposure` is a global median gain with no temporal smoothing, and `_match_sky_level` is a ±10 % post-develop gain. A real day-to-night ramp pumps or clips. | `pipeline._load_arrays`, time-lapse loop, manifest | M | Medium (noise amplification, clipped highlights, over-smoothing) | ~0 (scalars) | Partial (`unify_exposure`, `_match_sky_level`) | 40 synthetic frames with a known ramp: sky medians within 1 %, log-gain slope within 3 %, injected flicker removed while the ramp survives; resume reproduces the same curve |
| 5 | **Star reduction + PCC-lite colour** | Milky Way users want the core to dominate instead of a wall of stars. Median-star grey balance is a crude colour assumption. | `develop.py`, new catalogue subset, `stars.detect_stars` | M | Medium (halos, saturation, filter mismatch) | 0.3–1 GB during blur | Not started | Known synthetic gains recovered within 2 %; grey stars stay grey; FWHM 15–20 % lower with flux within 5 % and no ringing; saturated stars excluded |
| 6 | **FITS provenance and geometry updates** | A stack already carries the base WCS, but crop/rotation/resize do not update or invalidate it, and `EXPTIME`/`DATE-OBS`/`OBJECT` provenance is lost. A wrong WCS is worse than none. | `wcs.Wcs`, `output.save_result`, `export.save_image` | S | Low (write only when the geometry is known) | ~0 | WCS header exists; geometry not handled | Crop moves `CRPIX`; resize scales the CD matrix; rotation drops WCS with a HISTORY card; absent header writes none; provenance cards survive |
| 7 | **PSF-aware rejection** | Rejection still uses one fixed dilation radius. A soft frame is now down-weighted but its own PSF is not accounted for in clipping. | `stars`, `quality`, `stack._stack_select` | S–M | Medium (per-frame windows change rejection) | ~0 | Weights only | Synthetic sigma 1/1.5/2 stars: per-frame dilation tracks FWHM; a trailed frame is warned and down-weighted; existing alignment/quality tests unchanged |
| 8 | **Cheaper Develop chain** | `_as_rgb` and `_align_mask` re-copy and re-scan the full frame at every stage. The linear chain is 6.9 s at 22 MP (≈19 s at 60 MP). | `develop._as_rgb`, `_align_mask`, `neutralize_sky_image` | S–M | Low–medium (`repair_star_cores` writes into its input) | −1 to −2 GB transient | Measured, not changed | Bit-identical output on random frames; NaN/inf still renders; >1 still clips; gains within 1e-3 when sky statistics are subsampled |
| 9 | **Skip the validity mask when a warp covers the frame** | The border mask costs 56 % of the image warp and runs twice per frame. A corner test costs 0.009 ms. | `stack._warp_frame_u16` | S | Medium (inset/homography edge cases) | −22 MB per warp | Measured, not changed | Existing border-mask test; a shift that exposes a 2 px border must still produce a mask |
| 10 | **Alignment refine without a second RANSAC** | 0.6–0.8 s per frame pair; a 2500-sample RANSAC runs on matches already gated by a known transform. | `align.estimate_alignment`, `_match_triangles` | S–M | Medium (low-inlier fields) | ~0 | Measured, not changed | 50 real pairs: same transform within 0.05 px and same failure set; all alignment tests |
| 11 | **Time-lapse window reuse** | Fixed-sky windows re-warp every frame from scratch, ~33× redundant over 500 frames, and reallocate the group planes per window. | `pipeline` time-lapse loop, `stack.stack_images` | L | Medium (window boundaries) | −2 to −3 GB churn | Not started | Window 1 byte-identical; fingerprints unchanged; a fixed-sky 50-frame benchmark |
| 12 | **Mosaic canvas (MVP, 2–4 panels)** | Milky Way arches and DSO panels; the missing DSO-2 item. | New `mosaic.py`; `Wcs`, tiled accumulation | L | High (SIP, projection, seams, 240 MP output) | 1.5–3 GB canvas | Blocked on SIP | Synthetic 2×2 panels cut from one scene with 20 % overlap: stars < 0.5 px, seam < 1 %, flux preserved; 4 × 60 MP memory benchmark under budget |
| 13 | **SIP evaluation** | Required for wide-field corners; not a standalone product feature. | `wcs.Wcs.pixel_to_sky` / `sky_to_pixel` | S–M | Medium (iterative inversion) | ~0 | Not started | Round-trip synthetic SIP coefficients; mosaic uses it |
| 14 | **pytest + CI wiring, hash-pinned requirements** | A single command and a remote gate for sharing; today each file runs itself. | `pyproject`/`pytest.ini`, CI config | S | None | ~0 | Not started | CI runs all 20 files plus lint on macOS and Linux |
| 15 | **Signed, relocatable macOS build** | The current bundle is arm64-only, ad-hoc signed, Gatekeeper-rejected and symlinks to `.venv`. | `tools/build_app.py` | M | None | ~0 | Partial, documented in README | `codesign --verify`, `spctl`, launch from `/Applications`, Intel/Rosetta check |
| 16 | **True comet stacking** | Keeps stars and the comet sharp by stacking two tracks. Distinct from the StarStaX-style trail fade. | New tracker; two accumulations; composite | L | High (head/star confusion, seams) | ~1.4 GB | Not started | Synthetic moving comet: centroid < 1 px, both sharp, no double stars |

### Must fix before sharing

1. **#14 pytest/CI** — the 19-file suite is good; it needs one command and a
   remote gate so a contributor cannot merge a red tree.  The 60 MP memory
   budget (#1) landed in `aa63bb2`.

WCS provenance (#6) is not a live defect: Export currently writes no WCS, so
it cannot be wrong, and Stack & Save writes the reference grid. Add WCS to
Export only together with the crop/resize/rotation maths and a test that a
rotated image drops the solution.

### Nice to have, in order

#3 meteor composite → #4 deflicker → #5 star reduction and PCC-lite →
#7 PSF rejection → #8/#9/#10 performance → #11 time-lapse reuse → #13 SIP →
#12 mosaic → #16 comet.

---

## Top three implementation notes

### 1. Local background normalisation — landed (`a612451`)

`localnorm.fit_corrections` fits one additive correction per accepted frame
against the reference, in aligned coordinates at a ~1000 px cap:

1. 16 × 12 grid. Tiles outside `alpha > 0.5`, with less than 20 % sky, with
   saturated pixels, or with `p80/median > 4` are rejected.
2. The tile **median** is the dark level. A low percentile was tried first and
   biased the fit because it samples a linear ramp at 20 % of a tile rather
   than its centre — on a synthetic gradient the bias was ~1.4e-4 (0.014 % of
   full scale). A median is spatially unbiased, and stars cover only a few
   percent of a tile, so it is still the background.
3. Per tile `b = median_ref - median_i`; MAD drops outlier tiles; rejected
   tiles are filled by four-neighbour diffusion (a global-median fill dents a
   bright nebula) and the grid gets a 0.3-tile Gaussian; `b` is clamped to
   ±0.03.
4. The correction is applied band by band in `_stack_accumulate`,
   `_stack_select` and the freeze pass. Only the band's own rows of the coarse
   map are sampled; compressing the whole map into each band was the one bug
   this pass produced. The sky alpha feathers the correction so the frozen
   ground plate is untouched.

A multiplicative gain was deliberately dropped. On real star fields the
percentile spread is dominated by stars and resampling, so the fitted gain
collapsed onto its 0.7–1.4 clamp and dimmed faint stars; a pure level match
removes the gradient and the seam while preserving flux above the background.
Opt-in (`StackSettings.local_norm`, the Stack inspector and
`--normalize-background`) and refused for trails, Align only and time-lapse.

Evidence in `tests/test_localnorm.py` and `_runs/localnorm_real/report.txt`:
a synthetic gradient's plane slope falls from 2.4e-4 to 2.3e-6 and the
half-frame step from 8.3e-4 to 8.2e-7; five real half-size CR2 frames with
injected 1 % gradients lose 98 % of their inter-frame residual (5.8e-3 →
9.5e-5), the corrected stack sits 6.5e-5 from the reference, and star flux
changes by 0.003 % median (p95 0.015 %). Identical frames give an exactly
identity map, and a nebula core and its contrast are unchanged.

### 2. Transient detection and meteor composite

**Landed (`12218ee`): detection and removal.** `trails.detect_streaks`
downsamples to a 1600 px cap, reuses `remove_streaks_frames(..., replace=False)`
so the connected-component/length/width test runs on a cheap copy, maps the
mask back with a one-pixel dilation and applies it at full resolution. Detection
must stay cheap: a satellite track is only a few pixels wide but is long and
present in one frame, so the reduction keeps the evidence. `replace_streaks`
works band by band and only reads the masked sub-bounding-boxes, so a diagonal
track never forces seven full frames into memory. On the 11 real frames a
clean run finds nothing; an injected 2 px track is found in exactly one frame
and removed.

**Remaining: classification and the meteor composite.** Detection currently
returns a mask, not a label. A satellite, meteor and aircraft strobe are all
thin transients:

```python
# per-frame residual on the detection copy
R = L_i - median(neighbour luma, k=7, excluding i)
sigma = 1.4826 * MAD(R[sky])
B = (R > max(6 * sigma, 2e-3))
```

Classify across frames by `(theta, rho)`: the same track in two or more frames
with monotonic motion is a satellite; one frame with no collinear neighbour is
a meteor candidate; several collinear segments in one frame are an aircraft
strobe. Reject compact blobs (cosmic rays, hot pixels), wide cloud edges and
star chains. Do not allocate a full-frame meteor layer. Store `(frame_index,
bbox, full-res mask)` per meteor, warp only the padded bbox after the normal
stack, feather the mask 2–3 px, and choose RGB from the frame where luma is
maximum along the line so the meteor colour does not shift.

Label results “transient” with confidence, not “satellite” or “meteor”, until
the sample sequence flags exactly the airplane and satellite and no clean
frame. Ship the composite only after that test passes.

### 3. Holy-grail exposure matching / deflicker

Two layers, both in linear light:

1. **Per-frame normalisation before stacking.** `_load_arrays` already has a
   robust sky median per frame. Use `g_i = clip(m_ref / m_i, 0.25, 4.0)`, then
   `log_g = savgol_filter(medfilt(log(g_i), 5), window=9..15, polyorder=2)`
   and `g_i = exp(log_g) * clip(g_i / exp(log_g), 0.85, 1.15)`. The trend keeps
   a real sunset; the residual clamp removes frame-to-frame flicker. Apply the
   gain to the whole frame (exposure is physical) and multiply `noise_i` by the
   same gain so inverse-variance weights stay correct.
2. **Render-time residual deflicker.** A low-resolution pre-pass over all
   windows measures `level_g = _sky_level(linear_ready, alpha)`, a Savitzky–
   Golay curve is fitted and stored in the manifest, and full resolution
   applies `clip(target[g] / level_g, 0.9, 1.1)` in float32 before
   `render_develop` (never on 8-bit output, which bands).

Clamp at 4× and report the clipped fraction rather than amplifying an
underexposed frame into noise. Make the smoothing window a setting; a window
that is too wide flattens a real sunset. Extend the manifest fingerprint with
the camera exposure metadata only if it changes the measured sky level.

The tests are numeric, not visual: known ramp, injected flicker, overlapping
windows with a frame-to-frame sky step < 1/255, resume reproduces the curve.

---

## Do not build (now)

| Item | Why not |
| --- | --- |
| **Drizzle** | Needs dithered, undersampled data and a mosaic canvas. 60 MP → 240 MP (≈2.9 GB float32 RGB) and most nightscape rigs are oversampled. Revisit after #12 and dither metadata. |
| **Meridian-flip special handling** | A flip is approximately a 180° field rotation, which the existing alignment already models. The mount flip is an acquisition problem; special-casing risks false positives. At most, log the fitted angle. |
| **Continuum subtraction** | Needs a matched broadband channel and filter curves; meaningless for OSC nightscapes and risky for real Hα. |
| **Full Gaia/SPCC** | Multi-GB catalogues and per-camera passbands do not fit an offline bundle. PCC-lite with a bright-star B−V subset gets the visible benefit. |
| **Star removal / generative fill** | Outside the README scope; inpainting leaves halos and destroys star colour. Star **reduction** is the aesthetic need. |
| **Global AI denoise** | Adds a model dependency, GPU/cloud assumptions and non-deterministic artefacts; local denoise plus stacking SNR is adequate. |
| **Per-pixel weight maps** | A full-res float32 weight is 240 MB per frame at 60 MP (24 GB for 100 frames). Scalar inverse-noise + FWHM weights capture most of the gain. |
| **Automatic panorama projection** | A general cylindrical/spherical stitcher is a different product. Keep the mosaic MVP TAN/DSO-panel scoped. |
| **A second HDR exposure-blending engine** | It overlaps holy-grail work; do not build it before #4 is solid. |

SIP is not a standalone feature: add it with the mosaic (#13 → #12).

---

## Claims checked and rejected

These were reported by the research passes but do not survive inspection at
`a497f91`.

| Claim | Verdict |
| --- | --- |
| “Time-lapse leaves Enhance/light-pollution controls enabled.” | **Wrong.** `StackPanel._update_enabled()` disables them and shows the time-lapse note; `test_ui_audit.py test_timelapse_gating` covers it. |
| “The Output-format help names a Stack & Save button.” | **Already fixed** before this pass; the card says Stack keeps the result in memory. |
| “Stack-panel Format/Colour are globally inert.” | **Wrong as stated.** They feed the Export dialog through `output_changed`. They were inert only in Align-only mode, where the output is always 16-bit linear TIFF; now disabled there. |
| “The `.nsp` manifest is a privacy leak.” | **Wrong in the audit's original form.** The time-lapse manifest stays beside the output and stores no source folder. The genuine leak was `report.json`; it now stores the source folder name and basenames only. |
| “Subtract semantics diverge between still and movie.” | **Mostly wrong.** The real divergence was the comet floor (0.02), now shared; the blend kernels agree. |
| “Cancel is instantaneous.” | **Wrong.** It is a bounded wait for the step in flight; the messages now say finished frames are kept. |
| 5760 × 3840 is a 60 MP frame. | **Arithmetic error** in the performance brief. It is 22.1 MP; 60 MP figures are analytic and marked as such. |

All nine robustness findings from that pass are fixed in `6266522`/`f9c7745`
and covered by regression tests.

---

## Constraints for whoever picks this up

- **Memory:** 16 GB total. Budget 0.72 × RAM for frames plus working planes;
  never run two full-resolution jobs at once.
- **Non-destructive:** never modify the user's source photos or
  `program test/* input`; write under `_runs/…` or `program test/outputs/`.
- **Verify behaviour, not appearance:** numeric assertions or text; no image
  inspection during QA. Show real outputs to the user at the end.
- **No fake features:** disable or document an inert control; never claim a
  feature that does not run.
- **Parity:** retain StarStaX trail modes, the live preview, calibration,
  resume and time-lapse behaviour while adding anything above.
- **Real data:** the 11-frame Canon 5D III Milky Way set under
  `_runs/mw_homework/raw/` is the usability check; synthetic data is for
  numerical regressions only.

Verification for this document:

```sh
PYTHONPATH=. QT_QPA_PLATFORM=offscreen .venv/bin/python tests/test_*.py
.venv/bin/python -m pyflakes milkyway_stacker tests tools
.venv/bin/python -m compileall -q milkyway_stacker tests tools
git diff --check
```
