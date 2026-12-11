# Interface audit and design research

_December 2026 · Nightscape Studio 1.x_

This is a working audit, not a redesign proposal. It records what the current
interface does well, what measurably gets in the way, what the established
astrophotography tools do differently, and which changes were made in this
pass. Measurements come from the live Qt widget tree at the window's advertised
minimum size, from the theme's colour values, and from the existing regression
runs. No screenshots were inspected.

Reproduce the structural half with:

```bash
PYTHONPATH=. QT_QPA_PLATFORM=offscreen .venv/bin/python tools/audit_ui.py
```

---

## 1. Where the interface stands

| Area | Assessment | Evidence |
| --- | --- | --- |
| On-ramp | **Strong** | Empty-state canvas, sample project, hint strip with one-click fixes, 103 help topics behind 107 ⓘ buttons |
| Information architecture | **Strong** | Two explicit workspaces (Stack, Develop); the frame list disappears in Develop so the photograph gets the space |
| Inspector | **Strong** | Progressive disclosure: sections collapse, irrelevant controls hide rather than just disable, every slider has a reset |
| Canvas | **Good → strong** | Zoom, pan, split compare, crop with Shift-square, mask overlay, streak brush; previously keyboard-poor |
| Long-job feedback | **Good → strong** | Fractional progress, phase messages, live log; ETA was missing |
| Recovery | **Good** | `.nsp` recipes, develop undo/redo, unsaved-recipe prompt; no session restore or crash recovery |
| Accessibility | **Good → strong** | All theme pairs pass WCAG AA; icon-only buttons were unlabelled; focus states were invisible |
| Visual language | **Strong** | Near-black graphite, one sand accent, flat rails, consistent 11–21 px type scale; the image is the brightest object |
| Frame management | **Adequate** | Thumbnail gallery, base-frame choice, sortable frame report with CSV export; no metadata badges or filters |
| DSO depth | **Growing** | Plate solving, stuck-line repair, frame weighting, narrowband; mosaic/drizzle/continuum work still open |

### Measured before this pass

- The window advertised a **1080 × 700** minimum while its content demanded
  **1154 px**. The canvas was the victim: a 520 px minimum plus 272 px and
  304 px rails could not fit. At the stated minimum, the centre column was
  squeezed and the action bar was one message away from clipping.
- **28** visible interactive controls had no tooltip; **73** had no accessible
  name. Most were icon-only or label-adjacent controls (`i`, `↺`, `−`, `＋`,
  segmented buttons, checkboxes).
- The canvas accepted only `F`, `0`, `1` and `Esc`. There was no keyboard zoom,
  no before/after key, no arrow-key pan, no trackpad pinch, and no right-click
  menu.
- The action bar showed a message but no time estimate during 3–10 minute
  full-resolution stacks.
- The macOS modified indicator never appeared: the title used a trailing `*`
  but `setWindowModified()` was never updated.
- The **Details** menu item and the **Details** button could drift out of sync.
- There was no way to add a folder of lights, no Bias entry in the File menu,
  no frame-report command outside the action bar, and no last-session restore.
- Contrast was already healthy (WCAG AA or better everywhere):

  | Pair | Ratio |
  | --- | --- |
  | Text on panel | 16.9:1 |
  | Secondary text on panel | 11.0:1 |
  | Muted text on panel | 5.6:1 |
  | Accent on panel | 9.0:1 |
  | Warning on panel | 9.3:1 |
  | Danger on panel | 6.8:1 |

### Measured after this pass

- `minimumSizeHint` is **1034 × 513** at the 1080 × 700 minimum; the canvas is
  440 px wide and no label is clipped.
- Missing tooltips: **3** (two self-labelled workspace segments and Qt's
  internal spin-box line edit). Missing accessible names: **1** (the same
  spin-box line edit).
- No clipped labels; no horizontal scrollbar in either inspector.
- Keyboard, pinch, context menu, clipping overlay, ETA, session restore and
  focus rings are in place.
- The new audit command above is part of the repository.

---

## 2. What the other tools teach

### PixInsight

The reference for depth: a module for everything, scripting, masks, previews,
and total control. Its weakness is the absence of a default path. Reviewers
consistently describe the interface as scientific, dense and slow to learn;
users assemble a workflow from dozens of processes before producing a picture
they like.

**Borrow:** modeless tools, previews on the image, a visible processing
console, and the expectation that a serious user will want to tune everything.
**Do not borrow:** a flat wall of processes with no next step, or jargon in the
primary labels.

Sources: <https://astrobackyard.com/image-processing-software>,
<https://telescopespecs.com/pixinsight-vs-siril-comparison>

### Siril

Siril wins on approachability without hiding the manual path: scripted
one-click preprocessing gets a beginner to a calibrated master, then the same
app exposes the individual steps. Its viewer has a right-click context menu,
per-channel tabs for colour images, a history dropdown on Undo, and quick PSF
photometry.

**Borrow:** right-click commands on the image (added), a visible history the
user can jump around in (still open), channel-aware viewing for narrowband
(still open), and a one-click path that does not lock the manual path.
Source: <https://siril.readthedocs.io/en/latest/GUI/main-interface.html>

### Astro Pixel Processor

APP is the “structured workflow” school: load, calibrate, register, integrate,
then post-process, with a wizard for mosaics and strong local normalisation.
Its interface is frequently called clunky, but the sequence is legible.

**Borrow:** a legible phase sequence and explicit multi-session/mosaic entry
points. **Do not borrow:** modal wizards that hide the data while they run.
Sources: <https://www.stastrophotography.com/pixinsight-vs-astro-pixel-processor-which-is-best-for-astronomical-image-stacking>,
<https://akastroid.com/blog/best-astrophotography-processing-software-2026>

### Sequator

“Simple but powerful”: a handful of decisions (Align stars, Freeze ground,
Trails), automatic parameters, and a sky-region brush with wheel-controlled
size. It deliberately refuses to expose every option.

**Borrow:** automatic defaults, a sky-region workflow that is a first-class
step rather than an advanced setting, and brush-size feedback on the canvas.
Nightscape Studio already matches most of this; the remaining gap is a
one-glance explanation of what the chosen composition mode will do before the
stack starts.
Source: <https://sites.google.com/view/sequator/manual>

### StarStaX

The closest peer for trails. Its current interface keeps the sequence, result,
histogram and finishing tools in one window, has tooltips on nearly every
control, supports six blend modes, dark frames, gap filling, streak removal and
comet tails, and uses `+`, `−`, `F` and `Z` for zoom. A common criticism of the
older build was undersized controls on high-resolution screens.

**Borrow:** keyboard-first viewing (added), one-window workflow (already
matched), memory estimates before a long blend (still open), and hover help
everywhere (added/verified).
Sources: <https://markus-enzweiler.de/software/starstax>,
<https://markus-enzweiler.de/software/starstax/starstax-usage>,
<https://www.digitalcameraworld.com/reviews/starstax-review>

### Mainstream photo editors

Lightroom, Capture One, Affinity Photo and Photoshop establish the gestures
users already know: space for before/after, `J` for clipping, non-destructive
history, presets, a filmstrip, copy/paste of settings, and a crop overlay with
composition guides.

**Borrow:** those exact gestures (before/after, clipping, third-line crop
guides, presets, undo/redo), because they cost nothing to learn.
**Do not borrow:** layer stacks and adjustment-brush complexity that would
compete with the astro-specific pipeline.

---

## 3. Principles for this app

1. **One obvious next step.** The hint strip and the two action-bar buttons
   should always answer “what now?” before the help system does.
2. **The photograph is the interface.** Chrome stays graphite; the accent is
   reserved for the primary action and the active tool.
3. **Explain in place.** A hover tooltip and a pinned card use the same words.
   No control should require leaving the window to understand.
4. **The keyboard belongs to the image.** Space, `F`, `Z`, `+`, `−`, arrows,
   `J`, `C`, `K`, `B` and `Esc` should work while the canvas has focus.
5. **State is visible.** Progress, ETA, skipped frames, weights, clipping,
   unsaved changes and the last session all have a place on screen.
6. **Recoverable by default.** Non-destructive develop, undo/redo, recipes,
   reset buttons, and a last-session restore.
7. **Calm under load.** Long jobs show phase, fraction and a smoothed estimate;
   the log is available but not shouting.

---

## 4. Changes in this pass

| Change | Why | Where |
| --- | --- | --- |
| Responsive minimum size | The advertised 1080 px minimum used to clip; canvas and rails now fit | `ui/canvas.py`, `ui/main_window.py` |
| Keyboard canvas | `+ − F Z 0 1`, arrows, Space, `Esc`; pinch-zoom; shortcuts sheet | `ui/canvas.py`, `ui/shortcuts.py`, Help ▸ Keyboard Shortcuts |
| Clipping warning | `J` paints blown highlights red and crushed shadows blue; display-only | `ui/canvas.py`, View ▸ Clipping Warning |
| Right-click canvas menu | Fit, 100%, before/after, crop, pick, clipping without leaving the image | `ui/main_window.py` |
| Tooltips + accessible names | Every inspector field now reuses its help-card wording; icon buttons are named | `ui/widgets.py`, `ui/filelist.py`, `ui/help.py` |
| Visible focus rings | Tab users can see where they are | `ui/theme.py` |
| Progress ETA | Elapsed/fraction estimate, smoothed across phases, elided status text | `ui/main_window.py` |
| Session restore | File ▸ Reopen Last Session; file list and base frame survive a restart | `ui/main_window.py`, QSettings |
| File menu gaps | Add Bias Frames…, Add Light Folder…, Frame Report… | `ui/main_window.py` |
| Stack reset | One footer button returns every stacking option to its default | `ui/stack_panel.py` |
| Dirty indicator | Native macOS modified dot via `setWindowModified` | `ui/main_window.py` |
| Details sync | Menu and button can no longer disagree | `ui/main_window.py` |
| Log copy | Copy the processing log for a bug report | `ui/main_window.py` |
| Crop guides | Rule-of-thirds lines while drawing a crop | `ui/canvas.py` |
| Fit read-out | Zoom label says “Fit 23%” instead of just “23%” | `ui/main_window.py` |
| Refresh audit tool | `tools/audit_ui.py` makes the structural checks repeatable | `tools/audit_ui.py` |
| Sky-background toggle | Opt-in **Normalise sky background**, gated out of trails, Align only and time-lapse | `ui/stack_panel.py`, `ui/help.py` |

Verification: all 20 test files pass; `pyflakes`, `compileall` and
`git diff --check` are clean. The UI test now asserts the 1080 px layout, field
tooltips/accessible names, the shortcut sheet, canvas keys, clipping colours
and last-session restore.

---

## 5. What is still worth doing

Ordered by user-visible value per unit of work.

### Next

Nothing queued: the frame-report filter, the last item here, landed in the
third pass.

### Later

| Item | Why |
| --- | --- |
| Mosaic canvas | Required for multi-panel DSO work; the DSO-2 backlog item |
| SIP distortion terms | TAN-only plate solving leaves wide-field corners uncorrected |
| Drizzle | Recovers sampling on undersampled rigs; pairs with the mosaic canvas |
| Continuum subtraction | Makes Hα narrowband usable without a broadband channel |
| Multi-session library | Group nights by target, filter and exposure instead of one flat list |
| Localisation | The UI is English-only; Qt translation hooks are not wired |
| Follow-system appearance | A light theme is not needed for astro, but system accent/high-contrast support is |
| Scripted/batch operation | Siril and PixInsight both expose a script path; a CLI already exists, a recipe queue does not |

### Deliberately not planned

- A PixInsight-style wall of processes. The guided path is the product.
- Modal wizards that hide the image while processing.
- Layer stacks and adjustment brushes. Masks and the develop chain cover the
  astro use case without the complexity.
- Tiny icon-only toolbars. Text labels and 19 px help targets are easier to hit
  than the controls criticised in the StarStaX review.

---

## 6. Full-interface pass (second December 2026)

The earlier pass polished the shell. This pass restructured the workflow around
the scene and made long jobs legible while they run.

### Scene is the first decision

The Stack inspector now opens with a three-way **Milky Way / Deep sky / Star
trails** selector. Milky Way is the default: it selects the `freeze` method so
the landscape comes from the chosen reference frame, and turns on automatic sky
segmentation. Deep sky stacks stars only; Star trails keeps the camera locked
off and exposes the trail controls. The scene also chooses the matching Develop
preset unless the user has already edited the picture. Mode, method, mask and
the help card all agree on the same model in `config.py`, `pipeline.py`,
`stack.py`, `ui/stack_panel.py` and `ui/hints.py`.

### Calm under load

- **Live stack preview.** While a full-resolution stack integrates, the pipeline
  emits a ≤640 px running mean roughly sixteen times. It is decimated before it
  is resized, so a 60 MP frame costs ~10 ms instead of ~100 ms, and it never
  copies a full-resolution array across threads. The canvas shows it with
  “Live preview · stacking” until the finished frame arrives. A per-run token
  drops stale frames so a late preview cannot overwrite the result.
- **Status strip.** The action bar is now two rows: commands first, then a
  full-width status line with the phase message, smoothed ETA, a determinate
  progress bar and Cancel. The message is never elided while a job runs.
- **No stutter while moving the pointer.** The cursor read-out has a fixed width
  and only updates when the integer pixel changes; the canvas repaints on hover
  only for a real tool (streak brush, crop, colour pick), not in browse mode;
  and image drawing samples only the visible source rectangle instead of
  re-scaling the whole photograph on every paint.
- **Preflight cost.** The Stack footer shows “192 frames · 6000×4000 ·
  ≈ 7.4 GB · ~5:20 left” before the job starts, using the same working-set
  model the stack allocates.

### The six open improvements

| Item | What changed |
| --- | --- |
| Memory/time preflight | `pipeline.estimate_stack` models peak bytes and run time; shown in the Stack footer and refreshed on every settings change |
| Clickable history | Undo/redo now sit beside a named history picker (“3 · Exposure · Contrast”) that jumps to any earlier step |
| 1:1 develop detail | A checkable **1:1 Detail** button renders a full-resolution window under the pointer through the whole develop chain and shows it at actual pixels |
| Gallery quality badges | After a stack, each thumbnail carries a compact pill such as “★ 214 · σ 63”, in the danger colour when the frame was skipped |
| Export size estimate | The Export dialog shows “6000 × 4000 · 16-bit TIFF · ≈ 137 MB”, including the frame count for sequences |
| Copy/paste settings | Edit ▸ Copy/Paste Develop Settings round-trips the whole `DevelopSettings` as indented JSON on the clipboard and records a new history step |

The Develop export button, previously created and hidden, is now the visible
primary action. The 1:1 detail loupe clears the stored crop (which is normalised
to the whole frame) and keeps rotation, so the window is honest about what it
shows.

### Measured after the second pass

- `minimumSizeHint` is **1073 × 529** at the 1080 × 700 minimum; the canvas is
  507 px wide.
- 3 controls still lack tooltips (two self-labelled workspace segments and Qt’s
  internal spin-box line edit); one lacks an accessible name (the same line
  edit). No label is clipped and neither inspector scrolls horizontally.
- All 20 test files pass, including new checks for the live-preview callback,
  the cost estimate, JSON copy/paste and the 1:1 loupe. `pyflakes`,
  `compileall` and `git diff --check` are clean.

---

## 7. One-surface pass (third December 2026)

The second pass made the app correct and calm; this pass made it feel like one
instrument instead of a stack of panels. The canvas now owns its toolbar, the
window owns one commit dock, and every idle moment says something useful.

### One surface

- **Toolbar inside the image shell.** Fit / 1:1 / − / ＋, After/Split/Before,
  1:1 Detail, Sky, Streaks, Crop and Pick now share the top of the framed canvas
  rather than floating in a separate strip above it. The picture and its tools
  read as one object.
- **Single commit dock.** Status, progress, Cancel, Frame report, Details and
  the primary Stack/Export action live on one row. The status label expands to
  the space available and elides with an ellipsis (full text in its tooltip)
  rather than clipping mid-character, and the topbar Export button is gone;
  the File menu and the Develop dock carry export now.
- **Responsive toolbar.** At narrow widths the help buttons drop out first,
  then the three-way compare control folds into a single **Before** toggle, then
  the cursor read-out hides. The toolbar never overflows its frame: measured
  minimum hint falls from 792 px to 415 px for the narrow Develop bar.
- **Idle dock.** When no job is running the dock names the scene and the next
  action (“Add light frames to begin”, “Milky Way · 6 frames · 800×600 ·
  ≈ 0.1 GB · ~36s left”, “Editing · 3 history steps”). Tool prompts such as
  “Click a neutral sky patch” are preserved.
- **Live inspector chrome.** The rail header tracks the session: scene, frame
  count and dimensions in Stack; preset and history depth in Develop.
- **Empty state.** The canvas paints a lifted card with a moon mark, a title, a
  wrapped explanation and numbered steps, and only shows the steps when the
  message is about adding frames.
- **Gallery and calibration lists.** Pluralised count pills, a painted drop
  zone, consistent `＋ Add` primary buttons, middle-elided names and matching
  padding between the two lists.
- **Frame report filter.** The report now has a text filter and a *Skipped
  only* switch; the summary reads “showing 3 of 12”, and Copy table / Save CSV
  honour the filter instead of dumping every row.

### Measured after the third pass

- `minimumSizeHint` is **1034 × 521** at the 1080 × 700 minimum; the canvas is
  472 px wide and the toolbar 35 px tall.
- **Zero** missing tooltips, **zero** missing accessible names, **zero** clipped
  labels and **zero** widgets larger than their box at the advertised minimum
  size. The Develop inspector scrolls neither way; the Stack inspector scrolls
  vertically only (by design, for its long section list).
- A new regression guard walks every visible `QPushButton`, `QToolButton` and
  menu `QAction` and fails if one has no click, toggle or trigger slot, so a
  layout change cannot leave a decorative control behind.
- All 20 test files pass, plus `pyflakes`, `compileall` and `git diff --check`.

### Fourth pass: readable help and a first-run tour

- **Help cards no longer clip.** The card was sized from the unwrapped
  `sizeHint`, so the longest explanations were cut off with no way to scroll
  (seven topics, up to 90 px of text missing). The body now lives in a
  scroll area sized from `totalHeightForWidth`, so every card shows its whole
  story; on a short screen it scrolls instead of spilling off the display.
  A regression test checks all 103 topics label-by-label.
- **Guided tour.** A seven-step walkthrough (frames → scene → stack → develop
  → export → help) opens once on first start, is skippable, remembers that it
  has been seen, and stays reachable from Help ▸ Guided Tour (⌘⇧T) and the
  shortcut sheet. It is keyboard-driven (arrows, Enter, Esc) and never blocks
  the window.

---

## 8. Reproducing the numbers

```bash
# structural audit (tooltips, names, clipping, scrollbars)
PYTHONPATH=. QT_QPA_PLATFORM=offscreen .venv/bin/python tools/audit_ui.py

# interface regression suite
QT_QPA_PLATFORM=offscreen .venv/bin/python tests/test_ui.py

# full suite
for t in tests/test_*.py; do .venv/bin/python "$t" || break; done
```

The audit is intentionally text-only. It checks geometry and affordances, not
taste; visual judgement still belongs to a person looking at the window.
