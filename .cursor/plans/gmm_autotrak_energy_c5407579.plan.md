---
name: GMM autoTRAK energy
overview: Build a publication-ready notebook that implements Paul et al. (2012) depth/angle analysis from scratch on the local GMM detector, with significant scientific figures and full markdown captions ready to paste into a paper — no sibling spettrometry code.
todos:
  - id: upgrade-gmm
    content: Add physical calibration Config fields, contour-returning watershed, and run_detection_pipeline() to 00_gmm_nn_unsup_4.py
    status: completed
  - id: write-autotrak3d
    content: Write new autotrak_3d.py from Paul et al. equations only (depth, angle, profiles, energy map)
    status: completed
  - id: write-plotting
    content: Write plotting helpers (serif paper style, PNG-only export) used by the notebook
    status: completed
  - id: notebook
    content: Build 01 notebook with Better/Same/Extension framing, significant figs, honest captions vs Paul
    status: completed
  - id: run-validate
    content: Execute notebook on data_test; verify figures and captions are paper-usable
    status: completed
isProject: false
---

# GMM + autoTRAK energy — paper notebook

## Hard constraint

**Do not read, copy, or port** sibling spettrometry work. Sources of truth only:

1. [Paul et al., NIMA 690 (2012)](papers/1-s2.0-S0168900212007206-main.pdf)
2. Local GMM: [`gmm_energy/00_gmm_nn_unsup_4.py`](gmm_energy/00_gmm_nn_unsup_4.py), [`gmm_energy/00_gmm_nn_unsup.ipynb`](gmm_energy/00_gmm_nn_unsup.ipynb)
3. [`data_test/`](data_test/) (9600 dpi darkfield `LBS*.jpg` + ImageJ `Summary.csv`)

## Primary deliverable

**[`gmm_energy/01_gmm_autotrak_energy.ipynb`](gmm_energy/01_gmm_autotrak_energy.ipynb)** — a self-contained analysis notebook for a scientific paper:

- Each figure: code cell → saved **PNG** → **markdown caption cell** ready to paste into LaTeX/Word.
- Captions are **full figure legends** (not one-liners): what is shown, how it was obtained, what it demonstrates vs Paul et al., and any calibration caveat.
- Supporting modules (`autotrak_3d.py`, small plotting helpers) keep the notebook readable; the notebook is what you open and cite.

Leave [`00_gmm_nn_unsup.ipynb`](gmm_energy/00_gmm_nn_unsup.ipynb) as GMM diagnostics only.

```mermaid
flowchart LR
  imgs[LBS darkfield JPGs] --> gmm[GMM detect + WS + saliency]
  gmm --> autotrak[Paul 3D from paper]
  autotrak --> nb[01 notebook]
  nb --> figs[Significant PNG figures]
  nb --> caps[Markdown paper captions]
```

## Honest comparison with Paul et al. (2012)

Point out improvements **only where the data support them**. Do not market the method as universally superior. Structure the notebook intro + Fig. 8 around this split:

### Where this method is better (detection / sample definition)

1. **Threshold-free track selection.** Paul Table 2 shows track density changing by an order of magnitude with the interactive depth/size gate. GMM morphology clustering + saliency artifact rejection removes that manual knob for the primary sample — show this with ImageJ-stable counts (Fig. 2) and the method panel (Fig. 8).
2. **Overlap handling.** Post-GMM watershed splits agglomerates that a single greyscale threshold (and ImageJ/AxioVision automatic mode in their Figs. 6/8) often merges — show in ROI contours (Fig. 3) if splits are visible; if not, state neutrally.
3. **Batch scale.** Analysis over all `LBS*.jpg` with a reproducible pipeline, not a few hand-cropped frames.
4. **No circularity gate for the primary spectrum.** Classical spectrometry often drops `circ ≤ 0.8`; we keep elliptical/oblique tracks that Paul themselves analyse for angle. Fig. 6 overlays the circ-gated subset to quantify what that cut removes.

### Where we match Paul (reproduction, not “better”)

- Depth/angle geometry follows their §§2.3–2.4 and Eqs. (2)–(7). Captions should say **reproduced**, not improved, for the 3D formulae themselves.
- Absolute depth still rests on a linear greyscale↔depth assumption (darkfield-adapted). Do not claim better photometry than autoTRAK without a calibration experiment.

### Where we go beyond the paper (extension, not superiority of their core)

- **Energy spectrum and spatial energy map** — Paul stop at depth/angle and only motivate energy. Present as an *extension* of their photometric depth, with the linear MeV factor labelled provisional.

### What not to claim

- Better absolute MeV accuracy than a physical range–energy table.
- Better contour tracing than their autoTRAK on *their* images (different detector/optics; we have no pixel-perfect re-analysis of their Square1/Square2).
- That GMM replaces the need for etch / \(R_\mathrm{max}\) calibration.

Notebook must open with a short markdown table: **Better / Same / Extension**, then captions echo only the relevant column.

## Caption standard (every figure)

Each caption markdown cell must include:

1. **What** — panel contents, axes, colour encoding, sample definition (`is_track`, image/ROI).
2. **How** — method link (GMM features; Paul § / equation numbers for depth/angle).
3. **Evidence** — if the panel shows an improvement, name it in one sentence tied to the data in the figure; if it only reproduces Paul, say so; if it extends (energy), say “extends” not “improves”.
4. **Caveat** when relevant — darkfield adaptation; provisional linear MeV map.

Tone: journal figure-legend style (complete sentences, symbols in math, no chatty asides).

## Significant figures (curated set — quality over quantity)

Only figures that carry a paper claim. Skip decorative/diagnostic fluff.

1. **Fig. 1 — Morphology latent space.** Area vs circularity, coloured by GMM cluster; dashed line at circ = 0.8. *Role:* show unsupervised populations vs a hard circularity cut (improvement in sample definition).
2. **Fig. 2 — Detection vs ImageJ.** Per-image counts: ImageJ / GMM / GMM+WS / clean. *Role:* stability without Paul-style interactive depth threshold (cf. Table 2) — main “better detection” evidence.
3. **Fig. 3 — Incidence on the detector.** Stretched ROI, contours by normal/angular (Paul §2.4.1). *Role:* reproduce incidence classification on GMM tracks; note watershed only if overlaps are visibly resolved.
4. **Fig. 4 — Depth profiles (paper analogue).** Normal + angular exemplars (contour, A–B, \(P_I\) + major-axis depth). *Role:* reproduce Paul Figs. 7/9 method on darkfield data — “same physics, new detection”.
5. **Fig. 5 — Depth and angle distributions.** Histograms by incidence class (Eqs. 2–7). *Role:* batch-scale 3D summary (scale improvement; formulae unchanged).
6. **Fig. 6 — Energy spectrum (extension).** Photometric depth→energy for all GMM tracks vs circ>0.8 subset. *Role:* product Paul did not publish; quantify gating loss — not a claim of better absolute calibration.
7. **Fig. 7 — Spatial energy + morphology–intensity.** Energy map + area vs peak intensity by class. *Role:* field-level extension + photometric sanity check.
8. **Fig. 8 — Method comparison (honest).** Bars for objects retained and angular fraction under (i) simple intensity/size gate mimicking Paul-style thresholding, (ii) circ>0.8 gate, (iii) GMM+saliency. Caption states only differences supported by the bars; if a metric is not better, do not force the claim.

Also export a Paul-style parameter table (CSV + notebook preview) for a representative crop (major/minor/area/angle/error/length + depth/energy/class).

## Plot style (beautiful, scientific)

- Serif fonts, paper context, restrained colourblind-safe palettes (not neon dashboard).
- **PNG only** (300 dpi) under `gmm_energy/outputs/` — no PDF export.
- Clear axis labels with units; legends; no chart junk; tight layouts.
- Exemplars for Fig. 4 chosen for readable geometry (measurable depth, clear \(L\) for angular), not random medians.

## Physics / calibration (derive here)

- **Lateral:** 9600 dpi → `um_per_px = 25400/9600 ≈ 2.6458`.
- **Depth (§2.3.1):** darkfield \(\Delta I = |I - M_o|\); scale by configurable `max_theoretical_depth_um`.
- **Energy (beyond paper):** configurable `energy_conversion_factor` (MeV/µm); captions state provisional absolute scale.
- Energy spectrum uses **photometric depth at \(P_I\)**; geometric \(AQ\)/\(MD\) stay in tables/angles.

## Supporting code (minimal, new)

### Upgrade [`00_gmm_nn_unsup_4.py`](gmm_energy/00_gmm_nn_unsup_4.py)

Config calibration fields; `return_contours` watershed; `run_detection_pipeline()`. Keep local GMM defaults (`closing_kernel_size=5`, `max_area=4000`).

### New [`autotrak_3d.py`](gmm_energy/autotrak_3d.py)

Paul-faithful: \(P_I\), major/minor through \(P_I\), \(L\), normal/angular, Eqs. (2)–(7), depth profiles, energy map. Documented singular-geometry guards only.

### Thin plotting module or notebook helpers

Shared style + `savefig` so the notebook stays caption-first, not a 2k-line plotting dump. Prefer notebook-centric flow: analysis cells call helpers, then markdown captions.

## Out of scope

- Sibling spettrometry code/constants.
- Rebuilding autoTRAK’s bounding-box detector.
- TRACK_TEST / SRIM tables (unless requested later).
- Extra diagnostic plots that do not support a paper claim.
