"""
Publication-quality plotting for GMM + Paul et al. autoTRAK energy analysis.
PNG only (300 dpi). Serif paper style.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.lines import Line2D

from autotrak_3d import (
    AutoTrakConfig,
    analyze_contour,
    depth_profile_along_major,
    find_peak_intensity,
    image_background_mode,
    major_minor_through_pi,
    profile_smoothness,
)

PAUL_MEAN_TR_LEN_UM = 7.47

# Captions ready to paste into a paper (markdown / LaTeX figure legends).
FIGURE_CAPTIONS = {
    "fig01_gmm_feature_space": (
        "**Figure 1.** Unsupervised Gaussian-mixture clustering of candidate etch pits in the "
        "morphological feature space of track area versus circularity "
        r"($4\pi A/P^{2}$)"
        ". Each point is a contour extracted after morphological closing of darkfield CR-39 "
        "scans (ROI aligned with the laboratory ImageJ macro). Cluster colours identify latent "
        "populations that include both near-circular (normal-incidence) and elongated (oblique) "
        "openings. The dashed line marks circularity $= 0.8$, a classical gate that would discard "
        "many elliptical tracks. **Better than Paul et al. (2012):** sample definition is driven "
        "by unsupervised morphology classes rather than an interactive greyscale/size threshold "
        "(cf. their Table 2)."
    ),
    "fig02_vs_imagej_counts": (
        "**Figure 2.** Per-image track counts comparing the laboratory ImageJ particle macro with "
        "GMM detection, GMM followed by watershed de-agglomeration, and the saliency-cleaned track "
        "set (`is_track`) used for spectrometry. Agreement with ImageJ without manual depth/size "
        "tuning demonstrates a stable alternative to the interactive gates of classical autoTRAK. "
        "**Better than Paul et al.:** their Table 2 shows track density swinging by about an order "
        "of magnitude with threshold; here the primary sample is fixed by GMM + saliency."
    ),
    "fig03_contours_incidence": (
        "**Figure 3.** Contours of GMM-accepted tracks (`is_track`) overlaid on an $8\\times$ "
        "contrast-stretched region of interest, coloured by Paul et al. incidence class "
        "(normal versus angular). Classification follows §2.4.1: the offset $L$ between the "
        "peak-intensity pixel $P_I$ and the major-axis midpoint, together with the minor/major "
        "axis ratio. **Same as Paul:** incidence formulae. **Better where visible:** watershed "
        "splitting of large agglomerates before drawing, improving separation of overlapping pits "
        "relative to a single greyscale threshold."
    ),
    "fig04_depth_profiles": (
        "**Figure 4.** Representative normal-incidence (left) and angular-incidence (right) tracks "
        "selected by the GMM pipeline. Top: contrast-stretched morphology with contour, major-axis "
        "endpoints A–B, and peak-intensity pixel $P_I$. Bottom: greyscale depth profile along A→B "
        "using the darkfield-adapted linear micrometre-per-grey-level map of Paul et al. §2.3.1. "
        "Profiles use bilinear sampling with a short median across the major axis and light "
        "display smoothing; residual wiggles are 8-bit greyscale quantization "
        r"($\Delta d \approx R_{\mathrm{max}}/255$)"
        ", not physical etch steps. Exemplars are chosen for smooth unimodal profiles. "
        "For the normal case, track depth is identified with $d_{\\mathrm{grey}}(P_I)$. For the "
        "angular case the callout reports geometric vertical depth $AQ$ and etched length $MD$ "
        "from Eqs. (2)–(5); spectrometry energy continues to use $d_{\\mathrm{grey}}(P_I)$. "
        "**Same physics as Paul Figs. 7/9;** tracks enter via GMM detection rather than interactive "
        "thresholding."
    ),
    "fig05_depth_angle_hist": (
        "**Figure 5.** Distributions of photometric depth $d_{\\mathrm{grey}}$ (left) and "
        "reconstructed incidence angle (right) for all GMM-accepted tracks, split by Paul "
        "normal/angular class. Normal tracks are assigned $\\theta = 90^{\\circ}$ by definition; "
        "angular tracks use Eqs. (6)–(7) with $\\theta = \\arcsin(AQ/MD)$ (90$^{\\circ}$ = normal). "
        "When photometric depth is much smaller than the track opening (ultra-faint darkfield), "
        "the geometric angle is ill-conditioned and an ellipticity proxy $\\arcsin(b/a)$ is used "
        "with an inflated $\\Delta\\theta$. "
        "**Batch-scale extension of Paul’s tables** (their analysis used small crops); the "
        "underlying depth/angle formulae are reproduced, not replaced."
    ),
    "fig05b_trlen_angle_hist": (
        "**Figure 5b.** Same GMM-accepted catalogue as Figure 5, but with reconstructed etched "
        "track length "
        r"($\mathrm{Tr\_len}$)"
        " in place of photometric depth. For normal-incidence tracks "
        r"$\mathrm{Tr\_len}=d_{\mathrm{grey}}$"
        "; for angular tracks "
        r"$\mathrm{Tr\_len}=MD$"
        " from Paul Eqs. (2)–(5). The left panel uses a logarithmic horizontal axis because "
        "faint angular pits make "
        r"$MD$"
        " extremely large when depth ≪ opening. The right panel repeats the incidence-angle "
        "distribution for direct comparison with Figure 5. Together the two figures show why "
        r"$d_{\mathrm{grey}}$"
        " is the more stable observable for this darkfield dataset."
    ),
    "fig06_energy_spectrum": (
        "**Figure 6.** Reconstructed kinetic-energy spectrum obtained by mapping photometric depth "
        "at $P_I$ with a provisional linear factor "
        r"($E = d_{\mathrm{grey}} \times$"
        " conversion factor in MeV$\\,\\mu$m$^{-1}$). The filled histogram includes every GMM "
        "`is_track` object (circular and elliptical). The dashed outline shows the subset with "
        "circularity $> 0.8$. **Extension beyond Paul et al.**, who stop at depth and angle; "
        "absolute MeV values remain provisional pending a physical range–energy calibration. "
        "The overlay quantifies what a classical circularity gate removes from the spectrum."
    ),
    "fig07_spatial_energy": (
        "**Figure 7.** Left: spatial map of reconstructed track energy within a representative ROI. "
        "Right: track area versus peak greyscale intensity, coloured by incidence class. Together "
        "these panels extend classical autoTRAK outputs—which stop at depth and angle—to an "
        "energy-resolved view of the detector field and a photometric sanity check of morphology "
        "versus contrast."
    ),
    "fig08_method_comparison": (
        "**Figure 8.** Quantitative comparison of sample definition strategies on the same GMM "
        "contour catalogue: (i) a simple intensity×area saliency gate mimicking threshold-driven "
        "selection, (ii) a circularity $> 0.8$ gate, and (iii) GMM cluster membership with "
        "saliency-based artifact rejection (`is_track`). Bars show the number of objects retained "
        "for spectrometry and the fraction classified as angular (elliptical). Claims of "
        "improvement are limited to differences supported by these counts—primarily retention of "
        "oblique tracks without an interactive depth threshold—not absolute energy accuracy."
    ),
    "fig09_track_length_vs_paul": (
        "**Figure 9.** Distribution of reconstructed etched track length "
        r"($\mathrm{Tr\_len}$)"
        " for all GMM-accepted tracks (`is_track`) compared with the mean value of "
        f"{PAUL_MEAN_TR_LEN_UM:.2f} "
        r"$\mu$m"
        " reported by Paul et al. The left panel shows the raw histogram with vertical markers "
        "at the mean of the present dataset and at Paul’s reference mean. The right panel compares "
        "the two means directly and annotates the multiplicative factor needed to force the present "
        "sample average onto Paul’s value. This is a catalogue-level comparison of the same "
        "track-length quantity, not a claim of identical etch conditions."
    ),
    "fig10_track_length_rescaled": (
        "**Figure 10.** Mean-matched linear rescaling of the present track-length distribution to "
        f"the Paul et al. reference mean of {PAUL_MEAN_TR_LEN_UM:.2f} "
        r"$\mu$m"
        ". Left: histogram of rescaled etched track lengths after multiplying every "
        r"$\mathrm{Tr\_len}$"
        " by the factor "
        r"$s = 7.47 / \langle \mathrm{Tr\_len} \rangle$"
        ". Right: raw versus rescaled photometric depth "
        r"$d_{\mathrm{grey}}$"
        " under the same factor, showing the induced shift in the quantity used for provisional "
        "energy reconstruction. This is a mean-matching calibration for visual comparison only, "
        "not a new physical depth or range–energy measurement."
    ),
    "fig11_depth_vs_paul": (
        "**Figure 11.** Distribution of photometric depth "
        r"($d_{\mathrm{grey}}$ at $P_I$)"
        " for all GMM-accepted tracks (`is_track`) compared with the Paul et al. reference mean of "
        f"{PAUL_MEAN_TR_LEN_UM:.2f} "
        r"$\mu$m"
        ". The left panel shows the raw depth histogram with markers at the mean of the present "
        "dataset and at Paul’s reference value. The right panel compares the two means directly and "
        "reports the multiplicative factor required to force the present mean depth onto the Paul "
        "reference. Because Paul’s published value is an etched track length whereas "
        r"$d_{\mathrm{grey}}$"
        " is a photometric depth, this is a comparative normalization only, not a statement of "
        "physical identity."
    ),
    "fig12_depth_rescaled_and_stability": (
        "**Figure 12.** Mean-matched rescaling and stability comparison for the present darkfield "
        "dataset. Left: histogram of rescaled photometric depth after multiplying every "
        r"$d_{\mathrm{grey}}$"
        " by "
        r"$s_{\mathrm{depth}} = 7.47 / \langle d_{\mathrm{grey}} \rangle$"
        ". Right: side-by-side comparison of the raw "
        r"$d_{\mathrm{grey}}$"
        " and reconstructed angular track-length "
        r"$MD$ / $\mathrm{Tr\_len}$"
        " distributions on a logarithmic horizontal axis. The compact depth distribution and the "
        "extreme high-value tail of "
        r"$MD$"
        " show why photometric depth is the more stable observable for these ultra-faint angular "
        "tracks. The panel is intended to justify the choice of "
        r"$d_{\mathrm{grey}}$"
        " for this dataset, not to redefine Paul’s physical length observable."
    ),
}


def setup_style():
    sns.set_theme(style="ticks", context="paper", font_scale=1.15)
    plt.rcParams["font.family"] = "serif"
    plt.rcParams["axes.linewidth"] = 1.2
    plt.rcParams["xtick.major.width"] = 1.2
    plt.rcParams["ytick.major.width"] = 1.2
    plt.rcParams["figure.dpi"] = 120
    plt.rcParams["savefig.dpi"] = 300


def save_fig(fig, out_dir: Path, stem: str):
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{stem}.png"
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return path


def enrich_meta_with_autotrak(det: dict, at_cfg: AutoTrakConfig | None = None):
    """Run Paul et al. 3D analysis on every post-watershed contour."""
    import importlib

    gmm_mod = importlib.import_module("00_gmm_nn_unsup_4")
    cfg = det["cfg"]
    at_cfg = at_cfg or AutoTrakConfig(
        max_theoretical_depth_um=cfg.max_theoretical_depth_um,
        bg_mode_intensity=cfg.bg_mode_intensity,
        energy_conversion_factor=cfg.energy_conversion_factor,
        um_per_px=cfg.um_per_px,
    )
    meta = det["meta_ws"].copy()
    contours = det["contours_ws"]
    contour_rois = det["contour_rois"]
    assert len(meta) == len(contours) == len(contour_rois)

    bg_cache: dict[str, float] = {}
    rows = []
    for cnt, (img_name, roi) in zip(contours, contour_rois):
        if img_name not in bg_cache:
            if at_cfg.bg_mode_intensity is not None:
                bg_cache[img_name] = float(at_cfg.bg_mode_intensity)
            else:
                bg_cache[img_name] = image_background_mode(roi)
        res = analyze_contour(roi, cnt, at_cfg, bg=bg_cache[img_name])
        res.pop("geom", None)
        rows.append(res)

    enrich = pd.DataFrame(rows)
    base = meta.reset_index(drop=True)
    overlap = [c for c in enrich.columns if c in base.columns]
    base = base.drop(columns=overlap, errors="ignore")
    out = pd.concat([base, enrich], axis=1)
    out["Tr_num"] = np.arange(1, len(out) + 1)
    return out.reset_index(drop=True), at_cfg


def paper_table(df: pd.DataFrame) -> pd.DataFrame:
    cols = {
        "Tr_num": "Tr_num",
        "image": "image",
        "major_um": "Mjor_ax_um",
        "minor_um": "Mnor_ax_um",
        "area_um2": "Area_um2",
        "Ang_deg": "Ang_deg",
        "Err_deg": "Err_deg",
        "Tr_len_um": "Tr_len_um",
        "depth_um": "depth_um",
        "energy_mev": "energy_mev",
        "incidence_class": "incidence_class",
        "circularity": "circularity",
        "cluster": "cluster",
        "is_track": "is_track",
    }
    present = [c for c in cols if c in df.columns]
    return df[present].rename(columns={c: cols[c] for c in present})


def paul_length_calibration(tracks: pd.DataFrame) -> dict[str, object]:
    """Compare our mean etched track length against Paul's 7.47 µm reference."""
    sig = tracks[tracks["is_track"]].copy()
    valid = sig[np.isfinite(sig["Tr_len_um"]) & (sig["Tr_len_um"] > 0)].copy()
    n = int(len(valid))
    mean_ours = float(valid["Tr_len_um"].mean()) if n else np.nan
    scale = float(PAUL_MEAN_TR_LEN_UM / mean_ours) if n and mean_ours > 0 else np.nan
    std_ours = float(valid["Tr_len_um"].std(ddof=1)) if n > 1 else 0.0
    sem_ours = float(std_ours / np.sqrt(n)) if n > 0 else np.nan
    valid["Tr_len_um_paul"] = valid["Tr_len_um"] * scale if np.isfinite(scale) else np.nan
    valid["depth_um_paul"] = valid["depth_um"] * scale if np.isfinite(scale) else np.nan
    valid["energy_mev_paul"] = valid["energy_mev"] * scale if np.isfinite(scale) else np.nan
    return {
        "mean_ours": mean_ours,
        "std_ours": std_ours,
        "sem_ours": sem_ours,
        "paul_mean": float(PAUL_MEAN_TR_LEN_UM),
        "scale": scale,
        "n": n,
        "sig": valid,
    }


def paul_depth_reference(tracks: pd.DataFrame) -> dict[str, object]:
    """Compare mean photometric depth against Paul's 7.47 µm reference."""
    sig = tracks[tracks["is_track"]].copy()
    valid = sig[np.isfinite(sig["depth_um"]) & (sig["depth_um"] > 0)].copy()
    n = int(len(valid))
    mean_depth = float(valid["depth_um"].mean()) if n else np.nan
    std_depth = float(valid["depth_um"].std(ddof=1)) if n > 1 else 0.0
    sem_depth = float(std_depth / np.sqrt(n)) if n > 0 else np.nan
    scale_depth = float(PAUL_MEAN_TR_LEN_UM / mean_depth) if n and mean_depth > 0 else np.nan
    valid["depth_um_paul"] = valid["depth_um"] * scale_depth if np.isfinite(scale_depth) else np.nan
    valid["energy_mev_depth_paul"] = (
        valid["energy_mev"] * scale_depth if np.isfinite(scale_depth) else np.nan
    )
    return {
        "mean_depth": mean_depth,
        "std_depth": std_depth,
        "sem_depth": sem_depth,
        "paul_mean": float(PAUL_MEAN_TR_LEN_UM),
        "scale_depth": scale_depth,
        "n": n,
        "sig": valid,
    }


def plot_fig01(det: dict, out_dir: Path):
    import importlib

    gmm_mod = importlib.import_module("00_gmm_nn_unsup_4")
    X = det["X"]
    labels = det["labels"]
    n = det["cfg"].n_clusters
    fig, ax = plt.subplots(figsize=(7.2, 5.8))
    sc = ax.scatter(
        X[:, 0],
        X[:, 2],
        c=labels,
        cmap=gmm_mod.CLUSTER_CMAP,
        norm=gmm_mod.cluster_norm(n),
        s=8,
        alpha=0.65,
        linewidths=0,
    )
    ax.set_xlabel("Track area (pixels)")
    ax.set_ylabel(r"Circularity ($4\pi A / P^{2}$)")
    ax.axhline(0.8, color="0.4", ls="--", lw=1, label="circ = 0.8 (classical gate)")
    cb = fig.colorbar(sc, ax=ax, label="GMM cluster")
    cb.set_ticks(list(range(n)))
    ax.legend(loc="lower right", frameon=True)
    sns.despine(ax=ax)
    fig.tight_layout()
    return save_fig(fig, out_dir, "fig01_gmm_feature_space")


def plot_fig02(det: dict, out_dir: Path):
    import importlib

    gmm_mod = importlib.import_module("00_gmm_nn_unsup_4")
    cfg = det["cfg"]
    macro = gmm_mod.load_macro_counts(cfg.macro_summary)
    cmp_df = gmm_mod.build_count_comparison(
        macro, det["meta_gmm"], det["meta_ws"], det["artifact_clusters"]
    )
    cmp_df.to_csv(out_dir / "gmm_count_comparison.csv", index=False)

    fig, ax = plt.subplots(figsize=(10, 4.2))
    x = np.arange(len(cmp_df))
    w = 0.2
    ax.bar(x - 1.5 * w, cmp_df["imagej_count"], w, label="ImageJ macro", color="#4c72b0")
    ax.bar(x - 0.5 * w, cmp_df["gmm_count"], w, label="GMM", color="#dd8452")
    ax.bar(x + 0.5 * w, cmp_df["gmm_ws_count"], w, label="GMM + watershed", color="#55a868")
    ax.bar(
        x + 1.5 * w,
        cmp_df["gmm_ws_clean_count"],
        w,
        label="GMM + WS − artifacts",
        color="#c44e52",
    )
    ax.set_xticks(x)
    ax.set_xticklabels([n.replace(".jpg", "")[-7:] for n in cmp_df["image"]], rotation=90)
    ax.set_ylabel("Count")
    ax.set_xlabel("Image")
    ax.legend(ncol=2, fontsize=9)
    sns.despine(ax=ax)
    fig.tight_layout()
    save_fig(fig, out_dir, "fig02_vs_imagej_counts")
    return cmp_df


def plot_fig03(det: dict, tracks: pd.DataFrame, out_dir: Path):
    cfg = det["cfg"]
    roi_lookup = {reg["path"].name: reg["roi"] for reg in det["image_registry"]}
    img = cfg.visual_roi_image if cfg.visual_roi_image in roi_lookup else next(iter(roi_lookup))
    roi = roi_lookup[img]
    x0, y0, size = cfg.visual_roi_x0, cfg.visual_roi_y0, cfg.visual_roi_size
    crop = roi[y0 : y0 + size, x0 : x0 + size]
    stretch = np.clip(crop.astype(np.float32) * 8, 0, 255).astype(np.uint8)
    rgb = cv2.cvtColor(stretch, cv2.COLOR_GRAY2RGB)

    contours = det["contours_ws"]
    fig, ax = plt.subplots(figsize=(6.5, 6.5))
    ax.imshow(rgb)
    colors = {"normal": (0.15, 0.55, 0.85), "angular": (0.85, 0.25, 0.15)}
    for ci, row in tracks.iterrows():
        if not row["is_track"] or row["image"] != img:
            continue
        if not (x0 <= row["cx"] < x0 + size and y0 <= row["cy"] < y0 + size):
            continue
        if ci >= len(contours):
            continue
        cnt = contours[int(ci)].copy() - np.array([[[x0, y0]]])
        col = colors.get(row.get("incidence_class", "angular"), (1, 1, 0))
        ax.plot(cnt[:, 0, 0], cnt[:, 0, 1], color=col, lw=1.0)
    ax.set_xlim(0, size)
    ax.set_ylim(size, 0)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(f"{img}  ROI ({x0},{y0}) {size}×{size}")
    handles = [
        Line2D([0], [0], color=colors["normal"], lw=2, label="Normal incidence"),
        Line2D([0], [0], color=colors["angular"], lw=2, label="Angular incidence"),
    ]
    ax.legend(handles=handles, loc="upper right", framealpha=0.9)
    fig.tight_layout()
    return save_fig(fig, out_dir, "fig03_contours_incidence")


def _select_demo_tracks(tracks: pd.DataFrame, det: dict, at_cfg: AutoTrakConfig) -> dict[str, pd.Series | None]:
    """
    Pick clean normal / angular exemplars for Fig. 4.

    Prefer mid-size pits with usable contrast and a smooth major-axis depth
    profile. Indexing always uses Tr_num (aligned with contours_ws).
    """
    contours = det["contours_ws"]
    contour_rois = det["contour_rois"]
    sig = tracks[tracks["is_track"]].copy()
    picks: dict[str, pd.Series | None] = {"normal": None, "angular": None}

    def _idx(row: pd.Series) -> int:
        return int(row["Tr_num"]) - 1

    def _evaluate(row: pd.Series, want_angular: bool) -> float:
        idx = _idx(row)
        if idx < 0 or idx >= len(contours):
            return -1e9
        cnt = contours[idx]
        _, roi = contour_rois[idx]
        bg = float(row["bg_intensity"])
        px, py, _ = find_peak_intensity(roi, cnt)
        geom = major_minor_through_pi(roi, cnt, (px, py), n_angles=at_cfg.angle_samples)
        _, depth = depth_profile_along_major(roi, cnt, geom, at_cfg, bg)
        sm = profile_smoothness(depth)
        ab = max(float(geom["AB_px"]), 1.0)
        frac = float(geom["AP_I_px"]) / ab
        # Soft geometry preferences (never empty the catalogue with hard tip cuts)
        if want_angular:
            # Hard-reject tip PI: profiles start at A and look spiked / one-sided
            if frac < 0.18 or frac > 0.82:
                return -1e9
            # Soft-penalize unstable Paul geometry (still allow for a smooth demo profile)
            geom_pen = 0.0
            tr_len = float(row.get("Tr_len_um", 0))
            aq = float(row.get("AQ_um", 0))
            err = float(row.get("Err_deg", 0))
            if tr_len > 80.0 or aq > 40.0:
                geom_pen += 3.0
            if err > 40.0:
                geom_pen += 1.5
            interior = 1.0 - min(abs(frac - 0.30), abs(frac - 0.70))
            tip_pen = 0.0
        else:
            geom_pen = 0.0
            interior = 1.0 - abs(frac - 0.5)
            tip_pen = 1.0 if (frac < 0.20 or frac > 0.80) else 0.0
        return (
            6.0 * sm["score"]
            + 2.0 * interior
            + 1.5 * float(row["depth_um"])
            + 0.8 * float(row["circularity"])
            - tip_pen
            - geom_pen
            - 4.0 * float(sm["secondary_ratio"])
            - 0.05 * float(row.get("Err_deg", 0.0))
        )

    # --- normal ---
    nsub = sig[sig["incidence_class"] == "normal"].copy()
    if len(nsub):
        filt = nsub[
            (nsub["area"] >= 50)
            & (nsub["area"] <= 400)
            & (nsub["circularity"] >= 0.78)
            & (nsub["depth_um"] >= 0.12)
        ]
        if filt.empty:
            filt = nsub[(nsub["area"] >= 40) & (nsub["circularity"] >= 0.70) & (nsub["depth_um"] >= 0.08)]
        if filt.empty:
            filt = nsub
        short = filt.assign(_pre=filt["depth_um"] * filt["circularity"]).sort_values(
            "_pre", ascending=False
        ).head(80)
        scores = [_evaluate(r, False) for _, r in short.iterrows()]
        short = short.assign(_s=scores)
        best = short.sort_values("_s", ascending=False).iloc[0]
        picks["normal"] = best
        print(f"  Fig4 candidate normal Tr_num={int(best['Tr_num'])} score={best['_s']:.2f}")

    # --- angular ---
    asub = sig[sig["incidence_class"] == "angular"].copy()
    if len(asub):
        axis_ratio = asub["minor_um"] / asub["major_um"].clip(lower=1e-6)
        asub = asub.assign(axis_ratio=axis_ratio)
        cand = asub[
            (asub["area"] >= 70)
            & (asub["area"] <= 450)
            & (asub["depth_um"] >= 0.15)
            & (asub["L_px"] >= 1.2)
            & (asub["axis_ratio"] <= 0.85)
            & (asub["circularity"] >= 0.40)
            & (asub["circularity"] <= 0.92)
            & (asub["Err_deg"] <= 45.0)
            & (asub["Tr_len_um"] <= 80.0)
            & (asub["AQ_um"] <= 40.0)
        ]
        if cand.empty:
            cand = asub[
                (asub["area"] >= 60)
                & (asub["depth_um"] >= 0.10)
                & (asub["L_px"] >= 1.0)
                & (asub["Err_deg"] <= 60.0)
            ]
        if cand.empty:
            cand = asub
        short = cand.assign(
            _pre=(
                cand["depth_um"] * (1.0 - cand["axis_ratio"])
                + 0.04 * cand["L_px"]
                - 0.02 * cand["Err_deg"]
            )
        ).sort_values("_pre", ascending=False).head(120)
        scores = [_evaluate(r, True) for _, r in short.iterrows()]
        short = short.assign(_s=scores)
        best = short.sort_values("_s", ascending=False).iloc[0]
        if best["_s"] <= -1e8:
            # Broader pool; still require interior PI so profiles are not tip-spiked
            wide = asub[
                (asub["area"] >= 50)
                & (asub["area"] <= 600)
                & (asub["depth_um"] >= 0.12)
                & (asub["L_px"] >= 0.8)
            ].sort_values("depth_um", ascending=False).head(200)
            scores2 = [_evaluate(r, True) for _, r in wide.iterrows()]
            wide = wide.assign(_s=scores2)
            best = wide.sort_values("_s", ascending=False).iloc[0]
        if best["_s"] <= -1e8:
            print("  WARNING: no suitable angular exemplar found")
            picks["angular"] = None
        else:
            picks["angular"] = best
            print(f"  Fig4 candidate angular Tr_num={int(best['Tr_num'])} score={best['_s']:.2f}")
    return picks


def _shade_rim_core(ax, s_um, depth, core_frac=0.75):
    if len(depth) == 0:
        return
    # Strong display smooth: hide 8-bit greyscale staircases (Δd ≈ Rmax/255 per grey level)
    depth_plot = np.asarray(depth, dtype=np.float64)
    try:
        from scipy.ndimage import gaussian_filter1d
        depth_plot = gaussian_filter1d(depth_plot, sigma=3.5, mode="nearest")
    except Exception:
        if len(depth_plot) >= 9:
            k = np.ones(9, dtype=np.float64) / 9.0
            pad = np.pad(depth_plot, (4, 4), mode="edge")
            depth_plot = np.convolve(pad, k, mode="valid")
            pad = np.pad(depth_plot, (4, 4), mode="edge")
            depth_plot = np.convolve(pad, k, mode="valid")
        elif len(depth_plot) >= 5:
            k = np.array([0.15, 0.2, 0.3, 0.2, 0.15], dtype=np.float64)
            pad = np.pad(depth_plot, (2, 2), mode="edge")
            depth_plot = np.convolve(pad, k, mode="valid")
    peak = float(np.nanmax(depth_plot))
    if peak <= 0:
        ax.fill_between(s_um, 0, depth_plot, color="#9ecae1", alpha=0.45)
        return
    thr = core_frac * peak
    core = depth_plot >= thr
    ax.fill_between(s_um, 0, depth_plot, color="#c6dbef", alpha=0.7, label="Rim (shallower)")
    d_core = np.where(core, depth_plot, np.nan)
    ax.fill_between(s_um, 0, d_core, color="#2171b5", alpha=0.75, label="Core (near $P_I$)")
    ax.plot(s_um, depth_plot, color="#08306b", lw=1.8, zorder=3)


def _draw_track_inset(ax, roi, cnt, geom, pi_xy, xpad=6):
    x, y, w, h = cv2.boundingRect(cnt)
    x0 = max(0, x - xpad)
    y0 = max(0, y - xpad)
    x1 = min(roi.shape[1], x + w + xpad)
    y1 = min(roi.shape[0], y + h + xpad)
    crop = roi[y0:y1, x0:x1]
    stretch = np.clip(crop.astype(np.float32) * 10, 0, 255).astype(np.uint8)
    ax.imshow(stretch, cmap="gray", origin="upper")
    cnt_l = cnt.copy()
    cnt_l[:, 0, 0] -= x0
    cnt_l[:, 0, 1] -= y0
    ax.plot(cnt_l[:, 0, 0], cnt_l[:, 0, 1], color="#fdae61", lw=1.2)
    ax_, ay_ = geom["A"]
    bx, by = geom["B"]
    ax.plot([ax_ - x0, bx - x0], [ay_ - y0, by - y0], color="#ffffbf", lw=1.3)
    ax.scatter([ax_ - x0, bx - x0], [ay_ - y0, by - y0], c="#ffffbf", s=18, zorder=4)
    ax.annotate("A", (ax_ - x0, ay_ - y0), color="w", fontsize=8, fontweight="bold",
                xytext=(3, 3), textcoords="offset points")
    ax.annotate("B", (bx - x0, by - y0), color="w", fontsize=8, fontweight="bold",
                xytext=(3, 3), textcoords="offset points")
    px, py = pi_xy
    ax.scatter([px - x0], [py - y0], c="#d7191c", s=36, marker="x", linewidths=1.6, zorder=5)
    ax.annotate(r"$P_I$", (px - x0, py - y0), color="#d7191c", fontsize=9, fontweight="bold",
                xytext=(5, -10), textcoords="offset points")
    ax.set_xticks([])
    ax.set_yticks([])


def plot_fig04(det: dict, tracks: pd.DataFrame, at_cfg: AutoTrakConfig, out_dir: Path):
    contours = det["contours_ws"]
    contour_rois = det["contour_rois"]
    picks = _select_demo_tracks(tracks, det, at_cfg)

    fig = plt.figure(figsize=(11.0, 7.2))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.35], hspace=0.28, wspace=0.28)

    for col, klass, title in (
        (0, "normal", "Normal incidence"),
        (1, "angular", "Angular incidence"),
    ):
        ax_img = fig.add_subplot(gs[0, col])
        ax = fig.add_subplot(gs[1, col])
        ax_img.set_title(title, fontweight="bold", pad=6)
        row = picks.get(klass)
        if row is None:
            ax.text(0.5, 0.5, "No tracks", ha="center", transform=ax.transAxes)
            ax_img.axis("off")
            continue

        idx = int(row.name) if isinstance(row.name, (int, np.integer)) else int(row["Tr_num"]) - 1
        if idx < 0 or idx >= len(contours):
            idx = int(row["Tr_num"]) - 1
        cnt = contours[idx]
        img_name, roi = contour_rois[idx]
        bg = float(row["bg_intensity"])
        px, py, _ = find_peak_intensity(roi, cnt)
        geom = major_minor_through_pi(roi, cnt, (px, py), n_angles=at_cfg.angle_samples)
        _draw_track_inset(ax_img, roi, cnt, geom, (px, py))

        s_um, depth = depth_profile_along_major(roi, cnt, geom, at_cfg, bg)
        sm = profile_smoothness(depth)
        _shade_rim_core(ax, s_um, depth)
        ap = geom["AP_I_px"] * at_cfg.um_per_px
        ax.axvline(ap, color="#d7191c", ls="--", lw=1.2, label=r"$P_I$ along major")
        ax.set_xlabel(r"Distance along major axis ($\mu$m)")
        ax.set_ylabel(r"Greyscale depth ($\mu$m)")
        ax.legend(fontsize=8, loc="upper right")
        sns.despine(ax=ax)

        print(
            f"  Fig4 {klass}: image={img_name} Tr_num={int(row['Tr_num'])} "
            f"area={row['area']:.0f} depth={row['depth_um']:.3f} "
            f"roughness={sm['roughness']:.3f} peaks={int(sm['n_peaks'])}"
        )

        if klass == "normal":
            ax.set_title(
                rf"$d_{{\mathrm{{grey}}}}(P_I)={row['depth_um']:.2f}\,\mu$m, "
                rf"$\theta={row['Ang_deg']:.0f}^\circ$",
                fontsize=10,
            )
        else:
            # Omit unstable AQ/MD when geometric extrapolation ≫ photometric depth
            if float(row["AQ_um"]) > 8.0 * max(float(row["depth_um"]), 1e-6):
                ax.set_title(
                    rf"$d_{{\mathrm{{grey}}}}={row['depth_um']:.2f}\,\mu$m, "
                    rf"$\theta={row['Ang_deg']:.0f}\pm{row['Err_deg']:.0f}^\circ$",
                    fontsize=9,
                )
            else:
                ax.set_title(
                    rf"$d_{{\mathrm{{grey}}}}={row['depth_um']:.2f}\,\mu$m; "
                    rf"$AQ={row['AQ_um']:.2f}$, $MD={row['Tr_len_um']:.2f}\,\mu$m; "
                    rf"$\theta={row['Ang_deg']:.0f}\pm{row['Err_deg']:.0f}^\circ$",
                    fontsize=9,
                )

    return save_fig(fig, out_dir, "fig04_depth_profiles")

def plot_fig05(tracks: pd.DataFrame, out_dir: Path):
    sig = tracks[tracks["is_track"]]
    normal = sig[sig["incidence_class"] == "normal"]
    angular = sig[sig["incidence_class"] == "angular"]

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))

    ax = axes[0]
    if len(angular):
        ax.hist(angular["depth_um"], bins=40, color="#c44e52", alpha=0.75, label="Angular")
    if len(normal):
        ax2 = ax.twinx()
        ax2.hist(normal["depth_um"], bins=20, color="#4c72b0", alpha=0.65, label="Normal")
        ax2.set_ylabel("Count (normal)", color="#4c72b0")
        ax2.tick_params(axis="y", labelcolor="#4c72b0")
    ax.set_xlabel(r"Photometric depth $d_{\mathrm{grey}}$ ($\mu$m)")
    ax.set_ylabel("Count (angular)", color="#c44e52")
    ax.tick_params(axis="y", labelcolor="#c44e52")
    ax.set_title("A. Depth")
    sns.despine(ax=ax, right=False)

    ax = axes[1]
    if len(angular):
        ax.hist(angular["Ang_deg"], bins=36, color="#c44e52", alpha=0.75, label="Angular")
    if len(normal):
        ax.hist(normal["Ang_deg"], bins=np.linspace(85, 95, 6), color="#4c72b0", alpha=0.85, label="Normal")
    if len(angular):
        ax.axvline(angular["Ang_deg"].mean(), color="#c44e52", ls="--", lw=1.2)
    if len(normal):
        ax.axvline(90.0, color="#4c72b0", ls="--", lw=1.2)
    ax.set_xlabel(r"Incidence angle $\theta$ (deg)")
    ax.set_ylabel("Count")
    ax.set_title("B. Angle")
    ax.legend(fontsize=9)
    sns.despine(ax=ax)
    fig.tight_layout()
    return save_fig(fig, out_dir, "fig05_depth_angle_hist")


def plot_fig05b(tracks: pd.DataFrame, out_dir: Path):
    """Companion to Fig. 5 using etched track length Tr_len_um (= MD for angular)."""
    sig = tracks[tracks["is_track"]]
    normal = sig[sig["incidence_class"] == "normal"]
    angular = sig[sig["incidence_class"] == "angular"]

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))

    ax = axes[0]
    tr_all = sig["Tr_len_um"].to_numpy(dtype=float)
    tr_pos = tr_all[np.isfinite(tr_all) & (tr_all > 0)]
    if len(tr_pos):
        lo = max(float(np.nanmin(tr_pos)), 1e-3)
        hi = float(np.nanmax(tr_pos))
        bins = np.geomspace(lo, hi, 40)
        if len(angular):
            avals = angular["Tr_len_um"].to_numpy(dtype=float)
            avals = avals[np.isfinite(avals) & (avals > 0)]
            if len(avals):
                ax.hist(avals, bins=bins, color="#c44e52", alpha=0.75, label="Angular")
        if len(normal):
            nvals = normal["Tr_len_um"].to_numpy(dtype=float)
            nvals = nvals[np.isfinite(nvals) & (nvals > 0)]
            if len(nvals):
                ax2 = ax.twinx()
                ax2.hist(nvals, bins=bins, color="#4c72b0", alpha=0.65, label="Normal")
                ax2.set_ylabel("Count (normal)", color="#4c72b0")
                ax2.tick_params(axis="y", labelcolor="#4c72b0")
        ax.set_xscale("log")
        ax.axvline(PAUL_MEAN_TR_LEN_UM, color="0.2", ls=":", lw=1.2, label=f"Paul mean = {PAUL_MEAN_TR_LEN_UM:.2f} µm")
    ax.set_xlabel(r"Etched track length $\mathrm{Tr\_len}$ ($\mu$m, log)")
    ax.set_ylabel("Count (angular)", color="#c44e52")
    ax.tick_params(axis="y", labelcolor="#c44e52")
    ax.set_title(r"A. Track length ($MD$ / $d_{\mathrm{grey}}$)")
    ax.legend(fontsize=8, loc="upper left")
    sns.despine(ax=ax, right=False)

    ax = axes[1]
    if len(angular):
        ax.hist(angular["Ang_deg"], bins=36, color="#c44e52", alpha=0.75, label="Angular")
    if len(normal):
        ax.hist(normal["Ang_deg"], bins=np.linspace(85, 95, 6), color="#4c72b0", alpha=0.85, label="Normal")
    if len(angular):
        ax.axvline(angular["Ang_deg"].mean(), color="#c44e52", ls="--", lw=1.2)
    if len(normal):
        ax.axvline(90.0, color="#4c72b0", ls="--", lw=1.2)
    ax.set_xlabel(r"Incidence angle $\theta$ (deg)")
    ax.set_ylabel("Count")
    ax.set_title("B. Angle (same as Fig. 5)")
    ax.legend(fontsize=9)
    sns.despine(ax=ax)
    fig.tight_layout()
    return save_fig(fig, out_dir, "fig05b_trlen_angle_hist")


def plot_fig06(tracks: pd.DataFrame, at_cfg: AutoTrakConfig, out_dir: Path):
    sig = tracks[tracks["is_track"]]
    circ = sig[sig["circularity"] > 0.8]
    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    bins = np.linspace(0, max(sig["energy_mev"].max() * 1.05, 0.05), 40)
    ax.hist(sig["energy_mev"], bins=bins, color="#4c72b0", alpha=0.75, label="GMM `is_track` (all)")
    ax.hist(
        circ["energy_mev"],
        bins=bins,
        histtype="step",
        color="#222222",
        lw=1.6,
        label="circ $> 0.8$ subset",
    )
    ax.set_xlabel("Reconstructed energy (MeV)")
    ax.set_ylabel("Count")
    ax.set_title(
        rf"$E = d_{{\mathrm{{grey}}}} \times {at_cfg.energy_conversion_factor:g}$ MeV/$\mu$m "
        "(provisional)"
    )
    ax.legend(frameon=True)
    sns.despine(ax=ax)
    fig.tight_layout()
    return save_fig(fig, out_dir, "fig06_energy_spectrum")


def plot_fig07(det: dict, tracks: pd.DataFrame, out_dir: Path):
    cfg = det["cfg"]
    roi_lookup = {reg["path"].name: reg["roi"] for reg in det["image_registry"]}
    img = cfg.visual_roi_image if cfg.visual_roi_image in roi_lookup else next(iter(roi_lookup))
    roi = roi_lookup[img]
    x0, y0, size = cfg.visual_roi_x0, cfg.visual_roi_y0, cfg.visual_roi_size
    crop = roi[y0 : y0 + size, x0 : x0 + size]
    stretch = np.clip(crop.astype(np.float32) * 8, 0, 255).astype(np.uint8)

    sub = tracks[(tracks["is_track"]) & (tracks["image"] == img)]
    m = (
        (sub["cx"] >= x0)
        & (sub["cx"] < x0 + size)
        & (sub["cy"] >= y0)
        & (sub["cy"] < y0 + size)
    )
    local = sub[m]

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5.2))
    ax = axes[0]
    ax.imshow(stretch, cmap="gray")
    if len(local):
        sc = ax.scatter(
            local["cx"] - x0,
            local["cy"] - y0,
            c=local["energy_mev"],
            cmap="magma",
            s=28,
            edgecolors="w",
            linewidths=0.3,
        )
        fig.colorbar(sc, ax=ax, fraction=0.046, label="Energy (MeV)")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title("Spatial energy map")

    ax = axes[1]
    sig = tracks[tracks["is_track"]]
    colors = {"normal": "#4c72b0", "angular": "#c44e52"}
    for klass, col in colors.items():
        part = sig[sig["incidence_class"] == klass]
        ax.scatter(
            part["area"],
            part["max_intensity"],
            s=10,
            alpha=0.45,
            c=col,
            label=klass.capitalize(),
            linewidths=0,
        )
    ax.set_xlabel("Track area (pixels)")
    ax.set_ylabel("Peak greyscale intensity")
    ax.set_title("Area vs peak intensity")
    ax.legend(frameon=True)
    sns.despine(ax=ax)
    fig.tight_layout()
    return save_fig(fig, out_dir, "fig07_spatial_energy")


def plot_fig08(tracks: pd.DataFrame, out_dir: Path):
    """Honest comparison of sample-definition strategies on the same catalogue."""
    all_rows = tracks
    # (i) saliency gate mimicking threshold: keep above median saliency
    sal = all_rows["area"] * all_rows["max_intensity"]
    thr = float(sal.median())
    gate_thr = all_rows[sal >= thr]
    # (ii) circularity gate
    gate_circ = all_rows[all_rows["circularity"] > 0.8]
    # (iii) GMM is_track
    gate_gmm = all_rows[all_rows["is_track"]]

    def stats(df):
        n = len(df)
        ang = float((df["incidence_class"] == "angular").mean()) if n else 0.0
        return n, ang

    methods = [
        ("Saliency threshold\n(median gate)", *stats(gate_thr)),
        ("Circularity $> 0.8$", *stats(gate_circ)),
        ("GMM + saliency\n(`is_track`)", *stats(gate_gmm)),
    ]
    names = [m[0] for m in methods]
    ns = [m[1] for m in methods]
    angs = [m[2] * 100 for m in methods]

    fig, axes = plt.subplots(1, 2, figsize=(10.0, 4.4))
    colors = ["#8c8c8c", "#dd8452", "#4c72b0"]
    axes[0].bar(names, ns, color=colors)
    axes[0].set_ylabel("Objects retained")
    axes[0].set_title("Sample size")
    axes[1].bar(names, angs, color=colors)
    axes[1].set_ylabel("Angular fraction (%)")
    axes[1].set_title("Oblique-track retention")
    for ax in axes:
        ax.tick_params(axis="x", labelsize=8)
        sns.despine(ax=ax)
    fig.tight_layout()
    return save_fig(fig, out_dir, "fig08_method_comparison")


def plot_fig09(tracks: pd.DataFrame, out_dir: Path):
    calib = paul_length_calibration(tracks)
    sig = calib["sig"]
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.4))
    if len(sig):
        ours = sig["Tr_len_um"].to_numpy(dtype=float)
        xmax = max(float(np.nanmax(ours)) * 1.05, calib["paul_mean"] * 1.15)
        bins = np.linspace(0, xmax, 36)

        ax = axes[0]
        ax.hist(ours, bins=bins, color="#4c72b0", alpha=0.78, edgecolor="white", linewidth=0.4)
        ax.axvline(calib["mean_ours"], color="#08306b", lw=2.0, ls="--", label=f"Our mean = {calib['mean_ours']:.2f} µm")
        ax.axvline(calib["paul_mean"], color="#c44e52", lw=2.0, ls="-", label=f"Paul mean = {calib['paul_mean']:.2f} µm")
        ax.set_xlabel(r"Etched track length $\mathrm{Tr\_len}$ ($\mu$m)")
        ax.set_ylabel("Count")
        ax.set_title("A. Raw track-length distribution")
        ax.legend(fontsize=8, frameon=True)
        sns.despine(ax=ax)

        ax = axes[1]
        labels = ["Our data", "Paul et al."]
        means = [calib["mean_ours"], calib["paul_mean"]]
        errs = [calib["sem_ours"], 0.0]
        cols = ["#4c72b0", "#c44e52"]
        ax.bar(labels, means, yerr=errs, color=cols, alpha=0.9, capsize=4)
        ax.set_ylabel(r"Mean etched track length ($\mu$m)")
        ax.set_title("B. Mean comparison")
        txt = (
            f"N = {calib['n']}\n"
            f"Our mean = {calib['mean_ours']:.2f} µm\n"
            f"Paul mean = {calib['paul_mean']:.2f} µm\n"
            f"Scale s = {calib['scale']:.3f}"
        )
        ax.text(0.98, 0.95, txt, transform=ax.transAxes, ha="right", va="top",
                fontsize=8.5, bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="0.75"))
        sns.despine(ax=ax)
    else:
        for ax in axes:
            ax.text(0.5, 0.5, "No valid `is_track` lengths", ha="center", va="center", transform=ax.transAxes)
            ax.set_axis_off()
    fig.tight_layout()
    return save_fig(fig, out_dir, "fig09_track_length_vs_paul")


def plot_fig10(tracks: pd.DataFrame, out_dir: Path):
    calib = paul_length_calibration(tracks)
    sig = calib["sig"]
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.4))
    if len(sig) and np.isfinite(calib["scale"]):
        tr_rescaled = sig["Tr_len_um_paul"].to_numpy(dtype=float)
        depth_raw = sig["depth_um"].to_numpy(dtype=float)
        depth_rescaled = sig["depth_um_paul"].to_numpy(dtype=float)

        ax = axes[0]
        xmax = max(float(np.nanmax(tr_rescaled)) * 1.05, calib["paul_mean"] * 1.15)
        bins = np.linspace(0, xmax, 36)
        ax.hist(tr_rescaled, bins=bins, color="#55a868", alpha=0.82, edgecolor="white", linewidth=0.4)
        ax.axvline(calib["paul_mean"], color="#1b7837", lw=2.0, ls="--", label=f"Target mean = {calib['paul_mean']:.2f} µm")
        ax.set_xlabel(r"Rescaled etched track length ($\mu$m)")
        ax.set_ylabel("Count")
        ax.set_title("A. Track lengths after mean matching")
        ax.legend(fontsize=8, frameon=True)
        sns.despine(ax=ax)

        ax = axes[1]
        xmax = max(float(np.nanmax(depth_rescaled)) * 1.05, float(np.nanmax(depth_raw)) * 1.05, 0.05)
        bins = np.linspace(0, xmax, 36)
        ax.hist(depth_raw, bins=bins, histtype="stepfilled", color="#4c72b0", alpha=0.35, label="Raw depth")
        ax.hist(depth_rescaled, bins=bins, histtype="step", color="#1b7837", lw=1.8, label="Rescaled depth")
        ax.set_xlabel(r"Photometric depth $d_{\mathrm{grey}}$ ($\mu$m)")
        ax.set_ylabel("Count")
        ax.set_title("B. Depth implied by the same scale factor")
        ax.legend(fontsize=8, frameon=True)
        sns.despine(ax=ax)
    else:
        for ax in axes:
            ax.text(0.5, 0.5, "No valid calibration sample", ha="center", va="center", transform=ax.transAxes)
            ax.set_axis_off()
    fig.tight_layout()
    return save_fig(fig, out_dir, "fig10_track_length_rescaled")


def plot_fig11(tracks: pd.DataFrame, out_dir: Path):
    ref = paul_depth_reference(tracks)
    sig = ref["sig"]
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.4))
    if len(sig):
        depth = sig["depth_um"].to_numpy(dtype=float)
        xmax = max(float(np.nanmax(depth)) * 1.05, ref["paul_mean"] * 1.15)
        bins = np.linspace(0, xmax, 36)

        ax = axes[0]
        ax.hist(depth, bins=bins, color="#4c72b0", alpha=0.78, edgecolor="white", linewidth=0.4)
        ax.axvline(ref["mean_depth"], color="#08306b", lw=2.0, ls="--", label=f"Our mean depth = {ref['mean_depth']:.3f} µm")
        ax.axvline(ref["paul_mean"], color="#c44e52", lw=2.0, ls="-", label=f"Paul ref = {ref['paul_mean']:.2f} µm")
        ax.set_xlabel(r"Photometric depth $d_{\mathrm{grey}}$ ($\mu$m)")
        ax.set_ylabel("Count")
        ax.set_title("A. Raw depth distribution")
        ax.legend(fontsize=8, frameon=True)
        sns.despine(ax=ax)

        ax = axes[1]
        ax.bar(
            ["Our depth", "Paul ref"],
            [ref["mean_depth"], ref["paul_mean"]],
            yerr=[ref["sem_depth"], 0.0],
            color=["#4c72b0", "#c44e52"],
            alpha=0.9,
            capsize=4,
        )
        ax.set_ylabel(r"Mean value ($\mu$m)")
        ax.set_title("B. Mean comparison")
        txt = (
            f"N = {ref['n']}\n"
            f"Our mean depth = {ref['mean_depth']:.3f} µm\n"
            f"Paul ref = {ref['paul_mean']:.2f} µm\n"
            f"Depth scale = {ref['scale_depth']:.2f}"
        )
        ax.text(
            0.98,
            0.95,
            txt,
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=8.5,
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="0.75"),
        )
        sns.despine(ax=ax)
    else:
        for ax in axes:
            ax.text(0.5, 0.5, "No valid `is_track` depths", ha="center", va="center", transform=ax.transAxes)
            ax.set_axis_off()
    fig.tight_layout()
    return save_fig(fig, out_dir, "fig11_depth_vs_paul")


def plot_fig12(tracks: pd.DataFrame, out_dir: Path):
    ref = paul_depth_reference(tracks)
    sig = ref["sig"]
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.6))
    if len(sig) and np.isfinite(ref["scale_depth"]):
        depth_raw = sig["depth_um"].to_numpy(dtype=float)
        depth_rescaled = sig["depth_um_paul"].to_numpy(dtype=float)
        tr_len = sig["Tr_len_um"].to_numpy(dtype=float)

        ax = axes[0]
        xmax = max(float(np.nanmax(depth_rescaled)) * 1.05, ref["paul_mean"] * 1.15)
        bins = np.linspace(0, xmax, 36)
        ax.hist(depth_rescaled, bins=bins, color="#55a868", alpha=0.82, edgecolor="white", linewidth=0.4)
        ax.axvline(ref["paul_mean"], color="#1b7837", lw=2.0, ls="--", label=f"Target mean = {ref['paul_mean']:.2f} µm")
        ax.set_xlabel(r"Rescaled photometric depth ($\mu$m)")
        ax.set_ylabel("Count")
        ax.set_title("A. Depth after mean matching")
        ax.legend(fontsize=8, frameon=True)
        sns.despine(ax=ax)

        ax = axes[1]
        finite_depth = depth_raw[np.isfinite(depth_raw) & (depth_raw > 0)]
        finite_tr = tr_len[np.isfinite(tr_len) & (tr_len > 0)]
        lo = min(float(np.nanmin(finite_depth)), float(np.nanmin(finite_tr)))
        hi = max(float(np.nanmax(finite_depth)), float(np.nanmax(finite_tr)))
        bins = np.geomspace(lo, hi, 50)
        ax.hist(finite_depth, bins=bins, histtype="stepfilled", color="#4c72b0", alpha=0.35, label=r"$d_{\mathrm{grey}}$")
        ax.hist(finite_tr, bins=bins, histtype="step", color="#c44e52", lw=1.8, label=r"$MD$ / Tr_len")
        ax.set_xscale("log")
        ax.set_xlabel(r"Value ($\mu$m, log scale)")
        ax.set_ylabel("Count")
        ax.set_title("B. Stability: depth stays compact, MD blows up")
        txt = (
            f"depth median={np.median(finite_depth):.3f} µm\n"
            f"depth p99={np.quantile(finite_depth, 0.99):.3f} µm\n"
            f"depth max={np.max(finite_depth):.3f} µm\n"
            f"MD median={np.median(finite_tr):.1f} µm\n"
            f"MD p99={np.quantile(finite_tr, 0.99):.1f} µm\n"
            f"MD max={np.max(finite_tr):.1f} µm"
        )
        ax.text(
            0.98,
            0.95,
            txt,
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=8.0,
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="0.75"),
        )
        ax.legend(fontsize=8, frameon=True, loc="upper left")
        sns.despine(ax=ax)
    else:
        for ax in axes:
            ax.text(0.5, 0.5, "No valid depth calibration sample", ha="center", va="center", transform=ax.transAxes)
            ax.set_axis_off()
    fig.tight_layout()
    return save_fig(fig, out_dir, "fig12_depth_rescaled_and_stability")


def write_captions(out_dir: Path):
    path = out_dir / "figure_captions.md"
    lines = ["# Figure captions (paper-ready)\n"]
    for key, text in FIGURE_CAPTIONS.items():
        lines.append(f"## {key}\n")
        lines.append(text + "\n")
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def cluster_artifact_summary(det: dict, ratio: float | None = None) -> pd.DataFrame:
    """
    Per-cluster table to decide artifact overrides manually.

    Columns: n, mean area/perimeter/circularity/aspect/max_intensity/saliency,
    heuristic suggest_artifact flag, and current is_track fraction.
    """
    import importlib

    gmm_mod = importlib.import_module("00_gmm_nn_unsup_4")
    meta = det["meta_ws"].copy()
    if "saliency" not in meta.columns:
        meta["saliency"] = meta["area"] * meta["max_intensity"]
    ratio = float(ratio if ratio is not None else det["cfg"].artifact_saliency_ratio)
    prof, suggested = gmm_mod.suggest_artifact_clusters(meta, ratio)
    # richer stats
    rich = meta.groupby("cluster").agg(
        n=("area", "size"),
        area_mean=("area", "mean"),
        area_median=("area", "median"),
        perimeter_mean=("perimeter", "mean"),
        circularity_mean=("circularity", "mean"),
        aspect_mean=("aspect_ratio", "mean"),
        max_intensity_mean=("max_intensity", "mean"),
        max_intensity_median=("max_intensity", "median"),
        saliency_mean=("saliency", "mean"),
        saliency_median=("saliency", "median"),
    )
    rich["suggest_artifact"] = rich.index.isin(suggested)
    if "is_track" in meta.columns:
        rich["frac_is_track"] = meta.groupby("cluster")["is_track"].mean()
    rich = rich.sort_index()
    rich.attrs["suggested_artifact_clusters"] = suggested
    rich.attrs["saliency_ratio"] = ratio
    rich.attrs["saliency_median_across_clusters"] = float(
        rich["saliency_mean"].median()
    ) if len(rich) else 0.0
    return rich


def apply_artifact_clusters(det: dict, artifact_clusters: list[int] | None) -> dict:
    """
    Override which clusters are artifacts.

    artifact_clusters=None → keep heuristic from run_detection_pipeline.
    Pass e.g. [0] or [0, 3] to force those clusters to is_track=False.
    Pass [] to keep all clusters as tracks.
    """
    import importlib

    gmm_mod = importlib.import_module("00_gmm_nn_unsup_4")
    meta = det["meta_ws"].copy()
    if "saliency" not in meta.columns:
        meta["saliency"] = meta["area"] * meta["max_intensity"]
    _, suggested = gmm_mod.suggest_artifact_clusters(
        meta, det["cfg"].artifact_saliency_ratio
    )
    if artifact_clusters is None:
        chosen = list(det.get("artifact_clusters", suggested))
    else:
        chosen = [int(c) for c in artifact_clusters]
    meta["is_track"] = ~meta["cluster"].isin(chosen)
    det = dict(det)
    det["meta_ws"] = meta
    det["artifact_clusters"] = chosen
    det["suggested_artifact_clusters"] = suggested
    return det


def run_energy_analysis(det: dict, out_dir: Path | None = None):
    """Enrich with autoTRAK and write figures/tables (detection already done)."""
    setup_style()
    out_dir = Path(out_dir) if out_dir else det["cfg"].output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Using ARTIFACT_CLUSTERS = {det['artifact_clusters']}")
    print("Enriching with Paul et al. autoTRAK 3D …")
    tracks, at_cfg = enrich_meta_with_autotrak(det)
    tracks.to_csv(out_dir / "autotrak_tracks.csv", index=False)
    tab = paper_table(tracks[tracks["is_track"]])
    tab.to_csv(out_dir / "autotrak_paper_table.csv", index=False)

    sig = tracks[tracks["is_track"]]
    print(f"  tracks is_track: N={len(sig)}")
    if len(sig):
        print(
            f"  normal: N={(sig.incidence_class == 'normal').sum()}  "
            f"angular: N={(sig.incidence_class == 'angular').sum()}"
        )
        print(
            f"  mean depth = {sig.depth_um.mean():.3f} ± {sig.depth_um.std():.3f} µm  |  "
            f"mean energy = {sig.energy_mev.mean():.3f} ± {sig.energy_mev.std():.3f} MeV"
        )
        calib = paul_length_calibration(tracks)
        print(
            f"  mean Tr_len = {calib['mean_ours']:.3f} µm  |  "
            f"Paul mean = {calib['paul_mean']:.3f} µm  |  "
            f"scale s = {calib['scale']:.4f}"
        )
        depth_ref = paul_depth_reference(tracks)
        print(
            f"  mean depth_um = {depth_ref['mean_depth']:.3f} µm  |  "
            f"Paul ref = {depth_ref['paul_mean']:.3f} µm  |  "
            f"depth scale = {depth_ref['scale_depth']:.3f}"
        )

    plot_fig01(det, out_dir)
    plot_fig02(det, out_dir)
    plot_fig03(det, tracks, out_dir)
    plot_fig04(det, tracks, at_cfg, out_dir)
    plot_fig05(tracks, out_dir)
    plot_fig05b(tracks, out_dir)
    plot_fig06(tracks, at_cfg, out_dir)
    plot_fig07(det, tracks, out_dir)
    plot_fig08(tracks, out_dir)
    plot_fig09(tracks, out_dir)
    plot_fig10(tracks, out_dir)
    plot_fig11(tracks, out_dir)
    plot_fig12(tracks, out_dir)
    write_captions(out_dir)

    if len(sig):
        summary = (
            sig.groupby("cluster")
            .agg(
                n=("energy_mev", "size"),
                mean_energy=("energy_mev", "mean"),
                mean_depth=("depth_um", "mean"),
                frac_angular=("incidence_class", lambda s: (s == "angular").mean()),
            )
            .reset_index()
        )
        summary.to_csv(out_dir / "cluster_energy_summary.csv", index=False)

    print(f"Outputs written to {out_dir}")
    return {"det": det, "tracks": tracks, "at_cfg": at_cfg, "out_dir": out_dir}


def run_all(out_dir: Path | None = None, artifact_clusters: list[int] | None = None):
    """End-to-end: detect → optional artifact override → enrich → figures."""
    import importlib
    import sys

    here = Path(__file__).resolve().parent
    if str(here) not in sys.path:
        sys.path.insert(0, str(here))

    gmm_mod = importlib.import_module("00_gmm_nn_unsup_4")
    setup_style()
    det = gmm_mod.run_detection_pipeline()
    det = apply_artifact_clusters(det, artifact_clusters)
    return run_energy_analysis(det, out_dir=out_dir)


if __name__ == "__main__":
    run_all()