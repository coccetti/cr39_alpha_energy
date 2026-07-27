"""
Paul et al. (2012) autoTRAK-style 3D track geometry from 2D greyscale images.

Implements greyscale→depth (darkfield-adapted §2.3.1), normal vs angular
incidence (§2.4.1), oblique length/depth Eqs. (2)–(5), angle/error Eqs. (6)–(7),
and a provisional linear depth→energy map.

Reference: S. Paul, S.P. Tripathy, P.K. Sarkar,
Nucl. Instrum. Methods Phys. Res. A 690 (2012) 58–67.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np


@dataclass
class AutoTrakConfig:
    """Physical / photometric calibration for depth and energy."""

    max_theoretical_depth_um: float = 15.0
    bg_mode_intensity: float | None = None
    energy_conversion_factor: float = 0.08  # MeV / µm (provisional)
    um_per_px: float = 25400.0 / 9600.0
    # Paul §2.4.1: normal if L ≤ 0.1×major AND minor/major > 0.8
    normal_l_frac: float = 0.1
    normal_axis_ratio: float = 0.8
    profile_samples: int = 128
    angle_samples: int = 180


def image_background_mode(roi: np.ndarray) -> float:
    """Mode of 8-bit greyscale (Paul Mo); fall back to median."""
    flat = roi.ravel()
    if flat.size == 0:
        return 0.0
    hist = np.bincount(flat.astype(np.uint8), minlength=256)
    return float(np.argmax(hist))


def depth_from_greyscale(
    intensity: float,
    bg: float,
    d_max_um: float,
    full_scale: float = 255.0,
) -> float:
    """
    Linear greyscale↔depth map (Paul §2.3.1), darkfield-adapted.

    Transmission autoTRAK uses (Mo − PI) and multiplies by grey level.
    Darkfield pits are bright on a dark background, so we use
    ΔI = |I − Mo| and map full 8-bit contrast onto R_max (= d_max_um).
    """
    delta = abs(float(intensity) - float(bg))
    if delta < 1.0 or full_scale <= 0:
        return 0.0
    return (d_max_um / full_scale) * delta


def energy_from_depth(depth_um: float, factor: float) -> float:
    """Provisional linear map E = d × factor (MeV). Not a range–energy table."""
    return float(depth_um) * float(factor)


def classify_incidence(
    L_px: float,
    major_px: float,
    minor_px: float,
    cfg: AutoTrakConfig,
) -> str:
    """Paul §2.4.1 normal vs angular."""
    if major_px <= 0:
        return "angular"
    axis_ratio = minor_px / major_px
    if L_px <= cfg.normal_l_frac * major_px and axis_ratio > cfg.normal_axis_ratio:
        return "normal"
    return "angular"


def find_peak_intensity(roi: np.ndarray, cnt) -> tuple[float, float, float]:
    """Return (px, py, I_max) for the brightest pixel inside the contour."""
    x, y, w, h = cv2.boundingRect(cnt)
    sub = roi[y : y + h, x : x + w]
    mask = np.zeros((h, w), np.uint8)
    cv2.drawContours(mask, [cnt - np.array([[[x, y]]])], -1, 1, thickness=cv2.FILLED)
    masked = sub.astype(np.float64).copy()
    masked[mask == 0] = -np.inf
    if not np.isfinite(masked).any() or (mask > 0).sum() == 0:
        return float(x + w // 2), float(y + h // 2), 0.0
    j, i = np.unravel_index(np.argmax(masked), masked.shape)
    return float(x + i), float(y + j), float(sub[j, i])


def _point_in_mask(mask: np.ndarray, x0: int, y0: int, px: float, py: float) -> bool:
    ix, iy = int(round(px - x0)), int(round(py - y0))
    if iy < 0 or ix < 0 or iy >= mask.shape[0] or ix >= mask.shape[1]:
        return False
    return bool(mask[iy, ix])


def major_minor_through_pi(
    roi: np.ndarray,
    cnt,
    pi_xy: tuple[float, float],
    n_angles: int = 180,
) -> dict[str, Any]:
    """
    Major = longest chord through PI inside the filled contour;
    minor = longest chord through PI perpendicular to major.
    M = midpoint of major; L = |PI − M| (Paul §2.4.1).
    """
    x, y, w, h = cv2.boundingRect(cnt)
    mask = np.zeros((h, w), np.uint8)
    cv2.drawContours(mask, [cnt - np.array([[[x, y]]])], -1, 1, thickness=cv2.FILLED)
    px, py = pi_xy

    best_len = -1.0
    best_angle = 0.0
    best_ends = (px, py, px, py)

    for k in range(n_angles):
        ang = np.pi * k / n_angles
        dx, dy = np.cos(ang), np.sin(ang)
        t_pos = 0.0
        while _point_in_mask(mask, x, y, px + (t_pos + 1) * dx, py + (t_pos + 1) * dy):
            t_pos += 1.0
        t_neg = 0.0
        while _point_in_mask(mask, x, y, px - (t_neg + 1) * dx, py - (t_neg + 1) * dy):
            t_neg += 1.0
        length = t_pos + t_neg
        if length > best_len:
            best_len = length
            best_angle = ang
            best_ends = (
                px - t_neg * dx,
                py - t_neg * dy,
                px + t_pos * dx,
                py + t_pos * dy,
            )

    major_px = float(max(best_len, 0.0))
    ax, ay, bx, by = best_ends
    mx, my = 0.5 * (ax + bx), 0.5 * (ay + by)
    L_px = float(np.hypot(px - mx, py - my))

    ang_m = best_angle + np.pi / 2.0
    dx, dy = np.cos(ang_m), np.sin(ang_m)
    t_pos = 0.0
    while _point_in_mask(mask, x, y, px + (t_pos + 1) * dx, py + (t_pos + 1) * dy):
        t_pos += 1.0
    t_neg = 0.0
    while _point_in_mask(mask, x, y, px - (t_neg + 1) * dx, py - (t_neg + 1) * dy):
        t_neg += 1.0
    minor_px = float(t_pos + t_neg)
    cx0 = px - t_neg * dx
    cy0 = py - t_neg * dy
    cx1 = px + t_pos * dx
    cy1 = py + t_pos * dy

    ab = max(major_px, 1e-9)
    ap_i = float(np.hypot(px - ax, py - ay))
    mb = 0.5 * major_px

    return {
        "major_px": major_px,
        "minor_px": minor_px,
        "orientation_rad": float(best_angle),
        "A": (float(ax), float(ay)),
        "B": (float(bx), float(by)),
        "M": (float(mx), float(my)),
        "C_minor": ((float(cx0), float(cy0)), (float(cx1), float(cy1))),
        "L_px": L_px,
        "AP_I_px": ap_i,
        "AB_px": ab,
        "MB_px": mb,
    }


def depth_profile_along_major(
    roi: np.ndarray,
    cnt,
    geom: dict[str, Any],
    cfg: AutoTrakConfig,
    bg: float,
    half_width_px: float = 2.0,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Return (s_um along major from A→B, depth_um from greyscale).

    At each sample along A→B, take the median of bilinear-interpolated
    greyscale values on a short segment perpendicular to the major axis.
    This suppresses single-pixel / 8-bit staircasing spikes common in
    ultra-faint darkfield scans.
    """
    ax0, ay0 = geom["A"]
    bx, by = geom["B"]
    n = max(int(cfg.profile_samples), 8)
    ts = np.linspace(0.0, 1.0, n)
    xs = ax0 + ts * (bx - ax0)
    ys = ay0 + ts * (by - ay0)
    ang = float(geom["orientation_rad"])
    px_dir, py_dir = -np.sin(ang), np.cos(ang)
    h, w = roi.shape[:2]
    offsets = np.linspace(-half_width_px, half_width_px, 7)
    roi_f = roi.astype(np.float64)

    def _bilinear(x: float, y: float) -> float | None:
        if x < 0 or y < 0 or x > w - 1 or y > h - 1:
            return None
        x0 = int(np.floor(x))
        y0 = int(np.floor(y))
        x1 = min(x0 + 1, w - 1)
        y1 = min(y0 + 1, h - 1)
        fx, fy = x - x0, y - y0
        v00 = roi_f[y0, x0]
        v10 = roi_f[y0, x1]
        v01 = roi_f[y1, x0]
        v11 = roi_f[y1, x1]
        return float(
            (1 - fx) * (1 - fy) * v00
            + fx * (1 - fy) * v10
            + (1 - fx) * fy * v01
            + fx * fy * v11
        )

    depths = []
    for x, y in zip(xs, ys):
        vals = []
        for o in offsets:
            v = _bilinear(x + o * px_dir, y + o * py_dir)
            if v is not None:
                vals.append(v)
        if vals:
            depths.append(
                depth_from_greyscale(float(np.median(vals)), bg, cfg.max_theoretical_depth_um)
            )
        else:
            depths.append(0.0)
    s_um = ts * geom["AB_px"] * cfg.um_per_px
    return s_um, np.asarray(depths, dtype=np.float64)


def profile_smoothness(depth: np.ndarray) -> dict[str, float]:
    """
    Roughness / spike metrics for choosing clean Fig. 4 exemplars.

    Returns roughness (mean |Δd| / peak), n_local_maxima, secondary_ratio
    (2nd prominent peak / main peak), and a 0–1 score (higher = smoother).
    """
    d = np.asarray(depth, dtype=np.float64)
    if d.size < 5:
        return {
            "roughness": 1e9, "n_peaks": 0, "secondary_ratio": 0.0, "score": 0.0, "peak": 0.0
        }
    peak = float(np.nanmax(d))
    if peak <= 1e-9:
        return {
            "roughness": 1e9, "n_peaks": 0, "secondary_ratio": 0.0, "score": 0.0, "peak": 0.0
        }
    dd = np.abs(np.diff(d))
    roughness = float(dd.mean() / peak)

    # Prominent peaks only: strict local max, ≥50% of global peak, and a valley
    # below 75% of that peak height on both sides (avoids plateau stair-steps).
    peak_heights = []
    i = 1
    while i < len(d) - 1:
        if d[i] > d[i - 1] and d[i] > d[i + 1] and d[i] >= 0.5 * peak:
            h = float(d[i])
            # look for valleys left/right within a window
            left = d[max(0, i - 12) : i]
            right = d[i + 1 : min(len(d), i + 13)]
            left_ok = len(left) == 0 or float(left.min()) <= 0.75 * h
            right_ok = len(right) == 0 or float(right.min()) <= 0.75 * h
            if left_ok and right_ok:
                peak_heights.append(h)
                i += 6  # skip nearby wobble
                continue
        i += 1
    peak_heights.sort(reverse=True)
    n_peaks = len(peak_heights)
    secondary_ratio = (
        float(peak_heights[1] / peak_heights[0]) if len(peak_heights) >= 2 else 0.0
    )
    score = float(
        np.exp(-6.0 * roughness)
        * np.exp(-0.8 * max(n_peaks - 1, 0))
        * np.exp(-2.5 * secondary_ratio)
    )
    return {
        "roughness": roughness,
        "n_peaks": float(n_peaks),
        "secondary_ratio": secondary_ratio,
        "score": score,
        "peak": peak,
    }


def _angular_track_length(
    geom: dict[str, Any],
    d_pi_um: float,
    um_per_px: float,
) -> dict[str, float]:
    """
    Paul Eqs. (2)–(5) for angular incidence.

    AD' = sqrt(AP_I² + d_PI²),  y'' = arccos(AP_I / AD'),
    D'D = (AB − AP_I) / cos(y''),  AD = AD' + D'D,
    AQ = AD / sin(y''),  MD = sqrt(MB² + AQ²).

    On singular geometry (near-zero sin/cos), fall back to photometric depth.
    """
    ap_i = geom["AP_I_px"] * um_per_px
    ab = geom["AB_px"] * um_per_px
    mb = geom["MB_px"] * um_per_px
    d_pi = max(float(d_pi_um), 1e-6)

    ad_prime = float(np.sqrt(ap_i**2 + d_pi**2))
    cos_ypp = float(np.clip(ap_i / ad_prime, -1.0, 1.0))
    ypp = float(np.arccos(cos_ypp))
    sin_ypp = float(np.sin(ypp))

    if sin_ypp < 1e-8 or abs(cos_ypp) < 1e-8:
        aq = d_pi
        md = float(np.sqrt(mb**2 + aq**2))
        return {
            "y_double_prime_rad": ypp,
            "AD_prime_um": ad_prime,
            "AQ_um": aq,
            "MD_um": md,
            "singular": True,
        }

    d_prime_d = (ab - ap_i) / cos_ypp
    ad = ad_prime + max(d_prime_d, 0.0)
    aq = ad / sin_ypp
    md = float(np.sqrt(mb**2 + aq**2))
    return {
        "y_double_prime_rad": ypp,
        "AD_prime_um": ad_prime,
        "AQ_um": float(aq),
        "MD_um": md,
        "singular": False,
    }


def incidence_angle_deg(
    incidence: str,
    geom: dict[str, Any],
    md_um: float,
    aq_um: float,
    ypp_rad: float,
    um_per_px: float,
) -> tuple[float, float]:
    """
    Paul Eqs. (6)–(7), elevation convention matching their tables
    (Ang ≈ 90° for normal tracks).

    Primary: θ = arcsin(AQ / MD) so normal (AQ ≈ MD) → 90°.
    When photometric depth is ≪ opening (ultra-faint darkfield), AQ/MD → 0 and
    the geometric angle collapses; then fall back to an ellipticity proxy
    θ_ell = arcsin(minor/major), still 90° for circular openings, and inflate Err.
    """
    if incidence == "normal":
        return 90.0, 0.0

    mb = geom["MB_px"] * um_per_px
    major = max(geom["major_px"] * um_per_px, 1e-9)
    minor = geom["minor_px"] * um_per_px
    md = max(float(md_um), 1e-6)
    aq = max(float(aq_um), 0.0)

    theta_geom = float(np.degrees(np.arcsin(np.clip(aq / md, 0.0, 1.0))))
    theta_p = float(np.degrees(np.arcsin(np.clip(aq / md, 0.0, 1.0))))
    theta_pp = float(np.degrees(ypp_rad))
    # ellipticity proxy (90° = circular)
    theta_ell = float(np.degrees(np.arcsin(np.clip(minor / major, 0.0, 1.0))))

    # Ill-conditioned if vertical depth is tiny vs half-opening
    if aq < 0.05 * max(mb, 1e-6):
        theta = theta_ell
        # Do not mix θ'' from the singular geometric construction into Δθ.
        err = float(max(abs(theta_ell - theta_geom), 5.0))
    else:
        theta = theta_geom
        err = float(max(abs(theta_p - theta), abs(theta - theta_pp)))
    return theta, err


def analyze_contour(
    roi: np.ndarray,
    cnt,
    cfg: AutoTrakConfig,
    bg: float | None = None,
) -> dict[str, Any]:
    """Full autoTRAK 3D analysis for one contour (circular or elliptical)."""
    if bg is None:
        bg = (
            float(cfg.bg_mode_intensity)
            if cfg.bg_mode_intensity is not None
            else image_background_mode(roi)
        )

    px, py, i_max = find_peak_intensity(roi, cnt)
    geom = major_minor_through_pi(roi, cnt, (px, py), n_angles=cfg.angle_samples)
    incidence = classify_incidence(geom["L_px"], geom["major_px"], geom["minor_px"], cfg)
    d_pi = depth_from_greyscale(i_max, bg, cfg.max_theoretical_depth_um)

    if incidence == "normal":
        depth_um = d_pi
        tr_len_um = d_pi
        aq_um = d_pi
        ypp = 0.5 * np.pi
    else:
        ang = _angular_track_length(geom, d_pi, cfg.um_per_px)
        aq_um = ang["AQ_um"]
        tr_len_um = ang["MD_um"]
        # Spectrometry uses photometric depth at PI (Paul §2.3.1 primary map).
        depth_um = d_pi
        ypp = ang["y_double_prime_rad"]

    angle_deg, err_deg = incidence_angle_deg(
        incidence, geom, tr_len_um, aq_um, ypp, cfg.um_per_px
    )
    energy = energy_from_depth(depth_um, cfg.energy_conversion_factor)

    major_um = geom["major_px"] * cfg.um_per_px
    minor_um = geom["minor_px"] * cfg.um_per_px
    area_px = float(cv2.contourArea(cnt))
    area_um2 = area_px * (cfg.um_per_px**2)

    return {
        "pi_x": px,
        "pi_y": py,
        "max_intensity": i_max,
        "bg_intensity": float(bg),
        "major_px": geom["major_px"],
        "minor_px": geom["minor_px"],
        "major_um": major_um,
        "minor_um": minor_um,
        "area_px": area_px,
        "area_um2": area_um2,
        "L_px": geom["L_px"],
        "orientation_rad": geom["orientation_rad"],
        "incidence_class": incidence,
        "depth_um": float(depth_um),
        "AQ_um": float(aq_um),
        "Tr_len_um": float(tr_len_um),
        "Ang_deg": float(angle_deg),
        "Err_deg": float(err_deg),
        "energy_mev": float(energy),
        "geom": geom,
    }


def enrich_contours(
    roi: np.ndarray,
    contours: list,
    cfg: AutoTrakConfig | None = None,
    bg: float | None = None,
) -> list[dict[str, Any]]:
    """Analyze a list of contours on one ROI."""
    cfg = cfg or AutoTrakConfig()
    if bg is None:
        bg = (
            float(cfg.bg_mode_intensity)
            if cfg.bg_mode_intensity is not None
            else image_background_mode(roi)
        )
    return [analyze_contour(roi, cnt, cfg, bg=bg) for cnt in contours]
