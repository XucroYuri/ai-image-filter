"""Grid / multi-panel layout detection via gradient seam profiles.

Multi-panel images (2x2/3x3 contact sheets, side-by-side comparisons) contain
thin, straight, near-uniformly-spaced division lines. We detect them as strong,
narrow peaks in the horizontal/vertical gradient profiles of a downscaled
image, then validate that the implied partition is regular and panel-like.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import pairwise
from typing import TYPE_CHECKING, Literal

import cv2
import numpy as np

from ai_image_filter.vision.model import GridAnalysis, Layout

if TYPE_CHECKING:
    from collections.abc import Sequence

    from numpy.typing import NDArray

    from ai_image_filter.config import VisionConfig


@dataclass(frozen=True, slots=True)
class _GridContext:
    """Per-direction seam evidence and profiles for layout decisions."""

    seams_v: tuple[int, ...]
    seams_h: tuple[int, ...]
    lum_v: NDArray[np.float32]
    lum_h: NDArray[np.float32]
    mag: NDArray[np.float32]
    height: int
    width: int


def assess_grid(bgr: NDArray[np.uint8], cfg: VisionConfig) -> GridAnalysis:
    """Detect multi-panel layout seams in an image."""
    h, w = bgr.shape[:2]
    scale = min(1.0, cfg.grid_max_dim / max(h, w))
    if scale < 1.0:
        resized = cv2.resize(bgr, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
        bgr = np.asarray(resized, dtype=np.uint8)
        h, w = bgr.shape[:2]
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gx = np.asarray(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3), dtype=np.float32)
    gy = np.asarray(cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3), dtype=np.float32)
    col_prof: NDArray[np.float32] = np.abs(gx).sum(axis=0) / h
    row_prof: NDArray[np.float32] = np.abs(gy).sum(axis=1) / w
    seams_v = tuple(_find_seams(col_prof, w, cfg))
    seams_h = tuple(_find_seams(row_prof, h, cfg))
    ctx = _GridContext(
        seams_v=seams_v,
        seams_h=seams_h,
        lum_v=gray.mean(axis=0),
        lum_h=gray.mean(axis=1),
        mag=(np.abs(gx) + np.abs(gy)).astype(np.float32),
        height=h,
        width=w,
    )
    return GridAnalysis(seams_v, seams_h, _decide_layout(ctx, cfg))


def _find_seams(profile: NDArray[np.float32], dim: int, cfg: VisionConfig) -> list[int]:
    """Return positions of strong, narrow gradient peaks (candidate seams).

    The baseline is a median filter over a ~5% window, so a seam's own edge
    columns cannot pollute the local background. Peaks within a small window
    (the two edges of one gap) are clustered and reduced to the strongest.
    """
    k = dim // 20
    if k % 2 == 0:
        k += 1
    k = max(k, 5)
    bg = _median_baseline(profile, k)
    ratio: NDArray[np.float32] = profile / np.maximum(bg, 1e-6)
    lo, hi = int(dim * 0.02), int(dim * 0.98)
    peaks: list[int] = []
    for p in range(lo, hi):
        if ratio[p] < cfg.grid_ratio_threshold:
            continue
        if ratio[p] < ratio[p - 1] or ratio[p] < ratio[p + 1]:
            continue
        # thin line: profile must drop to near-background within 2px either side
        if min(ratio[p - 2], ratio[p + 2]) >= ratio[p] / 2:
            continue
        peaks.append(p)
    max_cluster_gap = max(4, int(dim * 0.02))
    seams: list[int] = []
    cluster: list[int] = []
    for p in peaks:
        if cluster and p - cluster[-1] > max_cluster_gap:
            seams.append(max(cluster, key=lambda q: ratio[q]))
            cluster = []
        cluster.append(p)
    if cluster:
        seams.append(max(cluster, key=lambda q: ratio[q]))
    return seams


def _median_baseline(profile: NDArray[np.float32], k: int) -> NDArray[np.float32]:
    """Sliding-window median baseline of a 1D profile (robust to seam columns)."""
    half = k // 2
    padded = np.pad(profile, half, mode="edge")
    out = np.empty_like(profile)
    for i in range(len(profile)):
        out[i] = np.median(padded[i : i + k])
    return out


def _even_parts(seams: Sequence[int], dim: int, cfg: VisionConfig) -> bool:
    """True when the seams partition the dimension into near-equal parts."""
    if not seams:
        return False
    parts = [seams[0], *[b - a for a, b in pairwise(seams)], dim - seams[-1]]
    mean = sum(parts) / len(parts)
    return all(abs(p - mean) <= mean * cfg.grid_spacing_tolerance for p in parts)


def _panels_differ(
    lum_profile: NDArray[np.float32], seams: Sequence[int], dim: int, cfg: VisionConfig
) -> bool:
    """True when at least one adjacent panel pair differs in mean luminance."""
    bounds = [0, *seams, dim]
    means = [float(lum_profile[bounds[i] : bounds[i + 1]].mean()) for i in range(len(bounds) - 1)]
    return any(abs(a - b) >= cfg.grid_panel_lum_diff for a, b in pairwise(means))


def _decide_layout(ctx: _GridContext, cfg: VisionConfig) -> Layout | None:
    """Combine seam evidence into a layout verdict (or None for single panel)."""
    seams_v, seams_h = ctx.seams_v, ctx.seams_h
    v_ok = _even_parts(seams_v, ctx.width, cfg) and len(seams_v) <= cfg.grid_max_seams_per_dir
    h_ok = _even_parts(seams_h, ctx.height, cfg) and len(seams_h) <= cfg.grid_max_seams_per_dir

    if (
        v_ok
        and h_ok
        and _panels_differ(ctx.lum_v, seams_v, ctx.width, cfg)
        and _panels_differ(ctx.lum_h, seams_h, ctx.height, cfg)
    ):
        return Layout.GRID
    if len(seams_v) >= 2 and v_ok and _panels_differ(ctx.lum_v, seams_v, ctx.width, cfg):
        return Layout.COLUMNS
    if len(seams_h) >= 2 and h_ok and _panels_differ(ctx.lum_h, seams_h, ctx.height, cfg):
        return Layout.ROWS
    if len(seams_v) == 1 and _is_2panel_split(seams_v[0], "v", ctx, cfg):
        return Layout.COLUMNS
    if len(seams_h) == 1 and _is_2panel_split(seams_h[0], "h", ctx, cfg):
        return Layout.ROWS
    return None


def _is_2panel_split(
    seam: int, axis: Literal["v", "h"], ctx: _GridContext, cfg: VisionConfig
) -> bool:
    """True when a single seam splits the image into two textured panel-like halves.

    A single seam is only accepted as a two-panel split when it sits on a thin
    bright/dark gap band (like contact-sheet dividers), not on a plain content
    transition (floor lines, lighting edges).
    """
    if not _even_parts([seam], ctx.width if axis == "v" else ctx.height, cfg):
        return False
    lum_profile = ctx.lum_v if axis == "v" else ctx.lum_h
    if not _is_gap_line(lum_profile, seam, cfg):
        return False
    match axis:
        case "v":
            half_a, half_b = ctx.mag[:, :seam], ctx.mag[:, seam:]
        case "h":
            half_a, half_b = ctx.mag[:seam, :], ctx.mag[seam:, :]
    if half_a.size < 4 or half_b.size < 4:
        return False
    return min(float(half_a.mean()), float(half_b.mean())) >= cfg.grid_min_half_gradient


def _is_gap_line(lum_profile: NDArray[np.float32], seam: int, cfg: VisionConfig) -> bool:
    """True when the seam sits on a thin band distinctly brighter/darker than neighbors.

    Median-based so textured panel noise cannot tip the verdict; real divider
    gaps differ by tens of luminance units while content transitions differ by
    a few at most.
    """
    lo, hi = max(0, seam - 3), min(len(lum_profile), seam + 4)
    band = lum_profile[lo:hi]
    if band.size < 3:
        return False
    left = lum_profile[max(0, seam - 10) : max(0, seam - 3)]
    right = lum_profile[min(len(lum_profile), seam + 4) : min(len(lum_profile), seam + 11)]
    if left.size < 2 or right.size < 2:
        return False
    band_median = float(np.median(band))
    side_median = (float(np.median(left)) + float(np.median(right))) / 2
    return abs(band_median - side_median) >= cfg.grid_gap_lum_diff
