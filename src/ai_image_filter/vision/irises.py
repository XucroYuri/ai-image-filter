"""Iris feature analysis on detected eye boxes (with face-strip fallback).

The GOOD case for this dataset is anime eyes with obvious red / dark-red /
black pupils or irises. A face counts as having an iris when at least one of
its detected eyes contains a compact dark or strongly-red blob of plausible
iris size in the eye core; faces whose eyes the eye detector missed fall back
to a coarse face-strip heuristic.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import cv2
import numpy as np

from ai_image_filter.vision.model import EyeAnalysis, FaceBox

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from ai_image_filter.config import VisionConfig

_EYE_CORE_TOP = 0.20
_EYE_CORE_BOTTOM = 0.90
_EYE_CORE_LEFT = 0.15
_EYE_CORE_RIGHT = 0.85

_STRIP_TOP = 0.25
_STRIP_BOTTOM = 0.62
_STRIP_LEFT = 0.06
_STRIP_RIGHT = 0.94

_STRIP_MIN_BLOB_FRAC = 0.002
_STRIP_MAX_BLOB_FRAC = 0.15
_STRIP_MAX_ASPECT = 4.0


def assess_irises(
    bgr: NDArray[np.uint8],
    faces: tuple[FaceBox, ...],
    eye_boxes: tuple[FaceBox, ...],
    cfg: VisionConfig,
) -> EyeAnalysis:
    """Count assessed faces and how many show dark/red iris features."""
    assessed = 0
    with_iris = 0
    for face in faces:
        eyes = _eyes_inside(eye_boxes, face)
        if eyes:
            assessed += 1
            if any(_eye_has_iris(_crop(bgr, eye), cfg) for eye in eyes):
                with_iris += 1
        elif face.w >= cfg.face_strip_min_px and face.h >= cfg.face_strip_min_px:
            assessed += 1
            if _strip_has_iris(_crop(bgr, face), cfg):
                with_iris += 1
    return EyeAnalysis(assessed, with_iris)


def _eyes_inside(eye_boxes: tuple[FaceBox, ...], face: FaceBox) -> tuple[FaceBox, ...]:
    """Eye boxes whose center falls inside the face box."""
    inside = [
        eye
        for eye in eye_boxes
        if face.x <= eye.x + eye.w / 2 <= face.x + face.w
        and face.y <= eye.y + eye.h / 2 <= face.y + face.h
    ]
    return tuple(inside)


def _eye_has_iris(crop: NDArray[np.uint8], cfg: VisionConfig) -> bool:
    """True when the eye crop shows a dark/red iris (compact blob or whole-core)."""
    eh, ew = crop.shape[:2]
    if min(ew, eh) < cfg.iris_min_eye_px:
        return False
    core = crop[
        int(eh * _EYE_CORE_TOP) : int(eh * _EYE_CORE_BOTTOM),
        int(ew * _EYE_CORE_LEFT) : int(ew * _EYE_CORE_RIGHT),
    ]
    if (
        _count_iris_blobs(
            core,
            cfg,
            cfg.iris_blob_min_eye_frac,
            cfg.iris_blob_max_eye_frac,
            cfg.iris_blob_max_aspect,
        )
        >= 1
    ):
        return True
    # whole-core dark/red coverage: a dark iris covering the eye counts as a feature
    fraction = _iris_fraction(core, cfg)
    return fraction >= cfg.iris_core_dark_frac


def _iris_mask(region: NDArray[np.uint8], cfg: VisionConfig) -> NDArray[np.uint8]:
    """Dark or red iris-like pixels (red must be darker than bright skin tones)."""
    gray = np.asarray(cv2.cvtColor(region, cv2.COLOR_BGR2GRAY), dtype=np.uint8)
    b = region[:, :, 0].astype(np.int16)
    g = region[:, :, 1].astype(np.int16)
    r = region[:, :, 2].astype(np.int16)
    dark = gray < cfg.iris_dark_v
    red = (
        (r >= cfg.iris_red_r)
        & (r >= cfg.iris_red_ratio_g * g)
        & (r >= cfg.iris_red_ratio_b * b)
        & (gray < cfg.iris_red_max_v)
    )
    return (dark | red).astype(np.uint8)


def _iris_fraction(region: NDArray[np.uint8], cfg: VisionConfig) -> float:
    """Fraction of the region that is dark/red (candidate iris coverage)."""
    return float(_iris_mask(region, cfg).mean())


def _strip_has_iris(crop: NDArray[np.uint8], cfg: VisionConfig) -> bool:
    """Face-strip fallback: search the eye band for dark/red iris blobs."""
    fh, fw = crop.shape[:2]
    strip = crop[
        int(fh * _STRIP_TOP) : int(fh * _STRIP_BOTTOM),
        int(fw * _STRIP_LEFT) : int(fw * _STRIP_RIGHT),
    ]
    return (
        _count_iris_blobs(strip, cfg, _STRIP_MIN_BLOB_FRAC, _STRIP_MAX_BLOB_FRAC, _STRIP_MAX_ASPECT)
        >= 1
    )


def _count_iris_blobs(
    region: NDArray[np.uint8],
    cfg: VisionConfig,
    min_frac: float,
    max_frac: float,
    max_aspect: float,
) -> int:
    """Count compact dark/red blobs in a region, sized within [min_frac, max_frac] of its area."""
    if region.size == 0:
        return 0
    mask = _iris_mask(region, cfg)
    mask = np.asarray(
        cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)), dtype=np.uint8
    )
    n, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    stats_arr: NDArray[np.int32] = np.asarray(stats, dtype=np.int32)
    area = float(region.shape[0] * region.shape[1])
    min_area = area * min_frac
    max_area = area * max_frac
    for i in range(1, n):
        bw = stats_arr[i][2]
        bh = stats_arr[i][3]
        blob_area = stats_arr[i][4]
        if blob_area < min_area or blob_area > max_area:
            continue
        aspect = max(bw, bh) / max(min(bw, bh), 1)
        if aspect > max_aspect:
            continue
        return 1
    return 0


def _crop(bgr: NDArray[np.uint8], box: FaceBox) -> NDArray[np.uint8]:
    y0 = max(0, box.y)
    x0 = max(0, box.x)
    y1 = min(bgr.shape[0], box.y + box.h)
    x1 = min(bgr.shape[1], box.x + box.w)
    return bgr[y0:y1, x0:x1]
