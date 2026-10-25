"""Human body structure anomaly detection (lightweight heuristics).

Three independent signals, each cheap and conservative:

1. **Extra limbs**: a single-person image showing 3+ detected hands.
2. **Deformed hands**: on large, clearly visible hands, count fingertips via
   convexity defects of the hand contour; 6+ or 2- fingers is an AI-gen
   artifact signature.
3. **Warped faces**: within a face, the two detected eyes must sit at similar
   height, a plausible separation, and similar size.

Signals are only trusted when the relevant body part is large enough, so
small/background detections cannot trigger false alarms.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import cv2
import numpy as np

from ai_image_filter.vision.model import FaceBox, StructureAnalysis, StructureInputs

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from ai_image_filter.config import VisionConfig


def assess_structure(
    bgr: NDArray[np.uint8], inputs: StructureInputs, cfg: VisionConfig
) -> StructureAnalysis:
    """Combine hand-count, finger-count and face-geometry signals."""
    extra_limbs = inputs.person_count <= 1 and len(inputs.hand_boxes) >= cfg.structure_min_hands
    fingers_abnormal = 0
    for hand in inputs.hand_boxes:
        if min(hand.w, hand.h) < cfg.hand_finger_min_px:
            continue
        fingers = _count_fingers(_crop(bgr, hand), cfg)
        if fingers is None:
            continue
        if fingers >= cfg.finger_abnormal_min or fingers <= cfg.finger_abnormal_max:
            fingers_abnormal += 1
    faces_abnormal = _count_warped_faces(inputs.faces, inputs.eye_boxes, cfg)
    return StructureAnalysis(
        hands=len(inputs.hand_boxes),
        fingers_abnormal=fingers_abnormal,
        faces_geometry_abnormal=faces_abnormal,
        is_deformed=extra_limbs or fingers_abnormal > 0 or faces_abnormal > 0,
    )


def _count_fingers(crop: NDArray[np.uint8], cfg: VisionConfig) -> int | None:
    """Count fingertips of a hand crop; None when the hand is too unclear.

    Fingertips are counted as deep convexity defects plus one for the far
    fingertip. Both Otsu polarities are tried and the larger count wins.
    """
    if min(crop.shape[:2]) < cfg.hand_analyze_min_px:
        return None
    gray = np.asarray(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), dtype=np.uint8)
    diag = float(np.hypot(gray.shape[0], gray.shape[1]))
    best = -1
    for mask in _otsu_variants(gray):
        contours = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
        if not contours:
            continue
        contour = max(contours, key=cv2.contourArea)
        if float(cv2.contourArea(contour)) < gray.size * 0.12:
            continue  # foreground too sparse to be a hand
        try:
            hull = cv2.convexHull(contour, returnPoints=False)
            defects = cv2.convexityDefects(contour, hull)
        except cv2.error:
            continue  # self-intersecting contour; this polarity is unusable
        if defects is None:
            deep = 0
        else:
            points = contour[:, 0]
            rect = cv2.boundingRect(contour)
            hand_mid_y = rect[1] + rect[3] / 2
            deep = sum(
                1
                for d in defects
                if d[0][3] / 256.0 > cfg.finger_depth_frac * diag
                and points[d[0][2]][1] < hand_mid_y  # fingers sit above the hand's midline
            )
        best = max(best, deep + 1)
    return best if best >= 0 else None


def _otsu_variants(gray: NDArray[np.uint8]) -> tuple[NDArray[np.uint8], NDArray[np.uint8]]:
    """Both Otsu binarizations (hand darker or lighter than the background)."""
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    thresh_arr: NDArray[np.uint8] = np.asarray(thresh, dtype=np.uint8)
    return thresh_arr, np.asarray(cv2.bitwise_not(thresh_arr), dtype=np.uint8)


def _count_warped_faces(
    faces: tuple[FaceBox, ...], eye_boxes: tuple[FaceBox, ...], cfg: VisionConfig
) -> int:
    """Count faces whose two eyes break plausible geometry (warped face)."""
    abnormal = 0
    for face in faces:
        eyes = [
            eye
            for eye in eye_boxes
            if face.x <= eye.x + eye.w / 2 <= face.x + face.w
            and face.y <= eye.y + eye.h / 2 <= face.y + face.h
        ]
        if len(eyes) < 2:
            continue
        ordered = sorted(eyes, key=lambda e: e.x + e.w / 2)
        left, right = ordered[0], ordered[1]
        dx = abs((left.x + left.w / 2) - (right.x + right.w / 2)) / face.w
        if dx < cfg.face_eye_dx_min:
            continue  # overlapping duplicate eye boxes; geometry cannot be assessed
        dy = abs((left.y + left.h / 2) - (right.y + right.h / 2)) / face.h
        left_area = left.w * left.h
        right_area = right.w * right.h
        size_ratio = max(left_area, right_area) / max(min(left_area, right_area), 1)
        if dy > cfg.face_eye_dy_max or size_ratio > cfg.face_eye_size_ratio_max:
            abnormal += 1
    return abnormal


def _crop(bgr: NDArray[np.uint8], box: FaceBox) -> NDArray[np.uint8]:
    y0 = max(0, box.y)
    x0 = max(0, box.x)
    y1 = min(bgr.shape[0], box.y + box.h)
    x1 = min(bgr.shape[1], box.x + box.w)
    return bgr[y0:y1, x0:x1]
