"""Weight-free face detection fallback (skin segmentation + connected components).

Used only when dghs-imgutils is unavailable; decent on anime renders with
light skin, weaker on stylized or heavily shaded art.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import cv2
import numpy as np

from ai_image_filter.vision.model import FaceBox

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from ai_image_filter.config import VisionConfig


@dataclass(frozen=True, slots=True)
class SkinBlobFaceDetector:
    """Face detection via skin-color segmentation + connected components."""

    cfg: VisionConfig

    def detect(self, bgr: NDArray[np.uint8]) -> tuple[FaceBox, ...]:
        """Return face-sized skin blobs as bounding boxes."""
        h, w = bgr.shape[:2]
        area = float(h * w)
        mask = _skin_mask(bgr)
        if float(mask.sum()) < area * 0.0002:
            return ()
        closed = np.asarray(
            cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8)),
            dtype=np.uint8,
        )
        opened = np.asarray(
            cv2.morphologyEx(closed, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)),
            dtype=np.uint8,
        )
        n, _, stats, _ = cv2.connectedComponentsWithStats(opened, connectivity=8)
        stats_arr: NDArray[np.int32] = np.asarray(stats, dtype=np.int32)
        min_area = area * 0.001
        boxes: list[FaceBox] = []
        for i in range(1, n):
            x = stats_arr[i][0]
            y = stats_arr[i][1]
            bw = stats_arr[i][2]
            bh = stats_arr[i][3]
            blob_area = stats_arr[i][4]
            if blob_area < min_area:
                continue
            aspect = bh / max(bw, 1)
            if aspect < 0.4 or aspect > 2.6:
                continue
            boxes.append(FaceBox(int(x), int(y), int(bw), int(bh)))
        return tuple(boxes)


def _skin_mask(bgr: NDArray[np.uint8]) -> NDArray[np.bool_]:
    """Fused YCrCb + HSV skin-color mask (int16 casts avoid uint8 wraparound)."""
    ycrcb = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)
    cr = np.asarray(ycrcb[:, :, 1], dtype=np.int16)
    cb = np.asarray(ycrcb[:, :, 2], dtype=np.int16)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    hue = np.asarray(hsv[:, :, 0], dtype=np.int16)
    sat = np.asarray(hsv[:, :, 1], dtype=np.uint8)
    val = np.asarray(hsv[:, :, 2], dtype=np.uint8)
    skin_ycrcb = (cr >= 133) & (cr <= 175) & (cb >= 77) & (cb <= 127)
    skin_hsv = (((hue >= 0) & (hue <= 25)) | (hue >= 335)) & (sat > 30) & (val > 40)
    return skin_ycrcb & skin_hsv
