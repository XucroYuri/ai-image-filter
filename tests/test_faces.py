"""Face detector tests on synthetic skin-colored faces."""

from __future__ import annotations

from typing import TYPE_CHECKING

import cv2
import numpy as np

if TYPE_CHECKING:
    from numpy.typing import NDArray

from ai_image_filter.config import VisionConfig
from ai_image_filter.vision.faces import SkinBlobFaceDetector

BG_BGR = (30, 30, 40)
SKIN_BGR = (163, 181, 233)


def _scene(face_boxes: list[tuple[int, int, int, int]]) -> NDArray[np.uint8]:
    img = np.full((300, 400, 3), BG_BGR, np.uint8)
    for x, y, w, h in face_boxes:
        cv2.ellipse(img, (x + w // 2, y + h // 2), (w // 2, h // 2), 0, 0, 360, SKIN_BGR, -1)
    return img


def test_no_person() -> None:
    detector = SkinBlobFaceDetector(VisionConfig())
    assert detector.detect(_scene([])) == ()


def test_single_face() -> None:
    detector = SkinBlobFaceDetector(VisionConfig())
    faces = detector.detect(_scene([(100, 80, 100, 120)]))
    assert len(faces) == 1


def test_two_faces() -> None:
    detector = SkinBlobFaceDetector(VisionConfig())
    faces = detector.detect(_scene([(60, 80, 90, 110), (240, 80, 90, 110)]))
    assert len(faces) == 2


def test_small_face_below_min_area_ignored() -> None:
    detector = SkinBlobFaceDetector(VisionConfig())
    faces = detector.detect(_scene([(150, 130, 10, 12)]))
    assert faces == ()
