"""Iris feature detection tests on synthetic faces with eye boxes."""

from __future__ import annotations

from typing import TYPE_CHECKING

import cv2
import numpy as np

if TYPE_CHECKING:
    from numpy.typing import NDArray

from ai_image_filter.config import VisionConfig
from ai_image_filter.vision.irises import assess_irises
from ai_image_filter.vision.model import FaceBox

SKIN_BGR = (163, 181, 233)
IRIS_BGR = (40, 40, 130)  # dark red-brown iris
CFG = VisionConfig()
FACE = FaceBox(20, 20, 200, 250)
LEFT_EYE = FaceBox(60, 100, 44, 20)
RIGHT_EYE = FaceBox(140, 100, 44, 20)


def _scene(eye_boxes: list[FaceBox], iris_color: tuple[int, int, int] | None) -> NDArray[np.uint8]:
    img = np.full((300, 300, 3), SKIN_BGR, np.uint8)
    if iris_color is not None:
        for eye in eye_boxes:
            cx = eye.x + eye.w // 2
            cy = eye.y + eye.h // 2
            cv2.circle(img, (cx, cy), 8, iris_color, -1)
    return img


def test_dark_iris_in_eye_boxes_detected() -> None:
    img = _scene([LEFT_EYE, RIGHT_EYE], IRIS_BGR)
    result = assess_irises(img, (FACE,), (LEFT_EYE, RIGHT_EYE), CFG)
    assert result.faces_assessed == 1
    assert result.faces_with_iris == 1
    assert result.iris_present


def test_blank_eye_boxes_not_detected() -> None:
    img = _scene([LEFT_EYE, RIGHT_EYE], None)
    result = assess_irises(img, (FACE,), (LEFT_EYE, RIGHT_EYE), CFG)
    assert result.faces_assessed == 1
    assert result.faces_with_iris == 0
    assert not result.iris_present


def test_red_iris_detected() -> None:
    img = _scene([LEFT_EYE], (30, 30, 200))
    result = assess_irises(img, (FACE,), (LEFT_EYE,), CFG)
    assert result.iris_present


def test_eyes_outside_face_ignored() -> None:
    outside = FaceBox(240, 240, 30, 16)
    img = _scene([outside], IRIS_BGR)
    result = assess_irises(img, (FACE,), (outside,), CFG)
    assert result.faces_assessed == 1
    assert result.faces_with_iris == 0  # strip fallback: no iris in strip
    assert not result.iris_present


def test_strip_fallback_finds_iris_when_eye_detector_misses() -> None:
    img = _scene([], IRIS_BGR)
    # iris circle must land inside the face strip (rows 25%-62%, cols 6%-94%)
    cv2.circle(img, (150, 120), 9, IRIS_BGR, -1)
    result = assess_irises(img, (FACE,), (), CFG)
    assert result.faces_assessed == 1
    assert result.faces_with_iris == 1


def test_small_face_without_eyes_not_assessed() -> None:
    small = FaceBox(10, 10, 30, 30)
    img = _scene([], None)
    result = assess_irises(img, (small,), (), CFG)
    assert result.faces_assessed == 0
    assert not result.iris_present
