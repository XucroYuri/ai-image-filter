"""Structure-anomaly detection tests on synthetic hands and faces."""

from __future__ import annotations

from typing import TYPE_CHECKING

import cv2
import numpy as np
import pytest

from ai_image_filter.config import VisionConfig
from ai_image_filter.vision.model import FaceBox, StructureInputs
from ai_image_filter.vision.structure import _count_fingers, assess_structure

if TYPE_CHECKING:
    from numpy.typing import NDArray

CFG = VisionConfig()


_TIP_HEIGHTS = (0.6, 0.85, 1.0, 0.95, 0.8, 0.55)


def _hand_image(finger_count: int, size: int = 260) -> NDArray[np.uint8]:
    """Dark hand silhouette on white: palm rectangle plus trapezoid fingers.

    Finger tips sit at different heights (middle longest) so the convex hull
    keeps every tip as a vertex and each finger gap forms a deep valley.
    """
    img = np.full((size, size, 3), 255, np.uint8)
    cx = size // 2
    palm_top = int(size * 0.55)
    palm_bottom = int(size * 0.85)
    half_w = size // 5
    pts: list[tuple[int, int]] = [
        (cx - half_w, palm_bottom),
        (cx - half_w, palm_top),
        (cx + half_w, palm_top),
        (cx + half_w, palm_bottom),
    ]
    if finger_count > 0:
        step = 2 * half_w / finger_count
        for i in range(finger_count):
            x0 = cx - half_w + i * step
            x1 = x0 + step
            tip_y = palm_top - int(size * 0.28 * _TIP_HEIGHTS[i % len(_TIP_HEIGHTS)])
            pts.append((int(x0), palm_top))
            pts.append((int(x0 + step * 0.2), tip_y))
            pts.append((int(x0 + step * 0.8), tip_y))
            pts.append((int(x1), palm_top))
    cv2.fillPoly(img, [np.asarray(pts, dtype=np.int32)], (30, 30, 30))
    return img


def _scene_with_hands(boxes: tuple[FaceBox, ...]) -> NDArray[np.uint8]:
    """White image with a dark hand silhouette filling each box."""
    img = np.full((260, 260, 3), 255, np.uint8)
    for box in boxes:
        cx = box.x + box.w // 2
        top = box.y + int(box.h * 0.25)
        bottom = box.y + box.h
        half_w = box.w // 2
        pts = [
            (cx - half_w, bottom),
            (cx - half_w, top),
            (cx + half_w, top),
            (cx + half_w, bottom),
        ]
        step = 2 * half_w / 5
        for i in range(5):
            x0 = cx - half_w + i * step
            x1 = x0 + step
            tip_y = top - int(box.h * 0.3 * _TIP_HEIGHTS[i])
            pts.append((int(x0), top))
            pts.append((int(x0 + step * 0.2), tip_y))
            pts.append((int(x0 + step * 0.8), tip_y))
            pts.append((int(x1), top))
        cv2.fillPoly(img, [np.asarray(pts, dtype=np.int32)], (30, 30, 30))
    return img


def test_finger_count_normal_hand() -> None:
    assert _count_fingers(_hand_image(5), CFG) == 5


def test_finger_count_extra_fingers() -> None:
    assert _count_fingers(_hand_image(6), CFG) == 6


def test_fist_counts_few_fingers() -> None:
    assert _count_fingers(_hand_image(0), CFG) <= 2


def test_extra_hands_deform_single_person() -> None:
    hands = (
        FaceBox(10, 10, 70, 90),
        FaceBox(90, 10, 70, 90),
        FaceBox(170, 10, 70, 90),
    )
    result = assess_structure(
        _scene_with_hands(hands),
        StructureInputs(faces=(), eye_boxes=(), hand_boxes=hands, person_count=1),
        CFG,
    )
    assert result.hands == 3
    assert result.is_deformed


def test_two_hands_are_normal() -> None:
    hands = (FaceBox(10, 10, 70, 90), FaceBox(170, 10, 70, 90))
    result = assess_structure(
        _scene_with_hands(hands),
        StructureInputs(faces=(), eye_boxes=(), hand_boxes=hands, person_count=1),
        CFG,
    )
    assert not result.is_deformed


def test_three_hands_with_two_people_normal() -> None:
    hands = (FaceBox(0, 0, 40, 40), FaceBox(60, 0, 40, 40), FaceBox(120, 0, 40, 40))
    result = assess_structure(
        _hand_image(0),
        StructureInputs(faces=(), eye_boxes=(), hand_boxes=hands, person_count=2),
        CFG,
    )
    assert not result.is_deformed


def test_face_geometry_normal() -> None:
    face = FaceBox(0, 0, 200, 240)
    eyes = (FaceBox(40, 80, 30, 18), FaceBox(130, 85, 30, 18))
    result = assess_structure(
        _hand_image(0),
        StructureInputs(faces=(face,), eye_boxes=eyes, hand_boxes=(), person_count=1),
        CFG,
    )
    assert result.faces_geometry_abnormal == 0
    assert not result.is_deformed


def test_face_geometry_warped_by_eye_height() -> None:
    face = FaceBox(0, 0, 200, 240)
    eyes = (FaceBox(40, 60, 30, 18), FaceBox(130, 210, 30, 18))
    result = assess_structure(
        _hand_image(0),
        StructureInputs(faces=(face,), eye_boxes=eyes, hand_boxes=(), person_count=1),
        CFG,
    )
    assert result.faces_geometry_abnormal == 1
    assert result.is_deformed


def test_face_geometry_warped_by_eye_size() -> None:
    face = FaceBox(0, 0, 200, 240)
    eyes = (FaceBox(40, 80, 30, 18), FaceBox(130, 85, 8, 5))
    result = assess_structure(
        _hand_image(0),
        StructureInputs(faces=(face,), eye_boxes=eyes, hand_boxes=(), person_count=1),
        CFG,
    )
    assert result.faces_geometry_abnormal == 1


def test_duplicate_eye_boxes_not_warped() -> None:
    """Two nearly-coincident eye boxes (detector duplicate) are not a warp."""
    face = FaceBox(0, 0, 200, 240)
    eyes = (FaceBox(80, 100, 30, 18), FaceBox(84, 101, 28, 17))
    result = assess_structure(
        _hand_image(0),
        StructureInputs(faces=(face,), eye_boxes=eyes, hand_boxes=(), person_count=1),
        CFG,
    )
    assert result.faces_geometry_abnormal == 0
    assert not result.is_deformed


@pytest.mark.parametrize("fingers", [4, 5])
def test_finger_count_uses_both_otsu_polarities(fingers: int) -> None:
    # inverted hand (white on black) must still be counted
    img = _hand_image(fingers)
    inverted = cv2.bitwise_not(img)
    assert _count_fingers(inverted, CFG) == fingers
