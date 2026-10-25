"""dghs-imgutils backed detectors (ONNX on CPU; models auto-download from HF).

Wraps the public ``imgutils.detect`` API: ``detect_faces`` / ``detect_eyes`` /
``detect_person`` (YOLO-family nano models). ``allow_dynamic=True`` keeps the
input at analysis scale instead of upscaling to the model's native size, which
roughly halves inference time.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

import cv2
from PIL import Image

from ai_image_filter.vision.model import FaceBox

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import NDArray

    from ai_image_filter.config import VisionConfig

_FACE_VERSION = "v1.4"
_EYE_VERSION = "v1.0"
_PERSON_VERSION = "v1.1"
_HAND_VERSION = "v1.0"

Detection = tuple[tuple[int, int, int, int], str, float]
DetectFn = Callable[..., list[Detection]]
_UNAVAILABLE_MSG = "dghs-imgutils is required for ONNX detection"


def _load_detectors() -> tuple[DetectFn, DetectFn, DetectFn, DetectFn]:
    from imgutils.detect import (  # noqa: PLC0415
        detect_eyes,
        detect_faces,
        detect_hands,
        detect_person,
    )

    return detect_faces, detect_eyes, detect_person, detect_hands


try:
    _detectors: tuple[DetectFn, DetectFn, DetectFn, DetectFn] | None = _load_detectors()
except ImportError:
    _detectors = None

_DETECTORS: tuple[DetectFn, DetectFn, DetectFn, DetectFn] | None = _detectors


class ImgutilsDetector:
    """Wraps the dghs-imgutils YOLO detectors for BGR images."""

    def __init__(self, cfg: VisionConfig) -> None:
        """Unpack the four detector functions (raises if imgutils is absent)."""
        self._cfg: VisionConfig = cfg
        if _DETECTORS is None:
            raise ImportError(_UNAVAILABLE_MSG)
        self._detect_faces_fn: DetectFn
        self._detect_eyes_fn: DetectFn
        self._detect_person_fn: DetectFn
        self._detect_hands_fn: DetectFn
        (
            self._detect_faces_fn,
            self._detect_eyes_fn,
            self._detect_person_fn,
            self._detect_hands_fn,
        ) = _DETECTORS

    @staticmethod
    def available() -> bool:
        """True when dghs-imgutils could be imported."""
        return _DETECTORS is not None

    def detect_faces(self, bgr: NDArray[np.uint8]) -> tuple[FaceBox, ...]:
        """Detect anime faces in the image."""
        results = self._detect_faces_fn(
            _to_pil(bgr),
            level=self._cfg.model_level,
            version=_FACE_VERSION,
            conf_threshold=self._cfg.face_conf_threshold,
            allow_dynamic=True,
        )
        return _to_boxes(results)

    def detect_eyes(self, bgr: NDArray[np.uint8]) -> tuple[FaceBox, ...]:
        """Detect anime eyes in the image."""
        results = self._detect_eyes_fn(
            _to_pil(bgr),
            level=self._cfg.model_level,
            version=_EYE_VERSION,
            conf_threshold=self._cfg.eye_conf_threshold,
            allow_dynamic=True,
        )
        return _to_boxes(results)

    def count_persons(self, bgr: NDArray[np.uint8]) -> int:
        """Count anime persons (full-body fallback for face-less images)."""
        results = self._detect_person_fn(
            _to_pil(bgr),
            level=self._cfg.model_level,
            version=_PERSON_VERSION,
            conf_threshold=self._cfg.person_conf_threshold,
            allow_dynamic=True,
        )
        return len(results)

    def detect_hands(self, bgr: NDArray[np.uint8]) -> tuple[FaceBox, ...]:
        """Detect anime hands in the image."""
        results = self._detect_hands_fn(
            _to_pil(bgr),
            level=self._cfg.model_level,
            version=_HAND_VERSION,
            conf_threshold=self._cfg.hand_conf_threshold,
            allow_dynamic=True,
        )
        return _to_boxes(results)


def _to_boxes(results: list[Detection]) -> tuple[FaceBox, ...]:
    return tuple(FaceBox(x0, y0, x1 - x0, y1 - y0) for (x0, y0, x1, y1), _label, _score in results)


def _to_pil(bgr: NDArray[np.uint8]) -> Image.Image:
    return Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
