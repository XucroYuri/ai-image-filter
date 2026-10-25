"""Default vision engine wiring the lightweight detectors together."""

from __future__ import annotations

from typing import TYPE_CHECKING

from ai_image_filter.vision.faces import SkinBlobFaceDetector
from ai_image_filter.vision.grid import assess_grid
from ai_image_filter.vision.imgutils_detect import ImgutilsDetector
from ai_image_filter.vision.irises import assess_irises
from ai_image_filter.vision.model import (
    EyeAnalysis,
    ImageAnalysis,
    PersonAnalysis,
    StructureInputs,
)
from ai_image_filter.vision.structure import assess_structure

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import NDArray

    from ai_image_filter.config import VisionConfig


class DefaultEngine:
    """Default VisionEngine: imgutils face/eye/person + iris color + grid seams.

    Falls back to weight-free skin-blob detection when dghs-imgutils is absent.
    """

    def __init__(self, cfg: VisionConfig) -> None:
        """Pick the best available face detector and hold the config."""
        self._cfg: VisionConfig = cfg
        use_imgutils = ImgutilsDetector.available() and cfg.use_face_detector
        self._imgutils: ImgutilsDetector | None = ImgutilsDetector(cfg) if use_imgutils else None
        self._skin: SkinBlobFaceDetector = SkinBlobFaceDetector(cfg)

    def analyze(self, bgr: NDArray[np.uint8]) -> ImageAnalysis:
        """Run all detectors and combine their evidence for one image."""
        if self._imgutils is not None:
            faces = self._imgutils.detect_faces(bgr)
            eye_boxes = self._imgutils.detect_eyes(bgr) if faces else ()
        else:
            faces = self._skin.detect(bgr)
            eye_boxes = ()
        if faces:
            has_person = True
            face_count = len(faces)
            person_count = face_count
        elif self._imgutils is not None and self._cfg.use_person_detector:
            person_count = self._imgutils.count_persons(bgr)
            has_person = person_count > 0
            face_count = 0
        else:
            has_person = False
            face_count = 0
            person_count = 0
        persons = PersonAnalysis(face_count, faces, has_person)
        eyes: EyeAnalysis = (
            assess_irises(bgr, faces, eye_boxes, self._cfg) if faces else EyeAnalysis(0, 0)
        )
        grid = assess_grid(bgr, self._cfg)
        hand_boxes = (
            self._imgutils.detect_hands(bgr)
            if self._imgutils is not None and self._cfg.use_hand_detector and has_person
            else ()
        )
        # with 2+ hands, the extra-limb verdict depends on the REAL person count
        # (the face count undercounts when a second person's face is hidden)
        if len(hand_boxes) >= 2 and self._imgutils is not None and self._cfg.use_person_detector:
            structure_person_count = self._imgutils.count_persons(bgr)
        else:
            structure_person_count = person_count
        structure = assess_structure(
            bgr,
            StructureInputs(faces, eye_boxes, hand_boxes, structure_person_count),
            self._cfg,
        )
        return ImageAnalysis(persons, eyes, grid, structure)
