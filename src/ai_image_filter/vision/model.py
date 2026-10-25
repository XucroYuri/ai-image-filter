"""Analysis result model shared by all vision detectors."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import NDArray


class Layout(StrEnum):
    """Detected multi-panel arrangement."""

    GRID = "grid"
    COLUMNS = "columns"
    ROWS = "rows"


@dataclass(frozen=True, slots=True)
class FaceBox:
    """A detected face bounding box in analysis-image pixel coordinates."""

    x: int
    y: int
    w: int
    h: int


@dataclass(frozen=True, slots=True)
class PersonAnalysis:
    """Person-presence evidence for one image."""

    face_count: int
    faces: tuple[FaceBox, ...]
    has_person: bool


@dataclass(frozen=True, slots=True)
class EyeAnalysis:
    """Iris-feature evidence across all assessed faces."""

    faces_assessed: int
    faces_with_iris: int

    @property
    def iris_present(self) -> bool:
        """True when at least one assessed face shows an iris feature."""
        return self.faces_with_iris > 0


@dataclass(frozen=True, slots=True)
class GridAnalysis:
    """Seam-line evidence for one image."""

    seams_v: tuple[int, ...]
    seams_h: tuple[int, ...]
    layout: Layout | None


@dataclass(frozen=True, slots=True)
class StructureAnalysis:
    """Body-structure anomaly evidence for one image."""

    hands: int
    fingers_abnormal: int
    faces_geometry_abnormal: int
    is_deformed: bool


@dataclass(frozen=True, slots=True)
class StructureInputs:
    """Detected boxes feeding the structure-anomaly check."""

    faces: tuple[FaceBox, ...]
    eye_boxes: tuple[FaceBox, ...]
    hand_boxes: tuple[FaceBox, ...]
    person_count: int


@dataclass(frozen=True, slots=True)
class ImageAnalysis:
    """Combined output of all detectors for one image."""

    persons: PersonAnalysis
    eyes: EyeAnalysis
    grid: GridAnalysis
    structure: StructureAnalysis


class VisionEngine(Protocol):
    """Backend that runs all lightweight detectors on one BGR image."""

    def analyze(self, bgr: NDArray[np.uint8]) -> ImageAnalysis:
        """Analyze one image and return its classification evidence."""
        ...
