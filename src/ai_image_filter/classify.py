"""Combine detector evidence into a final category verdict."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from ai_image_filter.categories import Category

if TYPE_CHECKING:
    from ai_image_filter.config import VisionConfig
    from ai_image_filter.vision.identity import CharacterAnalysis
    from ai_image_filter.vision.model import ImageAnalysis


@dataclass(frozen=True, slots=True)
class Classification:
    """Verdict for one image: chosen category plus all triggered flags."""

    category: Category
    flags: frozenset[Category]
    analysis: ImageAnalysis
    character: CharacterAnalysis | None = None


def classify(
    analysis: ImageAnalysis, cfg: VisionConfig, priority: tuple[Category, ...]
) -> Classification:
    """Map detector evidence to a single category using the configured priority."""
    flags: set[Category] = set()
    if analysis.grid.layout is not None:
        flags.add(Category.GRID)
    if not analysis.persons.has_person:
        flags.add(Category.NO_PERSON)
    if analysis.persons.face_count >= 2:
        flags.add(Category.MULTI)
    if analysis.structure.is_deformed:
        flags.add(Category.STRUCTURE)
    if (
        analysis.eyes.faces_assessed >= cfg.iris_min_faces_to_flag
        and not analysis.eyes.iris_present
    ):
        flags.add(Category.BAD_EYES)
    category = next((c for c in priority if c in flags), Category.KEEP)
    return Classification(category, frozenset(flags), analysis)
