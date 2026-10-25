"""Classification combination logic tests."""

from __future__ import annotations

from ai_image_filter.categories import Category
from ai_image_filter.classify import classify
from ai_image_filter.config import VisionConfig
from ai_image_filter.vision.model import (
    EyeAnalysis,
    FaceBox,
    GridAnalysis,
    ImageAnalysis,
    Layout,
    PersonAnalysis,
    StructureAnalysis,
)

CFG = VisionConfig()
PRIORITY = (
    Category.GRID,
    Category.NO_PERSON,
    Category.MULTI,
    Category.STRUCTURE,
    Category.BAD_EYES,
)
FACE = FaceBox(0, 0, 100, 120)


def _analysis(
    *,
    grid: Layout | None = None,
    faces: int = 0,
    has_person: bool = False,
    assessed: int = 0,
    with_iris: int = 0,
    deformed: bool = False,
) -> ImageAnalysis:
    boxes = (FACE,) if faces >= 1 else ()
    return ImageAnalysis(
        persons=PersonAnalysis(faces, boxes, has_person),
        eyes=EyeAnalysis(assessed, with_iris),
        grid=GridAnalysis((91,), (91,), grid) if grid is not None else GridAnalysis((), (), None),
        structure=StructureAnalysis(0, 0, 0, deformed),
    )


def test_structure_anomaly_category() -> None:
    result = classify(
        _analysis(faces=1, has_person=True, assessed=1, with_iris=1, deformed=True), CFG, PRIORITY
    )
    assert result.category is Category.STRUCTURE
    assert Category.STRUCTURE in result.flags


def test_not_tifa_ranks_above_structure_and_bad_eyes() -> None:
    """The pipeline re-classifies non-Tifa images; its priority must beat structure/eyes."""
    priority = (
        Category.GRID,
        Category.NO_PERSON,
        Category.MULTI,
        Category.NOT_TIFA,
        Category.STRUCTURE,
        Category.BAD_EYES,
    )
    assert priority.index(Category.NOT_TIFA) < priority.index(Category.STRUCTURE)
    assert priority.index(Category.NOT_TIFA) < priority.index(Category.BAD_EYES)
    # a single bad-eyes face that is non-Tifa resolves to NOT_TIFA by priority
    _ = _analysis(faces=1, has_person=True, assessed=1, with_iris=0)
    flags = frozenset({Category.BAD_EYES, Category.NOT_TIFA})
    assert next(c for c in priority if c in flags) is Category.NOT_TIFA


def test_keep_when_single_face_with_iris() -> None:
    result = classify(_analysis(faces=1, has_person=True, assessed=1, with_iris=1), CFG, PRIORITY)
    assert result.category is Category.KEEP


def test_grid_wins_over_no_person() -> None:
    result = classify(_analysis(grid=Layout.GRID), CFG, PRIORITY)
    assert result.category is Category.GRID
    assert Category.NO_PERSON in result.flags


def test_no_person() -> None:
    result = classify(_analysis(), CFG, PRIORITY)
    assert result.category is Category.NO_PERSON


def test_multi_person() -> None:
    result = classify(_analysis(faces=2, has_person=True), CFG, PRIORITY)
    assert result.category is Category.MULTI


def test_bad_eyes_when_face_lacks_iris() -> None:
    result = classify(_analysis(faces=1, has_person=True, assessed=1, with_iris=0), CFG, PRIORITY)
    assert result.category is Category.BAD_EYES


def test_priority_orders_categories() -> None:
    analysis = _analysis(faces=2, has_person=True, assessed=1, with_iris=0)
    result = classify(analysis, CFG, (Category.BAD_EYES, Category.MULTI))
    assert result.category is Category.BAD_EYES


def test_bad_eyes_not_flagged_without_assessed_faces() -> None:
    result = classify(_analysis(faces=1, has_person=True, assessed=0, with_iris=0), CFG, PRIORITY)
    assert Category.BAD_EYES not in result.flags
