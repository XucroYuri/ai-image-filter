"""Grid layout detection tests on synthetic multi-panel images."""

from __future__ import annotations

from typing import TYPE_CHECKING

import cv2
import numpy as np
import pytest

if TYPE_CHECKING:
    from numpy.typing import NDArray

from ai_image_filter.config import VisionConfig
from ai_image_filter.vision.grid import assess_grid
from ai_image_filter.vision.model import Layout


def _textured_panel(h: int, w: int, base: tuple[int, int, int], seed: int) -> NDArray[np.uint8]:
    rng = np.random.default_rng(seed)
    panel = np.zeros((h, w, 3), np.uint8)
    panel[:, :] = base
    noise = rng.integers(0, 45, (h, w, 3), dtype=np.uint8)
    return cv2.add(panel, noise)


def _grid_2x2() -> NDArray[np.uint8]:
    """Two-by-two textured panels separated by 3px white seams."""
    p, seam = 90, 3
    img = np.full((p * 2 + seam, p * 2 + seam, 3), 255, np.uint8)
    for r in range(2):
        for c in range(2):
            y0, x0 = r * (p + seam), c * (p + seam)
            img[y0 : y0 + p, x0 : x0 + p] = _textured_panel(
                p, p, (20 + r * 50 + c * 20, 40 + c * 60, 60 + r * 40), r * 10 + c
            )
    return img


def _two_columns() -> NDArray[np.uint8]:
    """Two textured halves (dark left, bright right) with a 3px white gap."""
    p, seam = 100, 3
    img = np.full((p, p * 2 + seam, 3), 255, np.uint8)
    img[:, :p] = _textured_panel(p, p, (30, 30, 30), 1)
    img[:, p + seam :] = _textured_panel(p, p, (220, 220, 220), 2)
    return img


def _sky_ground() -> NDArray[np.uint8]:
    """Uniform sky over textured ground with a hard boundary (not a panel seam)."""
    img = np.zeros((200, 200, 3), np.uint8)
    img[:100, :] = (200, 210, 220)
    img[100:, :] = _textured_panel(100, 200, (40, 45, 50), 3)
    return img


def _single_textured() -> NDArray[np.uint8]:
    return _textured_panel(160, 160, (90, 110, 130), 4)


def test_grid_2x2_detected() -> None:
    result = assess_grid(_grid_2x2(), VisionConfig())
    assert result.layout is Layout.GRID
    assert len(result.seams_v) >= 1
    assert len(result.seams_h) >= 1


def test_single_panel_not_grid() -> None:
    result = assess_grid(_single_textured(), VisionConfig())
    assert result.layout is None


def test_two_columns_detected() -> None:
    result = assess_grid(_two_columns(), VisionConfig())
    assert result.layout is Layout.COLUMNS


def test_horizon_not_grid() -> None:
    result = assess_grid(_sky_ground(), VisionConfig())
    assert result.layout is None


def test_uneven_strong_line_not_grid() -> None:
    """A strong vertical edge at 25% width is not an equal panel split."""
    img = np.full((160, 200, 3), 60, np.uint8)
    img[:, 50:] = _textured_panel(160, 150, (200, 200, 200), 5)
    result = assess_grid(img, VisionConfig())
    assert result.layout is None


@pytest.mark.parametrize(
    ("threshold", "expect"),
    [(3.5, Layout.GRID), (100.0, None)],
)
def test_ratio_threshold_tunes_detection(threshold: float, expect: Layout | None) -> None:
    result = assess_grid(_grid_2x2(), VisionConfig(grid_ratio_threshold=threshold))
    assert result.layout is expect
