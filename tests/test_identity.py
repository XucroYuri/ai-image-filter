"""Character identity check tests with injected fake taggers."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from PIL import Image

from ai_image_filter.config import VisionConfig
from ai_image_filter.vision.identity import (
    assess_identity,
    character_folder_name,
    top_character_tag,
)

if TYPE_CHECKING:
    import pytest

    from ai_image_filter.vision.identity import TaggerFn


def _fake_tagger(scores: dict[str, float]) -> TaggerFn:
    def tagger(_img: Image.Image) -> dict[str, float]:
        return scores

    return tagger


def test_tifa_above_threshold() -> None:
    cfg = VisionConfig()
    result = assess_identity(
        Image.fromarray(np.zeros((10, 10, 3), np.uint8)), cfg, _fake_tagger({"tifa_lockhart": 0.95})
    )
    assert result.checked
    assert result.is_tifa
    assert result.tifa_score == 0.95


def test_non_tifa_below_threshold() -> None:
    cfg = VisionConfig()
    result = assess_identity(
        Image.fromarray(np.zeros((10, 10, 3), np.uint8)),
        cfg,
        _fake_tagger({"aerith_gainsborough": 0.9}),
    )
    assert result.checked
    assert not result.is_tifa
    assert result.tifa_score == 0.0


def test_borderline_score_uses_threshold() -> None:
    cfg = VisionConfig(tifa_threshold=0.6)
    below = assess_identity(
        Image.fromarray(np.zeros((10, 10, 3), np.uint8)), cfg, _fake_tagger({"tifa_lockhart": 0.59})
    )
    above = assess_identity(
        Image.fromarray(np.zeros((10, 10, 3), np.uint8)), cfg, _fake_tagger({"tifa_lockhart": 0.60})
    )
    assert not below.is_tifa
    assert above.is_tifa


def test_unchecked_when_tagger_unavailable(monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = VisionConfig()
    monkeypatch.setattr("ai_image_filter.vision.identity.default_tagger", lambda _cfg: None)
    result = assess_identity(Image.fromarray(np.zeros((10, 10, 3), np.uint8)), cfg)
    assert not result.checked
    assert result.is_tifa  # neutral: unverifiable images are not flagged


def test_top_character_tag_picks_highest() -> None:
    scores = {"tifa_lockhart": 0.2, "aerith_gainsborough": 0.78}
    assert top_character_tag(scores) == "aerith_gainsborough"
    assert top_character_tag({}) is None


def test_character_folder_names() -> None:
    assert character_folder_name(None) == "未知角色"
    assert character_folder_name("aerith_gainsborough") == "爱丽丝(Aerith)"
    assert character_folder_name("yorha_no._2_type_b") == "2B(尼尔)"
    assert character_folder_name("some_unknown_tag") == "some unknown tag"
