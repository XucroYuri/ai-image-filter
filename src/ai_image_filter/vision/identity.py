"""Character identity check via WD14 danbooru character tags.

The WD14 tagger (SmilingWolf MOAT variant) classifies anime images into
danbooru tags including character tags. For this dataset the relevant tag is
``tifa_lockhart``; a score below the threshold means the visible character is
not recognizably Tifa Lockhart. The check only applies when a face is visible
(covered/blindfolded faces score zero and must not be judged).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from PIL import Image

    from ai_image_filter.config import VisionConfig

TaggerFn = Callable[["Image.Image"], dict[str, float]]


@dataclass(frozen=True, slots=True)
class CharacterAnalysis:
    """Character-identity evidence for one image."""

    tifa_score: float
    is_tifa: bool
    checked: bool


def assess_identity(
    pil_image: Image.Image,
    cfg: VisionConfig,
    tagger: TaggerFn | None = None,
) -> CharacterAnalysis:
    """Score how strongly the image matches the Tifa Lockhart character tag.

    ``tagger`` is injectable for tests; the default tagger runs the WD14
    model. Returns unchecked (neutral) when the tagger is unavailable.
    """
    if tagger is None:
        tagger = default_tagger(cfg)
        if tagger is None:
            return CharacterAnalysis(0.0, is_tifa=True, checked=False)
    scores = tagger(pil_image)
    tifa_score = float(scores.get("tifa_lockhart", 0.0))
    return CharacterAnalysis(tifa_score, is_tifa=tifa_score >= cfg.tifa_threshold, checked=True)


def top_character_tag(scores: dict[str, float]) -> str | None:
    """Highest-scoring danbooru character tag; None when no character is recognized."""
    if not scores:
        return None
    return max(scores.items(), key=lambda kv: kv[1])[0]


CHARACTER_NAMES: dict[str, str] = {
    "tifa_lockhart": "蒂法(低置信度)",
    "aerith_gainsborough": "爱丽丝(Aerith)",
    "artoria_pendragon_(fate)": "Saber(阿尔托莉雅)",
    "saber": "Saber(阿尔托莉雅)",
    "yorha_no._2_type_b": "2B(尼尔)",
    "avatar_(ff14)": "光之战士(FF14)",
    "megurine_luka": "巡音流歌",
    "yuna_(ff10)": "尤娜(FF10)",
    "samus_aran": "萨姆斯(银河战士)",
    "haruno_sakura": "春野樱(火影)",
    "kitagawa_marin": "喜多川海梦",
    "kanroji_mitsuri": "甘露寺蜜璃(鬼灭)",
    "mercy_(overwatch)": "Mercy(守望先锋)",
    "ayase_eli": "绚濑绘里(LL)",
    "annie_leonhardt": "阿妮(进击的巨人)",
    "kochou_shinobu": "胡蝶忍(鬼灭)",
    "shiranui_mai": "不知火舞(KOF)",
    "lucy_heartfilia": "露西(妖精的尾巴)",
    "kusanagi_motoko": "草薙素子(攻壳)",
    "yor_briar": "约尔(间谍过家家)",
}


def character_folder_name(tag: str | None) -> str:
    """Readable subfolder name for a character tag (or the unknown bucket)."""
    if tag is None:
        return "未知角色"
    return CHARACTER_NAMES.get(tag, tag.replace("_", " "))


def default_tagger(cfg: VisionConfig) -> TaggerFn | None:
    """Build a tagger backed by imgutils get_wd14_tags; None if imgutils is absent."""
    try:
        from imgutils.tagging import get_wd14_tags  # noqa: PLC0415
    except ImportError:
        return None

    def tagger(pil_image: Image.Image) -> dict[str, float]:
        tags = get_wd14_tags(
            pil_image,
            model_name=cfg.wd14_model_name,
            fmt=("character",),
            character_threshold=0.05,
        )
        return tags[0] if tags else {}

    return tagger
