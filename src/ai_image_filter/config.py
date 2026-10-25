"""Typed configuration for the filter tool (pydantic, frozen).

Note: no ``from __future__ import annotations`` here - pydantic v2 must resolve
field types at class-definition time, so annotation-only names must be real
runtime imports.
"""

from pathlib import Path
from typing import ClassVar

from pydantic import BaseModel, ConfigDict, Field

from ai_image_filter.categories import Category


class CategoryDirs(BaseModel):
    """Directory names (relative to the target root) for each category."""

    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True)

    grid: str = "04-多图网格"
    no_person: str = "01-无人物"
    multi: str = "02-多人"
    bad_eyes: str = "03-眼睛异常"
    structure: str = "05-结构异常"
    not_tifa: str = "07-非蒂法"
    unreadable: str = "06-无法识别"

    def dir_for(self, category: Category) -> str | None:
        """Return the relative directory for a category, or None for KEEP."""
        mapping: dict[Category, str] = {
            Category.GRID: self.grid,
            Category.NO_PERSON: self.no_person,
            Category.MULTI: self.multi,
            Category.BAD_EYES: self.bad_eyes,
            Category.STRUCTURE: self.structure,
            Category.NOT_TIFA: self.not_tifa,
            Category.UNREADABLE: self.unreadable,
        }
        return mapping.get(category)


class VisionConfig(BaseModel):
    """Thresholds for the lightweight vision detectors."""

    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True)

    max_dim: int = Field(default=800, ge=64, le=4096)

    # detection models (dghs-imgutils, ONNX CPU, auto-downloaded from HF)
    use_face_detector: bool = True
    use_person_detector: bool = True
    use_hand_detector: bool = True
    model_level: str = "n"
    face_conf_threshold: float = Field(default=0.35, ge=0.0, le=1.0)
    eye_conf_threshold: float = Field(default=0.15, ge=0.0, le=1.0)
    person_conf_threshold: float = Field(default=0.45, ge=0.0, le=1.0)
    hand_conf_threshold: float = Field(default=0.45, ge=0.0, le=1.0)

    # structure-anomaly detection (extra limbs / deformed hands / warped faces)
    structure_min_hands: int = Field(default=3, ge=2, le=8)
    hand_analyze_min_px: int = Field(default=40, ge=10)
    hand_finger_min_px: int = Field(default=55, ge=20)
    finger_depth_frac: float = Field(default=0.08, ge=0.02, le=0.5)
    finger_abnormal_min: int = Field(default=6, ge=4, le=10)
    finger_abnormal_max: int = Field(default=0, ge=0, le=4)
    face_eye_dy_max: float = Field(default=0.50, ge=0.1, le=0.9)
    face_eye_dx_min: float = Field(default=0.05, ge=0.01, le=0.6)
    face_eye_size_ratio_max: float = Field(default=4.0, ge=1.5, le=8.0)

    # character identity (Tifa Lockhart) check via WD14 danbooru character tags
    use_character_check: bool = True
    tifa_threshold: float = Field(default=0.60, ge=0.0, le=1.0)
    wd14_model_name: str = "MOAT"

    # iris color analysis (red / dark-red / black pupil+iris are the GOOD case)
    iris_dark_v: int = Field(default=130, ge=0, le=255)
    iris_red_r: int = Field(default=70, ge=0, le=255)
    iris_red_ratio_g: float = Field(default=1.1, ge=1.0)
    iris_red_ratio_b: float = Field(default=1.2, ge=1.0)
    iris_red_max_v: int = Field(default=170, ge=0, le=255)
    iris_blob_min_eye_frac: float = Field(default=0.05, ge=0.0, le=1.0)
    iris_blob_max_eye_frac: float = Field(default=0.90, ge=0.0, le=1.0)
    iris_blob_max_aspect: float = Field(default=3.0, ge=1.0)
    iris_core_dark_frac: float = Field(default=0.35, ge=0.0, le=1.0)
    iris_min_eye_px: int = Field(default=5, ge=1)
    face_strip_min_px: int = Field(default=60, ge=10)
    iris_min_faces_to_flag: int = Field(default=1, ge=1)

    # grid / multi-panel detection
    grid_max_dim: int = Field(default=600, ge=64, le=4096)
    grid_ratio_threshold: float = Field(default=3.5, ge=1.0)
    grid_spacing_tolerance: float = Field(default=0.25, ge=0.05, le=0.5)
    grid_min_half_gradient: float = Field(default=3.0, ge=0.0)
    grid_min_seam_gap_ratio: float = Field(default=0.015, ge=0.001, le=0.1)
    grid_max_seams_per_dir: int = Field(default=4, ge=1, le=16)
    grid_panel_lum_diff: float = Field(default=8.0, ge=0.0)
    grid_gap_lum_diff: float = Field(default=15.0, ge=0.0)


class RunConfig(BaseModel):
    """Runtime settings for a filter run."""

    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True)

    root: Path
    category_root: Path | None = None
    batch_size: int = Field(default=50, ge=1, le=1000)
    retry_attempts: int = Field(default=3, ge=1, le=10)
    retry_delay_s: float = Field(default=5.0, ge=0.1, le=300.0)
    quiet_pass_s: float = Field(default=30.0, ge=1.0, le=3600.0)
    archive_by_date: bool = True
    date_dir_format: str = "%Y/%m/%d"
    priority: tuple[Category, ...] = (
        Category.GRID,
        Category.NO_PERSON,
        Category.MULTI,
        Category.NOT_TIFA,
        Category.STRUCTURE,
        Category.BAD_EYES,
    )
    category_dirs: CategoryDirs = Field(default_factory=CategoryDirs)
    report_name: str = "_filter_report.csv"
    progress_name: str = "_filter_progress.json"
    log_name: str = "_filter.log"

    @property
    def output_root(self) -> Path:
        """Directory that holds the category subfolders (defaults to the scan root)."""
        return self.category_root or self.root

    @property
    def report_path(self) -> Path:
        """Absolute path of the per-file decision CSV report."""
        return self.output_root / self.report_name

    @property
    def progress_path(self) -> Path:
        """Absolute path of the machine-readable progress JSON."""
        return self.output_root / self.progress_name

    @property
    def log_path(self) -> Path:
        """Absolute path of the run log file."""
        return self.output_root / self.log_name
