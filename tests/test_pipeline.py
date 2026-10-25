"""Pipeline integration tests: batching, moving, reporting, progress."""

from __future__ import annotations

import csv
import json
import os
from datetime import UTC
from typing import TYPE_CHECKING

import cv2
import numpy as np
import pytest

from ai_image_filter.categories import Category
from ai_image_filter.config import RunConfig, VisionConfig
from ai_image_filter.pipeline import (
    REPORT_FIELDS,
    Summary,
    date_dir_for,
    iter_batches,
    read_image,
    run_pipeline,
    sync_orphan_jsons,
    with_retries,
)
from ai_image_filter.vision.model import (
    EyeAnalysis,
    FaceBox,
    GridAnalysis,
    ImageAnalysis,
    Layout,
    PersonAnalysis,
    StructureAnalysis,
)

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path

    from numpy.typing import NDArray

FACE = FaceBox(0, 0, 50, 60)

GRID_ANALYSIS = ImageAnalysis(
    persons=PersonAnalysis(face_count=0, faces=(), has_person=False),
    eyes=EyeAnalysis(0, 0),
    grid=GridAnalysis((91,), (91,), Layout.GRID),
    structure=StructureAnalysis(0, 0, 0, is_deformed=False),
)
NO_PERSON_ANALYSIS = ImageAnalysis(
    persons=PersonAnalysis(face_count=0, faces=(), has_person=False),
    eyes=EyeAnalysis(0, 0),
    grid=GridAnalysis((), (), None),
    structure=StructureAnalysis(0, 0, 0, is_deformed=False),
)
MULTI_ANALYSIS = ImageAnalysis(
    persons=PersonAnalysis(face_count=2, faces=(FACE, FACE), has_person=True),
    eyes=EyeAnalysis(0, 0),
    grid=GridAnalysis((), (), None),
    structure=StructureAnalysis(0, 0, 0, is_deformed=False),
)
BAD_EYES_ANALYSIS = ImageAnalysis(
    persons=PersonAnalysis(face_count=1, faces=(FACE,), has_person=True),
    eyes=EyeAnalysis(1, 0),
    grid=GridAnalysis((), (), None),
    structure=StructureAnalysis(0, 0, 0, is_deformed=False),
)
KEEP_ANALYSIS = ImageAnalysis(
    persons=PersonAnalysis(face_count=1, faces=(FACE,), has_person=True),
    eyes=EyeAnalysis(1, 1),
    grid=GridAnalysis((), (), None),
    structure=StructureAnalysis(0, 0, 0, is_deformed=False),
)

BY_COLOR: Mapping[int, ImageAnalysis] = {
    10: GRID_ANALYSIS,
    20: NO_PERSON_ANALYSIS,
    30: MULTI_ANALYSIS,
    40: BAD_EYES_ANALYSIS,
    50: KEEP_ANALYSIS,
}


class ScriptedEngine:
    """VisionEngine that maps solid-image B-channel values to scripted analyses."""

    def __init__(self, by_color: Mapping[int, ImageAnalysis]) -> None:
        self._by_color = by_color

    def analyze(self, bgr: NDArray[np.uint8]) -> ImageAnalysis:
        color = int(bgr[:, :, 0].mean())
        return self._by_color[color]


class ExplodingEngine:
    """VisionEngine that always raises; used to test per-file isolation."""

    def analyze(self, bgr: NDArray[np.uint8]) -> ImageAnalysis:
        del bgr
        failure = "boom"
        raise RuntimeError(failure)


def _solid_image(b: int) -> NDArray[np.uint8]:
    return np.full((32, 32, 3), (b, b + 5, b + 10), np.uint8)


def _write_image(path: Path, img: NDArray[np.uint8]) -> None:
    ok, buf = cv2.imencode(".png", img)
    assert ok
    buf.tofile(path)


def _seed_root(root: Path) -> None:
    for color, name in ((10, "grid.png"), (20, "nobody.png"), (30, "multi.png")):
        _write_image(root / name, _solid_image(color))
    _write_image(root / "badeyes.png", _solid_image(40))
    _write_image(root / "keep.png", _solid_image(50))
    (root / "corrupt.png").write_text("not an image", encoding="utf-8")


def _summary_counts(summary: Summary) -> dict[Category, int]:
    return {
        Category.GRID: summary.moved.get(Category.GRID, 0),
        Category.NO_PERSON: summary.moved.get(Category.NO_PERSON, 0),
        Category.MULTI: summary.moved.get(Category.MULTI, 0),
        Category.BAD_EYES: summary.moved.get(Category.BAD_EYES, 0),
        Category.UNREADABLE: summary.unreadable,
        Category.KEEP: summary.kept,
    }


def test_iter_batches_yields_chunks_and_skips_non_images(tmp_path: Path) -> None:
    for i in range(7):
        (tmp_path / f"a{i}.png").write_bytes(b"x")
    (tmp_path / "b.txt").write_text("x", encoding="utf-8")
    (tmp_path / "subdir").mkdir()
    batches = list(iter_batches(tmp_path, 3))
    assert [len(b) for b in batches] == [3, 3, 1]
    assert all(p.suffix == ".png" for b in batches for p in b)


def test_read_image_handles_non_ascii_name(tmp_path: Path) -> None:
    path = tmp_path / "蒂法_测试.png"
    _write_image(path, _solid_image(50))
    img = read_image(path)
    assert img is not None
    assert img.shape == (32, 32, 3)


def test_with_retries_succeeds_and_fails_properly() -> None:
    calls = 0

    def flaky() -> int:
        nonlocal calls
        calls += 1
        if calls < 3:
            blip = "blip"
            raise OSError(blip)
        return 42

    assert with_retries(flaky, attempts=3, delay_s=0.01) == 42
    calls = 0

    def always_fail() -> int:
        outage = "down"
        raise OSError(outage)

    with pytest.raises(OSError, match="down"):
        with_retries(always_fail, attempts=2, delay_s=0.01)


def test_run_moves_files_to_category_dirs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _seed_root(tmp_path)
    fixed_ts = 1_784_000_000.0
    monkeypatch.setattr(os.path, "getctime", lambda _p: fixed_ts)
    cfg = RunConfig(root=tmp_path, batch_size=2, quiet_pass_s=1.0)
    summary = run_pipeline(
        cfg, VisionConfig(use_character_check=False), ScriptedEngine(BY_COLOR), dry_run=False
    )
    counts = _summary_counts(summary)
    assert counts == {
        Category.GRID: 1,
        Category.NO_PERSON: 1,
        Category.MULTI: 1,
        Category.BAD_EYES: 1,
        Category.UNREADABLE: 1,
        Category.KEEP: 1,
    }
    assert (tmp_path / "04-多图网格" / "grid.png").exists()
    assert (tmp_path / "01-无人物" / "nobody.png").exists()
    assert (tmp_path / "02-多人" / "multi.png").exists()
    assert (tmp_path / "03-眼睛异常" / "badeyes.png").exists()
    assert (tmp_path / "06-无法识别" / "corrupt.png").exists()
    # keep image is archived into its creation-date directory
    archived = tmp_path / date_dir_for(fixed_ts) / "keep.png"
    assert archived.exists()
    # nothing image-like remains in root
    remaining = [p.name for b in iter_batches(tmp_path, 50) for p in b]
    assert remaining == []


def test_dry_run_does_not_move(tmp_path: Path) -> None:
    _seed_root(tmp_path)
    cfg = RunConfig(root=tmp_path, batch_size=2, quiet_pass_s=1.0)
    summary = run_pipeline(
        cfg, VisionConfig(use_character_check=False), ScriptedEngine(BY_COLOR), dry_run=True
    )
    assert summary.processed == 6
    assert not (tmp_path / "04-多图网格").exists()
    assert (tmp_path / "grid.png").exists()


def test_report_csv_written(tmp_path: Path) -> None:
    _seed_root(tmp_path)
    cfg = RunConfig(root=tmp_path, batch_size=2, quiet_pass_s=1.0)
    run_pipeline(
        cfg, VisionConfig(use_character_check=False), ScriptedEngine(BY_COLOR), dry_run=True
    )
    with (tmp_path / "_filter_report.csv").open(encoding="utf-8-sig") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 6
    assert set(rows[0].keys()) == set(REPORT_FIELDS)
    by_file = {r["file"]: r for r in rows}
    assert by_file["multi.png"]["category"] == "multi"
    assert by_file["keep.png"]["category"] == "keep"
    assert by_file["grid.png"]["category"] == "grid"
    assert by_file["corrupt.png"]["category"] == "unreadable"


def test_progress_json_written(tmp_path: Path) -> None:
    _seed_root(tmp_path)
    cfg = RunConfig(root=tmp_path, batch_size=2, quiet_pass_s=1.0)
    run_pipeline(
        cfg, VisionConfig(use_character_check=False), ScriptedEngine(BY_COLOR), dry_run=True
    )
    data = json.loads((tmp_path / "_filter_progress.json").read_text(encoding="utf-8"))
    assert data["processed"] == 6
    assert data["moved"]["no_person"] == 1
    assert data["kept"] == 1


def test_engine_failure_isolated_as_unreadable(tmp_path: Path) -> None:
    _seed_root(tmp_path)
    cfg = RunConfig(root=tmp_path, batch_size=2, quiet_pass_s=1.0)
    summary = run_pipeline(
        cfg, VisionConfig(use_character_check=False), ExplodingEngine(), dry_run=False
    )
    assert summary.unreadable == 6
    assert summary.processed == 6
    assert len(list((tmp_path / "06-无法识别").iterdir())) == 6


def test_json_pairs_follow_image_on_move(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _seed_root(tmp_path)
    (tmp_path / "multi.json").write_text("{}", encoding="utf-8")
    (tmp_path / "multi_api.json").write_text("{}", encoding="utf-8")
    (tmp_path / "keep.json").write_text("{}", encoding="utf-8")
    (tmp_path / "keep_api.json").write_text("{}", encoding="utf-8")
    fixed_ts = 1_784_000_000.0
    monkeypatch.setattr(os.path, "getctime", lambda _p: fixed_ts)
    cfg = RunConfig(root=tmp_path, batch_size=2, quiet_pass_s=1.0)
    run_pipeline(
        cfg, VisionConfig(use_character_check=False), ScriptedEngine(BY_COLOR), dry_run=False
    )
    assert (tmp_path / "02-多人" / "multi.json").exists()
    assert (tmp_path / "02-多人" / "multi_api.json").exists()
    archived = tmp_path / date_dir_for(fixed_ts)
    assert (archived / "keep.json").exists()
    assert (archived / "keep_api.json").exists()


def test_keep_stays_in_root_when_archive_disabled(tmp_path: Path) -> None:
    _seed_root(tmp_path)
    cfg = RunConfig(root=tmp_path, batch_size=2, quiet_pass_s=1.0, archive_by_date=False)
    summary = run_pipeline(
        cfg, VisionConfig(use_character_check=False), ScriptedEngine(BY_COLOR), dry_run=False
    )
    assert summary.kept == 1
    assert (tmp_path / "keep.png").exists()
    remaining = [p.name for b in iter_batches(tmp_path, 50) for p in b]
    assert remaining == ["keep.png"]


def test_sync_orphan_jsons_moves_to_matching_subdir(tmp_path: Path) -> None:
    # image was already moved by an earlier run; its JSONs are still in root
    dest = tmp_path / "02-多人"
    dest.mkdir()
    _write_image(dest / "gone.png", _solid_image(30))
    (tmp_path / "gone.json").write_text("{}", encoding="utf-8")
    (tmp_path / "gone_api.json").write_text("{}", encoding="utf-8")
    # json whose image is still in root must stay put
    _write_image(tmp_path / "pending.png", _solid_image(30))
    (tmp_path / "pending.json").write_text("{}", encoding="utf-8")
    moved = sync_orphan_jsons(tmp_path)
    assert moved == 2
    assert (dest / "gone.json").exists()
    assert (dest / "gone_api.json").exists()
    assert (tmp_path / "pending.json").exists()


def test_date_dir_for_formats_ymd() -> None:
    from datetime import datetime as dt  # noqa: PLC0415

    assert date_dir_for(dt(2026, 8, 12, 10, 30, tzinfo=UTC).timestamp()) == "2026/08/12"
    assert date_dir_for(dt(2026, 1, 5, 0, 0, tzinfo=UTC).timestamp()) == "2026/01/05"


def test_category_root_outputs_to_separate_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Scan an archive pool, move filtered images into category dirs of another root."""
    out_dir = tmp_path / "output"
    scan_dir = out_dir / "2026"
    fixed_ts = 1_784_000_000.0
    _year, month, day = date_dir_for(fixed_ts).split("/")
    sub = scan_dir / month / day
    sub.mkdir(parents=True)
    _write_image(sub / "keep.png", _solid_image(50))
    _write_image(sub / "multi.png", _solid_image(30))
    monkeypatch.setattr(os.path, "getctime", lambda _p: fixed_ts)
    cfg = RunConfig(root=scan_dir, category_root=out_dir, batch_size=2, quiet_pass_s=1.0)
    summary = run_pipeline(
        cfg,
        VisionConfig(use_character_check=False),
        ScriptedEngine(BY_COLOR),
        dry_run=False,
        recursive=True,
    )
    assert summary.moved[Category.MULTI] == 1
    assert (out_dir / "02-多人" / "multi.png").exists()
    # the keep image already sits in its creation-date dir: left in place
    assert (sub / "keep.png").exists()
