"""Batch scanning, classification orchestration, moving, reporting and progress."""

from __future__ import annotations

import csv
import json
import logging
import os
import shutil
import time
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from typing import TYPE_CHECKING

import cv2
import numpy as np
from PIL import Image

from ai_image_filter.categories import Category
from ai_image_filter.classify import classify
from ai_image_filter.vision.identity import assess_identity

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Mapping, Sequence
    from pathlib import Path
    from typing import Self, TextIO

    from numpy.typing import NDArray

    from ai_image_filter.classify import Classification
    from ai_image_filter.config import RunConfig, VisionConfig
    from ai_image_filter.vision.model import VisionEngine

logger = logging.getLogger("ai_image_filter")

IMAGE_EXTS: frozenset[str] = frozenset({".jpg", ".jpeg", ".png", ".webp", ".bmp"})

REPORT_FIELDS: tuple[str, ...] = (
    "timestamp",
    "file",
    "category",
    "flags",
    "faces",
    "has_person",
    "iris_present",
    "seams_v",
    "seams_h",
    "layout",
    "hands",
    "fingers_abnormal",
    "faces_abnormal",
    "tifa_score",
)


@dataclass(frozen=True, slots=True)
class Summary:
    """Final statistics of a filter run."""

    processed: int
    kept: int
    unreadable: int
    moved: Mapping[Category, int]
    elapsed_s: float


@dataclass(frozen=True, slots=True)
class ProcessorContext:
    """Shared services handed to a batch processor."""

    engine: VisionEngine
    report: ReportWriter
    state: RunState
    dry_run: bool


def iter_batches(root: Path, batch_size: int, recursive: bool = False) -> Iterator[list[Path]]:
    """Lazily yield batches of image paths (never materializes the full listing).

    Top-level by default; ``recursive`` descends into subdirectories (used to
    re-scan already-archived pools with upgraded detectors).
    """
    iterator: Iterator[Path] = root.rglob("*") if recursive else root.iterdir()
    batch: list[Path] = []
    for path in iterator:
        if not path.is_file():
            continue
        if path.suffix.lower() not in IMAGE_EXTS:
            continue
        batch.append(path)
        if len(batch) >= batch_size:
            yield batch
            batch = []
    if batch:
        yield batch


def date_dir_for(timestamp: float, fmt: str = "%Y/%m/%d") -> str:
    """Multi-level date directory (e.g. ``2026/08/12``) for a file timestamp.

    Interpreted in the local timezone so the archived folder matches the
    user's local calendar date.
    """
    local = datetime.fromtimestamp(timestamp, tz=UTC).astimezone()
    return local.strftime(fmt)


def json_pairs_for(image_path: Path) -> tuple[Path, Path]:
    """Paired JSON files for an image: ``X.json`` and ``X_api.json``."""
    return (image_path.with_suffix(".json"), image_path.with_name(f"{image_path.stem}_api.json"))


def sync_orphan_jsons(root: Path) -> int:
    """Move JSON files whose images were already relocated by earlier runs.

    Returns how many JSON files were moved. JSONs whose image is still in root
    are left alone (they travel with the image when it is processed).
    """
    json_files = [
        p
        for p in root.iterdir()
        if p.is_file() and p.suffix.lower() == ".json" and not p.name.startswith("_filter")
    ]
    moved = 0
    for json_path in json_files:
        image_stem = (
            json_path.name[: -len("_api.json")]
            if json_path.name.endswith("_api.json")
            else json_path.stem
        )
        if _image_in_dir(root, image_stem):
            continue
        target_dir = _find_image_in_subdirs(root, image_stem)
        if target_dir is None:
            continue
        shutil.move(str(json_path), str(target_dir / json_path.name))
        moved += 1
    return moved


def _image_in_dir(directory: Path, image_stem: str) -> bool:
    return any((directory / f"{image_stem}{ext}").exists() for ext in IMAGE_EXTS)


def _find_image_in_subdirs(root: Path, image_stem: str) -> Path | None:
    """Find the subdirectory containing an image with the given stem."""
    for sub in root.iterdir():
        if not sub.is_dir() or sub.name.startswith("_filter"):
            continue
        if _image_in_dir(sub, image_stem):
            return sub
    return None


def read_image(path: Path) -> NDArray[np.uint8] | None:
    """Read an image via numpy+imdecode (handles UNC and non-ASCII paths)."""
    buf = np.fromfile(path, dtype=np.uint8)
    if buf.size == 0:
        return None
    decoded: object = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if decoded is None:
        return None
    return np.asarray(decoded, dtype=np.uint8)


def analysis_scale(img: NDArray[np.uint8], max_dim: int) -> NDArray[np.uint8]:
    """Downscale for analysis while keeping small faces detectable."""
    h, w = img.shape[:2]
    scale = min(1.0, max_dim / max(h, w))
    if scale >= 1.0:
        return img
    resized = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    return np.asarray(resized, dtype=np.uint8)


def with_retries[T](fn: Callable[[], T], attempts: int, delay_s: float) -> T:
    """Run fn, retrying on OSError (network blips) with increasing backoff."""
    for attempt in range(attempts):
        try:
            return fn()
        except OSError:
            if attempt == attempts - 1:
                raise
            time.sleep(delay_s * (attempt + 1))
    raise AssertionError


class ReportWriter:
    """Appends per-file decision rows to a CSV report (header written on first open)."""

    def __init__(self, path: Path) -> None:
        """Create a writer bound to the report file (opened lazily)."""
        self._path: Path = path
        self._file: TextIO | None = None
        self._writer: csv.DictWriter[str] | None = None

    def __enter__(self) -> Self:
        """Context-manager entry; the writer is ready for use."""
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        """Close the underlying file on context exit."""
        self.close()

    def write(self, row: Mapping[str, object]) -> None:
        """Append one decision row to the CSV report."""
        writer = self._writer
        if writer is None:
            writer = self._open()
        writer.writerow(row)

    def close(self) -> None:
        """Flush and close the underlying file, if open."""
        if self._file is not None:
            self._file.close()
            self._file = None
            self._writer = None

    def _open(self) -> csv.DictWriter[str]:
        """Open the report file (appending) and return the row writer."""
        fresh = not self._path.exists() or self._path.stat().st_size == 0
        file = self._path.open("a", newline="", encoding="utf-8-sig")
        writer = csv.DictWriter[str](file, fieldnames=list(REPORT_FIELDS))
        if fresh:
            writer.writeheader()
        self._file = file
        self._writer = writer
        return writer


class RunState:
    """Mutable run counters (accumulator object; mutation is its documented purpose)."""

    def __init__(self) -> None:
        """Initialize all counters to zero and the seen-set empty."""
        self.counts: dict[Category, int] = dict.fromkeys(Category, 0)
        self.seen: set[str] = set()
        self.last_file: str = ""

    @property
    def processed(self) -> int:
        """Total number of files processed this run."""
        return sum(self.counts.values())

    @property
    def kept(self) -> int:
        """Number of files kept in place (no matching defect category)."""
        return self.counts[Category.KEEP]

    @property
    def unreadable(self) -> int:
        """Number of files that could not be decoded."""
        return self.counts[Category.UNREADABLE]

    @property
    def moved(self) -> dict[Category, int]:
        """Counts of files moved into defect-category directories."""
        return {
            c: n for c, n in self.counts.items() if c not in (Category.KEEP, Category.UNREADABLE)
        }


class BatchProcessor:
    """Processes one file at a time: read -> classify -> move -> record."""

    def __init__(
        self,
        run_cfg: RunConfig,
        vision_cfg: VisionConfig,
        ctx: ProcessorContext,
    ) -> None:
        """Bind run configuration, vision settings and shared services."""
        self._root: Path = run_cfg.root
        self._output_root: Path = run_cfg.output_root
        self._run_cfg: RunConfig = run_cfg
        self._vision_cfg: VisionConfig = vision_cfg
        self._ctx: ProcessorContext = ctx

    def process_batch(self, batch: Sequence[Path]) -> int:
        """Process a batch (skipping already-seen files); returns moves count."""
        moves = 0
        for path in batch:
            if path.name in self._ctx.state.seen:
                continue
            moves += self._process_file(path)
        return moves

    def _process_file(self, path: Path) -> int:
        """Process one file; returns 1 when the file was moved out of root."""
        self._ctx.state.seen.add(path.name)
        img = with_retries(
            lambda: read_image(path), self._run_cfg.retry_attempts, self._run_cfg.retry_delay_s
        )
        if img is None:
            classification = None
        else:
            bgr = analysis_scale(img, self._vision_cfg.max_dim)
            classification = self._analyze(bgr)
            if classification is not None:
                classification = self._apply_character_check(bgr, classification)
        category = classification.category if classification is not None else Category.UNREADABLE
        self._record(path, category, classification)
        return 1 if self._move(path, category) else 0

    def _apply_character_check(
        self, bgr: NDArray[np.uint8], classification: Classification
    ) -> Classification:
        """Flag clearly non-Tifa images; only on face images without a higher verdict."""
        if (
            not self._vision_cfg.use_character_check
            or classification.analysis.persons.face_count < 1
            or classification.category not in (Category.KEEP, Category.STRUCTURE, Category.BAD_EYES)
        ):
            return classification
        pil = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        char = assess_identity(pil, self._vision_cfg)
        if char.checked and not char.is_tifa:
            return replace(
                classification,
                category=Category.NOT_TIFA,
                flags=classification.flags | frozenset({Category.NOT_TIFA}),
                character=char,
            )
        return replace(classification, character=char)

    def _analyze(self, bgr: NDArray[np.uint8]) -> Classification | None:
        """Classify one image; None on failure (isolated per-file boundary)."""
        try:
            return classify(self._ctx.engine.analyze(bgr), self._vision_cfg, self._run_cfg.priority)
        except Exception:
            logger.exception("analysis failed; treating as unreadable")
            return None

    def _record(
        self, path: Path, category: Category, classification: Classification | None
    ) -> None:
        self._ctx.state.counts[category] += 1
        self._ctx.state.last_file = path.name
        self._ctx.report.write(self._row_for(path, category, classification))
        flags = "unreadable" if classification is None else _flags_text(classification.flags)
        logger.info("%s -> %s (%s)", path.name, category.value, flags)

    def _move(self, path: Path, category: Category) -> bool:
        """Move a file (with its JSON pairs) into its destination; True when moved."""
        if self._ctx.dry_run:
            return False
        rel = self._dest_rel(path, category)
        if rel is None:
            return False
        dest_dir = self._output_root / rel
        dest_dir.mkdir(parents=True, exist_ok=True)
        shutil.move(str(path), str(dest_dir / path.name))
        self._move_json_pairs(path, dest_dir)
        return True

    def _dest_rel(self, path: Path, category: Category) -> str | None:
        """Relative destination directory for a category.

        KEEP files are archived into creation-date directories (YYYY/MM/DD)
        when date archiving is enabled. Files already sitting in their target
        directory (recursive re-scans) are left in place.
        """
        if category is Category.KEEP:
            if not self._run_cfg.archive_by_date:
                return None
            rel = date_dir_for(os.path.getctime(path), self._run_cfg.date_dir_format)  # noqa: PTH205
        else:
            rel = self._run_cfg.category_dirs.dir_for(category)
        if rel is None:
            return None
        if path.parent == self._output_root / rel:
            return None  # already in place
        return rel

    def _move_json_pairs(self, image_path: Path, dest_dir: Path) -> None:
        """Move the image's paired JSON files (X.json and X_api.json) with it."""
        for json_path in json_pairs_for(image_path):
            if json_path.is_file():
                shutil.move(str(json_path), str(dest_dir / json_path.name))

    def _row_for(
        self, path: Path, category: Category, classification: Classification | None
    ) -> dict[str, object]:
        if classification is None:
            return {
                "timestamp": datetime.now().astimezone().isoformat(timespec="seconds"),
                "file": path.name,
                "category": category.value,
                "flags": "unreadable",
                "faces": 0,
                "has_person": "",
                "iris_present": "",
                "seams_v": "",
                "seams_h": "",
                "layout": "",
                "hands": "",
                "fingers_abnormal": "",
                "faces_abnormal": "",
                "tifa_score": "",
            }
        analysis = classification.analysis
        tifa_score = (
            f"{classification.character.tifa_score:.2f}"
            if classification.character is not None and classification.character.checked
            else ""
        )
        return {
            "timestamp": datetime.now().astimezone().isoformat(timespec="seconds"),
            "file": path.name,
            "category": classification.category.value,
            "flags": ",".join(sorted(c.value for c in classification.flags)),
            "faces": analysis.persons.face_count,
            "has_person": str(analysis.persons.has_person),
            "iris_present": str(analysis.eyes.iris_present),
            "seams_v": "|".join(str(s) for s in analysis.grid.seams_v),
            "seams_h": "|".join(str(s) for s in analysis.grid.seams_h),
            "layout": analysis.grid.layout.value if analysis.grid.layout is not None else "",
            "hands": analysis.structure.hands,
            "fingers_abnormal": analysis.structure.fingers_abnormal,
            "faces_abnormal": analysis.structure.faces_geometry_abnormal,
            "tifa_score": tifa_score,
        }


def _flags_text(flags: frozenset[Category]) -> str:
    return ",".join(sorted(c.value for c in flags))


def write_progress(path: Path, state: RunState, run_id: str) -> None:
    """Atomically persist run progress for external monitoring."""
    payload = {
        "updated": datetime.now().astimezone().isoformat(timespec="seconds"),
        "run_id": run_id,
        "processed": state.processed,
        "kept": state.kept,
        "unreadable": state.unreadable,
        "moved": {c.value: n for c, n in state.moved.items()},
        "last_file": state.last_file,
    }
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def run_pipeline(  # noqa: PLR0913, PLR0917 - all parameters are distinct run controls
    run_cfg: RunConfig,
    vision_cfg: VisionConfig,
    engine: VisionEngine,
    dry_run: bool,
    max_empty_passes: int = 2,
    recursive: bool = False,
) -> Summary:
    """Scan root in batches until no image files remain (long-running loop)."""
    if dry_run:
        max_empty_passes = 1  # nothing moves in dry-run; one full pass is enough
    run_id = datetime.now().astimezone().strftime("%Y%m%d-%H%M%S")
    state = RunState()
    empty_passes = 0
    start = time.monotonic()
    if not dry_run:
        synced = sync_orphan_jsons(run_cfg.root)
        if synced:
            logger.info("synced %d orphan JSON pairs left by earlier runs", synced)
    with ReportWriter(run_cfg.report_path) as report:
        ctx = ProcessorContext(engine=engine, report=report, state=state, dry_run=dry_run)
        processor = BatchProcessor(run_cfg, vision_cfg, ctx)
        while empty_passes < max_empty_passes:
            batch_total = 0
            moved_total = 0
            try:
                for batch in iter_batches(run_cfg.root, run_cfg.batch_size, recursive):
                    batch_total += len(batch)
                    moved_total += processor.process_batch(batch)
                    write_progress(run_cfg.progress_path, state, run_id)
                    logger.info("batch: +%d files, %d total processed", len(batch), state.processed)
            except OSError as exc:
                logger.warning(
                    "scan/process failed: %s; retrying in %.0fs", exc, run_cfg.retry_delay_s
                )
                time.sleep(run_cfg.retry_delay_s)
                continue
            # done when nothing moved: remaining files are KEEP or nothing left
            if moved_total == 0:
                empty_passes += 1
                if empty_passes < max_empty_passes:
                    logger.info(
                        "no files moved this pass; re-checking in %.0fs", run_cfg.quiet_pass_s
                    )
                    time.sleep(run_cfg.quiet_pass_s)
            else:
                empty_passes = 0
    elapsed = time.monotonic() - start
    write_progress(run_cfg.progress_path, state, run_id)
    return Summary(
        processed=state.processed,
        kept=state.kept,
        unreadable=state.unreadable,
        moved=state.moved,
        elapsed_s=elapsed,
    )
