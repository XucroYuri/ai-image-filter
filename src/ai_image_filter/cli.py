"""Typer CLI entry point."""

from __future__ import annotations

import io
import json
import logging
import os
import shutil
import sys
from pathlib import Path  # noqa: TC003 - typer evaluates command annotations at runtime
from typing import TYPE_CHECKING, Annotated, TypedDict

import cv2
import typer
from PIL import Image
from rich.console import Console
from rich.table import Table

from ai_image_filter.categories import Category
from ai_image_filter.config import RunConfig, VisionConfig
from ai_image_filter.pipeline import (
    IMAGE_EXTS,
    analysis_scale,
    json_pairs_for,
    read_image,
    run_pipeline,
)
from ai_image_filter.vision import DefaultEngine
from ai_image_filter.vision.identity import (
    character_folder_name,
    default_tagger,
    top_character_tag,
)

if TYPE_CHECKING:
    from ai_image_filter.pipeline import Summary


class ProgressFile(TypedDict, total=False):
    """Shape of the machine-readable _filter_progress.json."""

    updated: str
    run_id: str
    processed: int
    kept: int
    unreadable: int
    moved: dict[str, int]
    last_file: str


app = typer.Typer(help="批量筛选AI生成图片: 无人物 / 多人 / 眼睛异常 / 多图网格,移入对应子目录。")
console = Console()
logger = logging.getLogger("ai_image_filter")

DEFAULT_MAX_DIM = 800
DEFAULT_BATCH = 50
DEFAULT_QUIET = 30.0


@app.command()
def run(  # noqa: PLR0913, PLR0917 - CLI surface: one parameter per typer option
    root: Annotated[Path, typer.Argument(help="要筛选的图片目录(支持UNC路径)")],
    batch_size: Annotated[int, typer.Option(help="每批文件数,分批处理减轻IO压力")] = DEFAULT_BATCH,
    dry_run: Annotated[bool, typer.Option(help="只分类写报告,不移动文件")] = False,
    once: Annotated[bool, typer.Option(help="扫描一轮后退出(默认持续工作直到清空)")] = False,
    quiet_seconds: Annotated[float, typer.Option(help="空轮后复查间隔秒数")] = DEFAULT_QUIET,
    max_dim: Annotated[int, typer.Option(help="分析图像的最大边长")] = DEFAULT_MAX_DIM,
    archive: Annotated[
        bool,
        typer.Option(
            "--archive/--no-archive", help="保留图片按创建时间归档到 年/月/日 目录(默认开启)"
        ),
    ] = True,
    watch: Annotated[
        bool,
        typer.Option(
            "--watch/--no-watch",
            help="持续监控模式:空闲时保持运行,新文件到达自动处理(默认开启)",
        ),
    ] = True,
    recursive: Annotated[
        bool,
        typer.Option(
            "--recursive/--no-recursive",
            help="递归扫描子目录(回扫已归档的历史图,默认关闭)",
        ),
    ] = False,
    category_root: Annotated[
        Path | None,
        typer.Option(
            "--category-root",
            help="分类子文件夹所在目录(默认=扫描目录;回扫归档池时指向其父目录)",
        ),
    ] = None,
    cuda_dll_dir: Annotated[
        Path | None,
        typer.Option(
            "--cuda-dll-dir",
            help="CUDA/cuDNN DLL 目录(如 ComfyUI 的 torch\\lib),加入 PATH 启用 GPU 推理",
        ),
    ] = None,
) -> None:
    """筛选 root 目录:缺陷图入分类目录,保留图按创建日期归档."""
    if cuda_dll_dir is not None:
        os.environ["PATH"] = f"{cuda_dll_dir};{os.environ.get('PATH', '')}"
    if not root.is_dir():
        console.print(f"[red]目录不存在: {root}[/red]")
        raise typer.Exit(2)
    if category_root is not None and not category_root.is_dir():
        console.print(f"[red]分类目录不存在: {category_root}[/red]")
        raise typer.Exit(2)
    run_cfg = RunConfig(
        root=root,
        category_root=category_root,
        batch_size=batch_size,
        quiet_pass_s=quiet_seconds,
        archive_by_date=archive,
    )
    _setup_logging(run_cfg.log_path)
    vision_cfg = VisionConfig(max_dim=max_dim)
    engine = DefaultEngine(vision_cfg)
    logger.info(
        "run start: root=%s category_root=%s dry_run=%s once=%s archive=%s watch=%s recursive=%s",
        root,
        run_cfg.output_root,
        dry_run,
        once,
        archive,
        watch,
        recursive,
    )
    max_empty_passes = 1_000_000 if watch else (1 if (once or dry_run) else 2)
    summary = run_pipeline(run_cfg, vision_cfg, engine, dry_run, max_empty_passes, recursive)
    _print_summary(summary)


@app.command()
def subdivide(  # noqa: C901 - CLI entry: setup + per-file loop + summary
    directory: Annotated[Path, typer.Argument(help="按角色细分的目录(如 07-非蒂法)")],
    dry_run: Annotated[bool, typer.Option(help="只统计不移动")] = False,
    cuda_dll_dir: Annotated[
        Path | None,
        typer.Option("--cuda-dll-dir", help="CUDA/cuDNN DLL 目录,加入 PATH 启用 GPU 推理"),
    ] = None,
) -> None:
    """按 WD14 角色标签把目录内图片移入各角色子文件夹. 成对 JSON 同步移动."""
    if cuda_dll_dir is not None:
        os.environ["PATH"] = f"{cuda_dll_dir};{os.environ.get('PATH', '')}"
    if not directory.is_dir():
        console.print(f"[red]目录不存在: {directory}[/red]")
        raise typer.Exit(2)
    cfg = VisionConfig()
    tagger = default_tagger(cfg)
    if tagger is None:
        console.print("[red]dghs-imgutils 不可用,无法执行角色细分[/red]")
        raise typer.Exit(1)
    counts: dict[str, int] = {}
    total = 0

    def classify_one(path: Path) -> int:
        """Classify one image into its character folder; returns 1 when processed."""
        img = read_image(path)
        if img is None:
            logger.warning("无法读取: %s", path.name)
            return 0
        pil = Image.fromarray(cv2.cvtColor(analysis_scale(img, cfg.max_dim), cv2.COLOR_BGR2RGB))
        scores = tagger(pil)
        folder = character_folder_name(top_character_tag(scores))
        counts[folder] = counts.get(folder, 0) + 1
        if dry_run:
            logger.info("%s -> %s (dry-run)", path.name, folder)
            return 1
        dest_dir = directory / folder
        dest_dir.mkdir(parents=True, exist_ok=True)
        shutil.move(str(path), str(dest_dir / path.name))
        for json_path in json_pairs_for(path):
            if json_path.is_file():
                shutil.move(str(json_path), str(dest_dir / json_path.name))
        logger.info("%s -> %s", path.name, folder)
        return 1

    for path in sorted(directory.iterdir()):
        if not path.is_file() or path.suffix.lower() not in IMAGE_EXTS:
            continue
        total += classify_one(path)
    console.print(f"细分完成: {total} 张,{len(counts)} 个角色分组")
    for folder, n in sorted(counts.items(), key=lambda kv: -kv[1]):
        console.print(f"  {folder}: {n}")


@app.command()
def stats(root: Annotated[Path, typer.Argument(help="筛选目标目录")]) -> None:
    """显示当前筛选进度(读取 _filter_progress.json)."""
    progress = root / "_filter_progress.json"
    if not progress.exists():
        console.print("[yellow]尚无进度文件,请先运行 run 命令。[/yellow]")
        raise typer.Exit(1)
    data: ProgressFile = json.loads(progress.read_text(encoding="utf-8"))
    moved = data.get("moved") or {}
    table = Table(title="筛选进度")
    table.add_column("项目")
    table.add_column("数值")
    for key in ("updated", "run_id", "processed", "kept", "unreadable", "last_file"):
        table.add_row(key, str(data.get(key, "")))
    for category in (
        Category.GRID,
        Category.NO_PERSON,
        Category.MULTI,
        Category.NOT_TIFA,
        Category.STRUCTURE,
        Category.BAD_EYES,
    ):
        table.add_row(f"moved:{category.value}", str(moved.get(category.value, 0)))
    console.print(table)


def main() -> None:
    """CLI entry point."""
    if sys.stdout is not None:
        stream = sys.stdout
        if isinstance(stream, io.TextIOWrapper):
            stream.reconfigure(encoding="utf-8", errors="replace")
    app()


def _setup_logging(log_path: Path) -> None:
    handler = logging.FileHandler(log_path, encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)


def _print_summary(summary: Summary) -> None:
    table = Table(title=f"筛选完成,耗时 {summary.elapsed_s:.1f}s")
    table.add_column("分类")
    table.add_column("数量")
    table.add_row("处理总数", str(summary.processed))
    table.add_row("保留(keep)", str(summary.kept))
    table.add_row("无法识别", str(summary.unreadable))
    for category in (
        Category.GRID,
        Category.NO_PERSON,
        Category.MULTI,
        Category.NOT_TIFA,
        Category.STRUCTURE,
        Category.BAD_EYES,
    ):
        table.add_row(f"移入:{category.value}", str(summary.moved.get(category, 0)))
    console.print(table)
