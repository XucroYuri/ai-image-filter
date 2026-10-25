"""Scan 07-非蒂法 pool and report the top character-tag distribution (GPU)."""

import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, r"E:\Code\Github\ai-image-filter\src")

import cv2
from imgutils.tagging import get_wd14_tags
from PIL import Image

from ai_image_filter.pipeline import analysis_scale, read_image

BASE = Path(
    r"\\192.168.1.10\Assets\images\AI-Generate\ComfyUI\output\Krea2_turbo\最终幻想VII（Final Fantasy VII）\蒂法（Tifa Lockhart）"
)


def main() -> None:
    pool = BASE / "07-非蒂法"
    files = sorted(f for f in pool.iterdir() if f.is_file() and f.suffix.lower() == ".png")
    print(f"07-非蒂法 总数: {len(files)}", flush=True)
    dist: Counter[str] = Counter()
    nos = 0
    t0 = time.time()
    for i, f in enumerate(files):
        img = analysis_scale(read_image(f), 800)
        pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        tags = get_wd14_tags(pil, model_name="MOAT", fmt=("character",), character_threshold=0.05)
        chars = tags[0] if tags and tags[0] else {}
        if not chars:
            nos += 1
        else:
            top = max(chars.items(), key=lambda kv: kv[1])
            dist[top[0]] += 1
        if (i + 1) % 50 == 0:
            print(f"  {i + 1}/{len(files)} ({time.time() - t0:.0f}s)", flush=True)
    print("无角色标签:", nos, flush=True)
    print("角色分布:", flush=True)
    for tag, c in dist.most_common(20):
        print(f"  {tag}: {c}", flush=True)


if __name__ == "__main__":
    main()
