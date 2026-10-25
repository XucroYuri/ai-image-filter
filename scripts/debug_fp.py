"""Diagnose false positives: bad_eyes (00043) and grid (00109)."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, "src")

from ai_image_filter.config import VisionConfig
from ai_image_filter.pipeline import analysis_scale, read_image
from ai_image_filter.vision.engine import DefaultEngine
from ai_image_filter.vision.grid import assess_grid
from ai_image_filter.vision.irises import _crop, _eye_has_iris, assess_irises

ROOT = Path(
    r"\\192.168.1.10\Assets\images\AI-Generate\ComfyUI\output\Krea2_turbo\最终幻想VII（Final Fantasy VII）\蒂法（Tifa Lockhart）"
)


def main() -> None:
    cfg = VisionConfig()
    engine = DefaultEngine(cfg)
    for name in ("Krea2_turbo_00043_.png", "Krea2_turbo_00109_.png"):
        path = ROOT / name
        img = read_image(path)
        assert img is not None
        bgr = analysis_scale(img, cfg.max_dim)
        print(f"=== {name} ({bgr.shape[1]}x{bgr.shape[0]}) ===", flush=True)
        if engine._imgutils is not None:
            faces = engine._imgutils.detect_faces(bgr)
            eyes = engine._imgutils.detect_eyes(bgr)
        else:
            faces = engine._skin.detect(bgr)
            eyes = ()
        print("faces:", [(f.x, f.y, f.w, f.h) for f in faces], flush=True)
        print("eyes:", [(e.x, e.y, e.w, e.h) for e in eyes], flush=True)
        for i, eye in enumerate(eyes):
            crop = _crop(bgr, eye)
            print(f"  eye {i}: crop {crop.shape} iris={_eye_has_iris(crop, cfg)}", flush=True)
        ea = assess_irises(bgr, faces, eyes, cfg)
        print(
            "eye analysis: assessed=",
            ea.faces_assessed,
            "with_iris=",
            ea.faces_with_iris,
            flush=True,
        )
        ga = assess_grid(bgr, cfg)
        print(
            "grid: seams_v=", ga.seams_v, "seams_h=", ga.seams_h, "layout=", ga.layout, flush=True
        )


if __name__ == "__main__":
    main()
