"""Benchmark imgutils detectors with allow_dynamic=True at 800px."""

import os
import time

import cv2
import numpy as np
from imgutils.detect import detect_eyes, detect_faces, detect_person
from PIL import Image

ROOT = r"\\192.168.1.10\Assets\images\AI-Generate\ComfyUI\output\Krea2_turbo\最终幻想VII（Final Fantasy VII）\蒂法（Tifa Lockhart）"


def main() -> None:
    names = [n for n in os.listdir(ROOT) if n.lower().endswith(".png")]
    times: dict[str, list[float]] = {"faces": [], "eyes": [], "person": []}
    for name in names[1:9]:
        buf = np.fromfile(os.path.join(ROOT, name), dtype=np.uint8)
        img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        h, w = img.shape[:2]
        scale = min(1.0, 800 / max(h, w))
        img = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
        pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        for key, fn, conf, version in (
            ("faces", detect_faces, 0.35, "v1.4"),
            ("eyes", detect_eyes, 0.3, "v1.0"),
            ("person", detect_person, 0.45, "v1.1"),
        ):
            t0 = time.time()
            res = fn(pil, level="n", version=version, conf_threshold=conf, allow_dynamic=True)
            times[key].append(time.time() - t0)
            print(f"{name[:30]}: {key}={len(res)} {time.time() - t0:.2f}s", flush=True)
    for key, vals in times.items():
        print(f"{key}: avg {sum(vals) / len(vals):.2f}s")


if __name__ == "__main__":
    main()
