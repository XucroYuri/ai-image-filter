"""Debug grid seam detection internals on the synthetic 2x2 grid."""

import sys

import cv2
import numpy as np

sys.path.insert(0, "src")

from ai_image_filter.config import VisionConfig
from ai_image_filter.vision.grid import _find_seams

sys.path.insert(0, "tests")
from test_grid import _grid_2x2

cfg = VisionConfig()
img = _grid_2x2()
h, w = img.shape[:2]
scale = min(1.0, cfg.grid_max_dim / max(h, w))
if scale < 1.0:
    img = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    h, w = img.shape[:2]
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
col_prof = np.abs(gx).sum(axis=0) / h
print("img", w, "x", h)
print("col_prof max:", col_prof.max(), "at", int(col_prof.argmax()))
print("col_prof[85:100]:", col_prof[85:100])
print("col_prof[178:190]:", col_prof[178:190])

k = max(5, w // 40)
if k % 2 == 0:
    k += 1
bg = cv2.blur(col_prof.reshape(1, -1), (k, 1)).flatten()
ratio = col_prof / np.maximum(bg, 1e-6)
print("bg[90]:", bg[90], "ratio[90]:", ratio[90])
print("ratio max:", ratio.max(), "at", int(ratio.argmax()))
print("ratio[85:100]:", ratio[85:100])
seams = _find_seams(col_prof, w, cfg)
print("seams_v:", seams)
