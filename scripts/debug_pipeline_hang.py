"""Reproduce the pipeline hang with verbose logging."""

import logging
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, "src")
sys.path.insert(0, "tests")

logging.basicConfig(
    level=logging.DEBUG, format="%(asctime)s %(name)s %(levelname)s %(message)s", stream=sys.stdout
)

from ai_image_filter.config import RunConfig, VisionConfig
from ai_image_filter.pipeline import run_pipeline

# reuse the test helpers
from test_pipeline import BY_COLOR, ScriptedEngine, _seed_root


def main() -> None:
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        _seed_root(root)
        cfg = RunConfig(root=root, batch_size=2, quiet_pass_s=1.0)
        t0 = time.time()
        print("starting run_pipeline", flush=True)
        summary = run_pipeline(root, cfg, VisionConfig(), ScriptedEngine(BY_COLOR), dry_run=False)
        print("done", time.time() - t0, summary, flush=True)


if __name__ == "__main__":
    main()
