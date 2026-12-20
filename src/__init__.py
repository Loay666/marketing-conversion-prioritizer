"""Root implementation package for the Marketing Conversion Prioritizer.

Importing :mod:`src` guarantees that

* the repository root is importable (so ``import config`` works from any cwd), and
* ``Member_02_Model_Development`` is importable, which is required both to reuse
  ``m02_pipeline`` and to unpickle the saved model (its feature-engineering step
  is a reference to ``m02_pipeline.engineer_features``).

The Member folders are treated as read-only dependencies.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

# The Member folders are read-only. Importing their modules must not leave
# __pycache__ bytecode inside them, so stop Python writing .pyc files before any
# member module is imported. The environment variable is inherited by joblib/loky
# worker processes, which import ``m02_pipeline`` directly to unpickle the pipeline.
sys.dont_write_bytecode = True
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import config as cfg  # noqa: E402

for _path in (str(cfg.M2_DIR), str(cfg.M3_DIR)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

__all__ = ["cfg"]
