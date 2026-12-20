"""Shared pytest fixtures.

Run from the repository root::

    python -m pytest -q
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import cfg, data_loader  # noqa: E402
from src import predict as predict_api  # noqa: E402


@pytest.fixture(scope="session")
def root() -> Path:
    return ROOT


@pytest.fixture(scope="session")
def split():
    """The official train/test split shared by Members 02 and 03."""
    return data_loader.get_split()


@pytest.fixture(scope="session")
def schema() -> dict:
    return predict_api.load_schema()


@pytest.fixture(scope="session")
def sample_record(schema) -> dict:
    """A valid raw client record built from the schema."""
    return predict_api.client_template(schema)


@pytest.fixture(scope="session")
def model():
    return predict_api.load_model()


@pytest.fixture(scope="session")
def clean_frame() -> pd.DataFrame:
    return data_loader.load_clean_frame()
