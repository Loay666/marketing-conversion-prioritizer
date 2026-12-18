"""Configuration placeholders for the Marketing Conversion Prioritizer.

This module records intended settings only. It does not load data, build
features, train models, or start the dashboard.
"""

# TODO: Replace with the local raw-data filename after the dataset is obtained.
RAW_DATA_PATH = "data/raw/PLACEHOLDER.csv"

# TODO: Replace with the processed-table filename during implementation.
PROCESSED_DATA_PATH = "data/processed/PLACEHOLDER.csv"

# TODO: Set the binary conversion label column name from the chosen dataset.
TARGET_COLUMN = "converted"

# TODO: List predictor columns once the schema is confirmed.
FEATURE_COLUMNS: list[str] = []

# TODO: Keep this seed fixed when reproducible splits are implemented.
RANDOM_STATE = 42

# TODO: Confirm the hold-out fraction before any split is coded.
TEST_SIZE = 0.2

# TODO: Point this at the directory that will store saved models later.
MODEL_DIR = "models"

# TODO: Define the score cutoff used to flag high-priority leads.
PRIORITY_THRESHOLD = 0.5
