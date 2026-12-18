"""Settings for the Marketing Conversion Prioritizer.

Template only. This module does not load bank-full.csv, clean rows, or train a model.
"""

# TODO: Place the UCI file here locally. Do not commit it.
RAW_DATA_PATH = "data/raw/bank-full.csv"

# TODO: Point this at the cleaned table once Member 01 writes it locally.
PROCESSED_DATA_PATH = "data/processed/bank_full_precontact.csv"

# UCI Bank Marketing target. "yes" means the client subscribed a term deposit.
TARGET_COLUMN = "y"
POSITIVE_LABEL = "yes"

# duration is known only after the call and leaks the outcome for pre-contact ranking.
LEAKAGE_COLUMNS = ("duration",)

# In bank-full.csv, -1 means the client was not contacted in a previous campaign.
PDAYS_NOT_PREVIOUSLY_CONTACTED = -1

# These bank-full.csv fields use the category "unknown" for an unrecorded value.
UNKNOWN_CATEGORY_COLUMNS = ("job", "education", "contact", "poutcome")

# TODO: Keep this seed fixed when a later split is implemented.
RANDOM_STATE = 42

# TODO: Confirm the hold-out fraction before any split is coded.
TEST_SIZE = 0.2

# TODO: Choose a contact-priority cutoff after evaluation exists.
PRIORITY_THRESHOLD = 0.5

# Future fitted artifacts. The directory is empty in this template.
MODEL_DIR = "Member_02_Model_Development/models"
