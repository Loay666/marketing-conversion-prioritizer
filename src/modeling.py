"""Model training and inference placeholders.

Member 3 owns this module. Nothing is fit or predicted here.
"""


def train_baseline(features, target):
    """TODO: Fit the agreed baseline on training rows only.

    Args:
        features: Training predictors.
        target: Training conversion labels.

    Raises:
        NotImplementedError: Always, until the implementation phase.
    """
    raise NotImplementedError("Model training is not part of the project template.")


def predict_conversion_scores(model, features):
    """TODO: Return conversion scores for already transformed leads.

    Args:
        model: A fitted estimator from a later implementation.
        features: Predictors aligned with the training schema.

    Raises:
        NotImplementedError: Always, until the implementation phase.
    """
    raise NotImplementedError("Scoring is not part of the project template.")
