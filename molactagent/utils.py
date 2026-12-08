import logging
import warnings

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def validate_inputs(X_ref, y_ref, X_test, feature_names=None):
    """Validate feature arrays and reference labels for classification."""
    if X_ref.ndim != 2:
        raise ValueError(f"X_ref must be 2D, got shape {X_ref.shape}")
    if y_ref.ndim != 1:
        raise ValueError(f"y_ref must be 1D, got shape {y_ref.shape}")
    if X_ref.shape[0] != y_ref.shape[0]:
        raise ValueError(
            f"X_ref rows ({X_ref.shape[0]}) != y_ref length ({y_ref.shape[0]})"
        )

    if X_test.ndim != 2:
        raise ValueError(f"X_test must be 2D, got shape {X_test.shape}")
    if X_ref.shape[1] != X_test.shape[1]:
        raise ValueError(
            f"Feature dim mismatch: X_ref has {X_ref.shape[1]}, "
            f"X_test has {X_test.shape[1]}"
        )

    if feature_names is not None and len(feature_names) != X_ref.shape[1]:
        raise ValueError(
            f"feature_names length ({len(feature_names)}) != "
            f"n_features ({X_ref.shape[1]})"
        )

    n_features = X_ref.shape[1]
    if n_features > 1000:
        warnings.warn(
            f"Very high-dimensional input ({n_features} features). "
            "This may significantly reduce LLM reasoning stability. "
            "Consider feature selection or providing feature descriptions.",
            UserWarning,
        )
    elif n_features > 200:
        warnings.warn(
            f"High-dimensional input ({n_features} features). "
            "LLM reasoning may be less stable. "
            "Consider providing feature descriptions.",
            UserWarning,
        )

    if pd.isna(y_ref).any():
        raise ValueError(
            "y_ref contains missing values. Every reference row needs a class label."
        )
    unique_labels, counts = np.unique(y_ref.astype(str), return_counts=True)
    if len(unique_labels) < 2:
        raise ValueError(
            f"y_ref must contain at least 2 distinct classes; got "
            f"{unique_labels.tolist()!r}. MolActAgent needs at least two "
            "classes to perform contrastive comparisons."
        )

    n_classes = len(unique_labels)
    if n_classes > 10:
        warnings.warn(
            f"Reference set contains {n_classes} distinct classes. "
            "Multi-class MolActAgent works best with up to ~5 classes; "
            "larger label sets force the LLM to weigh many candidates "
            "per call and may reduce reasoning stability.",
            UserWarning,
        )

    per_class = ", ".join(
        f"{lbl}={int(c)}" for lbl, c in zip(unique_labels, counts)
    )
    logger.info(
        f"Input validated [classification]: {X_ref.shape[0]} ref samples, "
        f"{X_test.shape[0]} test samples, {n_features} features, "
        f"{n_classes} classes"
    )
    logger.info(f"Per-class counts: {per_class}")
