"""Shared Chat Completions settings and JSON utilities for the assay agent."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sklearn.metrics import matthews_corrcoef

CLASSES = ("active", "inactive")
ROUTE = {
    "base_url": "http://127.0.0.1:3425/v1",
    "api_key": None,
    "model_name": "group/deepseek-free",
    "max_tokens": 16384,
}


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(
            value,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
            default=lambda item: item.item() if isinstance(item, np.generic) else str(item),
        ),
        encoding="utf-8",
    )
    temporary.replace(path)


def metrics(truth: list[str], prediction: list[str]) -> dict:
    truth_array = np.asarray(truth)
    prediction_array = np.asarray(prediction)
    known = np.isin(prediction_array, CLASSES)
    true_positive = int(np.sum((truth_array == "active") & (prediction_array == "active")))
    true_negative = int(np.sum((truth_array == "inactive") & (prediction_array == "inactive")))
    false_positive = int(np.sum((truth_array == "inactive") & (prediction_array == "active")))
    false_negative = int(np.sum((truth_array == "active") & (prediction_array == "inactive")))
    abstain_active = int(np.sum((truth_array == "active") & ~known))
    abstain_inactive = int(np.sum((truth_array == "inactive") & ~known))
    return {
        "n": len(truth_array),
        "tp": true_positive,
        "tn": true_negative,
        "fp": false_positive,
        "fn": false_negative,
        "abstain_active": abstain_active,
        "abstain_inactive": abstain_inactive,
        "abstentions": abstain_active + abstain_inactive,
        "coverage": float(known.mean()),
        "mcc": float(matthews_corrcoef(truth_array, prediction_array)),
        "decisive_only_mcc": (
            float(matthews_corrcoef(truth_array[known], prediction_array[known]))
            if known.any() and len(set(truth_array[known])) > 1
            else None
        ),
    }
