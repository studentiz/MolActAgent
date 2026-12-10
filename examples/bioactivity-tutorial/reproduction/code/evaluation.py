"""Calculate full classification metrics for the assay reproduction."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from statistics import mean

from sklearn.metrics import average_precision_score, matthews_corrcoef, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]


def json_data(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def csv_rows(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"Cannot write an empty result table: {path.name}")
    with path.open("x", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def metrics(truth: list[str], labels: list[str], scores: list[float] | None = None) -> dict:
    pairs = list(zip(truth, labels, strict=True))
    positive_count = truth.count("active")
    negative_count = truth.count("inactive")
    true_positive = pairs.count(("active", "active"))
    false_positive = pairs.count(("inactive", "active"))
    true_negative = pairs.count(("inactive", "inactive"))
    false_negative = pairs.count(("active", "inactive"))
    abstentions = len(truth) - true_positive - false_positive - true_negative - false_negative

    def divide(numerator: int, denominator: int) -> float:
        return numerator / denominator if denominator else 0.0

    sensitivity = divide(true_positive, positive_count)
    specificity = divide(true_negative, negative_count)
    active_f1 = divide(2 * true_positive, positive_count + labels.count("active"))
    inactive_f1 = divide(2 * true_negative, negative_count + labels.count("inactive"))
    active_truth = [label == "active" for label in truth]
    ranking_available = scores is not None and positive_count and negative_count
    return {
        "n": len(truth),
        "n_active": positive_count,
        "n_inactive": negative_count,
        "tp": true_positive,
        "fp": false_positive,
        "tn": true_negative,
        "fn": false_negative,
        "abstentions": abstentions,
        "coverage": (len(truth) - abstentions) / len(truth),
        "accuracy": (true_positive + true_negative) / len(truth),
        "balanced_accuracy": mean([sensitivity, specificity]),
        "mcc": float(matthews_corrcoef(truth, labels)),
        "precision_active": divide(true_positive, true_positive + false_positive),
        "npv_inactive": divide(true_negative, true_negative + false_negative),
        "sensitivity": sensitivity,
        "specificity": specificity,
        "f1_active": active_f1,
        "f1_inactive": inactive_f1,
        "macro_f1": mean([active_f1, inactive_f1]),
        "roc_auc": float(roc_auc_score(active_truth, scores)) if ranking_available else None,
        "average_precision": float(average_precision_score(active_truth, scores)) if ranking_available else None,
    }


def aligned(rows: list[dict], truth: list[str]) -> list[dict]:
    ordered = sorted(rows, key=lambda row: int(row["fold"]))
    if [int(row["fold"]) for row in ordered] != list(range(len(truth))):
        raise ValueError("Wrong, missing, or repeated LOOCV folds.")
    if [row["true"] for row in ordered] != truth:
        raise ValueError("Fold labels differ from the bundled input.")
    for row in ordered:
        expected_id = f"C{int(row['fold']) + 1:02d}"
        if row.get("sample_id", expected_id) != expected_id:
            raise ValueError(f"Sample ID and row order disagree at fold {row['fold']}.")
    return ordered


def group_rows(rows: list[dict], field: str) -> dict[str, list[dict]]:
    groups: dict[str, list[dict]] = {}
    for row in rows:
        groups.setdefault(row[field], []).append(row)
    return groups


def headline(dataset: str, value: dict) -> dict:
    return {
        "dataset": dataset,
        "n": value["n"],
        "accuracy": value["accuracy"],
        "balanced_accuracy": value["balanced_accuracy"],
        "mcc": value["mcc"],
        "precision_active": value["precision_active"],
        "npv_inactive": value["npv_inactive"],
        "sensitivity_active": value["sensitivity"],
        "specificity_inactive": value["specificity"],
        "f1_active": value["f1_active"],
        "f1_inactive": value["f1_inactive"],
        "macro_f1": value["macro_f1"],
        "roc_auc": value["roc_auc"],
        "average_precision": value["average_precision"],
        "tp": value["tp"],
        "tn": value["tn"],
        "fp": value["fp"],
        "fn": value["fn"],
        "abstentions": value["abstentions"],
        "coverage": value["coverage"],
    }


def compare_summary(expected: dict, actual: dict, tolerance: float = 1e-12) -> None:
    """Compare summary values while allowing insignificant float rounding."""
    if expected.keys() != actual.keys():
        raise ValueError("summary.json fields differ.")
    for field, before in expected.items():
        after = actual[field]
        both_numbers = (
            isinstance(before, (int, float)) and not isinstance(before, bool)
            and isinstance(after, (int, float)) and not isinstance(after, bool)
        )
        if both_numbers:
            if abs(float(before) - float(after)) > tolerance:
                raise ValueError(f"summary.json/{field}: {before!r} != {after!r}")
        elif before != after:
            raise ValueError(f"summary.json/{field}: {before!r} != {after!r}")


def compare_csv(expected: Path, actual: Path) -> None:
    frozen, generated = csv_rows(expected), csv_rows(actual)
    if len(frozen) != len(generated):
        raise ValueError(f"{expected.name}: row count differs ({len(frozen)} != {len(generated)}).")
    for row_number, (before, after) in enumerate(zip(frozen, generated, strict=True), start=2):
        if before.keys() != after.keys():
            raise ValueError(f"{expected.name}: columns differ.")
        for field in before:
            if before[field] == after[field]:
                continue
            try:
                equivalent = abs(float(before[field]) - float(after[field])) <= 1e-12
            except (TypeError, ValueError):
                equivalent = False
            if not equivalent:
                raise ValueError(f"{expected.name}:{row_number}/{field}: {before[field]!r} != {after[field]!r}")
