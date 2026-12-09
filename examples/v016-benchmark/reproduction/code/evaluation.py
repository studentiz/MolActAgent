"""Evaluate candidate predictions and archived fold-local ML baselines."""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from dataclasses import dataclass
from math import isclose
from pathlib import Path
from statistics import mean

from sklearn.metrics import average_precision_score, matthews_corrcoef, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
BASELINES = ROOT / "results/baselines"
EVIDENCE = ROOT / "evidence/ml"
MODERN_SOURCE = "results/improvement/20261208/v010_original8_loocv/ml_balanced_accuracy_auc/metrics.csv"
LEGACY_SOURCE = "results/improvement/20261119/baselines/predictions.csv"
NCA_SOURCE = "results/improvement/20261208/assay_adaptive_metric_nested_original8/folds.csv"


def json_data(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def csv_rows(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict]) -> None:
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
        "n_active": positive_count, "n_inactive": negative_count,
        "tp": true_positive, "fp": false_positive, "tn": true_negative, "fn": false_negative,
        "abstentions": abstentions, "coverage": (len(truth) - abstentions) / len(truth),
        "accuracy": (true_positive + true_negative) / len(truth),
        "balanced_accuracy": mean([sensitivity, specificity]),
        "mcc": float(matthews_corrcoef(truth, labels)),
        "precision_active": divide(true_positive, true_positive + false_positive),
        "npv_inactive": divide(true_negative, true_negative + false_negative),
        "sensitivity": sensitivity, "specificity": specificity,
        "f1_active": active_f1, "f1_inactive": inactive_f1,
        "macro_f1": mean([active_f1, inactive_f1]),
        "roc_auc": float(roc_auc_score(active_truth, scores)) if ranking_available else None,
        "average_precision": (
            float(average_precision_score(active_truth, scores)) if ranking_available else None
        ),
    }


def aligned(rows: list[dict], truth: list[str]) -> list[dict]:
    ordered = sorted(rows, key=lambda row: int(row["fold"]))
    if [int(row["fold"]) for row in ordered] != list(range(len(truth))):
        raise ValueError("Wrong, missing, or repeated LOOCV folds.")
    if [row["true"] for row in ordered] != truth:
        raise ValueError("Fold labels differ from the frozen input.")
    for row in ordered:
        if row.get("sample_id", f"C{int(row['fold']) + 1:02d}") != f"C{int(row['fold']) + 1:02d}":
            raise ValueError(f"Sample ID and row order disagree at fold {row['fold']}.")
    return ordered


@dataclass
class Model:
    method: str
    source: str
    collection: str
    rows: list[dict]
    metrics: dict

    @classmethod
    def build(cls, method, source, collection, rows, truth, label_field, score_field=None):
        ordered = aligned(rows, truth)
        labels = [row[label_field] for row in ordered]
        scores = (
            [float(row[score_field]) for row in ordered]
            if score_field and all(row.get(score_field) not in ("", None) for row in ordered)
            else None
        )
        return cls(method, source, collection, ordered, metrics(truth, labels, scores))


def group_rows(rows: list[dict], *fields: str) -> dict:
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[field] for field in fields)].append(row)
    return groups


def modern_models(dataset: str, truth: list[str], rows: list[dict]) -> list[Model]:
    groups = group_rows(
        [row for row in rows if row["dataset"] == dataset and row["condition"] == "matched"],
        "track", "family",
    )
    families = {"knn", "lr", "svm", "rf", "gb"}
    return [
        Model.build(f"{track}/{family}", MODERN_SOURCE, "BAcc-tuned", folds, truth, "prediction", "score_active")
        for (track, family), folds in groups.items()
        if family in families or track == "nested_selector"
    ]


def historical_models(dataset: str, truth: list[str], legacy: list[dict], nca: list[dict]) -> list[Model]:
    collection = "historical MCC-tuned or fold-local diagnostic"
    original_fixed = (
        "CHEMBL1136170_internal_fixed_ml" if dataset == "CHEMBL1136170"
        else f"original8_fixed_matched/{dataset}"
    )
    fixed_source = f"results/improvement/20261126/{original_fixed}/predictions.csv"
    fixed = csv_rows(EVIDENCE / "fixed" / f"{dataset}.csv")
    if {row["external_reference_count"] for row in fixed} != {"0"}:
        raise ValueError(f"External references found in archived ML folds for {dataset}.")
    models = [
        Model.build(f"{family}/{track}", fixed_source, collection, rows, truth, "prediction")
        for (track, family), rows in sorted(group_rows(fixed, "track", "family").items())
    ]
    for (track,), rows in sorted(group_rows(fixed, "track").items()):
        best = [
            max(group, key=lambda row: (float(row["inner_mcc"]), float(row["inner_accuracy"])))
            for group in group_rows(rows, "fold").values()
        ]
        models.append(Model.build(f"inner-selected/{track}", fixed_source, collection, best, truth, "prediction"))

    for family in ("tabpfn", "xgboost"):
        for profile in ("descriptors_maccs", "molecular_features", "reference_evidence"):
            if dataset == "CHEMBL1136170":
                source = f"results/improvement/20261126/CHEMBL1136170_internal_supplemental/{family}_{profile}.json"
            else:
                source = f"results/improvement/20261120/tabpfn_xgboost/checkpoints/{family}/original8/{profile}/{dataset}.json"
            saved = json_data(EVIDENCE / "supplemental" / dataset / f"{family}_{profile}.json")
            if saved["configuration"]["data"]["external"] is not None:
                raise ValueError(f"Supplemental model used external references for {dataset}.")
            models.append(Model.build(
                f"{family}/{profile}", source, collection, saved["predictions"], truth,
                "prediction", "active_probability",
            ))
    for (family,), rows in sorted(group_rows(legacy, "family").items()):
        models.append(Model.build(f"{family}/legacy_descriptors", LEGACY_SOURCE, collection, rows, truth, "pred"))
    for method, field in (
        ("morgan_1nn", "morgan_nn_label"),
        ("fold_local_pca_nca_1nn", "nca_nn_label"),
        ("inner_selected_metric_1nn", "inner_selected_nn_label"),
    ):
        if {row["query_label_used_for_fit"] for row in nca} != {"False"}:
            raise ValueError(f"Query labels present in the NCA fit for {dataset}.")
        rows = [
            {**row, "true": json.loads(row["true_labels_in_group"])[0], field: row[field] or "Inconclusive"}
            for row in nca
        ]
        models.append(Model.build(method, NCA_SOURCE, collection, rows, truth, field))
    return models


def load_models(truth_by_task: dict[str, list[str]]) -> dict[str, list[Model]]:
    modern = csv_rows(BASELINES / "bacc_tuned_ml/predictions.csv")
    legacy = group_rows(csv_rows(BASELINES / "legacy_baseline_predictions.csv"), "dataset")
    nca = group_rows(csv_rows(BASELINES / "assay_adaptive_metric_folds.csv"), "dataset")
    archived_metrics = {
        (row["dataset"], row["method"]): row
        for row in csv_rows(EVIDENCE / "historical_candidate_metrics.csv")
    }
    result = {}
    for dataset, truth in truth_by_task.items():
        historic = historical_models(dataset, truth, legacy[(dataset,)], nca[(dataset,)])
        for model in historic:
            reported = archived_metrics[dataset, model.method]
            for field in ("balanced_accuracy", "mcc", "accuracy"):
                if not isclose(model.metrics[field], float(reported[field]), rel_tol=0, abs_tol=1e-12):
                    raise ValueError(f"Historical baseline metric differs for {dataset}/{model.method}/{field}.")
        result[dataset] = modern_models(dataset, truth, modern) + historic
    return result


def headline(dataset: str, value: dict) -> dict:
    return {
        "dataset": dataset, "n": value["n"], "accuracy": value["accuracy"],
        "balanced_accuracy": value["balanced_accuracy"], "mcc": value["mcc"],
        "precision_active": value["precision_active"],
        "sensitivity_active": value["sensitivity"], "specificity_inactive": value["specificity"],
        "f1_active": value["f1_active"], "f1_inactive": value["f1_inactive"],
        "macro_f1": value["macro_f1"], "auc_oriented_llm_confidence": value["roc_auc"],
        "tp": value["tp"], "tn": value["tn"], "fp": value["fp"], "fn": value["fn"],
        "abstentions": value["abstentions"], "coverage": value["coverage"],
        "auc_function": "classification_metrics",
    }


def outcome(delta: float) -> str:
    return "tie" if abs(delta) < 1e-12 else ("win" if delta > 0 else "loss")


def compare_csv(expected: Path, actual: Path, *, keys: tuple[str, ...] = ()) -> None:
    frozen, generated = csv_rows(expected), csv_rows(actual)
    if keys:
        frozen = sorted(frozen, key=lambda row: tuple(row[key] for key in keys))
        generated = sorted(generated, key=lambda row: tuple(row[key] for key in keys))
    for row_number, (before, after) in enumerate(zip(frozen, generated, strict=True), start=2):
        if before.keys() != after.keys():
            raise ValueError(f"{expected.name}: columns differ.")
        for field in before:
            if before[field] == after[field]:
                continue
            try:
                equivalent = isclose(float(before[field]), float(after[field]), rel_tol=0, abs_tol=1e-12)
            except ValueError:
                equivalent = False
            if not equivalent:
                raise ValueError(
                    f"{expected.name}:{row_number}/{field}: {before[field]!r} != {after[field]!r}"
                )
