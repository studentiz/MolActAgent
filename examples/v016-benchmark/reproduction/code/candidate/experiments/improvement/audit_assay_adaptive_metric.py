"""Offline audit of fold-local task-adaptive molecular retrieval distances.

The learned distance is diagnostic retrieval infrastructure only. It never
emits a MolActAgent prediction; a later API experiment must still give the
final molecule-level label to the LLM.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import warnings
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs
from sklearn.decomposition import PCA
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import accuracy_score, matthews_corrcoef
from sklearn.neighbors import NeighborhoodComponentsAnalysis
from sklearn.model_selection import GroupKFold

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(HERE), str(ROOT)]

from reference_llm import ReferenceLLMClassifier  # noqa: E402
from run_pairwise_llm import outer_train_indices  # noqa: E402


PCA_COMPONENT_CAP = 8
NCA_COMPONENTS = 2
NCA_MAX_ITER = 60
NCA_TOL = 1e-4
NCA_SEED = 20261208
PANEL_PER_CLASS = 3


def _fingerprint_matrix(records) -> np.ndarray:
    width = records[0].retrieval_morgan.GetNumBits()
    matrix = np.zeros((len(records), width), dtype=np.float64)
    for row, record in enumerate(records):
        DataStructs.ConvertToNumpyArray(record.retrieval_morgan, matrix[row])
    return matrix


def _task_local_metric(
    matrix: np.ndarray,
    labels: np.ndarray,
    train_idx: list[int],
) -> tuple[PCA, NeighborhoodComponentsAnalysis, np.ndarray, np.ndarray]:
    """Fit PCA and NCA on an outer-training fold only."""
    train_x = matrix[train_idx]
    train_y = labels[train_idx]
    if len(train_idx) < 6 or len(np.unique(train_y)) != 2:
        raise ValueError("insufficient training molecules or activity classes")
    counts = Counter(train_y.tolist())
    if min(counts.values()) < 2:
        raise ValueError("fewer than two training molecules in one activity class")

    pca_dim = min(PCA_COMPONENT_CAP, len(train_idx) - 1, train_x.shape[1])
    pca = PCA(n_components=pca_dim, svd_solver="full")
    train_low = pca.fit_transform(train_x)
    nca_dim = min(NCA_COMPONENTS, pca_dim, len(train_idx) - 1)
    nca = NeighborhoodComponentsAnalysis(
        n_components=nca_dim,
        init="pca",
        max_iter=NCA_MAX_ITER,
        tol=NCA_TOL,
        random_state=NCA_SEED,
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        nca.fit(train_low, train_y)
    converged = not any(issubclass(w.category, ConvergenceWarning) for w in caught)
    train_z = nca.transform(train_low)
    return pca, nca, train_z, np.asarray([converged], dtype=bool)


def _nearest_morgan(query: int, train_idx: list[int], matrix: np.ndarray) -> tuple[int, float]:
    query_bits = matrix[query].astype(bool)
    best_idx = -1
    best_similarity = -1.0
    for idx in train_idx:
        other = matrix[idx].astype(bool)
        union = np.logical_or(query_bits, other).sum()
        similarity = float(np.logical_and(query_bits, other).sum() / union) if union else 1.0
        if similarity > best_similarity or (
            similarity == best_similarity and (best_idx < 0 or idx < best_idx)
        ):
            best_idx, best_similarity = idx, similarity
    return best_idx, best_similarity


def _ranked_panel(
    train_idx: list[int],
    labels: np.ndarray,
    distances: np.ndarray,
    limit: int = PANEL_PER_CLASS,
) -> dict[str, list[int]]:
    selected = {}
    for label in ("active", "inactive"):
        candidates = [idx for idx in train_idx if labels[idx] == label]
        selected[label] = sorted(candidates, key=lambda idx: (float(distances[idx]), idx))[:limit]
    return selected


def _nca_query_distances(
    matrix: np.ndarray,
    labels: np.ndarray,
    train_idx: list[int],
    query_idx: list[int],
) -> tuple[dict[int, np.ndarray], bool]:
    pca, nca, train_z, converged_flag = _task_local_metric(
        matrix,
        labels,
        train_idx,
    )
    query_low = pca.transform(matrix[query_idx])
    query_z = nca.transform(query_low)
    result = {}
    for row, query in enumerate(query_idx):
        distances = np.full(len(labels), np.inf, dtype=np.float64)
        distances[train_idx] = [
            float(np.linalg.norm(query_z[row] - train_z[local]))
            for local in range(len(train_idx))
        ]
        result[query] = distances
    return result, bool(converged_flag[0])


def _inner_metric_scores(
    matrix: np.ndarray,
    labels: np.ndarray,
    groups: list[str],
    outer_train_idx: list[int],
) -> tuple[float | None, float | None, int]:
    """Compare Morgan and NCA on grouped inner-held-out outer-training rows."""
    train_groups = [groups[idx] for idx in outer_train_idx]
    n_groups = len(set(train_groups))
    if n_groups < 2:
        return None, None, 0
    splitter = GroupKFold(n_splits=min(3, n_groups))
    inner_truth: list[str] = []
    morgan_predictions: list[str] = []
    nca_predictions: list[str] = []
    split_count = 0
    train_x = matrix[outer_train_idx]
    train_y = labels[outer_train_idx]
    for inner_train_local, inner_valid_local in splitter.split(
        train_x,
        train_y,
        groups=train_groups,
    ):
        inner_train = [outer_train_idx[idx] for idx in inner_train_local]
        inner_valid = [outer_train_idx[idx] for idx in inner_valid_local]
        if not inner_train or not inner_valid:
            continue
        split_count += 1
        inner_truth.extend(str(labels[idx]) for idx in inner_valid)
        for query in inner_valid:
            nearest, _ = _nearest_morgan(query, inner_train, matrix)
            morgan_predictions.append(str(labels[nearest]))
        try:
            nca_distances, _ = _nca_query_distances(
                matrix,
                labels,
                inner_train,
                inner_valid,
            )
            for query in inner_valid:
                nearest = min(
                    inner_train,
                    key=lambda idx: (float(nca_distances[query][idx]), idx),
                )
                nca_predictions.append(str(labels[nearest]))
        except Exception:
            nca_predictions.extend(["Inconclusive"] * len(inner_valid))
    if not inner_truth or not split_count:
        return None, None, split_count
    return (
        float(matthews_corrcoef(inner_truth, morgan_predictions)),
        float(matthews_corrcoef(inner_truth, nca_predictions)),
        split_count,
    )


def _metrics(truth: list[str], predictions: list[str]) -> dict:
    active_n = sum(value == "active" for value in truth)
    inactive_n = sum(value == "inactive" for value in truth)
    sensitivity = (
        sum(t == "active" and p == "active" for t, p in zip(truth, predictions)) / active_n
        if active_n
        else 0.0
    )
    specificity = (
        sum(t == "inactive" and p == "inactive" for t, p in zip(truth, predictions)) / inactive_n
        if inactive_n
        else 0.0
    )
    return {
        "n": len(truth),
        "mcc": float(matthews_corrcoef(truth, predictions)),
        "accuracy": float(accuracy_score(truth, predictions)),
        "balanced_accuracy": (sensitivity + specificity) / 2.0,
        "sensitivity": sensitivity,
        "specificity": specificity,
        "abstentions": sum(value == "Inconclusive" for value in predictions),
        "coverage": sum(value != "Inconclusive" for value in predictions) / len(predictions),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest",
        type=Path,
        default=HERE / "development_catalogue_manifest_20261015.json",
    )
    parser.add_argument(
        "--datasets",
        nargs="*",
        default=None,
        help="optional diagnostic subset; default evaluates every manifest task",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "results/improvement/20261208/assay_adaptive_metric_offline",
    )
    args = parser.parse_args()

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    wanted = set(args.datasets or [item["dataset"] for item in manifest])
    missing = wanted - {item["dataset"] for item in manifest}
    if missing:
        raise ValueError(f"Selected datasets absent from manifest: {sorted(missing)}")

    fold_rows = []
    task_rows = []
    source_hashes = {}
    for item in manifest:
        dataset = item["dataset"]
        if dataset not in wanted:
            continue
        input_path = ROOT / item["path"]
        source_hashes[str(input_path.relative_to(ROOT))] = hashlib.sha256(
            input_path.read_bytes()
        ).hexdigest()
        frame = pd.read_csv(input_path)
        if item.get("n") is not None and len(frame) != int(item["n"]):
            raise ValueError(f"Input row count changed for {dataset}.")
        records = ReferenceLLMClassifier.records_from_frame(frame)
        groups = [Chem.MolToSmiles(record.mol, isomericSmiles=True) for record in records]
        members: dict[str, list[int]] = {}
        for idx, group in enumerate(groups):
            members.setdefault(group, []).append(idx)
        matrix = _fingerprint_matrix(records)
        labels = np.asarray([record.label for record in records], dtype=object)
        group_predictions = {"morgan": {}, "nca": {}, "inner_selected": {}}
        successful_folds = 0
        converged_folds = 0
        fit_failures = Counter()
        changed_panels = 0
        selected_metric_counts = Counter()

        for fold, group in enumerate(groups):
            if group in group_predictions["morgan"]:
                continue
            train_idx = outer_train_indices(groups, fold)
            if any(groups[idx] == group for idx in train_idx):
                raise AssertionError(f"Held-out molecule group leaked: {dataset}:{fold}")
            train_labels = [str(labels[idx]) for idx in train_idx]
            train_counts = Counter(train_labels)
            inner_morgan_mcc, inner_nca_mcc, inner_split_count = _inner_metric_scores(
                matrix,
                labels,
                groups,
                train_idx,
            )
            selected_metric = (
                "nca"
                if inner_morgan_mcc is not None
                and inner_nca_mcc is not None
                and inner_nca_mcc > inner_morgan_mcc
                else "morgan"
            )
            if set(train_counts) != {"active", "inactive"}:
                fit_failures["training_fold_missing_activity_class"] += 1
                group_predictions["nca"][group] = "Inconclusive"
                morgan_idx, morgan_sim = _nearest_morgan(fold, train_idx, matrix)
                group_predictions["morgan"][group] = str(labels[morgan_idx])
                group_predictions["inner_selected"][group] = str(labels[morgan_idx])
                selected_metric = "morgan_fallback_missing_class"
                selected_metric_counts[selected_metric] += 1
                fold_rows.append({
                    "dataset": dataset,
                    "fold": fold,
                    "molecule_group": group,
                    "true_labels_in_group": json.dumps(sorted({str(labels[i]) for i in members[group]})),
                    "training_rows": len(train_idx),
                    "training_active": train_counts.get("active", 0),
                    "training_inactive": train_counts.get("inactive", 0),
                    "nca_status": "missing_training_class",
                    "morgan_nn_index": morgan_idx,
                    "morgan_nn_label": str(labels[morgan_idx]),
                    "morgan_nn_similarity": morgan_sim,
                    "nca_nn_index": None,
                    "nca_nn_label": "Inconclusive",
                    "nca_nn_distance": None,
                    "morgan_panel": None,
                    "nca_panel": None,
                    "inner_morgan_mcc": inner_morgan_mcc,
                    "inner_nca_mcc": inner_nca_mcc,
                    "inner_split_count": inner_split_count,
                    "selected_metric": selected_metric,
                    "query_label_used_for_fit": False,
                })
                continue

            morgan_idx, morgan_sim = _nearest_morgan(fold, train_idx, matrix)
            group_predictions["morgan"][group] = str(labels[morgan_idx])
            nca_status = "ok"
            nca_idx = None
            nca_distance = None
            nca_panel = None
            try:
                pca, nca, train_z, converged_flag = _task_local_metric(
                    matrix,
                    labels,
                    train_idx,
                )
                query_low = pca.transform(matrix[[fold]])
                query_z = nca.transform(query_low)[0]
                distances = np.full(len(records), np.inf, dtype=np.float64)
                for local, idx in enumerate(train_idx):
                    distances[idx] = float(np.linalg.norm(query_z - train_z[local]))
                nca_idx = min(train_idx, key=lambda idx: (distances[idx], idx))
                nca_distance = float(distances[nca_idx])
                nca_panel = _ranked_panel(train_idx, labels, distances)
                group_predictions["nca"][group] = str(labels[nca_idx])
                successful_folds += 1
                if bool(converged_flag[0]):
                    converged_folds += 1
                else:
                    fit_failures["nca_convergence_warning"] += 1
            except Exception as exc:
                nca_status = f"fit_failed:{type(exc).__name__}"
                fit_failures[nca_status] += 1
                group_predictions["nca"][group] = "Inconclusive"

            if selected_metric == "nca" and nca_idx is not None:
                group_predictions["inner_selected"][group] = str(labels[nca_idx])
            else:
                group_predictions["inner_selected"][group] = str(labels[morgan_idx])
                if selected_metric == "nca":
                    selected_metric = "morgan_fallback_fit_failure"
            selected_metric_counts[selected_metric] += 1

            if nca_panel is not None:
                morgan_distances = np.full(len(records), np.inf, dtype=np.float64)
                morgan_distances[train_idx] = [
                    1.0 - _nearest_morgan(fold, [idx], matrix)[1]
                    for idx in train_idx
                ]
                morgan_panel = _ranked_panel(train_idx, labels, morgan_distances)
                changed_panels += int(morgan_panel != nca_panel)
            else:
                morgan_panel = None

            fold_rows.append({
                "dataset": dataset,
                "fold": fold,
                "molecule_group": group,
                "true_labels_in_group": json.dumps(sorted({str(labels[i]) for i in members[group]})),
                "training_rows": len(train_idx),
                "training_active": train_counts.get("active", 0),
                "training_inactive": train_counts.get("inactive", 0),
                "nca_status": nca_status,
                "morgan_nn_index": morgan_idx,
                "morgan_nn_label": str(labels[morgan_idx]),
                "morgan_nn_similarity": morgan_sim,
                "nca_nn_index": nca_idx,
                "nca_nn_label": str(labels[nca_idx]) if nca_idx is not None else "Inconclusive",
                "nca_nn_distance": nca_distance,
                "morgan_panel": json.dumps(morgan_panel, sort_keys=True),
                "nca_panel": json.dumps(nca_panel, sort_keys=True) if nca_panel else None,
                "inner_morgan_mcc": inner_morgan_mcc,
                "inner_nca_mcc": inner_nca_mcc,
                "inner_split_count": inner_split_count,
                "selected_metric": selected_metric,
                "inner_selected_nn_label": group_predictions["inner_selected"][group],
                "query_label_used_for_fit": False,
            })

        truth = [str(record.label) for record in records]
        predictions = {
            method: [group_predictions[method][group] for group in groups]
            for method in ("morgan", "nca", "inner_selected")
        }
        morgan_metrics = _metrics(truth, predictions["morgan"])
        nca_metrics = _metrics(truth, predictions["nca"])
        selected_metrics = _metrics(truth, predictions["inner_selected"])
        task_rows.append({
            "dataset": dataset,
            "n_rows": len(records),
            "n_molecule_groups": len(members),
            "morgan_1nn": morgan_metrics,
            "fold_local_pca_nca_1nn": nca_metrics,
            "inner_selected_metric_1nn": selected_metrics,
            "mcc_delta": nca_metrics["mcc"] - morgan_metrics["mcc"],
            "inner_selected_mcc_delta": selected_metrics["mcc"] - morgan_metrics["mcc"],
            "accuracy_delta": nca_metrics["accuracy"] - morgan_metrics["accuracy"],
            "successful_nca_folds": successful_folds,
            "converged_nca_folds": converged_folds,
            "folds_with_changed_top3_per_class_panel": changed_panels,
            "selected_metric_counts": dict(selected_metric_counts),
            "fit_failures": dict(fit_failures),
        })

    deltas = [row["mcc_delta"] for row in task_rows]
    selected_deltas = [row["inner_selected_mcc_delta"] for row in task_rows]
    summary = {
        "method": "nested_group_cv_select_between_Morgan_and_outer_training_fold_PCA8_NCA2",
        "role": "offline retrieval diagnostic only; never the final MolActAgent classifier",
        "training_scope": "each outer leave-one-isomeric-molecule-group-out training fold of the same assay only",
        "query_labels_used_for_fit_or_retrieval": False,
        "pca_component_cap": PCA_COMPONENT_CAP,
        "nca_components": NCA_COMPONENTS,
        "nca_max_iter": NCA_MAX_ITER,
        "nca_tol": NCA_TOL,
        "nca_random_state": NCA_SEED,
        "panel_per_class": PANEL_PER_CLASS,
        "n_tasks": len(task_rows),
        "n_outer_folds": len(fold_rows),
        "mean_task_mcc_delta_vs_morgan_1nn": float(np.mean(deltas)) if deltas else None,
        "median_task_mcc_delta_vs_morgan_1nn": float(np.median(deltas)) if deltas else None,
        "tasks_won_tied_lost_vs_morgan_1nn": {
            "wins": sum(delta > 1e-12 for delta in deltas),
            "ties": sum(abs(delta) <= 1e-12 for delta in deltas),
            "losses": sum(delta < -1e-12 for delta in deltas),
        },
        "inner_selected_metric_mean_task_mcc_delta_vs_morgan_1nn": float(np.mean(selected_deltas)) if selected_deltas else None,
        "inner_selected_metric_median_task_mcc_delta_vs_morgan_1nn": float(np.median(selected_deltas)) if selected_deltas else None,
        "inner_selected_metric_tasks_won_tied_lost_vs_morgan_1nn": {
            "wins": sum(delta > 1e-12 for delta in selected_deltas),
            "ties": sum(abs(delta) <= 1e-12 for delta in selected_deltas),
            "losses": sum(delta < -1e-12 for delta in selected_deltas),
        },
        "input_sha256": source_hashes,
        "tasks": task_rows,
    }
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    pd.DataFrame(fold_rows).to_csv(args.output / "folds.csv", index=False)
    pd.DataFrame([
        {
            "dataset": row["dataset"],
            "n_rows": row["n_rows"],
            "n_molecule_groups": row["n_molecule_groups"],
            "morgan_mcc": row["morgan_1nn"]["mcc"],
            "nca_mcc": row["fold_local_pca_nca_1nn"]["mcc"],
            "mcc_delta": row["mcc_delta"],
            "inner_selected_mcc": row["inner_selected_metric_1nn"]["mcc"],
            "inner_selected_mcc_delta": row["inner_selected_mcc_delta"],
            "morgan_accuracy": row["morgan_1nn"]["accuracy"],
            "nca_accuracy": row["fold_local_pca_nca_1nn"]["accuracy"],
            "inner_selected_accuracy": row["inner_selected_metric_1nn"]["accuracy"],
            "nca_coverage": row["fold_local_pca_nca_1nn"]["coverage"],
            "inner_selected_coverage": row["inner_selected_metric_1nn"]["coverage"],
            "successful_nca_folds": row["successful_nca_folds"],
            "converged_nca_folds": row["converged_nca_folds"],
            "changed_panels": row["folds_with_changed_top3_per_class_panel"],
            "selected_metric_counts": json.dumps(row["selected_metric_counts"], sort_keys=True),
            "fit_failures": json.dumps(row["fit_failures"], sort_keys=True),
        }
        for row in task_rows
    ]).to_csv(args.output / "metrics.csv", index=False)
    print(json.dumps({key: value for key, value in summary.items() if key != "tasks"}, indent=2))


if __name__ == "__main__":
    main()
