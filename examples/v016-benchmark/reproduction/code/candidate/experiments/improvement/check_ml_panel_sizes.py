"""Measure sensitivity to consistent reference counts for fit and test molecules."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed, parallel_config
from threadpoolctl import threadpool_limits

from matched_evidence import ReferenceFeatures
from run_matched_ml import (
    FAMILIES, LABELS, MANIFEST, MEASUREMENTS, ROOT, RUN, SELECTION,
    binary_classification_metrics, describe_spec, fold_design, get_candidates,
    inputs, predict, read_json, sha256,
)

TRACK = "reference_evidence"
RESULT_GROUP = ["dataset", "family"]


class FixedPanelCounts(ReferenceFeatures):
    def __init__(self, features, active_limit, inactive_limit):
        self.__dict__.update(vars(features))
        self.active_limit = active_limit
        self.inactive_limit = inactive_limit

    def panel(self, ordered):
        active, inactive = super().panel(ordered)
        return active[:self.active_limit], inactive[:self.inactive_limit]


def with_fixed_counts(features, train, external):
    """Use fixed quotas after excluding the largest complete training group.

    A canonical molecule can have repeated or even conflicting labeled rows.
    Each query excludes its entire group, so subtracting only one row can
    otherwise make the remaining panel size encode the query's label.
    """
    pool = np.concatenate((train, external))
    counts = np.bincount(features.labels[pool], minlength=2)
    maximum_removed = np.zeros(2, dtype=int)
    for group in np.unique(features.groups[train]):
        removed = np.bincount(features.labels[pool[features.groups[pool] == group]], minlength=2)
        maximum_removed = np.maximum(maximum_removed, removed)
    inactive, active = np.minimum(features.panel_size, counts - maximum_removed)
    return FixedPanelCounts(features, int(active), int(inactive))


def assess_fold(fold, features, n_original, candidates, original_rows):
    original = np.arange(n_original)
    train = original[features.groups[:n_original] != features.groups[fold]]
    external = np.arange(n_original, len(features.records))
    fixed = with_fixed_counts(features, train, external)
    base_count = len(train)
    counts = np.bincount(features.labels[train], minlength=2)
    external_counts = np.bincount(features.labels[external], minlength=2)
    full_pool_counts = counts + external_counts
    original_test_quota = tuple(np.minimum(features.panel_size, full_pool_counts))
    original_fit_quotas = {
        label: tuple(np.minimum(features.panel_size, full_pool_counts - (np.arange(2) == label)))
        for label in np.flatnonzero(counts)
    }

    # Keep each model and its original training-fold settings fixed here.
    # This probes sensitivity to consistent reference counts, with no new search.
    design = fold_design(fixed, train, np.array([fold]), external)
    output = []
    with threadpool_limits(limits=1):
        for row in original_rows:
            key = (row["family"], row["input"], row["configuration"])
            label = LABELS[predict(candidates[key], design)[0]]
            output.append({
                "dataset": row["dataset"], "family": row["family"], "fold": fold,
                "sample_id": row["sample_id"], "true": row["true"],
                "old_prediction": row["prediction"], "fixed_count_prediction": label,
                "fit_molecules": base_count, "external_molecules": len(external),
                "old_counts_encode_fit_label": len(set(original_fit_quotas.values())) == 2,
                "old_test_active": original_test_quota[1], "old_test_inactive": original_test_quota[0],
                "fixed_active": fixed.active_limit, "fixed_inactive": fixed.inactive_limit,
            })
    return output


def summarize(rows):
    output = []
    for (dataset, family), group in rows.groupby(RESULT_GROUP, sort=False):
        old = binary_classification_metrics(
            group.true.tolist(), group.old_prediction.tolist(),
            positive_class="active", negative_class="inactive",
        )
        fixed = binary_classification_metrics(
            group.true.tolist(), group.fixed_count_prediction.tolist(),
            positive_class="active", negative_class="inactive",
        )
        output.append({
            "dataset": dataset, "family": family, "n": old.n_samples,
            "old_mcc": old.mcc, "fixed_count_mcc": fixed.mcc, "delta_mcc": fixed.mcc - old.mcc,
            "old_balanced_accuracy": old.balanced_accuracy,
            "fixed_count_balanced_accuracy": fixed.balanced_accuracy,
            "fit_label_encoded_folds": int(group.old_counts_encode_fit_label.sum()),
            "changed_predictions": int((group.old_prediction != group.fixed_count_prediction).sum()),
        })
    return pd.DataFrame(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=RUN)
    parser.add_argument("--jobs", type=int, default=8)
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive.")

    run_dir = args.run_dir
    summary = read_json(run_dir / "summary.json")
    for name, digest in summary["source_sha256"].items():
        if sha256(ROOT / name) != digest:
            raise ValueError(f"Original experiment code changed at {name}.")
    candidates = {
        (family, spec["mode"], json.dumps(describe_spec(spec), sort_keys=True)): spec
        for family, specs in get_candidates()[TRACK].items() for spec in specs
    }
    archive = pd.read_csv(run_dir / "predictions.csv")
    archive = archive[
        (archive.condition == "matched") & (archive.track == TRACK) & archive.family.isin(FAMILIES)
    ]
    manifest = {item["dataset"]: item for item in read_json(MANIFEST)}
    selection = read_json(SELECTION)
    measurements = read_json(MEASUREMENTS)
    output = []
    with parallel_config(backend="loky", inner_max_num_threads=1):
        with Parallel(n_jobs=args.jobs) as pool:
            for dataset, rows in archive.groupby("dataset", sort=False):
                source = ROOT / selection[dataset]["run"]
                settings = read_json(source / "summary.json")["settings"]
                external = bool(summary["inputs"][f"{dataset}/matched"]["external"])
                features, n, _ = inputs(manifest[dataset], source, settings, measurements, external)
                scores = pool(
                    delayed(assess_fold)(fold, features, n, candidates, group.to_dict("records"))
                    for fold, group in rows.groupby("fold")
                )
                output.extend(row for fold_rows in scores for row in fold_rows)
                print(f"{dataset} · {len(rows)} fixed-configuration predictions", flush=True)
    predictions = pd.DataFrame(output)
    if len(predictions) != len(archive) or predictions.duplicated(["dataset", "family", "fold"]).any():
        raise ValueError("Incomplete fixed-count predictions.")
    metrics = summarize(predictions)
    predictions.to_csv(run_dir / "panel_count_sensitivity_predictions.csv", index=False)
    metrics.to_csv(run_dir / "panel_count_sensitivity.csv", index=False)
    print(metrics.to_string(index=False))


if __name__ == "__main__":
    main()
