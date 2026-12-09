"""Recover out-of-fold scores using the saved ML configurations."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import rdkit
import sklearn
from joblib import Parallel, delayed, parallel_config
from sklearn.base import clone
from sklearn.metrics import average_precision_score, roc_auc_score
from threadpoolctl import threadpool_limits

from run_matched_ml import (
    LABELS, MANIFEST, MEASUREMENTS, ROOT, RUN, SELECTION,
    base_pipeline, describe_spec, fold_design, get_candidates, inputs, read_json, sha256,
)

KEYS = ["dataset", "condition", "track", "family"]
PREDICTION_KEYS = [*KEYS, "fold", "sample_id", "true", "prediction"]


def scoring_candidates():
    return {
        (track, family, spec["mode"], json.dumps(describe_spec(spec), sort_keys=True)): spec
        for track, families in get_candidates().items()
        for family, specs in families.items()
        for spec in specs
    }


def fit_and_score(spec, design):
    x_fit, y_fit, x_eval = design[spec["mode"]]
    classes = np.unique(y_fit)
    if len(classes) == 1:
        return int(classes[0]), float(classes[0]), "constant"
    estimator = clone(spec["estimator"])
    if not spec["mode"].startswith("tanimoto_"):
        if not np.ptp(x_fit, axis=0).any():
            label = int(np.bincount(y_fit).argmax())
            return label, float(label), "constant"
        estimator = base_pipeline(estimator, spec["k_best"])
    estimator.fit(x_fit, y_fit)
    label = int(estimator.predict(x_eval)[0])
    if list(estimator.classes_) != [0, 1]:
        raise ValueError("Expected inactive and active in this fitted model.")
    if hasattr(estimator, "predict_proba"):
        return label, float(estimator.predict_proba(x_eval)[0, 1]), "active_probability"
    return label, float(estimator.decision_function(x_eval)[0]), "active_svm_margin"


def score_fold(fold, features, n_original, rows, candidates):
    original = np.arange(n_original)
    train = original[features.groups[:n_original] != features.groups[fold]]
    external = np.arange(n_original, len(features.records))
    design = fold_design(features, train, np.array([fold]), external)
    scores = []
    with threadpool_limits(limits=1):
        for row in rows:
            spec = candidates[row["track"], row["family"], row["input"], row["configuration"]]
            label, score, kind = fit_and_score(spec, design)
            if row["prediction"] != LABELS[label]:
                raise ValueError(
                    f"Refit differs for {row['dataset']}/{row['condition']}/{fold}/"
                    f"{row['track']}/{row['family']}."
                )
            if not np.isfinite(score):
                raise ValueError("The test score must be finite.")
            scores.append({
                **{key: row[key] for key in PREDICTION_KEYS},
                "score": score, "score_kind": kind,
            })
    return scores


def verified_archive(summary, task, condition):
    saved = summary["inputs"][f"{task}/{condition}"]
    archive_path = ROOT / saved["archive"]
    if sha256(archive_path) != saved["archive_sha256"]:
        raise ValueError(f"The frozen prediction archive changed for {task}.")
    if saved["external"]:
        extra = saved["external"]
        if sha256(ROOT / extra["source"]) != extra["sha256"]:
            raise ValueError(f"The external reference file changed for {task}.")
    return read_json(archive_path)


def agent_scores(archived, saved):
    output = []
    records = {row["fold"]: row for row in archived}
    for row in saved.to_dict("records"):
        raw = records[row["fold"]]
        if (row["prediction"], row["true"], row["sample_id"]) != (
            raw["llm_label"], raw["true"], raw["sample_id"],
        ):
            raise ValueError(f"Saved agent result differs for {row['dataset']}/{row['fold']}.")
        confidence = float(raw["llm_confidence"])
        if not 0 <= confidence <= 1 or row["prediction"] not in LABELS:
            raise ValueError("Expected a binary decision and bounded archived confidence.")
        score = confidence if row["prediction"] == "active" else -confidence
        output.append({
            **{key: row[key] for key in PREDICTION_KEYS},
            "score": score, "score_kind": "signed_final_confidence",
        })
    return output


def selector_scores(predictions, scored):
    selectors = predictions[predictions.family == "inner_selected"].copy()
    selectors["family"] = selectors["selected_family"]
    selected = selectors[PREDICTION_KEYS].merge(
        scored, on=PREDICTION_KEYS, how="left", validate="one_to_one",
    )
    if selected.score.isna().any():
        raise ValueError("A fold-selected ML prediction has no verified score.")
    selected["selected_family"] = selected["family"]
    selected["family"] = "inner_selected"
    return selected


def make_tables(metrics, scored, best):
    ranking = []
    expected_sizes = metrics.set_index(KEYS)["n"]
    for keys, group in scored.groupby(KEYS, sort=False):
        expected = expected_sizes.loc[keys]
        if len(group) != expected or group["fold"].nunique() != expected:
            raise ValueError(f"Incomplete test-fold scores for {keys}.")
        active = group.true == "active"
        kinds = set(group.score_kind)
        mixed_scales = "active_svm_margin" in kinds and len(kinds) > 1
        ranking.append({
            **dict(zip(KEYS, keys)),
            "roc_auc": None if mixed_scales else roc_auc_score(active, group.score),
            "average_precision": None if mixed_scales else average_precision_score(active, group.score),
            "score_kind": "+".join(sorted(kinds)),
        })
    complete = metrics.merge(pd.DataFrame(ranking), on=KEYS, how="left", validate="one_to_one")
    if complete.loc[complete.family != "inner_selected", "roc_auc"].isna().any():
        raise ValueError("Expected ranking metrics for all individually evaluated model families.")

    cols = ("mcc", "accuracy", "balanced_accuracy", "roc_auc", "average_precision",
            "f1_active", "f1_macro", "sensitivity", "specificity", "ppv", "npv")
    comparison = []
    lookup = complete.set_index(KEYS)
    for row in best.to_dict("records"):
        task = row["dataset"]
        agent = lookup.loc[(task, "matched", "saved_molactagent", "saved")]
        ml = lookup.loc[(task, "matched", row["best_new_ml_track"], row["best_new_ml_family"])]
        if not (np.isclose(agent.mcc, row["saved_molactagent_mcc"])
                and np.isclose(ml.mcc, row["best_new_ml_mcc"])):
            raise ValueError(f"Best-by-MCC row differs for {task}.")
        selectors = complete[
            (complete.dataset == task) & (complete.condition == "matched")
            & (complete.family == "inner_selected")
        ]
        selector = selectors.loc[selectors.mcc.idxmax()]
        track, family = row["best_new_ml_track"], row["best_new_ml_family"]
        if selector.mcc > ml.mcc + 1e-12:
            ml = selector
            track, family = selector.track, selector.family
        comparison.append({
            "dataset": task, "n": row["n"], "previous_ml_mcc": row["previous_ml_mcc"],
            "best_new_ml_track": track, "best_new_ml_family": family,
            "best_fixed_ml_mcc": row["best_new_ml_mcc"],
            **{f"molactagent_{key}": agent[key] for key in cols},
            **{f"ml_{key}": ml[key] for key in cols},
        })
    return complete, pd.DataFrame(comparison)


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
            raise ValueError(f"The original experiment code changed at {name}.")
    if (sha256(MEASUREMENTS) != summary["measurements_sha256"]
            or sha256(ROOT / summary["predictions_source"]) != summary["predictions_source_sha256"]):
        raise ValueError("The frozen evidence or predictions changed.")
    if summary["environment"] != {"scikit_learn": sklearn.__version__, "rdkit": rdkit.__version__}:
        raise ValueError("Use the recorded scikit-learn and RDKit versions.")
    metrics = pd.read_csv(run_dir / "metrics.csv")
    best = pd.read_csv(run_dir / "comparison.csv")
    predictions = pd.read_csv(run_dir / "predictions.csv")
    selected = predictions[predictions.family != "inner_selected"]
    manifest = {item["dataset"]: item for item in read_json(MANIFEST)}
    selection = read_json(SELECTION)
    measurements = read_json(MEASUREMENTS)
    candidates = scoring_candidates()
    scores = []
    with parallel_config(backend="loky", inner_max_num_threads=1):
        with Parallel(n_jobs=args.jobs) as pool:
            for (task, condition), rows in selected.groupby(["dataset", "condition"], sort=False):
                source = ROOT / selection[task]["run"]
                archived = verified_archive(summary, task, condition)
                settings = read_json(source / "summary.json")["settings"]
                use_external = bool(summary["inputs"][f"{task}/{condition}"]["external"])
                features, n_original, _ = inputs(manifest[task], source, settings, measurements, use_external)
                saved_agent = rows[rows.track == "saved_molactagent"]
                scores.extend(agent_scores(archived, saved_agent))
                ml = rows[rows.track != "saved_molactagent"]
                results = pool(
                    delayed(score_fold)(fold, features, n_original, fold_rows.to_dict("records"), candidates)
                    for fold, fold_rows in ml.groupby("fold", sort=True)
                )
                for fold_scores in results:
                    scores.extend(fold_scores)
                print(f"{task} {condition} · verified all {len(ml)} ML labels after rescoring", flush=True)
    scored = pd.DataFrame(scores)
    if len(scored) != len(selected) or scored.duplicated([*KEYS, "fold"]).any():
        raise ValueError("The refitted prediction rows do not match the archived evaluation.")
    scored = pd.concat((scored, selector_scores(predictions, scored)), ignore_index=True)
    complete, comparison = make_tables(metrics, scored, best)
    scored.to_csv(run_dir / "oof_scores.csv", index=False)
    complete.to_csv(run_dir / "metrics_with_auc.csv", index=False)
    comparison.to_csv(run_dir / "best_models_metrics.csv", index=False)
    print(comparison.to_string(index=False))


if __name__ == "__main__":
    main()
