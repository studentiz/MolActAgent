"""Train ML controls on the frozen eight-task splits and reference inputs."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import rdkit
import sklearn
from joblib import Parallel, delayed, parallel_config
from rdkit import Chem
from sklearn.base import clone
from sklearn.metrics import balanced_accuracy_score, matthews_corrcoef, roc_auc_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits

from run_baselines import (
    MANIFEST, ROOT, base_pipeline, candidate_grids, describe_spec,
    inner_splits, write_json,
)
from assay_reference_policy import eligible_same_assay_references
from matched_evidence import FOCUSED_PAIR_COUNT, ReferenceFeatures
from reference_llm import ReferenceLLMClassifier, canonical_smiles
from molactagent.metrics.classification import binary_classification_metrics

SELECTION = ROOT / "experiments/improvement/unified_v8_final_selection_20261120.json"
MEASUREMENTS = ROOT / "data/improvement/paper8/measurements.json"
EXTRA = ROOT / "data/improvement/extra_refs"
DOCUMENTS = ROOT / "data/improvement/chembl_documents"
FROZEN = ROOT / "results/improvement/20261120/unified_v8_final_audit/selected_predictions.csv"
LEGACY = ROOT / "results/improvement/20261119/baselines/best_per_task.csv"
RUN = ROOT / "results/improvement/20261120/matched_evidence_ml_v1"
FAMILIES = ("knn", "lr", "svm", "rf", "gb")
TRACKS = ("reference_evidence", "molecular_features")
LABELS = np.array(["inactive", "active"])


def read_json(path):
    return json.loads(path.read_text())


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def relative_to_root(path):
    resolved = Path(path).resolve()
    try:
        return str(resolved.relative_to(ROOT))
    except ValueError:
        return str(resolved)


def inputs(item, source, settings, measurements, use_external):
    path = ROOT / item["path"]
    if sha256(path) != item["sha256"]:
        raise ValueError(f"Input manifest hash differs for {item['dataset']}.")
    frame = pd.read_csv(path)
    n_original = len(frame)
    pchembl = {
        row["canonical_smiles"]: row["pchembl_value"]
        for row in measurements.get(item["dataset"], {}).get("rows", [])
        if row.get("pchembl_value") is not None
    }
    sample_groups = [canonical_smiles(smiles) for smiles in frame.canonical_smiles]
    if n_original != item["n"] or len(set(sample_groups)) != n_original:
        raise ValueError(f"Unexpected original row or group count for {item['dataset']}.")

    external_audit = None
    if use_external:
        if not settings.get("verified_extra_refs"):
            raise ValueError(
                "External references require the source-traceable same-assay policy."
            )
        path = EXTRA / f"{item['dataset']}_extra.csv"
        extra = pd.read_csv(path)
        original_constitutions = {
            Chem.MolToSmiles(Chem.MolFromSmiles(smiles), isomericSmiles=False)
            for smiles in frame.canonical_smiles
        }
        document_path = DOCUMENTS / f"{item['dataset']}_activities.json"
        extra, reference_audit = eligible_same_assay_references(
            extra,
            measurements.get(item["dataset"], {}),
            document_path,
            cutoff=float(settings["verified_extra_cutoff"]),
            original_constitutions=original_constitutions,
            candidate_path=path,
        )
        raw_counts = settings["extra_filter_counts"][item["dataset"]]
        if len(extra) != raw_counts["retained"]:
            raise ValueError(f"External reference count differs from {source}.")
        pchembl.update(dict(zip(
            extra.loc[extra.pchembl_value.notna(), "canonical_smiles"],
            extra.loc[extra.pchembl_value.notna(), "pchembl_value"],
        )))
        frame = pd.concat((frame, extra[frame.columns]), ignore_index=True)
        external_audit = {
            "source": str(path.relative_to(ROOT)),
            "sha256": sha256(path),
            "retained": len(extra),
            "counts_by_label": extra.class_label.value_counts().to_dict(),
            **reference_audit,
        }

    records = ReferenceLLMClassifier.records_from_frame(frame, pchembl_by_canonical=pchembl)
    if set(record.label for record in records) != {"active", "inactive"}:
        raise ValueError("Expected active and inactive references.")
    panel_size = 4 if settings["auto_panel_size"] and n_original <= 7 else settings["panel_size"]
    return ReferenceFeatures(records, settings, panel_size), n_original, external_audit


def get_candidates():
    candidates = {track: {family: [] for family in FAMILIES} for track in TRACKS}
    for family, specs in candidate_grids().items():
        for spec in specs:
            if family == "rf":
                estimator = clone(spec["estimator"]).set_params(n_estimators=80)
                spec = {**spec, "estimator": estimator}
            for mode in ("evidence", "evidence_with_fingerprints"):
                candidates["reference_evidence"][family].append({**spec, "mode": mode})
            keep = 48 if family in {"rf", "gb"} else spec["k_best"]
            candidates["molecular_features"][family].append({**spec, "mode": "structure", "k_best": keep})
    for k in (1, 3, 5, 7):
        for weight in ("uniform", "distance"):
            candidates["molecular_features"]["knn"].append({
                "family": "knn", "mode": "tanimoto_distance", "k_best": None,
                "estimator": KNeighborsClassifier(n_neighbors=k, weights=weight, metric="precomputed"),
            })
    for c in (0.1, 1.0, 10.0):
        for weight in (None, "balanced"):
            candidates["molecular_features"]["svm"].append({
                "family": "svm", "mode": "tanimoto_kernel", "k_best": None,
                "estimator": SVC(C=c, class_weight=weight, kernel="precomputed"),
            })
    return candidates


def fold_design(features, fit_rows, eval_rows, external):
    pool = np.concatenate((fit_rows, external))
    queries = np.concatenate((fit_rows, eval_rows))
    evidence = np.vstack([features.evidence(query, pool) for query in queries])
    combined = np.hstack((evidence, features.fingerprints[queries]))
    split = len(fit_rows)
    y_fit, y_pool = features.labels[fit_rows], features.labels[pool]
    fit_sim = features.similarity[np.ix_(pool, pool)]
    eval_sim = features.similarity[np.ix_(eval_rows, pool)]
    return {
        "evidence": (evidence[:split], y_fit, evidence[split:]),
        "evidence_with_fingerprints": (combined[:split], y_fit, combined[split:]),
        "structure": (features.structure[pool], y_pool, features.structure[eval_rows]),
        "tanimoto_distance": (1 - fit_sim, y_pool, 1 - eval_sim),
        "tanimoto_kernel": (fit_sim, y_pool, eval_sim),
    }


def predict(spec, design):
    x_fit, y_fit, x_eval = design[spec["mode"]]
    if np.unique(y_fit).size == 1:
        return np.full(len(x_eval), y_fit[0])
    estimator = clone(spec["estimator"])
    if spec["mode"].startswith("tanimoto_"):
        estimator.fit(x_fit, y_fit)
        return estimator.predict(x_eval)
    if not np.ptp(x_fit, axis=0).any():
        return np.full(len(x_eval), np.bincount(y_fit).argmax())
    pipeline = base_pipeline(estimator, spec["k_best"])
    pipeline.fit(x_fit, y_fit)
    return pipeline.predict(x_eval)


def predict_with_score(spec, design):
    """Return hard labels plus active-class ranking scores for held-out rows."""
    x_fit, y_fit, x_eval = design[spec["mode"]]
    if np.unique(y_fit).size == 1:
        label = int(y_fit[0])
        return (
            np.full(len(x_eval), label),
            np.full(len(x_eval), float(label)),
            "constant single-class training fold",
        )
    if not np.ptp(x_fit, axis=0).any():
        label = int(np.bincount(y_fit).argmax())
        return (
            np.full(len(x_eval), label),
            np.full(len(x_eval), float(np.mean(y_fit))),
            "constant-feature training fold; training prevalence",
        )
    estimator = clone(spec["estimator"])
    if spec["mode"].startswith("tanimoto_"):
        estimator.fit(x_fit, y_fit)
        model = estimator
    else:
        model = base_pipeline(estimator, spec["k_best"])
        model.fit(x_fit, y_fit)
    labels = np.asarray(model.predict(x_eval), dtype=int)
    classes = np.asarray(model.classes_)
    active_index = np.flatnonzero(classes == 1)
    if hasattr(model, "predict_proba"):
        scores = np.asarray(model.predict_proba(x_eval))[:, active_index[0]]
        kind = "predict_proba(active)"
    elif hasattr(model, "decision_function"):
        raw = np.asarray(model.decision_function(x_eval))
        if raw.ndim != 1 or len(classes) != 2:
            raise ValueError("Expected a binary decision score for the active class.")
        scores = raw if classes[1] == 1 else -raw
        kind = "decision_function(active-positive orientation)"
    else:
        scores = labels.astype(float)
        kind = "hard-label ranking fallback"
    return labels, scores, kind


def select(candidates, inner_designs, inner_truth, selection_metric="mcc"):
    best = None
    best_score = None
    for candidate in candidates:
        mode = candidate["mode"]
        k = getattr(candidate["estimator"], "n_neighbors", 1)
        if any(len(design[mode][1]) < k for design in inner_designs):
            continue
        out = np.concatenate([predict(candidate, design) for design in inner_designs])
        mcc = float(matthews_corrcoef(inner_truth, out))
        balanced_accuracy = float(balanced_accuracy_score(inner_truth, out))
        accuracy = float(np.mean(inner_truth == out))
        score = ((balanced_accuracy, mcc, accuracy) if selection_metric == "balanced_accuracy"
                 else (mcc, balanced_accuracy, accuracy))
        if best_score is None or score > best_score:
            best, best_score = candidate, score
    if best is None:
        raise ValueError("No viable configuration in the inner folds.")
    return best, {
        "mcc": best_score[1] if selection_metric == "balanced_accuracy" else best_score[0],
        "balanced_accuracy": best_score[0] if selection_metric == "balanced_accuracy" else best_score[1],
        "accuracy": best_score[2],
    }


def evaluate_fold(fold, features, n_original, candidates, selection_metric="mcc"):
    all_original = np.arange(n_original)
    train = all_original[features.groups[:n_original] != features.groups[fold]]
    external = np.arange(n_original, len(features.records))
    with threadpool_limits(limits=1):
        designs, truth = [], []
        for inner_fit, inner_val in inner_splits(features.labels[train], features.groups[train]):
            designs.append(fold_design(features, train[inner_fit], train[inner_val], external))
            truth.extend(features.labels[train[inner_val]])
        outer_design = fold_design(features, train, np.array([fold]), external)
        output = []
        for track, families in candidates.items():
            for family, specs in families.items():
                spec, score = select(specs, designs, np.asarray(truth), selection_metric)
                labels, active_scores, score_kind = predict_with_score(spec, outer_design)
                label = LABELS[labels[0]]
                output.append({
                    "fold": fold, "track": track, "family": family, "prediction": label,
                    "score_active": float(active_scores[0]), "score_kind": score_kind,
                    "inner_mcc": score["mcc"],
                    "inner_balanced_accuracy": score["balanced_accuracy"],
                    "inner_accuracy": score["accuracy"],
                    "input": spec["mode"], "configuration": describe_spec(spec),
                })
        family_rows = [row for row in output if row["family"] in FAMILIES]
        best = max(
            family_rows,
            key=lambda row: (
                row["inner_balanced_accuracy"], row["inner_mcc"], row["inner_accuracy"],
            ) if selection_metric == "balanced_accuracy" else (
                row["inner_mcc"], row["inner_balanced_accuracy"], row["inner_accuracy"],
            ),
        )
        output.append({
            **best,
            "track": "nested_selector",
            "family": "inner_selected_all",
            "selected_track": best["track"],
            "selected_family": best["family"],
            "selection_metric": selection_metric,
        })
    return output


def verify_inputs(dataset, condition, features, archived, frozen, n_original):
    if len(archived) != n_original or len(frozen) != n_original:
        raise ValueError(f"Incomplete archived comparison for {dataset}.")
    evidence_rows, audit = [], []
    all_rows = np.arange(len(features.records))
    comparison = frozen.sort_values("fold").to_dict("records")
    for fold, (record, saved) in enumerate(zip(sorted(archived, key=lambda row: row["fold"]), comparison)):
        if not (
            record["fold"] == saved["fold"] == fold
            and record["sample_id"] == saved["sample_id"]
            and LABELS[features.labels[fold]] == record["true"] == saved["true"]
            and record["llm_label"] == saved["prediction"]
        ):
            raise ValueError(f"Archived fold, label or prediction mismatch in {dataset}/{fold}.")
        pool = all_rows[features.groups != features.groups[fold]]
        if condition == "matched":
            active, inactive = features.verify_panel(fold, pool, record)
        else:
            active, inactive = features.panel(features.ranked_references(fold, pool))
        audit.append({
            "dataset": dataset, "condition": condition, "fold": fold,
            "sample_id": saved["sample_id"],
            "reference_pool_size": len(pool),
            "external_pool_size": len(pool[pool >= n_original]),
            "active_panel": [int(index) for index in active],
            "inactive_panel": [int(index) for index in inactive],
            "archived_panel_verified": condition == "matched",
        })
        evidence_rows.append(saved)
    return evidence_rows, audit


def summarize(predictions, legacy, output, selection_metric="mcc"):
    metrics = []
    for group, rows in predictions.groupby(["dataset", "condition", "track", "family"], sort=False):
        dataset, condition, track, family = group
        report = binary_classification_metrics(
            rows["true"].tolist(), rows["prediction"].tolist(),
            positive_class="active", negative_class="inactive",
        )
        auc = np.nan
        score_kinds = sorted(set(rows.get("score_kind", pd.Series(dtype=str)).dropna()) - {""})
        auc_score_kind = "unavailable: no continuous held-out score"
        if track != "nested_selector" and "score_active" in rows and rows["score_active"].notna().all():
            encoded_truth = np.array([1 if label == "active" else 0 for label in rows["true"]])
            if np.unique(encoded_truth).size == 2:
                auc = float(roc_auc_score(encoded_truth, rows["score_active"].astype(float)))
                auc_score_kind = "; ".join(score_kinds) if score_kinds else "held-out score"
        elif track == "nested_selector":
            auc_score_kind = "not computed: selected model score scales can differ across folds"
        metrics.append({
            "dataset": dataset, "condition": condition, "track": track, "family": family,
            "n": report.n_samples, "mcc": report.mcc, "accuracy": report.accuracy,
            "balanced_accuracy": report.balanced_accuracy, "sensitivity": report.recall_pos,
            "specificity": report.specificity_neg, "ppv": report.precision_pos,
            "npv": report.precision_neg, "f1_active": report.f1_pos,
            "f1_inactive": report.f1_neg, "f1_macro": report.macro_f1,
            "auc": auc, "auc_score_kind": auc_score_kind,
            "tp": report.tp, "tn": report.tn, "fp": report.fp, "fn": report.fn,
            "abstentions": report.unknown, "coverage": 1 - report.unknown_rate,
        })
    metrics = pd.DataFrame(metrics)
    metrics.to_csv(output / "metrics.csv", index=False)
    rows = []
    for (dataset, condition), group in metrics.groupby(["dataset", "condition"], sort=False):
        if condition != "matched":
            continue
        agent = group[group.track == "saved_molactagent"].iloc[0]
        ranked = group[group.family.isin(FAMILIES)].sort_values(
            selection_metric, ascending=False, kind="stable",
        )
        evidence = group[(group.track == "reference_evidence") & group.family.isin(FAMILIES)].sort_values(
            selection_metric, ascending=False, kind="stable",
        ).iloc[0]
        molecular = group[(group.track == "molecular_features") & group.family.isin(FAMILIES)].sort_values(
            selection_metric, ascending=False, kind="stable",
        ).iloc[0]
        best_fixed = ranked.iloc[0]
        nested = group[(group.track == "nested_selector") & (group.family == "inner_selected_all")].iloc[0]
        difference = float(agent[selection_metric] - nested[selection_metric])
        result = "tie" if abs(difference) < 1e-12 else ("win" if difference > 0 else "loss")
        rows.append({
            "dataset": dataset, "n": int(agent.n),
            "saved_molactagent_mcc": agent.mcc,
            "saved_molactagent_balanced_accuracy": agent.balanced_accuracy,
            "previous_ml_mcc": float(legacy.loc[dataset, "best_mcc"]),
            "best_reference_evidence_ml_mcc": evidence.mcc,
            "best_reference_evidence_ml_balanced_accuracy": evidence.balanced_accuracy,
            "best_reference_evidence_ml_family": evidence.family,
            "best_molecular_features_ml_mcc": molecular.mcc,
            "best_molecular_features_ml_balanced_accuracy": molecular.balanced_accuracy,
            "best_molecular_features_ml_family": molecular.family,
            "best_fixed_family_ml_mcc": best_fixed.mcc,
            "best_fixed_family_ml_balanced_accuracy": best_fixed.balanced_accuracy,
            "best_fixed_family_ml_track": best_fixed.track,
            "best_fixed_family_ml_family": best_fixed.family,
            "best_fixed_family_ml_auc": best_fixed.auc,
            "best_fixed_family_ml_auc_score_kind": best_fixed.auc_score_kind,
            "nested_selector_mcc": nested.mcc,
            "nested_selector_balanced_accuracy": nested.balanced_accuracy,
            "nested_selector_auc": nested.auc,
            "nested_selection_metric": selection_metric,
            "molactagent_minus_nested_ml_primary_metric": difference,
            "primary_metric_outcome": result,
        })
    comparison = pd.DataFrame(rows)
    comparison.to_csv(output / "comparison.csv", index=False)
    results = {}
    for field, agent_field in (
        ("nested_selector_mcc", "saved_molactagent_mcc"),
        ("nested_selector_balanced_accuracy", "saved_molactagent_balanced_accuracy"),
    ):
        delta = comparison[agent_field] - comparison[field]
        results[field] = {
            "wins": int((delta > 1e-12).sum()), "ties": int((delta.abs() <= 1e-12).sum()),
            "losses": int((delta < -1e-12).sum()),
            "mean_delta": float(delta.mean()), "median_delta": float(delta.median()),
        }
    return metrics, comparison, results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=RUN)
    parser.add_argument("--datasets", nargs="+")
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--selection-metric", choices=("mcc", "balanced_accuracy"), default="mcc")
    parser.add_argument("--selection-file", type=Path, default=SELECTION)
    parser.add_argument("--frozen-file", type=Path, default=FROZEN)
    parser.add_argument("--manifest-file", type=Path, default=MANIFEST)
    args = parser.parse_args()
    started = time.monotonic()
    manifest = {item["dataset"]: item for item in read_json(args.manifest_file)}
    selection = read_json(args.selection_file)
    chosen = args.datasets or list(selection)
    if args.jobs < 1 or len(set(chosen)) != len(chosen) or not set(chosen) <= selection.keys():
        parser.error("Use a positive job count and distinct datasets from the frozen evaluation.")
    output = args.output
    output.mkdir(parents=True, exist_ok=False)

    frozen = pd.read_csv(args.frozen_file)
    legacy = pd.read_csv(LEGACY).set_index("dataset")
    measurements = read_json(MEASUREMENTS)
    candidates = get_candidates()
    all_predictions, all_audits, provenance = [], [], {}
    with parallel_config(backend="loky", inner_max_num_threads=1):
        with Parallel(n_jobs=args.jobs) as pool:
            for dataset in chosen:
                source = ROOT / selection[dataset]["run"]
                archived_path = source / f"{dataset}.json"
                archived = read_json(archived_path)
                settings = read_json(source / "summary.json")["settings"]
                if settings["stereo_gated_pair"] and settings["n_pairs"] != FOCUSED_PAIR_COUNT:
                    raise ValueError("Stereo pair count differs from the frozen configuration.")
                enabled = settings["extra_filter_counts"].get(dataset, {}).get("auto_used", False)
                if enabled and not settings.get("verified_extra_refs"):
                    raise ValueError(
                        f"Unexpected unverified external references for {dataset}."
                    )
                conditions = [("matched", enabled)]
                if enabled:
                    conditions.append(("internal_only", False))
                for condition, use_external in conditions:
                    features, n_original, external_audit = inputs(
                        manifest[dataset], source, settings, measurements, use_external,
                    )
                    frozen_rows, audit = verify_inputs(
                        dataset, condition, features, archived, frozen[frozen.dataset == dataset], n_original,
                    )
                    print(f"{dataset} {condition} · {n_original} folds · "
                          f"{len(features.records) - n_original} external candidates", flush=True)
                    result = pool(
                        delayed(evaluate_fold)(fold, features, n_original, candidates, args.selection_metric)
                        for fold in range(n_original)
                    )
                    predictions = []
                    for fold, records in enumerate(result):
                        labels = frozen_rows[fold]
                        shared = {
                            "dataset": dataset, "condition": condition, "fold": fold,
                            "sample_id": labels["sample_id"], "true": labels["true"],
                        }
                        predictions.extend({**record, **shared} for record in records)
                        for track in TRACKS:
                            best = max(
                                (row for row in records if row["track"] == track),
                                key=lambda row: (
                                    row["inner_balanced_accuracy"], row["inner_mcc"], row["inner_accuracy"],
                                ) if args.selection_metric == "balanced_accuracy" else (
                                    row["inner_mcc"], row["inner_balanced_accuracy"], row["inner_accuracy"],
                                ),
                            )
                            predictions.append({
                                **best, **shared, "family": "inner_selected",
                                "selected_family": best["family"],
                            })
                        if condition == "matched":
                            predictions.append({
                                **shared, "track": "saved_molactagent", "family": "saved",
                                "prediction": labels["prediction"],
                            })
                    all_predictions.extend(predictions)
                    all_audits.extend(audit)
                    provenance[f"{dataset}/{condition}"] = {
                        "original": manifest[dataset]["path"],
                        "original_sha256": manifest[dataset]["sha256"],
                        "archive": str(archived_path.relative_to(ROOT)),
                        "archive_sha256": sha256(archived_path),
                        "external": external_audit,
                        "panel_size_per_class": features.panel_size,
                        "verified_folds": len(audit) if condition == "matched" else 0,
                    }
                    write_json(output / "checkpoints" / f"{dataset}_{condition}.json", {
                        "predictions": predictions, "references": audit,
                        "provenance": provenance[f"{dataset}/{condition}"],
                    })
                    print(f"Completed {dataset} {condition}", flush=True)
    predictions = pd.DataFrame(all_predictions)
    predictions["configuration"] = predictions["configuration"].map(
        lambda value: json.dumps(value, sort_keys=True) if isinstance(value, dict) else "",
    )
    predictions.to_csv(output / "predictions.csv", index=False)
    pd.DataFrame(all_audits).to_csv(output / "reference_audit.csv", index=False)
    _, comparison, results = summarize(predictions, legacy, output, args.selection_metric)
    write_json(output / "summary.json", {
        "datasets": chosen, "n_original": int(comparison.n.sum()),
        "selection_metric": args.selection_metric,
        "predictions_source": relative_to_root(args.frozen_file), "predictions_source_sha256": sha256(args.frozen_file),
        "selection_source": relative_to_root(args.selection_file),
        "manifest_source": relative_to_root(args.manifest_file),
        "measurements_source": relative_to_root(MEASUREMENTS), "measurements_sha256": sha256(MEASUREMENTS),
        "source_sha256": {
            relative_to_root(path): sha256(path) for path in (
                Path(__file__).resolve(), Path(__file__).with_name("matched_evidence.py").resolve(),
                Path(__file__).with_name("run_baselines.py").resolve(),
            )
        },
        "model_api_calls": 0, "environment": {"scikit_learn": sklearn.__version__, "rdkit": rdkit.__version__},
        "protocol": {
            "outer": "Frozen leave-one-molecule-out on original task molecules",
            "inner": "Existing stratified splits of the outer training set, LOO for singleton classes",
            "evidence_fit": "Original fit rows with reference features from the current fit pool. Each query excludes its own exact molecule.",
            "molecular_fit": "All labeled molecules in the current fit pool, with structure-only features or Morgan Tanimoto.",
            "external_references": "Archive-matched pool stays in training for both inner and outer evaluations.",
            "selection": ("Highest inner balanced accuracy, then inner MCC, then inner accuracy; selection uses only the outer training fold." if args.selection_metric == "balanced_accuracy" else "Highest inner MCC, then inner balanced accuracy, then inner accuracy; selection uses only the outer training fold."),
            "headline": "The nested_selector row selects a feature track and model family using only outer-training inner folds; best_fixed_family rows are descriptive per-family out-of-fold scores.",
            "comparison_scope": "Saved MolActAgent predictions versus new ML. Reconstructed structured reference inputs and archived main panels. Text instructions, sidechain SMILES sequences and model knowledge retain their original representation in MolActAgent.",
        },
        "results_saved_molactagent_vs_ml": results, "inputs": provenance,
        "elapsed_seconds": round(time.monotonic() - started, 2),
    })
    print(comparison.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
