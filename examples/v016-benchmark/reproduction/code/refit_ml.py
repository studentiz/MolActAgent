"""Refit reported ML comparators with their archived training-fold selections."""

from __future__ import annotations

import ast
import json

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from evaluation import EVIDENCE, LEGACY_SOURCE, MODERN_SOURCE, NCA_SOURCE, ROOT, json_data, write_csv


def refit(manifest, chosen_models, output):
    import audit_assay_adaptive_metric as retrieval
    import run_baselines as legacy
    import run_matched_ml as matched
    from check_ml_panel_sizes import with_fixed_counts
    from score_matched_ml import fit_and_score, scoring_candidates

    matched.ROOT = ROOT
    measurements = json_data(ROOT / "data/measurements.json")
    modern_settings = json_data(EVIDENCE / "bacc_fit_settings.json")["settings"]
    fixed_settings = json_data(EVIDENCE / "6170_fixed_fit_settings.json")["settings"]
    matched_specs = scoring_candidates()
    legacy_specs = {
        json.dumps(legacy.describe_spec(spec), sort_keys=True): spec
        for specs in legacy.candidate_grids().values()
        for spec in specs
    }
    result = []
    with threadpool_limits(limits=1):
        for item in manifest:
            dataset = item["dataset"]
            source_path = ROOT / item["path"]
            cached_designs = {}
            matrix, labels, groups = legacy.load_task(source_path)
            modern_features, count, _ = matched.inputs(item, ROOT, modern_settings, measurements, False)
            for category, model in chosen_models[dataset].items():
                fixed = model.source not in {MODERN_SOURCE, LEGACY_SOURCE, NCA_SOURCE}
                if fixed:
                    if dataset != "CHEMBL1136170":
                        raise ValueError(f"Unexpected historical winner for deterministic refit: {model.method}")
                    features, _, _ = matched.inputs(item, ROOT, fixed_settings, measurements, False)
                else:
                    features = modern_features
                if model.source == NCA_SOURCE:
                    records = retrieval.ReferenceLLMClassifier.records_from_frame(pd.read_csv(source_path))
                    fingerprint_matrix = retrieval._fingerprint_matrix(records)
                for row in model.rows:
                    fold = int(row["fold"])
                    train = [index for index, group in enumerate(groups) if group != groups[fold]]
                    external = np.array([], dtype=int)
                    if model.source == NCA_SOURCE:
                        distances, _ = retrieval._nca_query_distances(fingerprint_matrix, labels, train, [fold])
                        nearest = min(train, key=lambda index: (distances[fold][index], index))
                        prediction = labels[nearest]
                        if nearest != int(float(row["nca_nn_index"])):
                            raise ValueError(f"NCA nearest reference differs at {dataset}/{fold}.")
                        expected, score = row["nca_nn_label"], None
                    elif model.source == LEGACY_SOURCE:
                        selected = legacy_specs[json.dumps(read_configuration(row["config"]), sort_keys=True)]
                        pipeline = legacy.base_pipeline(legacy.clone(selected["estimator"]), selected["k_best"])
                        pipeline.fit(matrix[train], labels[train])
                        prediction = pipeline.predict(matrix[[fold]])[0]
                        expected, score = row["pred"], None
                    else:
                        configuration = read_configuration(row["configuration"])
                        track = row.get("selected_track") or row["track"]
                        key = (track, configuration["family"], row["input"], json.dumps(configuration, sort_keys=True))
                        spec = matched_specs[key]
                        if (fixed, fold) not in cached_designs:
                            training = np.asarray(train)
                            fold_features = with_fixed_counts(features, training, external) if fixed else features
                            cached_designs[fixed, fold] = matched.fold_design(
                                fold_features, training, np.array([fold]), external
                            )
                        if fixed:
                            converted, score, _ = fit_and_score(spec, cached_designs[fixed, fold])
                        else:
                            labels_refit, scores_refit, _ = matched.predict_with_score(spec, cached_designs[fixed, fold])
                            converted, score = labels_refit[0], float(scores_refit[0])
                        prediction = matched.LABELS[converted]
                        expected = row["prediction"]
                        saved_score = row.get("score_active")
                        if saved_score not in ("", None) and not np.isclose(
                            score, float(saved_score), rtol=0, atol=1e-10
                        ):
                            raise ValueError(f"ML ranking score differs at {dataset}/{fold}/{model.method}.")
                    if prediction != expected or count != item["n"]:
                        raise ValueError(f"ML refit differs at {dataset}/{fold}/{model.method}.")
                    result.append({
                        "dataset": dataset, "fold": fold, "system": category, "method": model.method,
                        "true": row["true"], "prediction": str(prediction), "score_active": score,
                    })
    write_csv(output / "ml_refit_predictions.csv", result)
    return len(result)


def read_configuration(value: str) -> dict:
    try:
        return json.loads(value)
    except json.JSONDecodeError:
        return ast.literal_eval(value)
