"""Nested leave-one-out evaluation of tuned molecular ML baselines.

The eight paper tasks are evaluated with the same molecular folds used by the
historical improvement work.  Hyperparameters are selected with an inner split
constructed from the outer training fold only; no outer-test labels participate
in preprocessing, feature selection, or model selection.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from rdkit import Chem, RDLogger
from sklearn.base import clone
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import matthews_corrcoef
from sklearn.model_selection import (
    LeaveOneOut,
    StratifiedGroupKFold,
    StratifiedKFold,
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.feature_selection import VarianceThreshold

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(HERE), str(ROOT), str(ROOT / "scripts")]

from prepare_features import DESCRIPTOR_FUNCS, compute_descriptors, compute_maccs
from assay_reference_policy import eligible_same_assay_references

RDLogger.DisableLog("rdApp.*")

RUN = ROOT / "results/improvement/20261119/baselines"
MANIFEST = ROOT / "results/improvement/20261015/input_manifest.json"
EXTRA = ROOT / "data/improvement/extra_refs"
FEATURE_NAMES = list(DESCRIPTOR_FUNCS) + [f"MACCS_{i}" for i in range(167)]
SEED = 20261119

warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", category=UserWarning)


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(
        json.dumps(
            value,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
            default=lambda x: x.item() if isinstance(x, np.generic) else str(x),
        )
    )
    tmp.replace(path)


def load_task(
    path: Path,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    frame = pd.read_csv(path)
    mols = [Chem.MolFromSmiles(s) for s in frame["canonical_smiles"]]
    if any(m is None for m in mols):
        raise ValueError(f"Invalid SMILES in {path}")
    X = np.asarray(
        [
            list(compute_descriptors(m).values()) + list(compute_maccs(m))
            for m in mols
        ],
        dtype=float,
    )
    y = frame["class_label"].to_numpy(dtype=str)
    if X.shape != (len(y), 193) or not np.isfinite(X).all():
        raise ValueError(f"Unexpected feature matrix for {path}: {X.shape}")
    groups = [
        Chem.MolToSmiles(mol, isomericSmiles=True)
        for mol in mols
    ]
    return X, y, groups


def append_verified_extra_refs(
    dataset: str,
    X: np.ndarray,
    y: np.ndarray,
    groups: list[str],
    original_smiles,
    task_measurement,
    *,
    cutoff: float,
) -> tuple[np.ndarray, np.ndarray, list[str], dict]:
    path = EXTRA / f"{dataset}_extra.csv"
    if not path.exists():
        return X, y, groups, {"retained": 0, "policy": "original-task references only"}
    extra = pd.read_csv(path)
    document_path = ROOT / f"data/improvement/chembl_documents/{dataset}_activities.json"
    if not document_path.is_file():
        raise ValueError(f"Verified extras require a source snapshot for {dataset}.")
    original_constitutions = {
        Chem.MolToSmiles(Chem.MolFromSmiles(smiles), isomericSmiles=False)
        for smiles in original_smiles
    }
    extra, audit = eligible_same_assay_references(
        extra,
        task_measurement,
        document_path,
        cutoff=cutoff,
        original_constitutions=original_constitutions,
        candidate_path=path,
    )
    if extra.empty:
        return X, y, groups, audit
    mols = [Chem.MolFromSmiles(s) for s in extra["canonical_smiles"]]
    if any(m is None for m in mols):
        raise ValueError(f"Invalid extra SMILES in {path}")
    X_extra = np.asarray(
        [
            list(compute_descriptors(m).values()) + list(compute_maccs(m))
            for m in mols
        ],
        dtype=float,
    )
    y_extra = extra["class_label"].to_numpy(dtype=str)
    groups_extra = [
        Chem.MolToSmiles(mol, isomericSmiles=True)
        for mol in mols
    ]
    return (
        np.vstack([X, X_extra]),
        np.concatenate([y, y_extra]),
        groups + groups_extra,
        audit,
    )


def base_pipeline(estimator, k_best: int | None = None) -> Pipeline:
    steps = [
        ("variance", VarianceThreshold(0.0)),
        ("scale", StandardScaler()),
    ]
    if k_best is not None:
        steps.append(("select", SelectKBest(f_classif, k=k_best)))
    steps.append(("model", estimator))
    return Pipeline(steps)


def candidate_grids(fast: bool = False) -> dict[str, list[dict]]:
    grids: dict[str, list[dict]] = {
        "knn": [],
        "lr": [],
        "svm": [],
        "rf": [],
        "gb": [],
    }

    k_values = (1, 3, 5) if fast else (1, 3, 5, 7)
    for k in k_values:
        for weights in ("uniform", "distance"):
            grids["knn"].append(
                dict(
                    family="knn",
                    estimator=KNeighborsClassifier(
                        n_neighbors=k,
                        weights=weights,
                        metric="euclidean",
                    ),
                    k_best=None,
                )
            )

    c_values = (0.1, 1.0, 10.0) if fast else (0.01, 0.1, 1.0, 10.0)
    for c in c_values:
        for balanced in (False, True):
            k_best_values = (None, 25) if fast else (None, 10, 25)
            for k_best in k_best_values:
                grids["lr"].append(
                    dict(
                        family="lr",
                        estimator=LogisticRegression(
                            C=c,
                            class_weight="balanced" if balanced else None,
                            solver="liblinear",
                            max_iter=5000,
                            random_state=SEED,
                        ),
                        k_best=k_best,
                    )
                )

    for c in c_values:
        for balanced in (False, True):
            for kernel, gamma in (("rbf", "scale"), ("linear", "scale")):
                grids["svm"].append(
                    dict(
                        family="svm",
                        estimator=SVC(
                            C=c,
                            kernel=kernel,
                            gamma=gamma,
                            class_weight="balanced" if balanced else None,
                        ),
                        k_best=None,
                    )
                )

    for max_depth in (None, 4):
        for min_leaf in (1, 2):
            for max_features in ("sqrt",):
                for balanced in (False, True):
                    grids["rf"].append(
                        dict(
                            family="rf",
                            estimator=RandomForestClassifier(
                                n_estimators=50 if fast else 200,
                                max_depth=max_depth,
                                min_samples_leaf=min_leaf,
                                max_features=max_features,
                                class_weight="balanced_subsample" if balanced else None,
                                random_state=SEED,
                                n_jobs=1,
                            ),
                            k_best=None,
                        )
                    )

    for n_estimators in ((40,) if fast else (60, 120)):
        for learning_rate in (0.05, 0.1):
            for max_depth in (1, 2):
                for min_leaf in (1,):
                    grids["gb"].append(
                        dict(
                            family="gb",
                            estimator=GradientBoostingClassifier(
                                n_estimators=n_estimators,
                                learning_rate=learning_rate,
                                max_depth=max_depth,
                                min_samples_leaf=min_leaf,
                                subsample=0.8,
                                random_state=SEED,
                            ),
                            k_best=None,
                        )
                    )
    return grids


def inner_splits(
    y_train: np.ndarray,
    groups_train: np.ndarray,
):
    if len(set(groups_train)) < len(groups_train):
        n_groups = len(set(groups_train))
        _, counts = np.unique(y_train, return_counts=True)
        n_splits = min(3, int(counts.min()), n_groups)
        if n_splits < 2:
            return list(
                LeaveOneOut().split(np.zeros((len(y_train), 1)))
            )
        return list(
            StratifiedGroupKFold(
                n_splits=n_splits,
                shuffle=True,
                random_state=SEED,
            ).split(
                np.zeros((len(y_train), 1)),
                y_train,
                groups_train,
            )
        )
    _, counts = np.unique(y_train, return_counts=True)
    if int(counts.min()) < 2:
        return list(LeaveOneOut().split(np.zeros((len(y_train), 1)), y_train))
    n_splits = min(3, int(counts.min()))
    return list(
        StratifiedKFold(
            n_splits=n_splits,
            shuffle=True,
            random_state=SEED,
        ).split(np.zeros((len(y_train), 1)), y_train)
    )


def outer_train_indices(
    groups: np.ndarray,
    fold: int,
) -> np.ndarray:
    return np.flatnonzero(groups != groups[fold])


def score_candidate(
    spec: dict,
    X_train: np.ndarray,
    y_train: np.ndarray,
    splits: list[tuple[np.ndarray, np.ndarray]],
) -> float:
    truth: list[str] = []
    pred: list[str] = []
    for fit_idx, val_idx in splits:
        pipe = base_pipeline(clone(spec["estimator"]), spec["k_best"])
        try:
            pipe.fit(X_train[fit_idx], y_train[fit_idx])
            out = pipe.predict(X_train[val_idx])
        except Exception:
            return -2.0
        truth.extend(y_train[val_idx].tolist())
        pred.extend(np.asarray(out, dtype=str).tolist())
    if len(set(truth)) < 2 or len(set(pred)) < 2:
        return -1.0
    return float(matthews_corrcoef(truth, pred))


def select_spec(
    specs: list[dict],
    X_train: np.ndarray,
    y_train: np.ndarray,
    splits: list[tuple[np.ndarray, np.ndarray]],
) -> tuple[dict, float]:
    scored = []
    for idx, spec in enumerate(specs):
        score = score_candidate(spec, X_train, y_train, splits)
        # Prefer the simpler (earlier) candidate on an exact score tie.
        scored.append((score, -idx, spec))
    best = max(scored, key=lambda item: (item[0], item[1]))
    return best[2], best[0]


def describe_spec(spec: dict) -> dict:
    est = spec["estimator"]
    return {
        "family": spec["family"],
        "k_best": spec["k_best"],
        "class": type(est).__name__,
        "params": {
            k: v
            for k, v in est.get_params(deep=False).items()
            if k
            in {
                "n_neighbors",
                "weights",
                "metric",
                "C",
                "kernel",
                "gamma",
                "class_weight",
                "n_estimators",
                "max_depth",
                "min_samples_leaf",
                "max_features",
                "learning_rate",
                "subsample",
            }
        },
    }


def evaluate_fold(
    name: str,
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    fold: int,
    n_test: int,
    fast: bool,
) -> tuple[list[dict], dict]:
    grids = candidate_grids(fast=fast)
    train_idx = outer_train_indices(groups, fold)
    X_train, y_train = X[train_idx], y[train_idx]
    splits = inner_splits(y_train, groups[train_idx])
    records: list[dict] = []
    fold_selection = {"dataset": name, "fold": fold, "true": y[fold]}
    for family, specs in grids.items():
        spec, inner_mcc = select_spec(specs, X_train, y_train, splits)
        pipe = base_pipeline(clone(spec["estimator"]), spec["k_best"])
        pipe.fit(X_train, y_train)
        pred = str(pipe.predict(X[fold : fold + 1])[0])
        records.append(
            dict(
                dataset=name,
                fold=fold,
                true=y[fold],
                family=family,
                pred=pred,
                inner_mcc=inner_mcc,
                config=describe_spec(spec),
            )
        )
        fold_selection[family] = {
            "inner_mcc": inner_mcc,
            "config": describe_spec(spec),
        }
    print(
        f"{name} fold {fold + 1}/{n_test} "
        + " ".join(f"{r['family']}={r['pred']}" for r in records),
        flush=True,
    )
    return records, fold_selection


def evaluate_task(
    name: str,
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    *,
    jobs: int,
    n_test: int,
    fast: bool,
) -> tuple[list[dict], list[dict]]:
    output = Parallel(n_jobs=jobs, backend="loky")(
        delayed(evaluate_fold)(name, X, y, groups, fold, n_test, fast)
        for fold in range(n_test)
    )
    records = [record for fold_records, _ in output for record in fold_records]
    selections = [selection for _, selection in output]
    return records, selections


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="*", default=None)
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--output", type=Path, default=RUN)
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--extra-refs", action="store_true")
    parser.add_argument(
        "--verified-extra-refs",
        action="store_true",
        help="use only source-traceable same-assay references",
    )
    parser.add_argument(
        "--verified-extra-cutoff",
        type=float,
        default=7.0,
        help="documented pChEMBL cutoff for verified same-assay references",
    )
    parser.add_argument("--fast", action="store_true")
    args = parser.parse_args()
    if args.extra_refs:
        parser.error(
            "--extra-refs is disabled; use --verified-extra-refs for "
            "source-traceable same-assay records."
        )

    logging.basicConfig(level=logging.ERROR)
    started = time.time()
    manifest = json.loads(args.manifest.read_text())
    measurements = json.loads(
        (ROOT / "data/improvement/paper8/measurements.json").read_text()
    )
    wanted = set(args.datasets or [item["dataset"] for item in manifest])
    all_records: list[dict] = []
    all_selections: list[dict] = []

    for item in manifest:
        name = item["dataset"]
        if name not in wanted:
            continue
        X, y, groups = load_task(ROOT / item["path"])
        if item.get("n") is not None and len(y) != item["n"]:
            raise ValueError(f"Row-count mismatch for {name}")
        n_test = len(y)
        reference_audit = None
        if args.verified_extra_refs:
            frame_smiles = pd.read_csv(ROOT / item["path"])["canonical_smiles"]
            X, y, groups, reference_audit = append_verified_extra_refs(
                name,
                X,
                y,
                groups,
                frame_smiles,
                measurements.get(name, {}),
                cutoff=args.verified_extra_cutoff,
            )
        records, selections = evaluate_task(
            name,
            X,
            y,
            np.asarray(groups),
            jobs=args.jobs,
            n_test=n_test,
            fast=args.fast,
        )
        all_records.extend(records)
        all_selections.extend(selections)
        write_json(args.output / f"{name}.json", records)
        if reference_audit is not None:
            print(
                f"{name}: appended {reference_audit['retained']} verified "
                "same-assay references",
                flush=True,
            )

    predictions = pd.DataFrame(
        [
            {
                "dataset": r["dataset"],
                "fold": r["fold"],
                "true": r["true"],
                "family": r["family"],
                "pred": r["pred"],
                "inner_mcc": r["inner_mcc"],
                "config": json.dumps(r["config"], sort_keys=True),
            }
            for r in all_records
        ]
    )
    predictions.to_csv(args.output / "predictions.csv", index=False)

    metrics = []
    for (dataset, family), frame in predictions.groupby(["dataset", "family"], sort=True):
        metrics.append(
            {
                "dataset": dataset,
                "family": family,
                "n": len(frame),
                "mcc": float(matthews_corrcoef(frame["true"], frame["pred"])),
                "accuracy": float((frame["true"] == frame["pred"]).mean()),
            }
        )
    metrics_df = pd.DataFrame(metrics)
    metrics_df.to_csv(args.output / "metrics.csv", index=False)
    best = (
        metrics_df.sort_values(["dataset", "mcc", "family"], ascending=[True, False, True])
        .groupby("dataset", as_index=False)
        .first()
        .rename(columns={"family": "best_family", "mcc": "best_mcc"})
    )
    best.to_csv(args.output / "best_per_task.csv", index=False)
    write_json(
        args.output / "summary.json",
        {
            "status": "complete",
            "protocol": {
                "outer": "leave-one-molecule-group-out",
                "inner": (
                    "stratified group k-fold on outer training only when exact "
                    "canonical duplicates exist; otherwise stratified k-fold; "
                    "LOO when a class is singleton"
                ),
                "seed": SEED,
                "families": sorted(predictions["family"].unique().tolist()),
                "features": "26 RDKit descriptors + 167 MACCS bits",
            "extra_refs": False,
            "verified_extra_refs": args.verified_extra_refs,
            "verified_extra_cutoff": args.verified_extra_cutoff,
            "fast_grid": args.fast,
            },
            "elapsed_seconds": round(time.time() - started, 2),
            "metrics": metrics,
            "best_per_task": best.to_dict(orient="records"),
        },
    )
    write_json(args.output / "selections.json", all_selections)
    print(best.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
