"""Calibration of classification confidence.

Use fold records from cross-validation or arrays of true labels, predicted
labels and confidence scores to compute a reliability curve and calibration
metrics.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass
class CalibrationReport:
    """Calibration metrics for a (predictions, confidences) pair.

    Attributes
    ----------
    n : int
        Number of samples with finite confidence. Inconclusive
        predictions count as incorrect.
    expected_calibration_error : float
        Weighted mean of ``|accuracy(bin) - mean_confidence(bin)|``
        across confidence bins. Lower is better. Range [0, 1].
    brier_score : float | None
        Mean squared error between confidence and correctness
        (1/0). Lower is better. Range [0, 1]. ``None`` when there
        are no usable samples.
    bin_centers : np.ndarray
        Midpoint of each confidence bin (length ``n_bins``).
    bin_accuracy : np.ndarray
        Accuracy within each bin.
    bin_confidence : np.ndarray
        Mean confidence within each bin.
    bin_count : np.ndarray
        Number of samples in each bin.
    """

    n: int
    expected_calibration_error: float
    brier_score: float | None
    bin_centers: np.ndarray
    bin_accuracy: np.ndarray
    bin_confidence: np.ndarray
    bin_count: np.ndarray

    def reliability_curve(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return ``(bin_centers, bin_accuracy, bin_confidence)``
        with empty bins masked out — handy for plotting."""
        mask = self.bin_count > 0
        return (
            self.bin_centers[mask],
            self.bin_accuracy[mask],
            self.bin_confidence[mask],
        )

    def summary(self) -> str:
        lines = [
            f"Calibration report (n={self.n})",
            "-" * 40,
            f"  ECE          : {self.expected_calibration_error:.4f}",
        ]
        if self.brier_score is not None:
            lines.append(f"  Brier score  : {self.brier_score:.4f}")
        lines.append("")
        lines.append(
            f"  Reliability curve ({int((self.bin_count > 0).sum())} "
            "non-empty bins):"
        )
        for c, acc, conf, n in zip(
            self.bin_centers, self.bin_accuracy,
            self.bin_confidence, self.bin_count,
        ):
            if n == 0:
                continue
            lines.append(
                f"    bin@{c:.2f}  n={int(n):>3d}  "
                f"acc={acc:.3f}  conf_mean={conf:.3f}  "
                f"|gap|={abs(acc - conf):.3f}"
            )
        return "\n".join(lines)


def confidence_calibration(
    y_true: list | np.ndarray | None = None,
    y_pred: list | np.ndarray | None = None,
    confidence: list[float] | np.ndarray | None = None,
    *,
    fold_records: list[dict[str, Any]] | None = None,
    bins: int = 10,
) -> CalibrationReport:
    """Compute a calibration report.

    Either pass three parallel arrays ``(y_true, y_pred, confidence)``
    or pass ``fold_records=`` (the per-fold list from
    :func:`molactagent.tl.loocv` / :func:`molactagent.tl.kfold_cv`).
    """
    if fold_records is not None:
        y_true = np.array(
            [r["true"] for r in fold_records], dtype=object,
        )
        y_pred = np.array(
            [r["pred"] for r in fold_records], dtype=object,
        )
        confidence = np.array(
            [r.get("confidence", 0.5) for r in fold_records], dtype=float,
        )
    else:
        if y_true is None or y_pred is None or confidence is None:
            raise ValueError(
                "Either pass fold_records= OR all three of "
                "y_true / y_pred / confidence."
            )
        y_true = np.asarray(y_true, dtype=object)
        y_pred = np.asarray(y_pred, dtype=object)
        confidence = np.asarray(confidence, dtype=float)

    n = len(y_true)
    if n == 0:
        return CalibrationReport(
            n=0,
            expected_calibration_error=0.0,
            brier_score=None,
            bin_centers=np.linspace(0.5 / bins, 1.0 - 0.5 / bins, bins),
            bin_accuracy=np.zeros(bins),
            bin_confidence=np.zeros(bins),
            bin_count=np.zeros(bins, dtype=int),
        )

    correct = np.array(
        [str(y_pred[i]) == str(label) for i, label in enumerate(y_true)],
        dtype=float,
    )

    # Ignore missing or non-finite confidence values before binning.
    finite_mask = np.isfinite(confidence)
    if finite_mask.sum() == 0:
        return CalibrationReport(
            n=0,
            expected_calibration_error=0.0,
            brier_score=None,
            bin_centers=np.linspace(0.5 / bins, 1.0 - 0.5 / bins, bins),
            bin_accuracy=np.zeros(bins),
            bin_confidence=np.zeros(bins),
            bin_count=np.zeros(bins, dtype=int),
        )

    confidence = confidence[finite_mask]
    correct = correct[finite_mask]

    edges = np.linspace(0.0, 1.0, bins + 1)
    centers = (edges[:-1] + edges[1:]) / 2

    bin_accuracy = np.zeros(bins)
    bin_confidence = np.zeros(bins)
    bin_count = np.zeros(bins, dtype=int)
    ece = 0.0
    for i in range(bins):
        # Half-open intervals; the last bin includes its right edge
        # so confidence==1.0 lands in the top bin instead of nowhere.
        if i < bins - 1:
            mask = (confidence >= edges[i]) & (confidence < edges[i + 1])
        else:
            mask = (confidence >= edges[i]) & (confidence <= edges[i + 1])
        bin_count[i] = int(mask.sum())
        if bin_count[i] == 0:
            continue
        bin_accuracy[i] = float(correct[mask].mean())
        bin_confidence[i] = float(confidence[mask].mean())
        ece += (bin_count[i] / len(confidence)) * abs(
            bin_accuracy[i] - bin_confidence[i]
        )

    # Confidence estimates the probability that the predicted label is correct.
    brier = float(np.mean((confidence - correct) ** 2))

    return CalibrationReport(
        n=int(len(confidence)),
        expected_calibration_error=float(ece),
        brier_score=brier,
        bin_centers=centers,
        bin_accuracy=bin_accuracy,
        bin_confidence=bin_confidence,
        bin_count=bin_count,
    )


def expected_calibration_error(
    y_true: list | np.ndarray | None = None,
    y_pred: list | np.ndarray | None = None,
    confidence: list[float] | np.ndarray | None = None,
    *,
    fold_records: list[dict[str, Any]] | None = None,
    bins: int = 10,
) -> float:
    """Convenience scalar — just the ECE number."""
    return confidence_calibration(
        y_true, y_pred, confidence,
        fold_records=fold_records, bins=bins,
    ).expected_calibration_error
