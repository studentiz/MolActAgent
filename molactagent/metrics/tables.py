"""Multi-method classification comparison tables."""

from __future__ import annotations

from typing import Any

from .classification import ClassificationReport


def format_comparison_table(
    results: dict[str, ClassificationReport | dict[str, Any]],
) -> str:
    """Render a comparison of named classification reports.

    Values are :class:`ClassificationReport` instances or dictionaries
    with the same fields.
    """
    if not results:
        return "(no methods to compare)"

    coerced: dict[str, ClassificationReport] = {}
    for name, report in results.items():
        if isinstance(report, ClassificationReport):
            coerced[name] = report
        elif isinstance(report, dict):
            if "balanced_accuracy" not in report:
                raise ValueError(
                    f"Expected a classification report for method {name!r}."
                )
            coerced[name] = _classification_report_from_dict(report)
        else:
            raise TypeError(
                f"Unsupported report type for {name!r}: {type(report)}."
            )

    return _format_classification_table(coerced)


def _classification_report_from_dict(d: dict[str, Any]) -> ClassificationReport:
    return ClassificationReport(
        n_samples=int(d.get("n_samples", 0)),
        n_classes=int(d.get("n_classes", 2)),
        accuracy=float(d.get("accuracy", 0.0)),
        balanced_accuracy=float(d.get("balanced_accuracy", 0.0)),
        mcc=float(d.get("mcc", 0.0)),
        macro_f1=float(d.get("macro_f1", 0.0)),
        unknown_rate=float(d.get("unknown_rate", 0.0)),
        confusion_matrix=d.get("confusion_matrix") or [],
        class_labels=list(d.get("class_labels") or []),
        positive_class=d.get("positive_class"),
        negative_class=d.get("negative_class"),
        precision_pos=d.get("precision_pos"),
        recall_pos=d.get("recall_pos"),
        f1_pos=d.get("f1_pos"),
        precision_neg=d.get("precision_neg"),
        recall_neg=d.get("recall_neg"),
        f1_neg=d.get("f1_neg"),
        specificity_neg=d.get("specificity_neg"),
        roc_auc=d.get("roc_auc"),
        pr_auc=d.get("pr_auc"),
        tp=d.get("tp"), tn=d.get("tn"),
        fp=d.get("fp"), fn=d.get("fn"),
        unknown=d.get("unknown"),
    )


# ── classification table (binary-flavoured) ─────────────────────────


def _format_classification_table(
    results: dict[str, ClassificationReport],
) -> str:
    """Fixed-width comparison table — exactly matches the legacy
    ``format_metrics_table`` output."""
    methods = list(results.keys())
    metric_keys = [
        "balanced_accuracy", "accuracy", "mcc", "macro_f1",
        "f1_pos", "f1_neg", "precision_pos", "recall_pos",
        "precision_neg", "recall_neg", "specificity_neg",
        "roc_auc", "pr_auc", "unknown_rate",
    ]
    labels = [
        "Bal Acc", "Accuracy", "MCC", "Macro F1",
        "F1 (Pos)", "F1 (Neg)", "Prec (Pos)", "Recall (Pos)",
        "Prec (Neg)", "Recall (Neg)", "Specificity",
        "ROC AUC", "PR AUC", "Unknown rate",
    ]

    col_w = max(11, max(len(m) for m in methods) + 2)
    label_w = 16

    def _fmt(v):
        if v is None:
            return f"{'—':>{col_w}s}"
        return f"{v:>{col_w}.3f}"

    sep = "-" * (label_w + col_w * len(methods))
    lines = [sep]
    lines.append(
        f"{'Metric':<{label_w}s}"
        + "".join(f"{m:>{col_w}s}" for m in methods)
    )
    lines.append(sep)

    for key, label in zip(metric_keys, labels):
        row = f"{label:<{label_w}s}"
        for m in methods:
            row += _fmt(getattr(results[m], key, None))
        lines.append(row)
    lines.append(sep)

    # Confusion-matrix breakdown only emitted if at least one method
    # is binary (i.e. has populated TP/TN/FP/FN).
    have_binary = any(r.tp is not None for r in results.values())
    if have_binary:
        lines.append("Confusion matrix (TP / FP / FN / TN  + Unknown):")
        for m in methods:
            r = results[m]
            if r.tp is None:
                continue
            lines.append(
                f"  {m:<14s}  TP={r.tp:>2d}  FP={r.fp:>2d}  "
                f"FN={r.fn:>2d}  TN={r.tn:>2d}  Unk={r.unknown:>2d}"
                f"  (n={r.n_samples})"
            )
    return "\n".join(lines)
