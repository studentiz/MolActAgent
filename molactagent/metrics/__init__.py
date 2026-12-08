"""Classification metrics and comparison tables.

:class:`ClassificationReport` exposes named metrics along with table,
dictionary and DataFrame exports. Use :func:`format_comparison_table`
to compare several classifiers.
"""

from .classification import (
    ClassificationReport,
    binary_classification_metrics,
    classification_metrics,
)
from .tables import format_comparison_table

__all__ = [
    "ClassificationReport",
    "classification_metrics",
    "binary_classification_metrics",
    "format_comparison_table",
]
