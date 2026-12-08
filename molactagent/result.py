"""Typed wrappers around per-sample classification results.

The result wrapper exposes verdicts, confidence and evidence through named
properties. The original record is available through ``raw`` and
:meth:`ClassificationResult.to_dict`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable

import numpy as np

__all__ = [
    "DriverEntry",
    "ClassificationResult",
    "wrap_result",
]


# ── per-driver record ────────────────────────────────────────────────


@dataclass(frozen=True)
class DriverEntry:
    """One entry in a per-tuple ``key_drivers`` list, attribute-accessible.

    Mirrors the schema produced by the LLM and validated in
    :func:`molactagent.agent.MolActAgent._check_tuple` / ``_finalize_tuple``:

    - ``feature``        : the discriminative feature this driver cites
    - ``favored_class``  : which candidate class this feature pushes toward
                           (always one of the tuple's ``candidate_classes``)
    - ``strength``       : the LLM's stated decisiveness, clamped to [0, 1]
    - ``test_value``     : the test sample's value on this feature
    - ``favored_value``  : the favoured class's reference value on this feature
    - ``why``            : the LLM's one-sentence justification

    Frozen because driver records are immutable evidence — the engine
    never mutates them after :meth:`_finalize_tuple` returns.
    """

    feature: str
    favored_class: str
    strength: float
    test_value: float | None
    favored_value: float | None
    why: str

    @classmethod
    def from_dict(cls, d: dict) -> "DriverEntry":
        # Defensive coercion — the wrapper layer must accept every
        # variant the engine has ever produced, including legacy
        # records cached from older versions where some fields might
        # be missing or string-typed.
        def _num(v):
            try:
                return float(v) if v is not None else None
            except (TypeError, ValueError):
                return None

        return cls(
            feature=str(d.get("feature", "")),
            favored_class=str(d.get("favored_class", "")),
            strength=float(d.get("strength", 0.0) or 0.0),
            test_value=_num(d.get("test_value")),
            favored_value=_num(d.get("favored_value")),
            why=str(d.get("why", "")),
        )


# ── classification result ────────────────────────────────────────────


@dataclass
class ClassificationResult:
    """Attribute-accessible wrapper around a per-sample classification dict.

    The underlying dict is exactly what
    :func:`molactagent.agent.MolActAgent.predict_one` returns when
    ``task='classification'``. See ``docs/design.md`` §18.5 for the
    canonical schema.
    """

    raw: dict[str, Any]

    # ── identity ────────────────────────────────────────────────────

    @property
    def test_index(self) -> Any:
        """Position of this test sample in the input matrix.

        Defaults to ``None`` for results assembled outside the normal
        per-sample loop (e.g. dummy refusal records).
        """
        return self.raw.get("test_index")

    @property
    def task(self) -> str:
        return self.raw.get("task", "classification")

    # ── verdict ─────────────────────────────────────────────────────

    @property
    def label(self) -> str:
        """The predicted class name (or ``"Inconclusive"``).

        Note: even when the verdict is ``"Inconclusive"`` the
        :attr:`proba` distribution is still meaningful — it carries
        the per-class weighted votes that the aggregator was unable
        to resolve into a unique winner.
        """
        return self.raw.get("final_label", "Inconclusive")

    @property
    def confidence(self) -> float:
        """Calibrated confidence in ``[0, 1]``.

        This is the witness-layer calibration from §18.2 of
        ``docs/design.md``: ``margin × sample-size × coverage``. It
        is **not** the same as ``max(self.proba)`` — see
        :attr:`proba` for that.
        """
        return float(self.raw.get("confidence", 0.0) or 0.0)

    @property
    def candidate_classes(self) -> list[str]:
        """The classes the adaptive top-M selector kept "in contention"
        for this sample. May be a strict subset of the agent's
        ``classes_``."""
        return list(self.raw.get("candidate_classes") or [])

    # ── probability distribution ────────────────────────────────────

    def proba(
        self, classes: Iterable[str] | None = None,
    ) -> dict[str, float]:
        """Per-class probabilities derived from the weighted vote tally.

        For each candidate class the probability is its weighted-vote
        share of the per-class weighted total:
        ``proba[c] = vote_summary['per_class'][c]['weighted'] / sum_of_weighted``.

        Classes outside the candidate set always get probability
        ``0`` — this is the faithful representation of "the agent did
        not consider this class for this sample". Callers who want a
        full-class vector can pass ``classes=`` to control the order
        and pad with zeros for classes the agent never saw at fit
        time.

        When the aggregator returned ``Inconclusive`` because no
        single class won decisively but votes were cast, the
        normalised weighted votes are still returned. When **no**
        decisive votes were cast (e.g. every tuple returned
        ``Unknown``), the distribution falls back to uniform over
        the candidate classes — which is the maximally-honest "no
        information" prior.
        """
        vs = self.raw.get("vote_summary") or {}
        per_class = vs.get("per_class") or {}
        target_classes = (
            list(classes) if classes is not None else self.candidate_classes
        )

        # Sum of weighted votes across the candidate classes the
        # engine actually saw (not the user-supplied ``classes``
        # argument — we want the denominator to match the evidence).
        weights: dict[str, float] = {
            cls: float((per_class.get(cls) or {}).get("weighted", 0.0) or 0.0)
            for cls in self.candidate_classes
        }
        total = sum(weights.values())

        if total <= 1e-12 and self.candidate_classes:
            # No decisive evidence anywhere → uniform over the
            # candidate set. Classes outside the candidate set still
            # get 0.
            uniform_p = 1.0 / len(self.candidate_classes)
            uniform = {cls: uniform_p for cls in self.candidate_classes}
            return {cls: float(uniform.get(cls, 0.0)) for cls in target_classes}

        if not target_classes:
            return {}

        # By the time we reach this branch ``total > 1e-12`` (the
        # zero-total case was handled by the uniform-fallback
        # short-circuit above). Dividing by ``total`` directly is
        # safe; we don't carry the redundant ``if total > 0`` guard.
        out: dict[str, float] = {}
        for cls in target_classes:
            w = weights.get(cls, 0.0)
            out[cls] = w / total
        return out

    def proba_vector(self, classes: list[str]) -> np.ndarray:
        """The :meth:`proba` distribution as a fixed-order numpy vector.

        Used by :class:`molactagent.estimators.MolActAgentClassifier`
        to assemble the ``(n_test, n_classes)`` matrix that
        scikit-learn's ``predict_proba`` contract expects.
        """
        d = self.proba(classes=classes)
        return np.array([d[c] for c in classes], dtype=float)

    # ── evidence accessors ─────────────────────────────────────────

    @property
    def vote_summary(self) -> dict[str, Any]:
        return dict(self.raw.get("vote_summary") or {})

    @property
    def confidence_basis(self) -> dict[str, Any]:
        """The decomposed confidence score (margin / sample-size /
        coverage components plus a human-readable rationale).

        Schema documented in ``docs/design.md`` §18.2.
        """
        return dict(self.raw.get("confidence_basis") or {})

    @property
    def reason(self) -> str:
        return str(self.raw.get("reason", ""))

    @property
    def supporting_evidence(self) -> str:
        return str(self.raw.get("supporting_evidence", ""))

    @property
    def opposing_evidence(self) -> str:
        return str(self.raw.get("opposing_evidence", ""))

    @property
    def uncertainty(self) -> str:
        return str(self.raw.get("uncertainty", ""))

    @property
    def driver_attribution(self) -> list[dict[str, Any]]:
        """Aggregated per-feature driver attribution across all tuples."""
        return list(self.raw.get("driver_attribution") or [])

    @property
    def key_features_per_class(self) -> dict[str, list[str]]:
        return dict(self.raw.get("key_features_per_class") or {})

    @property
    def tuple_results(self) -> list[dict[str, Any]]:
        return list(self.raw.get("tuple_results") or [])

    @property
    def reference_info(self) -> dict[str, Any]:
        return dict(self.raw.get("reference_info") or {})

    @property
    def test_feature_values(self) -> dict[str, float]:
        return dict(self.raw.get("test_feature_values") or {})

    @property
    def drivers(self) -> list[DriverEntry]:
        """Flat list of driver entries from the FIRST tuple.

        For multi-tuple aggregation use :attr:`driver_attribution`
        instead — that's the version that's been cross-tuple
        weighted. ``drivers`` here is a quick accessor for the simple
        common case where M=2 and there is exactly one tuple to
        introspect.
        """
        if not self.tuple_results:
            return []
        first_drivers = self.tuple_results[0].get("key_drivers") or []
        return [DriverEntry.from_dict(d) for d in first_drivers]

    # ── interop ────────────────────────────────────────────────────

    def to_dict(self) -> dict[str, Any]:
        """Return the underlying raw dict (engine wire format).

        Returned dict is a shallow copy — mutating its top level does
        not mutate this wrapper, but mutating nested containers does.
        Callers who need full isolation should ``copy.deepcopy`` the
        result.
        """
        return dict(self.raw)

    def __repr__(self) -> str:
        return (
            f"ClassificationResult(label={self.label!r}, "
            f"confidence={self.confidence:.3f}, "
            f"candidates={self.candidate_classes})"
        )


# ── factory ──────────────────────────────────────────────────────────


def wrap_result(raw: dict[str, Any]) -> ClassificationResult:
    """Wrap a classification result, including records without a task field."""
    if raw.get("task") not in (None, "classification"):
        raise ValueError("Expected a classification result.")
    return ClassificationResult(raw=raw)
