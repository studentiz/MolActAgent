"""Load non-target assay measurements from the source-document snapshots.

These values are supporting properties, never the target label.  The target
assay's pChEMBL values are already handled separately by the measurement
sidecar and are deliberately excluded here.
"""

from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DOCS = ROOT / "data/improvement/chembl_documents"

# Names are intentionally explicit so the LLM cannot mistake them for the
# target assay.  Gamma binding/transactivation is excluded because it is too
# close to the supplied PPAR-gamma target label.
AUX_ASSAYS: dict[str, dict[str, str]] = {
    "CHEMBL1136170": {
        "PPARalpha_binding": "CHEMBL764508",
        "PPARdelta_binding": "CHEMBL759405",
    },
    "CHEMBL1136294": {
        "PPARalpha_binding": "CHEMBL765405",
        "PPARdelta_binding": "CHEMBL759296",
    },
    "CHEMBL1134689": {
        "delta_opioid_binding": "CHEMBL750413",
        "kappa_opioid_binding": "CHEMBL751990",
    },
    "CHEMBL3393026": {
        "ORL1_binding": "CHEMBL3395051",
    },
    "CHEMBL1131001": {
        "BChE_IC50": "CHEMBL651303",
    },
}


def load_auxiliary(dataset: str) -> dict[str, dict[str, float]]:
    mapping = AUX_ASSAYS.get(dataset, {})
    path = DOCS / f"{dataset}_activities.json"
    if not mapping or not path.exists():
        return {}
    activities = json.loads(path.read_text()).get("activities", [])
    by_assay = {assay_id: name for name, assay_id in mapping.items()}
    result: dict[str, dict[str, float]] = {}
    for activity in activities:
        name = by_assay.get(activity.get("assay_chembl_id"))
        smiles = activity.get("canonical_smiles")
        value = activity.get("pchembl_value")
        if name is None or smiles is None or value is None:
            continue
        try:
            result.setdefault(str(smiles), {})[name] = float(value)
        except (TypeError, ValueError):
            continue
    return result


def describe_auxiliary(
    dataset: str,
    values: dict[str, float] | None,
    *,
    empty: str = "none supplied",
) -> str:
    if not values:
        return empty
    names = AUX_ASSAYS.get(dataset, {})
    parts = [
        f"{name}={value:.3f}"
        for name, value in values.items()
        if name in names
    ]
    return "; ".join(parts) if parts else empty
