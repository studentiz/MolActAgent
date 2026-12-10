"""Validate additional reference labels against the original source assay.

Target identity or chemical similarity alone is not sufficient. This policy
accepts only traceable records from the original assay and endpoint type;
unverifiable or mixed-assay rows remain excluded from supervised references.
"""
from __future__ import annotations

import ast
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem


def same_assay_references(candidates, task_measurement, document_activities, *, cutoff):
    """Return verified candidate rows and explicit rejection counts.

    Original-fold structure exclusion remains the caller's responsibility.
    A cutoff must come from the task, not be guessed by this function.
    """
    required = {'canonical_smiles', 'class_label', 'pchembl_value', 'assay_chembl_id',
                'document_chembl_id', 'source_activity_ids'}
    missing = required - set(candidates.columns)
    if missing:
        return candidates.iloc[0:0].copy(), {'untraceable_columns': len(candidates), 'missing_columns': sorted(missing)}
    assay = task_measurement.get('assay_chembl_id')
    document = task_measurement.get('document_chembl_id')
    if not assay or not document or cutoff is None or not np.isfinite(cutoff):
        return candidates.iloc[0:0].copy(), {'missing_task_assay_or_cutoff': len(candidates)}
    original_rows = task_measurement.get('rows', [])
    expected_types = {value for row in original_rows for value in row.get('standard_type', [])}
    expected_units = {value for row in original_rows for value in row.get('standard_units', [])}
    if len(expected_types) != 1 or len(expected_units) != 1:
        return candidates.iloc[0:0].copy(), {'ambiguous_original_endpoint': len(candidates)}
    by_id = {int(row['activity_id']): row for row in document_activities if row.get('activity_id') is not None}
    kept, rejected = [], Counter()
    for index, candidate in candidates.iterrows():
        if candidate.get('assay_chembl_id') != assay or candidate.get('document_chembl_id') != document:
            rejected['different_or_missing_assay_document'] += 1
            continue
        try:
            ids = ast.literal_eval(str(candidate['source_activity_ids']))
            if not isinstance(ids, list) or not ids:
                raise ValueError('expected source activity ID list')
            records = [by_id[int(activity)] for activity in ids]
            mol = Chem.MolFromSmiles(str(candidate.canonical_smiles))
            if mol is None:
                raise ValueError('invalid candidate structure')
            canonical = Chem.MolToSmiles(mol)
            for row in records:
                source_mol = Chem.MolFromSmiles(row.get('canonical_smiles') or '')
                if (source_mol is None or Chem.MolToSmiles(source_mol) != canonical
                        or row.get('assay_chembl_id') != assay or row.get('document_chembl_id') != document
                        or row.get('standard_type') not in expected_types or row.get('standard_units') not in expected_units
                        or row.get('standard_relation') != '=' or row.get('pchembl_value') is None):
                    raise ValueError('source record does not match assay, structure or endpoint')
            observed = float(np.median([float(row['pchembl_value']) for row in records]))
            if not np.isfinite(observed) or not np.isclose(observed, float(candidate.pchembl_value), rtol=0, atol=1e-6):
                raise ValueError('candidate pChEMBL does not reconstruct from source records')
            inferred = 'active' if observed >= cutoff else 'inactive'
            if candidate.class_label != inferred:
                raise ValueError('candidate label disagrees with task cutoff')
        except (ValueError, TypeError, SyntaxError, KeyError, OverflowError):
            rejected['invalid_or_incompatible_source_record'] += 1
            continue
        kept.append(index)
    return candidates.loc[kept].copy(), dict(rejected)


def load_document_activities(path):
    """Load and hash a complete ChEMBL source-document snapshot."""
    path = Path(path)
    snapshot = json.loads(path.read_text(encoding="utf-8"))
    activities = snapshot.get("activities")
    metadata = snapshot.get("page_meta", {})
    if not isinstance(activities, list):
        raise ValueError(f"Missing activities in {path}")
    if metadata.get("next") is not None or len(activities) != metadata.get("total_count"):
        raise ValueError(f"Incomplete source snapshot in {path}")
    return activities, hashlib.sha256(path.read_bytes()).hexdigest()


def eligible_same_assay_references(
    candidates,
    task_measurement,
    document_path,
    *,
    cutoff,
    original_constitutions,
    candidate_path=None,
):
    """Return traceable same-assay references and a complete provenance audit.

    A candidate can enter supervised evidence only when its activity IDs,
    structure, assay, document, endpoint, units, value and cutoff-derived label
    all reconstruct from the original source document. Records overlapping the
    original task by constitution are excluded so they cannot leak an outer-test
    molecule into a reference panel.
    """
    activities, document_sha256 = load_document_activities(document_path)
    verified, rejected = same_assay_references(
        candidates,
        task_measurement,
        activities,
        cutoff=cutoff,
    )
    before_overlap = len(verified)
    if before_overlap:
        verified = verified[
            [
                Chem.MolToSmiles(Chem.MolFromSmiles(smiles), isomericSmiles=False)
                not in original_constitutions
                for smiles in verified["canonical_smiles"]
            ]
        ].copy()
    audit = {
        "policy": "source-traceable same-assay references only",
        "candidate_path": str(candidate_path or Path(document_path).with_name(
            Path(document_path).name.replace("_activities.json", "_extra.csv")
        )),
        "document_path": str(document_path),
        "document_sha256": document_sha256,
        "label_cutoff": float(cutoff),
        "input": len(candidates),
        "assay_verified": before_overlap,
        "excluded_original_constitution": before_overlap - len(verified),
        "retained": len(verified),
        "rejection_reasons": rejected,
    }
    return verified, audit
