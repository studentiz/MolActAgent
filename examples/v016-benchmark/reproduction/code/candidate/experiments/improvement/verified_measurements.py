"""Check a same-assay potency sidecar against its source-document snapshot."""
import hashlib
import json
from pathlib import Path

import numpy as np
from rdkit import Chem


def verify_sidecar(root, dataset, frame, sidecar):
    assay, document = sidecar.get('assay_chembl_id'), sidecar.get('document_chembl_id')
    expected_type, expected_units = sidecar.get('standard_type'), sidecar.get('standard_units')
    cutoff = sidecar.get('label_cutoff')
    source_path, digest = sidecar.get('source_snapshot'), sidecar.get('source_snapshot_sha256')
    if not all((assay, document, expected_type, expected_units, source_path, digest)) or cutoff is None:
        raise ValueError(f'Incomplete source provenance for {dataset}.')
    path = Path(root) / source_path
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f'Source snapshot hash differs for {dataset}.')
    snapshot = json.loads(path.read_text())
    source_rows = snapshot['activities']
    metadata = snapshot.get('page_meta', {})
    expected_count = metadata.get('total_count', snapshot.get('source_total_count'))
    complete = snapshot.get('complete', metadata.get('next') is None)
    if not complete or len(source_rows) != expected_count:
        raise ValueError(f'Source snapshot is incomplete for {dataset}.')
    by_id = {int(r['activity_id']): r for r in source_rows if r.get('activity_id') is not None}
    by_structure = {}
    for r in source_rows:
        mol = Chem.MolFromSmiles(r.get('canonical_smiles') or '')
        if mol is not None:
            by_structure.setdefault(Chem.MolToSmiles(mol), []).append(r)
    rows = sidecar.get('rows', [])
    if len(rows) != len(frame):
        raise ValueError(f'Incomplete same-assay measurement sidecar for {dataset}.')
    output = {}
    for row, expected in zip(rows, frame.itertuples()):
        try:
            source = by_id[int(row['activity_id'])]
            mol = Chem.MolFromSmiles(source.get('canonical_smiles') or '')
            canonical = Chem.MolToSmiles(mol) if mol is not None else None
            source_ids = row.get('source_activity_ids')
            if isinstance(source_ids, list) and source_ids:
                source_rows_for_value = [by_id[int(activity_id)] for activity_id in source_ids]
            else:
                source_rows_for_value = [source]
            value = float(np.median([
                float(r['pchembl_value']) for r in source_rows_for_value
            ]))
            if (row.get('canonical_smiles') != expected.canonical_smiles
                    or row.get('class_label') != expected.class_label
                    or row.get('assay_chembl_id') != assay or source.get('assay_chembl_id') != assay
                    or source.get('document_chembl_id') != document or canonical != row['canonical_smiles']
                    or source.get('standard_type') != expected_type or source.get('standard_units') != expected_units
                    or any(r.get('standard_relation') != '=' for r in source_rows_for_value)
                    or not np.isfinite(value)
                    or not np.isclose(value, float(row['pchembl_value']), rtol=0, atol=1e-8)
                    or ('active' if value >= float(cutoff) else 'inactive') != expected.class_label
                    or canonical in output):
                raise ValueError('mismatch')
        except (ValueError, TypeError, KeyError, OverflowError):
            raise ValueError(f'Misaligned same-assay measurement for {dataset}.') from None
        output[canonical] = value
    return output
