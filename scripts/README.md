# Additional scripts

These scripts support selected data-preparation and result-inspection tasks. For the usual compound-assessment workflow, start with the [MolActAgent tutorial](../docs/tutorial.md).

- `prepare_features.py` converts labeled SMILES into numeric molecular features.
- `run_loocv_metrics.py` evaluates a binary classification table with leave-one-molecule-out splits.
- `split_cox2.py` prepares a scaffold-based split for a COX-2 input table.
- `verify_molecular_examples.py` checks that included recorded examples replay correctly.

Keep the original assay inputs, settings and model responses with each assessment.
