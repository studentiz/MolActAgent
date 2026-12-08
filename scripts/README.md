# Development and evaluation scripts

Use the [tutorial](../docs/tutorial.md) to run MolActAgent on assay data.
The [Python reference](../docs/tutorial-reference.md#python-interfaces) describes
the supported classification and evaluation interfaces.

- `verify_molecular_examples.py` replays the public molecular recordings offline.
- `prepare_features.py` converts a labeled SMILES table into numeric features.
- `run_loocv_metrics.py` runs leave-one-out evaluation for a labeled classification dataset.
- `split_cox2.py` prepares a scaffold-based split for a local COX-2 input table.

Use input files you are authorized to share. Model configuration and
generated evidence should be kept with the corresponding analysis.
