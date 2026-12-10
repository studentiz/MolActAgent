# ChEMBL source and assay mapping

The seven ChEMBL task tables retain the source document identifiers used for the compounds. The associated activity records identify the specific assay, measured endpoint and value used for each label.

| Task table | Source document | Assay used for this task | Label agreement |
|---|---|---|---:|
| CHEMBL5727467 | CHEMBL5727467 | CHEMBL5734737 | 7/7 |
| CHEMBL1137856 | CHEMBL1137856 | CHEMBL827807 | 49/49 |
| CHEMBL1136294 | CHEMBL1136294 | CHEMBL759453 | 20/20 |
| CHEMBL1136170 | CHEMBL1136170 | CHEMBL759452 | 17/17 |
| CHEMBL1134689 | CHEMBL1134689 | CHEMBL757823 | 24/24 |
| CHEMBL3393026 | CHEMBL3393026 | CHEMBL3395052 | 15/15 |
| CHEMBL1131001 | CHEMBL1131001 | CHEMBL644099 | 6/6 |

The supplied task tables contain all reference molecules used in the evaluation. No additional compounds from another dataset are added to any fold. For each held-out molecule, the task's own remaining rows are the only reference pool. The continuous ChEMBL measurements are included to document the original records; only training-fold measurements are available when building a prediction.

The CHEMBL3393026 source description contains a receptor-name discrepancy. Its mapped activity records and assay identifier correspond to human μ-opioid receptor binding. This task is evaluated with the supplied labels and the assay mapping shown above; it is not combined with another receptor dataset.

See [`data/measurements.json`](../data/measurements.json) for row-level source activity and molecule identifiers, measured values, units and label agreement. The input checksums and class counts are in [`data/input_manifest.json`](../data/input_manifest.json).
