# ChEMBL source-document activity snapshots

These JSON files are read-only snapshots of ChEMBL activity records for the
source documents of the eight paper tasks. They were fetched from the public
ChEMBL API on 2026-11-19.

The task CSV files contain the supplied binary labels. The snapshots are used
only to:

1. recover the measured continuous pChEMBL value for each supplied reference
   compound from the matching source assay;
2. record the source assay and activity identifiers; and
3. identify additional same-document, same-assay compounds for controlled
   extra-reference experiments.

Assay mapping used by `experiments/improvement/prepare_measurements.py`:

| Task | Source document | Matching assay | Supplied labels agree |
| --- | --- | --- | --- |
| CHEMBL5727467 | CHEMBL5727467 | CHEMBL5734737 | 7/7 |
| CHEMBL1137856 | CHEMBL1137856 | CHEMBL827807 | 49/49 |
| CHEMBL1136294 | CHEMBL1136294 | CHEMBL759453 | 20/20 |
| CHEMBL1136170 | CHEMBL1136170 | CHEMBL759452 | 17/17 |
| CHEMBL1134689 | CHEMBL1134689 | CHEMBL757823 | 24/24 |
| CHEMBL3393026 | CHEMBL3393026 | CHEMBL3395052 | 15/15 |
| CHEMBL1131001 | CHEMBL1131001 | CHEMBL644099 | 6/6 |

For `CHEMBL3393026`, the supplied description mentions ORL-1, but the supplied
labels match the document's mu-opioid binding assay exactly. The model and
measurement sidecar use the supplied labels and the matching mu-opioid assay;
the description mismatch is recorded rather than silently corrected.

The matching assay for `CHEMBL1131001` contains 11 additional compounds beyond
the six supplied task rows. They are in
`data/improvement/extra_refs/CHEMBL1131001_extra.csv` with their measured
pChEMBL values and source activity identifiers. No extra compounds were found
for the other tasks in their matching assays.

No target-row pChEMBL value is passed to a held-out prediction. The sidecar is
filtered to the outer training references for every fold.
