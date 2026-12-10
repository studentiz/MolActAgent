# The measurements and where they came from

An assay is a biological test with its own conditions and way of measuring a result. The files here keep separate experiments separate: when MolActAgent assesses one compound, its references come from the same experiment. The table below uses the original file names and source-record IDs so readers can trace each experiment back to its public record.

| Dataset file | Assay described by the source record | Assay ID | Active / inactive |
|---|---|---|---:|
| `CHEMBL5727467.csv` | Human dopamine D2 receptor functional activity | CHEMBL5734737 | 3 / 4 |
| `CHEMBL1137856.csv` | IKr potassium-channel inhibition | CHEMBL827807 | 11 / 38 |
| `CHEMBL1136294.csv` | Human PPARγ in-vitro binding affinity | CHEMBL759453 | 8 / 12 |
| `CHEMBL1136170.csv` | Human PPARγ in-vitro binding affinity | CHEMBL759452 | 8 / 9 |
| `CHEMBL1134689.csv` | Binding affinity at cloned human μ-opioid receptor | CHEMBL757823 | 17 / 7 |
| `CHEMBL3393026.csv` | Human μ-opioid receptor ligand-displacement assay | CHEMBL3395052 | 8 / 7 |
| `CHEMBL1131001.csv` | Human erythrocyte acetylcholinesterase inhibition | CHEMBL644099 | 4 / 2 |
| `BSLT16.csv` | Brine-shrimp lethality classification | Source-study assay | 6 / 10 |

ChEMBL is a public database of chemical structures and measured activity data. The IDs in the table are catalog numbers for locating source records; they are not activity scores. `data/measurements.json` links each row to its source molecule, measurement type, units and value.

For eligible ChEMBL measurements, pChEMBL is the negative base-10 logarithm of potency expressed in molar units. This transformation puts measurements on a common scale: larger values correspond to stronger measured potency. In this example, a value of 7 or higher is labeled active; a value below 7 is labeled inactive. The cutoff is part of this example's data definition. A pChEMBL value of 7 corresponds to 100 nM for the measurement types included in this field. See the [ChEMBL explanation of pChEMBL](https://chembl.gitbook.io/chembl-interface-documentation/frequently-asked-questions/chembl-data-questions). The brine-shrimp test uses the labels recorded in its source study.

## Why the experiments are separate

The two PPARγ datasets come from distinct experiment records and remain separate reference pools. The CHEMBL3393026 source notes have conflicting receptor descriptions; the mapped activity records identify the human μ-opioid receptor experiment used here. Labels from these records should not be generalized to other receptor types or experimental conditions.

## How each compound is assessed

The row order in each CSV defines the assessment order. One compound's measured result is hidden while MolActAgent assesses it; the other rows from the same CSV are the available reference examples. The hidden result is used only afterward to score the prediction. The reproduction checks file hashes, compound counts, result counts, row order and hidden-compound identity before computing results.

The brine-shrimp measurements and their source are described in the [source and experiment notes](../provenance/chembl-source-assays.md) and the repository’s [data attributions](../../../../data/SOURCES.md).
