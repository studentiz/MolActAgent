<p align="center"><img src="docs/assets/logo.svg" alt="MolActAgent project mark" width="76" height="76"></p>

# MolActAgent

**MolActAgent is an open-source AI tool for prioritizing compounds for bioactivity testing.** It assesses candidate structures against measured active and inactive compounds from the same assay. The report shows the decision, the measured references and the model's reasoning. It also records why a result is inconclusive.

[![Release 0.9.0](https://img.shields.io/badge/release-0.9.0-20553d)](https://github.com/studentiz/MolActAgent/releases/tag/v0.9.0)
[![Software license MIT](https://img.shields.io/badge/license-MIT-37483f)](LICENSE)
[![Tests](https://github.com/studentiz/MolActAgent/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/studentiz/MolActAgent/actions/workflows/tests.yml)

[Replay the default profile](#replay-the-example-offline) · [Previous cell-assay report](https://studentiz.github.io/MolActAgent/cell-assay.html) · [Tutorial](docs/tutorial.md) · [Design](docs/design.md) · [Project site and film](https://studentiz.github.io/MolActAgent/)

<a name="start-here"></a>
<a name="quick-start-with-smiles"></a>

## Quick start

### See the recorded cell-assay result

The earlier `adaptive` profile was used for this retrospective cell-assay example. It uses seven measured compounds as references and four candidate structures as inputs. MolActAgent predicted Q2 and Q4 as active. The candidate measurements were held back from the model and checked against the predictions afterward. In the example report, Q2 links to the measured active R2 and inactive R5. [View Q2 in the report](https://studentiz.github.io/MolActAgent/cell-assay.html#compound-2) · [Case data and sources](examples/cell-assay)

<picture>
  <source media="(max-width: 672px)" srcset="docs/assets/assay-poster-mobile.png">
  <img src="docs/assets/assay-poster.png" alt="A retrospective cell assay with seven measured references and four candidates. Measured active R2 and inactive R5 provide a comparison for Q2. The recorded predictions put Q2 and Q4 on the shortlist.">
</picture>

### Installation

The example uses Git and Python 3.12 with the dependencies pinned in v0.9.0. The package supports Python 3.10–3.12.

```bash
git clone --branch v0.9.0 https://github.com/studentiz/MolActAgent.git
cd MolActAgent
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[chem]" -c examples/molecular/constraints.txt
molactagent --version
```

Run the examples from the `MolActAgent` folder. [Windows setup](docs/tutorial.md#install-the-example-environment)

<a name="reproduce-the-report-offline"></a>

### Replay the example offline

The default profile is `unified_v7_final_r5_noextra_two_votes`. This small public example uses synthetic labels and scripted replies to verify the default policy offline.

```bash
molactagent molecular \
  --reference examples/v7-voting/reference.csv \
  --test examples/v7-voting/query.csv \
  --id-column id \
  --replay examples/v7-voting/responses.json \
  --output-dir v7-voting-replay
```

`Q1` is prioritized as active with two of five active votes. `Q2` is classified as inactive with one active vote. Open `v7-voting-replay/report.html` and inspect `predictions.json` for the applied policy. [Read the tutorial](docs/tutorial.md#replay-a-complete-prediction) · [Default settings](docs/design.md#default-v7-profile)

<a name="start-with-your-own-assay"></a>
<a name="use-your-own-data"></a>

## Run MolActAgent on assay data

<a name="data-requirements"></a>

| File | Contents |
| --- | --- |
| `reference.csv` | `id,smiles,label` for experimentally measured compounds. Include both `active` and `inactive` under comparable assay conditions. |
| `query.csv` | `id,smiles` for the candidate structures. |
| `assay.txt` | The measured endpoint, units, assay conditions and rules for assigning each activity label. |

SMILES is a text representation of a compound's structure. Use unique IDs and keep results from different endpoints or protocols in separate runs. [Input preparation and optional measurement fields](docs/tutorial.md#use-your-own-data)

<a name="configuration"></a>
<a name="command-line-usage"></a>
<a name="run-a-live-prediction"></a>

Create a model configuration with `molactagent init-config --path llm_config.jsonc`. Fill in `api_key`, `base_url` and `model_name` for a compatible service. The service receives the assay description and selected compound data. [Model configuration](docs/tutorial.md#use-a-live-model)

```bash
molactagent molecular \
  --reference reference.csv --test query.csv \
  --id-column id --endpoint @assay.txt \
  --llm-config llm_config.jsonc \
  --record assay-responses.json --output-dir assay-output
```

<a name="read-the-chemistry-behind-the-decision"></a>

The command writes `assay-output/report.html` and `assay-output/predictions.json`. An inconclusive query returns exit code `4` and still produces both files. This command uses `unified_v7_final_r5_noextra_two_votes`. Write `--molecular-profile unified_v7_final_r5_noextra_two_votes` to pin the policy explicitly. [Live-run walkthrough and recovery](docs/tutorial.md#run-your-own-candidate-batch) · [Pairwise comparisons](docs/tutorial.md#pairwise-reference-profile)

<a name="run-the-same-assessment-from-python"></a>

The same molecular classifier is available as `MolecularClassifier` for scripts and notebooks. [Molecular Python example](docs/tutorial-reference.md#molecular-classifier)

## Quick start with numeric tables

The numeric-table engine accepts precomputed features and supports two or more classes. The bundled Iris example shows input validation, classification and report reading through the CLI and Python. [Iris walkthrough](docs/tutorial.md#iris-tutorial-for-numeric-tables) · [Numeric inputs and outputs](docs/tutorial-reference.md#numeric-table-inputs)

## Architecture

The molecular engine retrieves structurally similar references from both measured classes. A language model compares the candidate with those references in the context of the assay. MolActAgent checks the reply and cited reference IDs, then combines the usable judgments. The numeric engine builds comparisons from nearby feature rows and checks cited values before counting each class vote. [Design rationale](docs/design.md)

## When the evidence is inconclusive

The recorded CDK2 example shows how a missing comparison can leave a prediction inconclusive. [CDK2 report](https://studentiz.github.io/MolActAgent/cdk2-report.html) · [Worked example](docs/tutorial.md#optional-worked-example)

## Interactive chemical evidence reports

The saved-record viewer for numeric classifications shows evidence for and against the prediction alongside the original decision record. [Offline example and export guide](docs/reports.md#export-your-own-saved-classification)

<a name="whats-new-in-v082"></a>

## Documentation and development

- [Tutorial reference](docs/tutorial-reference.md) covers command options, Python interfaces and troubleshooting.
- [Report guide](docs/reports.md) explains molecular and numeric outputs.
- [Experimental regression](docs/experimental-regression.md) covers continuous numeric targets.
- [Changelog](CHANGELOG.md) records algorithm and compatibility changes by release.
- [Development and tests](docs/tutorial-reference.md#development-and-tests) · [Contributing](CONTRIBUTING.md)

## License

The software is available under the MIT license. The cell-assay and CDK2 examples document their ChEMBL sources and data terms. [Software license](LICENSE) · [Cell-assay data](examples/cell-assay) · [CDK2 data](examples/cdk2/README.md) · [Citation information](CITATION.cff)
