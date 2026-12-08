<p align="center"><img src="docs/assets/logo.svg" alt="MolActAgent project mark" width="76" height="76"></p>

# MolActAgent

**MolActAgent helps chemistry researchers decide which compounds to test next when activity data is limited.** It uses the measurements you already have to suggest a shortlist and shows which measured compounds support each recommendation.

[![Release 0.9.1](https://img.shields.io/badge/release-0.9.1-20553d)](https://github.com/studentiz/MolActAgent/releases/tag/v0.9.1)
[![Software license MIT](https://img.shields.io/badge/license-MIT-37483f)](LICENSE)
[![Tests](https://github.com/studentiz/MolActAgent/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/studentiz/MolActAgent/actions/workflows/tests.yml)

[Project site](https://studentiz.github.io/MolActAgent/) · [Use your own assay data](#run-molactagent-on-assay-data) · [Tutorial](docs/tutorial.md) · [Design rationale](docs/design.md)

## Why it matters

Early measurements can guide the next round of testing while much of the chemistry is still unexplored. In drug discovery, natural-product research and studies of newly synthesized compounds, that can help you make better use of limited samples and assay time.

An inactive compound on the shortlist costs an assay slot. A genuinely active compound left off the shortlist may never get tested. MolActAgent gives more weight to keeping promising candidates under consideration, so you can review the evidence before committing resources. [Rationale for the decision rule](docs/design.md#default-v7-profile)

## How it works

MolActAgent starts with your candidate structures and compounds measured as active or inactive under comparable assay conditions. For each candidate, it finds structurally related compounds from both groups. A language model reviews the similarities and differences for your assay. MolActAgent combines several judgments and reports the recommendation, the measurements behind it and any inconclusive results.

A conventional supervised classifier fits a model to labeled compounds and uses the fitted model to predict new ones. MolActAgent builds a comparison for each candidate from the measurements you supply, then asks an existing language model to judge it. The report lets you trace that specific judgment back to the measured compounds. [Full design rationale](docs/design.md) · [How to read a report](docs/reports.md)

<a name="start-here"></a>
<a name="quick-start-with-smiles"></a>

## Installation

Use Git and Python 3.12 for the pinned release setup. The package supports Python 3.10–3.12.

```bash
git clone --branch v0.9.1 https://github.com/studentiz/MolActAgent.git
cd MolActAgent
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[chem]" -c examples/molecular/constraints.txt
molactagent --version
```

[Windows setup](docs/tutorial.md#2-installing-molactagent)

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

The same molecular classifier is available as `MolecularClassifier` for scripts and notebooks. [Python interface](docs/tutorial-reference.md#molecular-classifier)

## Numeric feature tables

MolActAgent also supports classification from precomputed numeric features, with two or more classes. [Numeric inputs and outputs](docs/tutorial-reference.md#numeric-table-inputs) · [Report guide](docs/reports.md#reports-from-numeric-tables)

## Documentation and development

- [Tutorial reference](docs/tutorial-reference.md) covers command options, Python interfaces and troubleshooting.
- [Report guide](docs/reports.md) explains molecular and numeric outputs.
- [Experimental regression](docs/experimental-regression.md) covers continuous numeric targets.
- [Changelog](CHANGELOG.md) records algorithm and compatibility changes by release.
- [Development and tests](docs/tutorial-reference.md#development-and-tests) · [Contributing](CONTRIBUTING.md)

## License

The software is available under the MIT license. [Software license](LICENSE) · [Citation information](CITATION.cff)
