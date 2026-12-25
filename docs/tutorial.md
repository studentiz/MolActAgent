# MolActAgent tutorial

MolActAgent helps chemists choose compounds for follow-up testing when only a few results are available. An assay is a biological test with a stated target, procedure and rule for interpreting activity. A reference is a compound already measured in that test; a candidate is a compound whose result is not yet known. MolActAgent compares each candidate with measured compounds from the same test and shows the evidence behind its active or inactive assessment.

- [Prepare your own assay data](#use-your-own-data)
- [See a worked cell-assay example](https://studentiz.github.io/MolActAgent/cell-assay.html)
- [Try the offline example](#replay-a-complete-prediction)
- [Run a live prediction on assay data](#run-a-live-molecular-prediction)
- [Use pairwise references](#pairwise-reference-profile)
- [Follow a worked compound assessment](#follow-a-compound-through-a-biological-test)
- [Classify numeric tables with the Iris example](#iris-tutorial-for-numeric-tables)
- [Find commands, configuration and Python interfaces](tutorial-reference.md)

<a name="3-the-big-idea-in-three-sentences"></a>

## Predict from SMILES

SMILES is a text representation of a chemical structure. For your own assay, start with [the input preparation guide](#use-your-own-data). The optional offline demonstration uses artificial labels and scripted replies to show how to open a report and replay a saved run.

<a name="1-what-you-need-before-you-start"></a>
<a name="2-getting-molactagent-onto-your-computer"></a>
<a name="2-installing-molactagent"></a>

### Install MolActAgent

The following commands use Git and Python 3.12 and install the version currently available in the project repository with pinned chemistry dependencies.

```bash
git clone https://github.com/studentiz/MolActAgent.git
cd MolActAgent
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[chem]" -c examples/molecular/constraints.txt
molactagent --version
```

Run the examples from the `MolActAgent` folder. The package supports Python 3.10–3.12. For numeric tables alone, install with `python -m pip install -e .` in an active environment. See the [command and Python reference](tutorial-reference.md) for optional readers and configuration details.

### Replay a complete prediction

Run this command from the repository root after installing the example environment. Choose a fresh output directory for each replay.

```bash
molactagent molecular \
  --reference examples/offline-molecular/reference.csv \
  --test examples/offline-molecular/query.csv \
  --id-column id \
  --replay examples/offline-molecular/responses.json \
  --output-dir molecular-replay
```

Replay uses the supplied inputs and scripted replies without connecting to a model service. The report identifies the run as a software demonstration.

### Read a molecular prediction

Open `molecular-replay/report.html` and select a candidate. Start at **Prediction overview**,
inspect the reasons and counter-evidence, then use **Comparison explorer** to compare
structures. **Evidence aggregation** explains how the individual judgments led to
the displayed class. The JSON file records the decisions and effective settings.

To replay the same inputs and recorded policy from Python, use the example below from the repository root.

```python
from pathlib import Path

import pandas as pd

from molactagent._molecular_recording import ReplayClient
from molactagent.molecular import MolecularClassifier

case = Path("examples/offline-molecular")
client = ReplayClient(case / "responses.json")
classifier = MolecularClassifier(client, **client.settings)
classifier.fit(pd.read_csv(case / "reference.csv"), id_column="id")
results = classifier.predict(pd.read_csv(case / "query.csv"), id_column="id")
assert [(row.identifier, row.label) for row in results] == [("Q1", "active"), ("Q2", "inactive")]
```

[Report guide](reports.md#reports-from-smiles)

## Run a live molecular prediction

<a name="bring-your-own-smiles"></a>

### Use your own data

Put the following files in the project folder. The references should share an endpoint and comparable assay conditions. [Install MolActAgent](#install-molactagent)

| File | Contents |
| --- | --- |
| `reference.csv` | Columns `id,smiles,label` for measured compounds, including both `active` and `inactive` labels. |
| `query.csv` | Columns `id,smiles` for the candidate structures. |
| `assay.txt` | The endpoint, conditions, units and label rules. State both rules when active and inactive have separate cutoffs. |

Use unique IDs and isomeric SMILES when the stereochemistry is known. An optional `name` column identifies compounds in the report. A `pchembl` column can supply numeric reference evidence with `--pchembl-column pchembl`. The optional `measurement` and `source_url` columns display original values and source links. Keep candidate measurements in a separate file for checking the predictions afterward. [Molecular input options](tutorial-reference.md#molecular-cli)

<a name="5-setting-up-your-ai-service"></a>

### Use a live model

To assess new compounds, MolActAgent sends the test description and selected chemical comparisons to an AI model through an online service. The provider must accept OpenAI-compatible chat requests, a standard way for software to send messages to an AI model. Create a local settings file for the service.

```bash
molactagent init-config --path llm_config.jsonc
```

In the settings file, enter the service address, the model name supplied by the provider and your API key. This private key lets the program access your service; protect it like a password and keep it out of shared notebooks and public files. In the example commands, the file is named llm_config.jsonc and the CLI option --llm-config points to it. [Credentials, profiles, and local services](tutorial-reference.md#model-and-api-configuration)

### Run your own candidate batch

With the three input files and model configuration in place, run the molecular classifier.

```bash
molactagent molecular \
  --reference reference.csv --test query.csv \
  --id-column id --endpoint @assay.txt \
  --llm-config llm_config.jsonc \
  --record assay-responses.json --output-dir assay-output
```

Open `assay-output/report.html` to review the predictions and cited measurements. The CLI also writes `predictions.json`. For an inconclusive result, the report gives the reason and the CLI returns exit code `4` after writing both outputs.

To resume an interrupted run, repeat the original command with `--resume`. Keep the input files, settings, output directory and recording path. Each `compound-*.json` under `.molactagent` holds a completed decision. Use new output and recording paths for an independent run.

## Further molecular examples

### Follow a compound through a biological test

To run the notebook interactively, first install JupyterLab in the Python environment created above and start it from the MolActAgent project folder:

```bash
python -m pip install jupyterlab
python -m jupyter lab
```

In the Jupyter page that opens, open examples/bioactivity-tutorial/compound_bioactivity_tutorial.ipynb and choose Run All. The notebook installs the example’s chemistry dependencies, rebuilds the comparisons and checks the saved answers against the included results.

The [compound bioactivity walkthrough](../examples/bioactivity-tutorial/compound_bioactivity_tutorial.ipynb) starts with measured compounds, follows a candidate through comparisons with compounds from the same biological test, and explains its final classification using a structural example. It also defines the reported metrics in plain language and lists the complete results for the included experiments.

The worked example uses the AI replies supplied with the project after rebuilding and checking the requests that produced them. To classify your own compounds, configure an OpenAI-compatible AI service and request fresh assessments. The [example guide](../examples/bioactivity-tutorial/README.md) describes the included measurements and their sources.

### Run the published cell assay

This retrospective example shows why a fluorinated candidate was shortlisted in a PPAR-alpha cell assay. Its published measurement was held back until after the prediction. To reproduce the decisions offline, replay the saved replies with the earlier `adaptive` configuration used in the report.

```bash
molactagent molecular \
  --reference examples/cell-assay/reference.csv \
  --test examples/cell-assay/query.csv \
  --molecular-profile adaptive \
  --replay examples/cell-assay/responses.json --output-dir cell-assay-replay
```

A fresh live assessment of that case also uses an explicit `adaptive` profile.

```bash
molactagent molecular \
  --reference examples/cell-assay/reference.csv \
  --test examples/cell-assay/query.csv \
  --id-column id --endpoint @examples/cell-assay/endpoint.txt \
  --molecular-profile adaptive \
  --llm-config llm_config.jsonc \
  --record cell-assay-live-responses.json --output-dir cell-assay-live
```

The new results are written to `cell-assay-live/report.html` and may differ from the recorded run. [Published report](https://studentiz.github.io/MolActAgent/cell-assay.html) · [Molecular comparison design](design.md#from-comparisons-to-a-recommendation)

<a id="pairwise-reference-profile"></a>

### Use the pairwise reference profile

This live example uses the bundled cell assay to show separate comparisons
against pairs of measured active and inactive compounds.

```bash
molactagent molecular \
  --reference examples/cell-assay/reference.csv \
  --test examples/cell-assay/query.csv \
  --id-column id --endpoint @examples/cell-assay/endpoint.txt \
  --molecular-profile pairwise --pair-count 3 \
  --llm-config llm_config.jsonc \
  --record pairwise-responses.json --output-dir pairwise-output
```

In **Comparison explorer**, select a recorded pair to see both reference structures
and classes, the model’s choice and its supporting and opposing evidence. It records uncertain or failed
calls separately. The result is `Inconclusive` if too few judgments supply a
class or the weighted class totals tie. References must come from the same
assay and conditions. [How pairwise decisions work](design.md#pairwise-reference-comparisons)

### Replay a recorded run

To replay a live run, pass its original CSVs and the response file created with `--record` to `--replay`. The recording supplies the assay description, column names and settings. Replay checks the original files, the RDKit version and the rebuilt model requests. Use a fresh output path.

Version 0.11.4 supports recordings made with 0.11.2 and 0.11.3 and compatible schema 2 recordings from earlier releases, including the v0.8.1 and v0.8.2 panel, focused, adaptive and pairwise profiles. Earlier recordings retain their original reference-selection policy. [Replay design](design.md#replay-molecular-decisions)

The historical phenol example uses synthetic labels to illustrate a structure comparison. v0.7.0 accepts its v0.5.0 schema 2 recording in the pinned environment.

```bash
molactagent molecular \
  --reference examples/molecular/reference.csv \
  --test examples/molecular/query.csv \
  --replay examples/molecular/responses.json \
  --output-dir molecular-output
```

Open `molecular-output/report.html` to compare 4-fluorophenol with p-cresol and benzyl alcohol. For a schema 1 recording made with v0.4.1, use that release, its dependencies, and the original command options. [Historical teaching report](https://studentiz.github.io/MolActAgent/molecular-example.html)

### Use the Python interface

Use `MolecularClassifier` to access the reference comparisons and judgments in a notebook or script. [Molecular Python example](tutorial-reference.md#molecular-classifier)

## Iris tutorial for numeric tables

<a name="4-a-tour-of-the-iris-flower-example"></a>

The feature-table engine works with numeric measurements or descriptors. In this example, `reference.csv` contains 24 flowers labeled as `setosa`, `versicolor`, or `virginica`. The six test flowers have the same four sepal and petal measurements without species labels. The JSON descriptions explain each measurement and the label. The background file gives the model context for the comparison. [Iris example files](../examples/iris_flowers)

<a name="6-step-1--validate-the-data"></a>

### Validate the inputs

Run validation before paying for a prediction. The check reads the tables and reports problems with IDs, labels, features, and descriptions without calling a model.

```bash
molactagent validate \
  --reference examples/iris_flowers/reference.csv \
  --test examples/iris_flowers/test.csv \
  --label-column species --id-column flower_id --k 3 \
  --feature-descriptions examples/iris_flowers/feature_descriptions.json \
  --background @examples/iris_flowers/background.txt
```

<a name="7-step-2--run-the-classification-default-mode"></a>

### Run the classification

Reuse `llm_config.jsonc` from the live example, or create and fill one in with `molactagent init-config`. This command writes a batch report and the predicted species.

```bash
molactagent run \
  --reference examples/iris_flowers/reference.csv \
  --test examples/iris_flowers/test.csv \
  --label-column species --id-column flower_id --task classification --k 3 \
  --feature-descriptions examples/iris_flowers/feature_descriptions.json \
  --background @examples/iris_flowers/background.txt \
  --llm-config llm_config.jsonc \
  --output-dir iris-output
```

<a name="8-reading-the-default-outputs"></a>

### Read the batch outputs

Open `iris-output/summary.csv` for the labels and `iris-output/interpretability.html` for the vote and feature evidence. `interpretability.md` gives a text version. The labels are predictions for the six queries. A run can emit `Inconclusive` if there are no usable comparisons or the votes are too close. [Output formats and fields](tutorial-reference.md#numeric-table-outputs)

<a name="9-adding-per-sample-reports"></a>

### Adding per-sample reports

Add `--per-sample` to save HTML, Markdown, and JSON for each query. HTML or Markdown requests a separate narrative from the model. For structured evidence only, use `--per-sample --per-sample-format json`. To open a saved classification record in the named-compound viewer, add the report context described in the report guide. [Export a saved record](reports.md#export-your-own-saved-classification)

<a name="10-how-molactagent-handles-multi-class"></a>

### How multi-class predictions work

For each query, the numeric engine selects nearby candidate classes. In the Iris example it may compare two species or all three. Each comparison uses one reference row from each candidate class and the query's feature values. The engine checks the model's response against numerical evidence and combines the weighted votes. Inspect the candidate classes and vote evidence when judging a prediction. [Candidate selection, cost, and scores](tutorial-reference.md#how-numeric-classification-works)

<a name="16-using-molactagent-from-python"></a>
### Classify a numeric table in Python

The bundled loader prepares arrays with consistent feature columns. Pass feature names, descriptions, and background from the loader to preserve that context in the comparisons.

```python
import molactagent as ma

iris = ma.datasets.load_iris_flowers()
config = ma.load_llm_config("llm_config.jsonc")
classifier = ma.MolActAgentClassifier(
    llm_config=config,
    feature_names=iris.feature_names,
    feature_descriptions=iris.feature_descriptions,
    background=iris.background,
    k=3,
)
classifier.fit(iris.X_train, iris.y_train)
print(classifier.predict(iris.X_test))
print(classifier.classes_)
print(classifier.predict_proba(iris.X_test))

for sample_id, result in zip(iris.test_index, classifier.predict_full(iris.X_test)):
    print(sample_id, result.label, result.confidence, result.candidate_classes)
```

`predict_proba` returns weighted-vote shares in `classes_` order. Read them as evidence scores. The estimator reuses its most recent predictions when called again on the same batch. For reports and file-oriented processing from Python, use `run_classification`. [Estimator and pipeline examples](tutorial-reference.md#python-interfaces)

## Reference and troubleshooting

- <a name="13-bringing-your-own-data"></a>Prepare your own feature tables, descriptions, and labels. [Numeric table inputs](tutorial-reference.md#numeric-table-inputs)
- <a name="14-the-full-cli-reference"></a>Look up commands and flags. [Command-line reference](tutorial-reference.md#command-line-reference)
- <a name="12-pipe-friendly-mode-using-molactagent-inside-other-tools"></a>Read a table from standard input and send structured results to another tool. [Using the CLI in scripts](tutorial-reference.md#using-the-cli-in-scripts)
- <a name="162--compound-chemistry-smiles--molactagent-in-one-call"></a>Build numeric features from SMILES for the feature-table classifier. [SMILES to numeric features](tutorial-reference.md#smiles-to-numeric-features)
- <a name="163--downstream-analysis-loocv-baselines-calibration-attribution"></a>Inspect batches, calibration, or results on your own measured data. [Downstream analysis](tutorial-reference.md#downstream-analysis)
- <a name="15-common-error-messages"></a><a name="17-faq"></a>Resolve input, model, and replay errors. [Troubleshooting](tutorial-reference.md#troubleshooting)
