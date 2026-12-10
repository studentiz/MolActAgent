# Reproduce the worked bioactivity example

This folder contains the measurements, saved AI answers and result files used by the [compound bioactivity walkthrough](../compound_bioactivity_tutorial.ipynb). The runnable example uses the MolActAgent code in the repository; it does not include a duplicate copy of the program.

## Repeat the included assessment

Run these commands from the root of the downloaded MolActAgent project folder. Python 3.12 and the listed chemistry dependencies are used for this example.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[chem]" -r examples/bioactivity-tutorial/reproduction/requirements.txt
(cd examples/bioactivity-tutorial/reproduction && shasum -a 256 -c SHA256SUMS.txt)
python -m molactagent.assay_tutorial --output replay-results
```

Choose a new output directory if `replay-results` already exists. The software rebuilds the candidate comparisons and AI requests from the included measurements. It uses a recorded AI answer only if its request matches the saved request hash, then recalculates the predictions and metrics and checks them against the included results.

The saved answers reproduce this worked example; they do not assess new compounds. The replay command in this folder is for the included measurements. To assess compounds from another biological test, follow the [guide for preparing your own data](../../../docs/tutorial.md#use-your-own-data) and use the general MolActAgent command-line instructions to configure your AI service. Fresh AI answers can change individual classifications and scores.

## Files in this folder

- `data/` contains the structures, measured activity labels and linked measurement records.
- `evidence/panel/` contains the requests and AI replies for the initial candidate assessments.
- `evidence/reviews/` contains requests and replies for the additional review judgments.
- `results/assay_assessment/` contains molecule-level predictions, comparison evidence, complete experiment-level metrics and summary values.
- `provenance/` identifies the source measurements, method files and run settings.
- `reproduce.py` rebuilds the result tables by calling the MolActAgent package.

## Reading the metrics

Every measured compound is included. The files report accuracy, balanced accuracy, the Matthews correlation coefficient (MCC), precision, negative predictive value, sensitivity, specificity, F1 scores, area under the receiver operating characteristic curve (ROC AUC), average precision, counts, unclassified cases and coverage. The [method guide](docs/method.md) explains what the measures mean. Confidence is used to rank predictions for ROC AUC and average precision; it is not a calibrated probability.

These results describe the listed experiments and activity rules. They do not establish performance for another biological test or protocol. See [data sources and definitions](docs/data.md).
