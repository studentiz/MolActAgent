# Reproduce the v016 eight-assay evaluation

This example reruns the complete eight-task leave-one-out evaluation through the v016 benchmark implementation included in this public repository and sends fresh requests to the configured OpenAI-compatible model route. The notebook does not use the archived LLM replies to make predictions. It compares the fresh run with the frozen local v016 tables and reports every task separately.

The benchmark contains seven ChEMBL tasks and the separately sourced BSLT16 classification task (154 molecules total). Each test molecule is predicted from the remaining molecules in its own assay. No activity labels or reference compounds are shared across assays. The bundled reproduction materials include the input tables, assay mappings, code required by the benchmark runner, baseline evidence and the frozen v016 metric tables.

## Run the notebook

Use Python 3.12 and Jupyter from the repository root. If Jupyter is not already installed, create an environment and install it first:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install jupyter
```

The notebook installs the pinned benchmark dependencies and this checkout of MolActAgent, then checks that the imported package comes from this repository.

For a fresh live run, make the Magpie OpenAI-compatible Chat Completions endpoint available at `http://127.0.0.1:3425/v1` and set `MOLACTAGENT_API_KEY` in the environment. The required route is `group/deepseek-free`, with temperature `0` and `max_tokens=16384`. The full run makes hundreds of model calls; endpoint availability and any usage charges depend on the configured service.

Open and run [the eight-assay notebook](V016_full_eight_dataset_reproduction.ipynb) from top to bottom. It writes fresh requests, replies, fold predictions, full metrics and an API audit into `runs/`. The notebook displays the full v016 and strongest-ML metrics for all eight tasks, plots the task-by-task comparison, and flags material deviations from the frozen local v016 results.

## What the comparison means

The notebook's frozen v016 values are a development-set reference, not independent validation. The 0.70 support gate and review prompt were chosen after examining errors on these same eight tasks. The strongest saved ML comparator is the retrospective per-task maximum by balanced accuracy over 208 recorded configurations on the same folds, so that ML comparison is optimistic. AUC and average precision are unavailable for ML rows without saved decision scores.

The original v016 first stage used its recorded `classic` implementation for seven tasks and the `adaptive` implementation for CHEMBL1131001. These source versions and their assignment are retained in the reproduction bundle so the notebook can recreate the historical protocol through fresh calls. This benchmark runner is for reproducing those eight assay tasks; it does not claim that the same scores transfer to a new assay.

BSLT16 is the 16-compound LOOCV task. It is distinct from the study's prospective 12-reference/4-query experiment and from the existing 15-row regression example.
