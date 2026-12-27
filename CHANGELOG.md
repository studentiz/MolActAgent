# Changelog

## Unreleased

- Adopted [MITNC-1.0](LICENSE) for MolActAgent and its original project materials. Third-party licenses are unchanged.
- Redrew the six method and research illustrations on the English and Chinese project pages.

## 0.11.4 — 2026-12-25

- Updated the Remotion tooling lockfile to `cross-spawn` 7.1.2 for [CVE-2026-137199](https://github.com/advisories/GHSA-ghv9-86vm-4v8m) and the related [CVE-2026-137197](https://github.com/advisories/GHSA-w3gc-668g-rf8f).
- Kept request-verified replay compatible with molecular response recordings saved in 0.11.3.

## 0.11.3 — 2026-12-23

- Reworked molecular HTML reports around the predicted class, supporting and opposing chemical evidence, comparisons with measured references, and the recorded decision. Reports render from the completed assessment and make zero additional model calls.
- Improved 2D drawings of crowded molecular structures by checking alternative coordinates against the input stereochemistry.
- Updated the report guide, tutorial and generated examples. Response recordings made with 0.11.2 remain compatible with exact replay.

## 0.11.2 — 2026-12-09

- Reworked the Jupyter example into a guided bioactivity walkthrough that starts with measured compounds and explains a candidate assessment and its chemical evidence.
- Added an exact request-verified replay of the saved AI responses, alongside clear instructions for requesting fresh responses through the configured model service.
- Organized the example measurements, recorded AI replies and results into a runnable project example.
- Updated the project documentation and site links to describe MolActAgent for first-time readers.

## 0.11.1 — 2026-12-09

- Updated the saved HTML example reports and synchronized their recorded software metadata.

## 0.11.0 — 2026-12-09

- Added a public reproduction example for seven ChEMBL assay tasks and the 16-compound BSLT16 classification task.
- Included assay-source notes, per-molecule predictions and complete task metrics.

## 0.10.1 — 2026-12-08

- Fixed an import error in the classification evaluation script when the optional XGBoost dependency is absent. The script accepts the `label` input column used in the molecular tutorial.

## 0.10.0 — 2026-12-08

- Focused the public release on molecular and numeric-table classification.
- Updated the installation guide, command help and evidence reports to describe the default comparison method in plain language.
- New molecular requests use the supplied assay definition for activity. Compatible saved recordings retain the prompts from their original release.
- Moved the offline software demonstration to a descriptive path and marked its reports as demonstrations.

## 0.9.1 — 2026-12-08

- Fixed line endings in saved molecular replay inputs and the project-site report so the files match their recorded checksums.

## 0.9.0 — 2026-12-08

- Updated the default molecular comparison method and retained replay compatibility for earlier methods.
- Added a public synthetic replay case and a leave-one-out Python entry point. The CLI and Python use the same profile and save effective policy details in recordings.
- Updated the README, tutorial, design reference, and project site to the same default and pinned installation instructions.

## 0.8.2 — 2026-11-30

- Focused stereochemical comparisons rank inactive analogs by one-to-one matching across the complete Murcko sidechain-fragment sets. Small sets use an exact maximum-weight assignment; unusually large sets use a deterministic greedy assignment to keep retrieval bounded. Unmatched fragments lower the normalized similarity, and a fragment cannot be reused to inflate the score.
- This deterministic similarity is used only to retrieve a comparison reference. The AI model continues to assess the assay-specific evidence and make the activity classification.
- Added replay compatibility for v0.8.1 recordings. Replayable recordings from supported earlier versions retain the reference-matching policy used when they were created.

## 0.8.1 — 2026-11-30

- Pairwise reports now describe the individual active/inactive comparisons and their selected references. Existing profiles keep their established report wording.
- Refreshed saved molecular example reports so replay checks reproduce the published files.
- Preserved replay support for v0.7.0 panel, focused and adaptive recordings, subject to the original inputs and matching RDKit version.

## 0.8.0 — 2026-11-30

- Added the optional `pairwise` molecular profile. It asks the language model
  to compare a candidate with paired active/inactive references one pair at a
  time, then aggregates the model's cited judgments. A majority of selected
  pair calls must return usable class judgments; otherwise the result is
  `Inconclusive`.
- Added `--pair-count` to set the number of reference pairs for the pairwise
  profile. The default `panel` profile and prior replay settings are unchanged.
- Pairwise predictions and HTML reports show the selected references, mapped
  model judgments and evidence citations. The prediction JSON also records
  A/B orientation, aggregation details and call status.

## 0.7.0 — 2026-11-28

- Added the `adaptive` molecular profile to the SMILES command and Python classifier. It ranks references with Morgan fingerprint weights learned from the supplied assay classes. Conflicting model and similarity directions prompt an independent model review of the same evidence.
- The molecular report gathers candidates to prioritize for measurement and shows the measured comparisons and limitations behind each call. Reviewed judgments distinguish a final class, an explicit abstention and an unsuccessful request.
- The molecular replay command accepts compatible v0.6.0 panel and focused recordings with the original files and matching RDKit. Request validation still checks the reconstructed prompt and options.

## 0.6.0 — 2026-11-20

- Added a retrospective COS-1 cell-assay example with seven measured references and four saved candidate decisions. The project site and scientific animation follow the same compounds through to the chemist's shortlist.
- Molecular reference panels count a repeated isomeric structure once. Its records retain their individual measurements and sources. The prompt asks the model to establish where structures can be compared across series.
- Added a batch comparison to the standalone HTML report. A failed request, an explicit abstention and opposing valid judgments have separate outcomes.
- Live molecular batches save completed molecules and, when requested, their model replies. Use the original invocation with `--resume` to recover the batch after an interruption.
- Feature-table tuple judgments retain the accepted model label, cited numerical values, class tally and decision source. Invalid citations and missing or out-of-range model scores trigger response validation. An invalid response contributes no class vote. Users revisiting numeric work can inspect the original record or run the original software tag to reconstruct its historical decision rule.
- The starter configuration uses 16,384 output tokens. Numeric classification honors the configured client budget. Historical v0.5.0 and v0.5.1 molecular recordings use their original comparison instructions on replay.

## 0.5.1 — 2026-11-20

- The project site and README introduce the experimental decision that MolActAgent supports. The tutorial walks through a live assessment of your own molecules. A command reference covers numeric tables, multi-class workflows, Python use, automation and troubleshooting.
- Molecular reports show a candidate with labeled references, original measurement text and optional source links. When two displayed compounds differ at one unambiguous terminal atom, the report marks the corresponding bonds in both structures. Repeated identical written interpretations share one entry. Other interpretations, limitations, abstentions and failed calls remain available for inspection.
- Added an optional public, single-assay example with a withheld query measurement, four traceable ChEMBL references, model responses and the resulting inconclusive assessment.
- Molecular recordings from v0.5.0 can also be replayed on v0.5.1 with matching RDKit and original inputs. Replay verifies the request digests. The molecular prompts and class decision rules are shared by these two releases.

## 0.5.0 — 2026-11-20

- Rebuilt GitHub Pages and the public guides around an illustrated example of the SMILES agent. The report now leads with the class, evidence coverage, structures, rationale and missing comparisons.
- Added validated reference citations, explicit AI model abstention and a minimum of usable class judgments from more than half of the requested main-panel votes.
- Preserved CSV identifiers and checked conflicting labels on identical canonical structures. Matched stereochemical comparisons require assigned configurations and preserve isotope identity. Users can declare and check a pChEMBL cutoff label rule.
- Added preflight checks for output paths and cleanup of incomplete output files. Completed batches with inconclusive queries write all results and exit with code 4.
- Added schema 2 recordings with file fingerprints and effective settings. Schema 1 recordings use the v0.4.1 release and the original run options.
- Aligned the SMILES default output cap at 16,384 tokens and constrained RDKit to compatible versions. The request client records HTTP attempts, retries transient API failures, and always sends the initial request with `--max-retries 0`.

## 0.4.1 — 2026-11-20

- Redesigned SMILES evidence reports for experimental review with 2D query and reference structures, calculated properties, and recorded chemical rationale, counter-evidence and disagreement.
- Added optional compound names in SMILES reports and retained the reference rows for each focused model judgment.

## 0.4.0 — 2026-11-20

- Added an opt-in SMILES binary classifier for labelled active and inactive references. Python and CLI use the same molecular engine.
- Added per-class reference retrieval, structural and property comparison, repeated model judgments, and evidence reports.
- Added an offline replay of recorded responses for a synthetic-label teaching assay and instructions for live prediction.
- Rebuilt GitHub Pages around the SMILES workflow and updated the tutorial and design notes.

### Feature-table Documentation and Reports

- Focused the README on classification and evidence reports.
- Added an optional interactive HTML evidence viewer for named compounds,
  enabled by presentation metadata in a classification record. The public
  `render_html_report` signature and existing classification rendering paths remain compatible.
- Preserved complete supporting and opposing explanations, feature
  rationales, local comparisons, numerical values, aggregation details
  and the original prediction record in the viewer.
- Added an offline illustrative example and a report guide covering
  export, reference-name mappings, feature definitions and interpretation.
- Added report tests for lossless records, script delimiter
  escaping and template-token handling.

## 0.3.0 — 2026-09-17

- Rebranded the original codebase as MolActAgent.
- Renamed the canonical Python package, public engine/classes, CLI, environment variables, and logging identifiers.
- Positioned the project around small-data molecular activity prediction while retaining the generic tabular API.
- Added an original molecular-agent SVG logo and refreshed the documentation site copy.
- Added open-source project metadata, data provenance guidance, and a GitHub Actions test workflow.
