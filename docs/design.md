# How MolActAgent supports assay decisions

MolActAgent helps researchers decide which compounds to test next when they already have some results from an assay. It builds a comparison for each candidate and shows the evidence behind its recommendation so a researcher can judge whether to spend an assay slot on it.

## Molecular classification

The molecular classifier compares candidate structures with compounds already measured under comparable conditions. A label such as active has meaning within the study's endpoint, protocol and cutoff. Use the same definition for all reference compounds in the run.

### Prepare the evidence

Supply candidate structures, structures and activity labels for the measured compounds, and the definition of activity in your assay. MolActAgent checks that both active and inactive comparisons remain after excluding any reference with the same specified structure as the candidate. An inconclusive report can flag a gap in those comparisons.

SMILES encodes a compound's structure. Include stereochemistry when it is known. MolActAgent distinguishes specified stereoisomers and uses structural fingerprints to find related compounds in each measured class. A high fingerprint similarity shows structural resemblance. How that resemblance relates to the assay still needs to be judged.

[Prepare your assay data](tutorial.md#use-your-own-data) · [Supported input fields](tutorial-reference.md#molecular-cli)

### From comparisons to a recommendation

The language model compares the candidate with the selected active and inactive compounds and explains which structural differences support its judgment. MolActAgent checks the returned classes and combines usable judgments. Where the required evidence exists, additional comparisons can assess a local halogen change or stereochemistry before the final prediction is recorded. The report presents the decision, disagreements and details of the comparisons. If the evidence or responses leave the class unresolved, the report marks it inconclusive.

In conventional supervised learning, a classifier learns from labeled compounds and uses the fitted model to predict a new compound. MolActAgent retrieves comparisons for the specific candidate and uses a pre-trained language model to assess them for the stated assay. A researcher can then check the cited structures and measured activity. The result supports experimental prioritization. Confidence in the prediction depends on the quality and coverage of the measured reference compounds.

[Read the report](reports.md#reports-from-smiles) · [Default settings](tutorial-reference.md#default-molecular-settings)

### Support review in the v016 benchmark

The v016 eight-assay benchmark adds a review step when a first-stage active call lacks direct same-core, same-key-site active support and the training assay's active class has dense local support. Support coverage is calculated by leaving each training active out in turn. A threshold selects which calls receive review; it does not assign the activity label. The final class is selected by three fresh LLM judgments using the same-assay evidence.

The benchmark is tied to its frozen evaluation protocol. Its first-stage source uses the recorded classic profile for seven tasks and the adaptive profile for CHEMBL1131001. The gate threshold and reviewer prompt were selected after examining errors on these same eight tasks. The gate only selects cases for review; it does not assign their labels. In the frozen evaluation, all 12 reviewer votes were inactive, matching a separate inactive-label control. This result does not establish that the reviewer adds predictive value beyond that control. The accompanying [live Jupyter reproduction](../examples/v016-benchmark/V016_full_eight_dataset_reproduction.ipynb) runs the benchmark code included in this repository, records fresh requests and compares every task with the frozen result. Those eight-task scores should not be read as independent validation or as a guarantee for a new assay.

### Pairwise reference comparisons

The optional pairwise method shows the model one measured active compound and one measured inactive compound at a time. The report keeps the separate judgments and identifies which pairs were used. This method is useful when a comparison between individual compounds is the form of evidence the researcher wants to inspect.

[Run pairwise comparisons](tutorial.md#pairwise-reference-profile)

## Feature-table engine

The numeric classifier makes classification judgments from precomputed features. It compares nearby rows using the same feature definitions and units, small sets of reference rows, and the values the model supplies in support of its judgment. It combines usable judgments and keeps the evidence available to inspect.

[Numeric inputs](tutorial-reference.md#numeric-table-inputs) · [How individual comparisons work](feature-table-design.md#tuple-construction-and-assessment) · [How decisions are combined](feature-table-design.md#aggregation-and-result-fields)

## Replay molecular decisions

Recording a run preserves the effective settings, software versions, input fingerprints, and model replies or errors. Offline replay rebuilds requests and verifies them against the recording. Keep the original input files and use matching chemistry dependencies. Replay tests whether the saved replies give the same decisions. A fresh run sends new requests to the model service.

[Replay instructions](tutorial.md#replay-a-recorded-run) · [Run settings and report](reports.md#reports-from-smiles)

## Limits of the evidence

A chemically distant reference, an unmeasured structural change or incompletely specified stereochemistry can weaken a comparison. Repeated model judgments on shared evidence can be correlated. Read the measured results, the rationale and any plausible opposing interpretation when choosing candidates. An assay result under the stated conditions is the way to confirm a prediction.
