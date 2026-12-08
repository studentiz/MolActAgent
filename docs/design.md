# How MolActAgent makes a prediction

MolActAgent helps researchers decide what to test next when they already have some measured examples. The molecular classifier compares candidate structures with measured reference compounds from a single assay. The numeric classifier compares rows with the same feature definitions and units. Both retain the evidence and accepted model judgments for review.

## Design rationale

**Why compare within one assay?** An activity label has meaning within an endpoint and protocol. Measurements reported in the same units can differ because the assays use different readouts or conditions. References from one assay give the model a common basis for comparison.

**Why retrieve references from both classes?** The nearest compounds can all belong to one class. Retrieving active and inactive examples separately gives the model a measured contrast. In the cell-assay example, the candidate has fluorine at the site where an active compound has chlorine and an inactive compound has a hydroxyl group. The report links the model’s interpretation to both measurements. [Fluorinated candidate in the cell-assay report](https://studentiz.github.io/MolActAgent/cell-assay.html#compound-2)

**What does each component decide?** The software ranks references and calculates structural or numerical differences. The model judges which differences matter for the endpoint and cites the evidence. MolActAgent checks the response format and allowed labels before aggregating usable judgments. The earlier named profiles also validate citation IDs. Experimental review assesses whether the cited measurements support the chemical argument.

**Why preserve inconclusive results?** A relevant comparison can be missing, replies can fail validation, and valid judgments can disagree. Recording the reason alongside the measurements and judgments helps identify what needs review or another experiment.

- [Molecular binary classification](#molecular-binary-classification) describes assay inputs, reference panels and the recorded CDK2 example.
- [Focused molecular comparisons](#focused-molecular-comparisons) explains when a local comparison can replace the panel result.
- [Feature-table engine](#feature-table-engine) describes numeric comparisons, tuple labels and weighted class support.
- [Model service and run checks](#model-service-and-run-checks) covers live configuration, validation and offline replay.
- [Limits of the evidence](#limits-of-the-evidence) describes how to interpret a prediction at the bench.

## Molecular binary classification

The CLI command `molactagent molecular` and the Python interface
`molactagent.molecular.MolecularClassifier` use the same classifier.
Both receive reference and candidate structures as SMILES. The reference
table supplies the `active` and `inactive` labels. The assay description
defines those labels and the endpoint the model is assessing.
[SMILES tutorial](tutorial.md#predict-from-smiles) · [Classifier source](../molactagent/molecular.py)

### Default V7 profile

CLI and Python use `unified_v7_final_r5_noextra_two_votes` by default. [Default configuration in code](../molactagent/_molecular_profiles.py)

<!-- v7-defaults:begin -->
| Setting | Default |
| --- | --- |
| Molecular profile | `unified_v7_final_r5_noextra_two_votes` |
| Reference cap per class | 8, reduced to 4 for at most 6 structures including the query |
| Initial panel judgments | 5 |
| Active vote threshold | 2 valid active judgments |
| Subsequent reviews | Eligible halogen deletion and stereochemical comparisons |
| External reference sources | None |
| Concurrent model calls | 8 |
| Temperature and maximum output tokens | 0 and 16,384 |
| Default HTTP attempt timeout and retries | 180 seconds and 3 retries |
<!-- v7-defaults:end -->

**Why two votes?** MolActAgent prioritizes compounds for experimental follow-up. Advancing an inactive compound consumes sample and bench time. Discarding an active compound can take it out of the experimental queue entirely. When model judgments lean toward inactivity, a majority requirement can leave candidates worth testing off the shortlist. To give more weight to retaining active candidates, the initial label becomes `active` when at least two valid panel judgments support it. This requires repeated support and allows a two-to-three split to advance a candidate. The votes are repeated assessments of shared evidence. Experimental tests determine activity.

Below the two-active-vote threshold, V7 uses the original vote aggregation. Equal total class scores or an absence of usable class votes leave the initial result inconclusive. When counts tie but class scores differ, the higher total wins. An invalid or `Uncertain` initial judgment receives one corrective request for a binary decision. The follow-up comparisons keep their V7 rules. A valid halogen-deletion reply can replace a different label at confidence 0.50 or confirm an agreeing label at 0.60. When an opposite stereochemical assignment is present in an active same-connectivity reference and contrastive pairs exist, V7 accepts an eligible stereo reply at 0.60, otherwise uses the score-weighted pair judgments if they yield a valid class.

The frozen original-only evaluation used 154 folds, with no extra reference pool. Seven ChEMBL datasets had macro balanced accuracy 0.7998. BSLT16 had balanced accuracy 1.0000 on the saved replies. The two-vote threshold was assessed after observing the BSLT16 replies. The evaluation used `group/deepseek-free` via Magpie, with WorkBuddy free DeepSeek V4.1 Flash confirmed as the provider and model by the operator. Live model calls may produce different votes. The public synthetic fixture reproduces the decision rule from published inputs and scripted replies. [Offline tutorial](tutorial.md#replay-a-complete-prediction)

### Supply comparable measurements

The reference labels must come from a common endpoint and comparable
assay conditions. For example, two kinase assays can report IC₅₀ in nM
and still differ in ATP concentration, enzyme construct or readout.
Such differences can change the apparent potency. The assay description
records the conditions, units, label definitions and how replicates or
qualified values such as `>10 µM` were handled. Assay curation establishes
comparability before the classifier checks the input files.

Stable IDs connect citations to compounds. RDKit parses each structure
and produces canonical isomeric SMILES, preserving specified stereochemistry.
MolActAgent rejects invalid structures and conflicting labels for an
identical canonical reference structure. For each query it excludes
references with the same canonical SMILES. Each other distinct isomeric structure occupies one reference slot. The first replicate with a supplied pChEMBL value represents the structure, or the first row if all lack one. Other measurements and their individual IDs remain on its record. The query is `Inconclusive`
if this leaves either class absent.

Optional reference pChEMBL values supply numeric activity evidence to the
model. For an exact IC₅₀ measurement, pChEMBL expresses the negative
base-10 logarithm of its value in mol/L. Pass the numeric column with
`--pchembl-column`. The optional `measurement` text with the original
value and units and the HTTP(S) `source_url` are display fields for the
reference records.

`--pchembl-threshold` alone gives the model assay context. Add
`--labels-from-pchembl` to check every supplied reference label against
one cutoff. In that mode every reference needs a finite pChEMBL value,
and `active` means at or above the cutoff. For an assay with separate
active and inactive limits, supply labels and state both limits in the
assay description.

### Retrieve analogs and build the panel

1. **Reference retrieval.** The engine ranks each class separately by
   Tanimoto similarity on RDKit's 2,048-bit, radius-2 Morgan fingerprints.
   Tanimoto measures the overlap of fingerprint bits. Searching both classes gives the model a
   contrast even when most close references share one label. The default
   maximum is eight per class, reduced to four in V7 when the query and eligible references total
   six or fewer structures. The earlier profiles reduce it when six
   or fewer unique references remain. A class with fewer
   eligible rows contributes its available rows.
2. **Structural context.** The prompt includes the
   endpoint, canonical SMILES, reference labels, supplied pChEMBL,
   fingerprint similarities and computed structural features. These
   include ring and functional-group descriptions, stereochemistry and
   descriptors such as molecular weight and polar surface area. The
   prompt can add related rows for same-scaffold, constitutional-isomer,
   halogen or stereochemical comparisons. It also summarizes some
   fingerprint features that differ in prevalence between classes.
3. **Chemical interpretation.** The prompt asks the model to name a structural
   contrast, place the query in relation to it, cite supporting reference
   rows and describe the strongest counter-evidence or missing
   comparison. It may return `Uncertain`. The reported main panel is the
   nearest set from step 1. The full evidence references include the
   additional rows actually available for citation.

The same scaffold can accommodate changes in substitution or
stereochemistry that produce large changes in activity. A high
fingerprint similarity helps find analogs for closer inspection. An
activity-cliff claim needs measured compounds that isolate the proposed
change. [Evidence extraction and prompts](../molactagent/_molecular_evidence.py)

### Check the replies and decide

This section describes the earlier `panel` and `focused` profiles. For the v0.9.0 default, see [Default V7 profile](#default-v7-profile). The earlier panel requests **five judgments on the same panel** by default. A
valid reply supplies an allowed class or `Uncertain`, a finite numeric
score from 0 to 1, a written rationale and counter-evidence. Citation IDs
must refer to rows available in that comparison. A class judgment needs
at least one supporting reference. This checks response structure and
citation membership. Chemists can inspect the cited structures and
measurements to judge whether they support the argument.

The engine can ask once for a correction after a truncated, invalid or
abnormally finished reply. The model client can also retry transient HTTP
errors. Both kinds of retry belong to the original planned judgment.
Valid `Uncertain` replies count as abstentions. A judgment that ends in
request or response failure is counted separately and casts no vote.

| Decision step | Rule |
| --- | --- |
| Require usable judgments | More than half of the planned panel judgments must give `active` or `inactive`. With five calls planned, at least three must give a class. Otherwise the result is `Inconclusive`. |
| Compare the class counts | The larger count of valid class judgments wins. The final score is the average model score of the winning judgments. |
| Resolve equal counts | The larger sum of class judgment scores wins unless the two sums are effectively equal. The saved score is the winning sum divided by the combined sum. Equal counts and effectively equal sums give `Inconclusive`. |

There is no minimum model score for a valid class vote in the main panel.
The evidence score summarizes the returned judgments. Repeated calls see
the same evidence and can give correlated responses. A score of 0.8
gives no estimated 80% chance of the class being correct, and the engine
assigns no numeric potency to Q1.

### Adaptive retrieval and independent review

The `adaptive` profile ranks references with fingerprint weights derived
from the measured activity classes. Each available training structure
counts once. The profile excludes references identical to the candidate's
canonical structure before calculating weights. Each Morgan fingerprint bit gets weight
`1 + |frequency_active - frequency_inactive|`, using one pseudo-count
for presence and one for absence in each class. The same weight applies
whether the bit appears more often in the active or inactive class.
Weighted Tanimoto divides the total weight of shared bits by the total
weight of bits present in either fingerprint.

The profile still retrieves a panel from each measured class. It includes
both ordinary Tanimoto and the retrieval score for each main reference.
The model compares the measured labels, structures and properties, and
cites the rows it uses. The report and prediction JSON preserve those
rows and the individual judgments.

The agent adds the retrieval scores within each class as a diagnostic.
If both the main-panel decision and this check favor a class and they
disagree, the agent requests an independent model review of the same
reference evidence. The review sees the individual comparisons and
their measurements. The first decision, its vote counts and the summed
retrieval direction are withheld. An accepted review supplies the
classification or abstention. If it fails to produce a usable reply, the
report keeps the usable main-panel decision and records the failed
review. Similarity supplies structure comparisons and triggers the
review. Only validated model judgments cast class votes.

### Pairwise reference comparisons

The `pairwise` profile evaluates the candidate in separate comparisons.
It selects up to the requested number of contrasting pairs from the supplied
assay references.
It excludes an identical query structure and uses only the fitted reference
table; it does not search for labels from another assay or dataset.

Each pair contains one measured active and one measured inactive compound.
The prompt alternates which compound is presented as A or B in a stable,
reproducible order. The LLM compares the candidate with both structures using
the assay description, measured labels, available potency values, and
calculated structural and physicochemical differences. It must cite evidence
from the pair and may abstain. The software maps A/B back to the measured
classes using the saved orientation.

The final label comes from the LLM's pair judgments, weighted by their
reported confidence. A strict majority of the selected pair calls must provide
usable active/inactive judgments. Uncertain or failed responses do not count;
insufficient support produces `Inconclusive`. Similarity and calculated
properties select and describe evidence, but do not assign the activity
label. The prediction and HTML report preserve every pair, orientation,
judgment, citation and API call status for review or replay.

The default is three comparisons. If the assay has fewer distinct
training references, the profile uses the available pairs and reports
how many supported the decision. [Pairwise CLI example](tutorial.md#pairwise-reference-profile)

### Worked example from the CDK2 assay

The v0.5.1 case uses ChEMBL assay **CHEMBL897015**, a biochemical assay of
human cyclin-dependent kinase 2 (CDK2) inhibition from Lee and colleagues'
published study of 3-hydroxychromones. The case defines active references
as IC₅₀ ≤ 100 nM (pChEMBL ≥ 7) and inactive references as IC₅₀ ≥ 10,000 nM
(pChEMBL ≤ 5). Intermediate measurements are outside these two example
classes. The cutoffs describe this example's label selection.
[ChEMBL assay](https://www.ebi.ac.uk/chembl/explore/assay/CHEMBL897015) · [Original study](https://doi.org/10.1016/j.bmcl.2006.12.011)

**Q1 is CHEMBL392776.** The run supplies its structure and withholds its
measured activity and class. Its closest active reference, CHEMBL232557,
has a phenolic hydroxyl at the site where Q1 has bromine. The rest of the
structure matches. The reference's measured **87 nM** is close to the
100 nM active cutoff. All four references are halogen-free. The closest
inactive reference, CHEMBL50 (**40,000 nM**), differs at several sites,
so its measurement cannot isolate the effect of the hydroxyl-to-bromine
substitution.

The recorded result was **Inconclusive**. One judgment favored active
and four abstained because the effect of the substitution remained open.
At least three of the five planned judgments had to supply a class.
All five returned valid replies, with zero failed calls.
[CDK2 input files](../examples/cdk2/) · [Open the CDK2 report](https://studentiz.github.io/MolActAgent/cdk2-report.html)

### Focused molecular comparisons

The earlier `panel` profile stops at the panel decision. In `focused`
(`--molecular-profile focused`), the engine may make additional local
comparisons once the main panel meets its required count of decisive
judgments, including when those judgments leave a tied panel.

| View | When it runs and how it can decide |
| --- | --- |
| Halogen deletion | The query must have a scaffold and fewer F, Cl, Br and I atoms in total than its closest same-scaffold reference. A valid class judgment can replace the current result at a score of at least **0.50** if it differs from the current label, or **0.60** if it agrees. The trigger uses a halogen count. The model is asked to examine the site of substitution and whether available references isolate the change. |
| Stereochemical comparison | The query and an active reference must have identical connectivity after removing stereochemistry, preserving isotope identity. Their canonical structures must differ and both must have fully specified stereochemistry. The comparison uses this active reference and an inactive analog selected by scaffold match, terminal-group similarity and fingerprint similarity. A valid class judgment with score **≥ 0.60** is used if the paired comparisons can be formed. |
| Stereochemical paired fallback | The engine also requests judgments on up to three active–inactive pairs for the stereochemical view. If the direct stereo judgment is ineligible, more than half of the planned pair judgments must give a class and the score-weighted class totals must have a clear winner. The selected class score is its share of the combined pair weights. |

The halogen result is considered first. An eligible stereo result can
supersede it. A selected focused result supplies the final label and
score, even when it agrees with the panel. The saved decision records the
selected view, the original panel counts and which focused decisions were
applied. These rules operate on model judgments. Assigned R/S labels and
halogen counts alone provide no activity rule.

Since v0.8.2, the inactive analog for a stereochemical comparison is ranked
by one-to-one matching across the complete Murcko sidechain-fragment sets.
Small sets use an exact maximum-weight assignment; unusually large sets use a
deterministic greedy assignment to keep retrieval bounded. The score is
normalized by the larger set, so unmatched fragments lower the match and a
single shared group cannot satisfy several substituent comparisons. This
deterministic score only selects the reference sent to the model; it never
assigns the activity label. Recordings made by earlier supported versions
keep their original matching policy during replay.

### The hydroxyl teaching case

The secondary example uses a synthetic rule. A compound is active if its
hydroxyl is bonded directly to an aromatic carbon. 4-Fluorophenol and
p-cresol share this attachment. Benzyl alcohol has a methylene group
between its hydroxyl and its aromatic ring. The simple contrast makes it
easy to follow the reference citations and see how the model describes a
missing comparable substitution. [Open the hydroxyl report](https://studentiz.github.io/MolActAgent/molecular-example.html)

## Feature-table engine

The feature-table engine uses one row of numeric features per candidate
or reference. For compounds, those features can describe structures or
experimentally measured properties. The engine also handles general
numeric tables and more than two classes. Structures with identical
descriptor vectors are indistinguishable in this representation. Feature
names, units, definitions and assay background help the model interpret
the columns.
[Feature-table technical reference](feature-table-design.md) · [Numeric-table tutorial](tutorial.md#iris-tutorial-for-numeric-tables)

### Find local comparisons

- **Prepare the features.** The CLI matches the tables by column name and
  sets aside the label and any designated ID column. The engine removes
  zero-variance reference columns by default. It fits scaling on the
  reference data and applies it to the query for retrieval. Standard
  scaling is the default, with min–max and no scaling also available.
  By default the tuple prompt uses the retained features in their original
  units.
- **Rank by feature and neighborhood similarity.** The default combines
  direct feature similarity and similarity between the two rows' local
  reference neighborhoods in equal proportions. The neighborhoods use
  up to three nearest references by default. This lets nearby examples
  with similar surroundings influence retrieval. The prompt also shows
  each chosen reference's neighboring rows and labels, which can reveal
  mixed labels near a class boundary.
- **Keep competing classes.** The CLI and pipeline default to up to three
  neighbors per class. With more than two classes, the engine considers
  how close each class's closest reference is. By default it admits
  distances up to 1.5 times the smallest contextual distance, with a
  small floor for a near-zero distance. It uses the closest two classes
  if fewer qualify and the default cap is four. A binary task uses both
  classes when they are available.
- **Form tuples.** Each tuple consists of the query and one reference from
  each candidate class. The engine tries each combination of the chosen
  references and skips tuples with a reference whose feature vector is
  nearly identical to the query. The number of combinations grows as the
  product of the class pool sizes, and tuples can share references.

For implementation details, feature similarity is `max(0, 1 − d/D)`,
where `d` is the feature-space distance and `D` is the largest fitted
reference-pair distance with a floor for zero. Neighborhood comparison
uses the same normalization. Its distance is the average of the mean
nearest distances from each neighborhood to the other. Contextual
distance is one minus the blended similarity. Two compounds can differ
on individual descriptors while sharing many of the same neighboring
references. [Retrieval source](../molactagent/neighbors.py) · [Preprocessor](../molactagent/preprocessing.py)

### Decide a tuple from its feature alignment

For each tuple, keep features whose values differ across the references.
On each retained feature, the class of the uniquely closest reference
value gets one alignment count. A tie is neutral. For example, if the
query has 1 donor, and the two references have 0 and 2, that column adds
no count. The unique class with the largest positive tally is the
numeric baseline. A tied or zero tally gives `Unknown`. A tuple with
identical reference values on every feature returns `Unknown` without
asking the model.

The language model receives the tally alongside the feature table, neighboring rows, feature definitions and assay background. It judges which differences matter here. The validator checks the cited feature names, candidate classes, and quoted candidate and reference values against the displayed precision. A proposed class needs a driver supporting it. The local record retains the measured alignment and the accepted model decision separately.

| Outcome of a comparison | Effect on the decision |
| --- | --- |
| Valid model judgment, including a class different from the alignment leader | The accepted class and its model score go into the vote. The record saves `model_label`, `baseline_class` and `decision_source`. |
| Valid model abstention | The record saves `Unknown` with source `model_abstention`. |
| No valid reply after the correction attempts | The record saves `Unknown` with source `invalid_response` and the validation issue. |
| Request failure or indistinguishable reference feature values | The reason is retained. The comparison has no class vote. |

In v0.5.1 the numeric engine could replace a valid model label with the alignment leader. Use the original tag to reconstruct those historical runs. A saved historical field has the meaning assigned by its originating version.

### Combine tuple results

A decisive tuple adds its weight to the total for its **saved** class.
The aggregation uses the accepted model score. A score of zero adds zero
weight. New judgments require a valid score. Historical tuples that lack a
score use a weight of 0.5. `Unknown` tuples add no class weight.

The leading class must exceed the runner-up's summed weight by **more
than 0.05 × the number of decisive tuples**. If the lead falls short,
including an exact tie, or if no tuple is decisive, the result is
`Inconclusive`. The recorded class votes and their model weights determine the winner.

The final `confidence` is a heuristic. With a winning class, it
multiplies `0.5 + 0.5 × relative weight margin` by a factor that rises
with reference size and coverage. The relative margin is the winning
weight minus the runner-up weight, divided by their sum. The multiplier is
`0.5 + 0.25 × reference size score + 0.25 × coverage`. The reference size
score is the smallest candidate class's full reference count divided by
ten, capped at one. Coverage is the fraction of evaluated tuples that
gave a class. An inconclusive aggregation normally displays 0.4. An empty
result from before aggregation displays 0.

The estimator's `predict_proba` exposes normalized class support from
the weights. Its `predict_with_confidence` returns the label with the
separate final evidence score. Both values summarize the run and provide
no estimate of accuracy on new compounds. Driver attributions count
feature citations across tuples and sum the reported strengths by
favored class. These attributions connect the model's interpretations
to individual comparisons.
[Estimator interface](../molactagent/estimators/classifier.py) · [Numeric report guide](reports.md#reports-from-numeric-tables)

<a name="19-the-ccr-regression-backend"></a>

### Experimental regression

The feature-table path also offers experimental cross-classification
regression (CCR), exposed by `MolActAgentRegressor`, `run_regression` and
the numeric-target CLI. It groups the reference rows in two ways.
One view uses roughly equal-frequency target bins. The other clusters
the standardized feature vectors by cosine distance with average
linkage. The default requested group count is based on
`floor(sqrt(n)) + 1`, subject to the size and distinct values in the
reference set.

Each view uses the feature-table classifier. The regressor draws up to
two contextual neighbors from each selected class by default. A view
with an inconclusive classification can still supply a class from its
recorded class weights. CCR averages the selected reference targets,
weighted by each view's classification score by default. A reference
selected by both views receives weight from both. CCR can refuse when
the views yield no usable references or the aggregation has no usable
weight.

The interval spans the minimum and maximum selected reference targets.
It describes their spread and has no statistical coverage guarantee.
The confidence score is the mean classification score of the views that
supplied a class to CCR. The code remains experimental, and the
accompanying manuscript evaluates classification.
[CCR implementation reference](feature-table-design.md#experimental-cross-classification-regression) · [Regression status](experimental-regression.md)

## Model service and run checks

### Live model configuration

Both CLI engines use a service that implements the OpenAI-compatible
**Chat Completions** interface. The client configuration supplies the
service's `base_url`, `model_name` and `api_key`. The chosen endpoint must
support the specified model and request options. For
molecular runs the client requests JSON mode by default. If the service
can return JSON as text and rejects the JSON-mode parameter, use
`--plain-json`. Reply validation still applies.

For each field, explicit CLI options take precedence over supported
environment variables, which take precedence over the selected config
file. The connection variables are `MOLACTAGENT_API_KEY`,
`MOLACTAGENT_BASE_URL` and `MOLACTAGENT_MODEL`. The loader also reads
`MOLACTAGENT_TEMPERATURE` and `MOLACTAGENT_TIMEOUT`. Pass `--llm-config` to
select a file. Otherwise the loader looks upward from the current
directory for a known configuration filename, starting with
`llm_config.jsonc` at each level. If a file contains multiple profiles,
`--profile` selects one and the default selection is the last one.
`--molecular-profile` selects the chemical comparison mode.
[Live-model tutorial](tutorial.md#use-a-live-model) · [Configuration loader](../molactagent/config.py)

The molecular CLI uses the configured temperature and output budget,
which default to 0 and 16,384 tokens. Numeric classification tuples honor the configured client budget. V7 defaults to a 180-second timeout per HTTP attempt and up to three
retries for transient failures. The earlier profiles and numeric client default
to 120 seconds and up to ten retries. A transport retry and a
request to correct the response are separate operations. Check the
service's policies before sending structures and assay information.

### Validate before interpreting

For feature tables, `molactagent validate` checks input files without
contacting the model service. It checks the label or target column,
numeric feature compatibility, missing data, class coverage and possible
overlap in the tables. A live feature-table pipeline also checks service
reachability when the client supports it. Molecular runs parse and check
their structures and labels during input preparation. Their API failures
appear in the call records. These checks cover input and response
consistency. Comparable assay conditions and credible chemical arguments
require experimental judgment.
[Input checks](../molactagent/io.py) · [Numeric pipeline](../molactagent/pipeline.py)

### Replay molecular decisions

A schema 2 recording stores effective settings, software versions,
hashes of inputs and requests, and responses or request errors. CLI
recordings also store file fingerprints and column mappings. Replay
rebuilds the requests from the original input files, checks them against
the recording and recomputes the decisions offline.

Match the recorded RDKit version. v0.9.0 uses the recorded profile for
compatible v0.6.0 through v0.8.2 recordings, and selects the original panel
instructions for v0.5.0 and v0.5.1 schema 2 recordings. File,
settings and request checks still apply. Keep the historical inputs
byte-for-byte, including their original headers. Editing the CSVs to
add provenance columns changes their file fingerprints. For older schema 1
recordings, use v0.4.1 with its original options and dependencies.
[Replay walkthrough](tutorial.md#replay-a-complete-prediction) · [Replay source](../molactagent/_molecular_recording.py)

## Limits of the evidence

- **Reference coverage sets the scope.** A close analog with a measured
  result in the same assay can support a local comparison. A distant
  scaffold, missing substituent control or ambiguous stereochemistry
  weakens the inference. Retrieval can still supply the closest available
  references when all are distant.
- **Structural similarity is a calculated comparison.** Fingerprints and
  descriptors give a reproducible view of the supplied structures. They
  do not account for the full assay environment, a binding pose or every
  relevant protonation state. A small change can alter potency sharply.
- **A prediction can guide the next experiment.** Five replies from one
  panel are repeated assessments of shared evidence. The public CDK2
  example illustrates one assay decision with held-out activity. Broader
  accuracy requires evaluation on separate experimental data. To
  confirm a chemical inference, compare it with a measured result under
  the stated assay conditions.
- **Keep enough detail to audit the call.** Preserve the original
  structures, assay definitions, result JSON and any recording. Follow
  reference citations and check plausible opposing interpretations,
  abstentions and failures alongside the winning result.
  [Guide to reading reports](reports.md)
