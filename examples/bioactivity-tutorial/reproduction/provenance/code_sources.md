# Where the method and reproduction code live

For readers who want to inspect the implementation: the method is part of the MolActAgent program; the example folder supplies the measurements and saved AI answers needed to repeat this walkthrough.

| Location | Purpose |
|---|---|
| `molactagent/assay_agent/profiles/standard/` | Retrieves same-assay references, builds chemical comparisons and requests AI judgments for the standard assay profile. |
| `molactagent/assay_agent/profiles/small_assay/` | Provides the assay-weighted reference selection used for the small CHEMBL1131001 dataset. |
| `molactagent/assay_agent/profiles/evidence_review/` | Checks local support and requests additional AI judgments when the evidence condition is met. |
| `molactagent/assay_agent/site_evidence.py` | Builds the structural-site evidence used in the molecular comparison. |
| `examples/bioactivity-tutorial/reproduction/code/` | Connects the package method to the example measurements, recorded responses and result tables. |
| `examples/bioactivity-tutorial/reproduction/evidence/` | Contains the recorded requests and responses required for deterministic replay. |

The tutorial command imports the method from the installed MolActAgent package. The reproduction folder supplies the assay data, run settings, saved responses and reporting code; it does not include a second copy of the MolActAgent package.
