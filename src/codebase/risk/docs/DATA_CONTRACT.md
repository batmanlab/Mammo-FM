# Risk training manifest

The [training loader](../src/codebase/mayo_mammofm_risk/data.py) reads one row per DICOM image. Each complete exam needs left and right CC and MLO views. Set patient-disjoint splits before training.

| Information | Default columns |
| --- | --- |
| DICOM path | `file` |
| Patient and exam | `patient_id`, `AccessionNumber` |
| Image view | `laterality`, `view` |
| Assignment | `split` or the configured fold column |
| Outcomes | `cancer1yr_updated` through `cancer5yr_updated` |
| Follow-up availability | `known_yr1` through `known_yr5`, or `cancer_registry` and `years_to_last_followup` |
| Stage 1 teacher probabilities | `1_year_risk` through `5_year_risk` |

See the [training instructions](../README.md) for column overrides and split selection.
