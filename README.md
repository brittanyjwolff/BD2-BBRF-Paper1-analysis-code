# Evaluating Multisystem Subtypes in Bipolar I Disorder: Evidence from Peripheral Biological and Psychological-Cognitive Measures

Analysis code for Wolff et al. (BD² Integrated Network, baseline data, N = 615 adults with bipolar I disorder).
The code reproduces every step from the merged BD² export to the results tables and figures.

**No participant data are included in this repository.** Data are available to registered researchers
through the BD² Data Platform: https://bd2datarelease.indocpilot.io/ (dataset version 2.18.58 baseline).

## Requirements

Python 3.10 or later (analyses were run on Python 3.13) with numpy, scipy, pandas, scikit-learn, diptest,
matplotlib and openpyxl:

```
pip install numpy scipy pandas scikit-learn matplotlib openpyxl diptest
```

No other packages are needed. The latent profile engine is included and validated
(`2_analysis/tests_validate_engine.py`).

## Before running

Put these files in `data/`:

- `Combined_BD2_v10_Wolff_Paper1.xlsx` (the merged baseline release, 615 participants)
- the BD² data dictionaries (`BD2_*_DICT_*.csv`) and `BD2_InauguralRelease_Biosample_LABS_METADATA_20260202.csv`
- for the medication variables: the concomitant medication export (`BD2_InauguralRelease_Clinical_CNMD_20260202.csv`), the medication class crosswalk (`BD2_CNMD_medications_coded_wide.xlsx`), and `Combined_BD2_v11_Wolff_Meds_Edit.xlsx` (SCID medication text, SCID interview date, and the free-text corrections log)

## Running

```
cd 1_data_preparation
python code_medications.py   # medication coding -> data/BD2_medication_variables.xlsx
python build_dataset.py      # subset, clean, score  -> outputs/_intermediate/
python codebook.py           # codebook, descriptives -> outputs/BD2_Paper1_analytic.xlsx

cd ../2_analysis
python run_all.py            # every analysis step in order (several hours; mostly the bootstrap LRT)
```

Each numbered script in `2_analysis` also runs on its own, in order, from inside that folder.
Random seeds are fixed throughout, so results reproduce exactly on the same data.

| Step | Script | What it does | Status |
|---|---|---|---|
| 0 | `tests_validate_engine.py` | Checks the LPA engine against scikit-learn and simulated data with known profiles | Validation |
| 1 | `01_prepare_lpa_data.py` | Eight indicators (log transforms, fasting insulin only, TSH 0.1 to 10 mIU/L), outcomes, covariates | Planned |
| 2 | `02_enumerate_profiles.py` | 1 to 6 profiles under 3 variance-covariance structures; re-fits non-replicated models with 1,000 starts | Planned |
| 2b | `02b_blrt.py` | Bootstrap likelihood ratio tests for the shared-covariance models | Planned |
| 3 | `03_inspect_solutions.py` | Profile means and plots | Planned |
| 4 | `04_sensitivity_skew.py` | Profiles after rank-based normalization (all indicators; PSQI only) | Planned (H1a criterion) |
| 4b | `04b_sensitivity_skew_alt.py` | Milder transformations (square-root, log, Yeo-Johnson) | Post hoc |
| 4c | `04c_single_skewed_population.py` | Direct comparison on untransformed indicators of two subgroups against a single population with skewed scores (Jacobian-adjusted likelihood); unimodality tests | Post hoc |
| 5 | `05_aim1_tests.py` | H1a, H1b, burden composites | Planned |
| 5b | `05b_indicator_correlations.py` | Full 8 x 8 indicator correlation matrix; the 15 cross-system correlations with FDR correction (Supplementary Table S8) | Post hoc |
| 6 | `06_aim1_sensitivity.py` | Global cognition replacing dispersion; hs-CRP > 10 mg/L excluded | Planned |
| 6b | `06b_site_sensitivity.py` | Indicators centered within recruitment site | Post hoc |
| 7 | `07_aim2_rsa.py` | H2a and H2b: response surface models for six outcomes | Planned (amended plan) |
| 8 | `08_secondary_sensitivity.py` | Secondary (stress-sleep vs dispersion; individual markers), sensitivity (medication, CRP, multiple imputation, MADRS without sleep item), covariate analyses | Planned (amended plan) |
| 8c | `08c_onset_sensitivity.py` | Childhood adjustment models excluding onset at or before age 11, and before age 13 | Post hoc |
| 8d | `08d_metabolic_medication_sensitivity.py` | Individual-marker and response surface models additionally adjusted for metformin, GLP-1 receptor agonist, SGLT2 inhibitor, and statin use | Post hoc |
| 8e | `08e_session_interval_sensitivity.py` | Response surface models restricted to participants whose two baseline sessions were 0 to 30 days apart, and adjusted for the interval | Post hoc |
| 8f | `08f_adjudicated_medication_check.py` | Agreement between the primary medication coding and the independently adjudicated BD2 medication release, and medication-adjusted models refit with the adjudicated variables. Needs the adjudicated release (restricted; not distributed); not part of `run_all.py` | Post hoc |
| 9 | `09_results_workbook.py` | Collects every table into `BD2_Paper1_results.xlsx` | Reporting |
| 10 | `10_figures_tables.py` | Manuscript Figures 1 to 3 and Table 1 | Reporting |
| 11 | `11_exploratory_resilience.py` | Exploratory addendum (specified 11 October 2026): childhood adjustment and functioning beyond biological burden and current symptoms | Exploratory |
| 12 | `12_resilience_table.py` | Coefficients for Supplementary Table S6 | Exploratory |

## Medication coding

`1_data_preparation/bd2_medication_pipeline.py` maps each concomitant medication record to a drug class
and derives participant-level indicators. `code_medications.py` runs it with the settings used in the
manuscript: current treatment is medication active at the baseline visit (the SCID interview date),
determined from recorded start and stop dates and reconciled against the SCID free-text medication
fields. `python code_medications.py ongoing` instead uses the form's ongoing-treatment flag, the
sensitivity coding reported in the supplement. `build_dataset.py` uses the resulting
`data/BD2_medication_variables.xlsx` in place of the medication variables in the merged file.
Manual adjudications that name participants are held with the restricted data and are read from an
optional local file; none are stored in this repository.

## Modules

- `lpa_engine.py`: latent profile analysis by EM with full-information maximum likelihood for missing data; equal-variance, free-variance, and shared-full-covariance structures; random starts with replication check; BIC, aBIC, AIC, entropy, posterior probabilities; bootstrap LRT.
- `rsa.py`: polynomial regression with response surface parameters a1 to a4 and bootstrap confidence intervals.
- `stats_utils.py`: OLS, linear-combination tests, Benjamini-Hochberg FDR, composites, rank-based inverse normal transform.

## Protocol and citation

The analysis protocol, including dated amendments, is available at https://doi.org/10.5281/zenodo.24961594.
Please cite the article and this archive (https://doi.org/10.5281/zenodo.24961518).

## License

MIT (see `LICENSE`).
