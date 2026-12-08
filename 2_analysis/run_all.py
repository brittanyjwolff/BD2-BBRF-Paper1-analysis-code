"""
run_all.py  Reproduce every BD2 Paper 1 analysis in order.

Requirements: Python >= 3.10, numpy, scipy, pandas, scikit-learn, matplotlib, openpyxl.
Place BD2_Paper1_analytic.xlsx one folder up in outputs/ or pass its path to step 01.
Total run time is several hours, almost all of it in the bootstrap LRT (02b) and in
re-fitting models whose best log-likelihood did not replicate. Every script also runs
on its own, in this order.
"""
import subprocess, sys

STEPS = [
    ['tests_validate_engine.py'],                 # engine checks vs scikit-learn + simulation
    ['01_prepare_lpa_data.py'],                   # indicators, outcomes, covariates
    ['02_enumerate_profiles.py'],                 # 1-6 profiles x 3 parameterizations
    ['02b_blrt.py', 'EEE', '2', '4', '100'],      # bootstrap LRTs, leading parameterization
    ['03_inspect_solutions.py', 'EEE:2', 'EEE:3', 'EEE:4'],
    ['04_sensitivity_skew.py'],                   # profiles vs indicator non-normality
    ['04b_sensitivity_skew_alt.py'],              # post hoc: milder transformations
    ['04c_single_skewed_population.py'],          # post hoc: single skewed population vs two subgroups
    ['05_aim1_tests.py'],                         # H1a, H1b, burden composites
    ['05b_indicator_correlations.py'],            # post hoc: full indicator correlation matrix
    ['06_aim1_sensitivity.py'],                   # global cognition; hs-CRP > 10 excluded
    ['06b_site_sensitivity.py'],                  # post hoc: site-centered Aim 1 checks
    ['07_aim2_rsa.py'],                           # H2a, H2b response surface models
    ['08_secondary_sensitivity.py'],              # secondary, sensitivity, covariates
    ['08c_onset_sensitivity.py'],                 # post hoc: onset-age exclusions
    ['08d_metabolic_medication_sensitivity.py'],  # post hoc: metabolic medication adjustment
    ['08e_session_interval_sensitivity.py'],      # post hoc: interval between the two baseline sessions
    # 08f_adjudicated_medication_check.py is run separately: it needs the restricted adjudicated medication release
    ['11_exploratory_resilience.py'],             # exploratory addendum (11 Oct 2026)
    ['12_resilience_table.py'],                   # Supplementary Table S6 coefficients
    ['09_results_workbook.py'],                   # collect all tables into one workbook
]
for step in STEPS:
    print('\n=== running', ' '.join(step), flush=True)
    subprocess.run([sys.executable, *step], check=True)
