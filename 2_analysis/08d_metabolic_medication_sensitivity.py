"""
08d  Post hoc sensitivity analysis: adjustment for metabolic medications.

Added after co-author review. Tests whether the individual-marker associations (S2) and the
response surface models are robust to current use of medications that act on the biological
indicators: metformin, GLP-1 receptor agonists, SGLT2 inhibitors, and statins.

Medication status
  metformin, GLP-1 receptor agonists : coded by 1_data_preparation/bd2_medication_pipeline.py
                                       (columns metformin_current, glp1_current)
  SGLT2 inhibitors, statins          : coded here from the same two sources the pipeline uses for
                                       current treatment (medications active at the baseline visit
                                       and the SCID free-text medication list). Combination products
                                       with metformin (e.g., Synjardy, Xigduo) are counted under
                                       metformin by the pipeline; they are identified here only when
                                       named by the participant, not from the form's category label.

Requires data/BD2_medication_variables.xlsx (written by code_medications.py) and analysis_data.csv.
Outputs: metabolic_medication_markers.csv, metabolic_medication_rsa.csv
"""
import importlib
import re
import numpy as np, pandas as pd
from pathlib import Path
from scipy import stats
from rsa import design
from stats_utils import BIO, zscore, ols, lincom, bh_fdr

HERE = Path(__file__).resolve().parent
m7 = importlib.import_module('07_aim2_rsa')
OUTCOMES = m7.OUTCOMES
BASE = ('age', 'male', 'site')
METAB = ['metformin_current', 'glp1_current', 'sglt2_current', 'statin_current']

# Any term ending in -statin(e) except the antifungal nystatin, or a statin brand name.
STATIN = re.compile(r'\b(?!nystatin)[a-z]*statine?\b|\b(lipitor|crestor|zocor|pravachol|livalo|zypitamag|mevacor|altoprev|'
                    r'lescol|vytorin|caduet)\b')
SGLT2 = re.compile(r'\b[a-z]*gliflozin\b|\b(jardiance|farxiga|invokana|steglatro|brenzavvy|inpefa|glyxambi|qtern|steglujan)\b')
# CNMD category labels list brand names for the whole category and must not be read as participant reports.
CATEGORY_LABEL = re.compile(r'metformin/metformin combo/glucophage/.*?xigduo xr', re.I)

med = pd.read_excel(HERE.parent / 'data' / 'BD2_medication_variables.xlsx', sheet_name='medication_variables')
text = (med.current_medication_names.fillna('') + ' ; ' + med.meds.fillna('').astype(str)).str.lower()
text = text.map(lambda t: CATEGORY_LABEL.sub(' ', t))
med['statin_current'] = text.str.contains(STATIN).astype(int)
med['sglt2_current'] = text.str.contains(SGLT2).astype(int)

a = pd.read_csv(HERE / 'analysis_data.csv').merge(med[['participant_id'] + METAB], on='participant_id', how='left')
print('Current use, n (of %d):' % len(a), {c: int(a[c].sum()) for c in METAB},
      '| any:', int((a[METAB].sum(axis=1) > 0).sum()))


def marker_models(covs):
    rows = []
    for o in OUTCOMES:
        for mk in BIO:
            sub = a[[o, mk] + covs].dropna()
            X = design(sub.assign(_none=0.0), mk, '_none', covs).drop(columns=['P', 'B2', 'BP', 'P2'])
            X = X.loc[:, (X != 0).any()]
            f = ols(zscore(sub[o]).values, X.values, list(X.columns))
            est, se, t, p = lincom(f, {'B': 1})
            crit = stats.t.ppf(.975, f['df'])
            rows.append(dict(outcome=OUTCOMES[o], marker=mk, n=len(sub), beta=est, se=se,
                             ci_low=est - crit * se, ci_high=est + crit * se, p=p))
    out = pd.DataFrame(rows)
    out['q'] = bh_fdr(out.p.values)
    return out


primary = marker_models(list(BASE) + ['current_med_ap', 'current_lithium'])
adjusted = marker_models(list(BASE) + ['current_med_ap', 'current_lithium'] + METAB)
mk = primary.merge(adjusted, on=['outcome', 'marker'], suffixes=('_primary', '_metabolic'))
mk.to_csv(HERE / 'metabolic_medication_markers.csv', index=False)
show = mk[(mk.q_primary < .05) | (mk.q_metabolic < .05)]
print(show[['outcome', 'marker', 'n_metabolic', 'beta_primary', 'q_primary', 'beta_metabolic', 'ci_low_metabolic',
            'ci_high_metabolic', 'p_metabolic', 'q_metabolic']].round(3).to_string(index=False))

rsa = m7.run_set(a, covs=BASE + tuple(METAB), label='E7: + metabolic medications (post hoc)')
rsa.to_csv(HERE / 'metabolic_medication_rsa.csv', index=False)
print(rsa[['label', 'n', 'a1', 'a1_ci_low', 'a1_ci_high', 'a1_q', 'a3', 'a3_ci_low', 'a3_ci_high', 'a3_q', 'a2_p', 'a4_p']]
      .round(3).to_string(index=False))
