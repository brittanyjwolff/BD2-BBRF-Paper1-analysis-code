"""
08f  Post hoc check: independently adjudicated medication release.

Added after co-author review. Compares the primary medication coding (medication active at the
diagnostic visit; code_medications.py) with the independently adjudicated BD2 medication release, in
which exposure is defined across the interval between the diagnostic and neurocognitive visits, and
refits the medication-adjusted models with the adjudicated variables.

  1. Agreement (Cohen's kappa) for the eight classes used in the manuscript.
  2. Individual-marker models (S2), with and without metabolic medication adjustment.
  3. Response surface models adjusted for antipsychotic and lithium use (E1) and for metabolic
     medications (E7).

Requires analysis_data.csv, data/BD2_medication_variables.xlsx, and the adjudicated release workbook
(sheet "Participant_Medications"), which is restricted data and is not distributed with this code.
Pass its path as the first argument, or place it in data/ as BD2_Medications_ADJUDICATED_RELEASE.xlsx.
Outputs: adjudicated_medication_agreement.csv, adjudicated_medication_markers.csv,
         adjudicated_medication_rsa.csv
"""
import importlib, re, sys
import pandas as pd
from pathlib import Path
from sklearn.metrics import cohen_kappa_score
from rsa import design
from stats_utils import BIO, zscore, ols, lincom, bh_fdr

HERE = Path(__file__).resolve().parent
m7 = importlib.import_module('07_aim2_rsa')
m8d = importlib.import_module('08d_metabolic_medication_sensitivity')   # statin and SGLT2 coding
OUTCOMES = m7.OUTCOMES
BASE = ('age', 'male', 'site')
REL = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parent / 'data' / 'BD2_Medications_ADJUDICATED_RELEASE.xlsx'

MAP = {'current_med_ap': 'any_antipsychotic_bsl1_bsl2_interval',
       'current_med_ms': 'any_mood_stabilizer_bsl1_bsl2_interval',
       'current_med_ad': 'any_antidepressant_bsl1_bsl2_interval',
       'current_lithium': 'lithium_therapeutic_bsl2',
       'metformin_current': 'metformin_bsl1_bsl2_interval',
       'glp1_current': 'glp1_bsl1_bsl2_interval',
       'sglt2_current': 'any_sglt2_inhibitor_bsl1_bsl2_interval',
       'statin_current': 'any_statin_bsl1_bsl2_interval'}

rel = pd.read_excel(REL, sheet_name='Participant_Medications', usecols=['participant_id'] + list(MAP.values()))
rel = rel.rename(columns={v: 'adj_' + k for k, v in MAP.items()})
prim = m8d.med[['participant_id'] + list(MAP)]
both = prim.merge(rel, on='participant_id')
agree = pd.DataFrame([dict(variable=k, n_primary=int(both[k].fillna(0).sum()), n_adjudicated=int(both['adj_' + k].sum()),
                           kappa=cohen_kappa_score(both[k].fillna(0).astype(int), both['adj_' + k].astype(int)))
                      for k in MAP])
agree.to_csv(HERE / 'adjudicated_medication_agreement.csv', index=False)

a = pd.read_csv(HERE / 'analysis_data.csv')
a = a.merge(prim[['participant_id'] + m8d.METAB], on='participant_id', how='left').merge(rel, on='participant_id', how='left')
P, PM = ['current_med_ap', 'current_lithium'], m8d.METAB
J, JM = ['adj_' + c for c in P], ['adj_' + c for c in PM]


def marker_models(covs):
    rows = []
    for o in OUTCOMES:
        for mk in BIO:
            sub = a[[o, mk] + covs].dropna()
            X = design(sub.assign(_none=0.0), mk, '_none', covs).drop(columns=['P', 'B2', 'BP', 'P2'])
            X = X.loc[:, (X != 0).any()]
            f = ols(zscore(sub[o]).values, X.values, list(X.columns))
            est, se, t, p = lincom(f, {'B': 1})
            rows.append(dict(outcome=OUTCOMES[o], marker=mk, n=len(sub), beta=est, p=p))
    out = pd.DataFrame(rows)
    out['q'] = bh_fdr(out.p.values)
    return out


mk = []
for tag, c1, c2 in [('S2', P, J), ('S2 + metabolic medications', P + PM, J + JM)]:
    m = marker_models(list(BASE) + c1).merge(marker_models(list(BASE) + c2), on=['outcome', 'marker', 'n'],
                                             suffixes=('_primary', '_adjudicated'))
    mk.append(m.assign(model=tag))
mk = pd.concat(mk, ignore_index=True)
mk.to_csv(HERE / 'adjudicated_medication_markers.csv', index=False)

rsa = pd.concat([m7.run_set(a, covs=BASE + tuple(J), label='E1 with adjudicated release'),
                 m7.run_set(a, covs=BASE + tuple(JM), label='E7 with adjudicated release')], ignore_index=True)
rsa.to_csv(HERE / 'adjudicated_medication_rsa.csv', index=False)

if __name__ == '__main__':
    pd.set_option('display.width', 220)
    print(agree.round(3).to_string(index=False))
    d = (mk.beta_primary - mk.beta_adjudicated).abs()
    print('marker models: max |difference in beta| = %.3f' % d.max())
    for tag, g in mk.groupby('model'):
        print(tag, '| q < .05 primary:', sorted(zip(g.outcome[g.q_primary < .05], g.marker[g.q_primary < .05])),
              '| adjudicated:', sorted(zip(g.outcome[g.q_adjudicated < .05], g.marker[g.q_adjudicated < .05])))
    print(rsa[['label', 'outcome', 'n', 'a1', 'a1_q', 'a3', 'a3_q']].round(3).to_string(index=False))
