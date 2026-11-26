"""How different are balanced sample weights computed on the whole tuning sample vs. on each training fold (XGB, S1)?"""
import numpy as np, pandas as pd, sys
from sklearn.model_selection import train_test_split, StratifiedGroupKFold
from sklearn.utils.class_weight import compute_sample_weight
tr = pd.read_csv(sys.argv[1]); tr.columns = [c.strip().lower() for c in tr.columns]; tr = tr.drop(columns=['id'])
tr['attack_cat'] = tr.attack_cat.astype(str).str.strip().replace({'Backdoors': 'Backdoor', '': 'Normal', 'nan': 'Normal'})
CAT = ['proto', 'service', 'state']; FEAT = [c for c in tr.columns if c not in ('label', 'attack_cat')]
tr[CAT] = tr[CAT].astype(str); tr[[c for c in FEAT if c not in CAT]] = tr[[c for c in FEAT if c not in CAT]].astype(np.float64)
h = pd.util.hash_pandas_object(tr[FEAT], index=False).values
dup = pd.DataFrame({'h': h, 'c': tr.attack_cat.values}).duplicated(['h', 'c']).values
assert dup.sum() == 67601
CLASSES = sorted(tr.attack_cat.unique()); ci = {c: i for i, c in enumerate(CLASSES)}
rows = []
for v, df in [('original', tr.reset_index(drop=True)), ('dedup', tr.loc[~dup].reset_index(drop=True))]:
    for t in ['binary', 'multiclass']:
        y = df.label.values if t == 'binary' else df.attack_cat.map(ci).values
        d, _, yy, _ = train_test_split(df, y, train_size=0.2, stratify=y, random_state=0)
        g = pd.util.hash_pandas_object(d[FEAT], index=False).values
        w_all = compute_sample_weight('balanced', yy)
        for k, (a, _) in enumerate(StratifiedGroupKFold(3, shuffle=True, random_state=0).split(d, yy, g)):
            w_fold = compute_sample_weight('balanced', yy[a]); r = w_all[a] / w_fold
            rows.append(dict(version=v, task=t, fold=k, max_rel_diff_pct=100 * np.abs(r - 1).max(), mean_rel_diff_pct=100 * np.abs(r - 1).mean()))
r = pd.DataFrame(rows); print(r.round(2).to_string(index=False)); print('overall max %.2f%%' % r.max_rel_diff_pct.max())
r.to_csv('v3_analysis/classweight_fold_check.csv', index=False)
