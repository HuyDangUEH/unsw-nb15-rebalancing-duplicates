"""Row vs. feature-hash-group bootstrap on test_full, where duplicate multiplicity is large."""
import numpy as np, pandas as pd, sys
R, A = 'v3full', 'v3_analysis'
yt = np.load(f'{R}/y_true.npz'); C = list(yt['classes'])
M, S, V, SEEDS = ['DT', 'RF', 'XGB'], ['none', 'class_weight', 'rus', 'rus_partial', 'smotenc'], ['original', 'dedup'], [0, 1, 2]
P = lambda v, t, s, m, sd: np.load(f'{R}/preds/{v}__{t}__{s}__{m}__{sd}__test_full.npz')['y_pred'].astype(np.int64)
te = pd.read_csv(sys.argv[1]); te.columns = [c.strip().lower() for c in te.columns]; te = te.drop(columns=['id'])
CAT = ['proto', 'service', 'state']; FEAT = [c for c in te.columns if c not in ('label', 'attack_cat')]
te[CAT] = te[CAT].astype(str); te[[c for c in FEAT if c not in CAT]] = te[[c for c in FEAT if c not in CAT]].astype(np.float64)
gid = pd.factorize(pd.util.hash_pandas_object(te[FEAT], index=False).values)[0]; G = gid.max() + 1; n = len(gid)
print(f'test_full: {n} records, {G} groups, largest {np.bincount(gid).max()}')
rng = np.random.default_rng(2026); B = 1000
Wg = np.stack([np.bincount(rng.integers(0, G, G), minlength=G)[gid] for _ in range(B)]).astype(np.uint16)
Wr = np.stack([np.bincount(rng.integers(0, n, n), minlength=n) for _ in range(B)]).astype(np.uint16)
def f1w(y, p, k, W):
    code = y * k + p; out = np.empty(B)
    for i in range(B):
        cm = np.bincount(code, weights=W[i].astype(np.float64), minlength=k * k).reshape(k, k); tp = np.diag(cm)
        den = 2 * tp + (cm.sum(0) - tp) + (cm.sum(1) - tp); out[i] = np.mean((2 * tp / np.maximum(den, 1e-12))[den > 0])
    return out
rows = []
for t in ['binary', 'multiclass']:
    k = 2 if t == 'binary' else len(C); y = yt[f'test_full_{t}'].astype(np.int64)
    for v in V:
        for m in M:
            per = {(s, w): np.stack([f1w(y, P(v, t, s, m, sd), k, W) for sd in SEEDS], 1) for s in S for w, W in [('row', Wr), ('grp', Wg)]}
            for s in S[1:]:
                rec = dict(task=t, version=v, model=m, strategy=s)
                for w in ['row', 'grp']:
                    rb = np.arange(B)[:, None]; pick = rng.integers(0, 3, (B, 3))
                    comb = per[(s, w)][rb, pick].mean(1) - per[('none', w)][rb, pick].mean(1)
                    lo, hi = 100 * np.percentile(comb, [2.5, 97.5]); rec[f'{w}_lo'], rec[f'{w}_hi'] = lo, hi; rec[f'{w}_sig'] = bool(lo > 0 or hi < 0)
                rows.append(rec)
        print('done', t, flush=True)
d = pd.DataFrame(rows); d['row_w'] = d.row_hi - d.row_lo; d['grp_w'] = d.grp_hi - d.grp_lo
d.to_csv(f'{A}/group_bootstrap_test_full.csv', index=False)
print('width ratio grp/row: median %.2f, max %.2f' % ((d.grp_w / d.row_w).median(), (d.grp_w / d.row_w).max()))
print('verdict changes (CI excludes 0):', int((d.row_sig != d.grp_sig).sum()), 'of', len(d))
print(d[d.row_sig != d.grp_sig][['task', 'version', 'model', 'strategy', 'row_lo', 'row_hi', 'grp_lo', 'grp_hi']].round(2).to_string(index=False))
