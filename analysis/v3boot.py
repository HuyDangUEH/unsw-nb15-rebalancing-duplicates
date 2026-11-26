import numpy as np, pandas as pd
from sklearn.metrics import f1_score
R='v3full'; A='v3_analysis'; out=[]
yt=np.load(f'{R}/y_true.npz'); C=list(yt['classes'])
B = 1000; rng = np.random.default_rng(2026)
def f1_boot(yv, p, idx, k):
    code = (yv * k + p).astype(np.int32); outv = np.zeros(len(idx))
    for a in range(0, len(idx), 50):
        cc = code[idx[a:a + 50]]
        cm = np.stack([np.bincount(row, minlength=k * k) for row in cc]).reshape(-1, k, k)
        tp = np.diagonal(cm, axis1=1, axis2=2); fn = cm.sum(2) - tp; fp = cm.sum(1) - tp; den = 2 * tp + fp + fn
        outv[a:a + 50] = np.nanmean(np.where(den > 0, 2 * tp / np.maximum(den, 1), np.nan), 1)
    return outv
S = ['none', 'class_weight', 'rus', 'rus_partial', 'smotenc']; rows = []
for t in ['binary', 'multiclass']:
    k = 2 if t == 'binary' else len(C); yv = yt[f'test_clean_{t}'].astype(np.int64); n = len(yv)
    idx = rng.integers(0, n, size=(B, n)).astype(np.int32)
    seedpick = rng.integers(0, 3, size=(B, 3))           # seeds resampled with replacement
    for v in ['original', 'dedup']:
        for m in ['DT', 'RF', 'XGB']:
            per = {}; pt = {}
            for s in S:
                P = [np.load(f'{R}/preds/{v}__{t}__{s}__{m}__{sd}__test_clean.npz')['y_pred'].astype(np.int64) for sd in [0, 1, 2]]
                per[s] = np.stack([f1_boot(yv, p, idx, k) for p in P], 1)          # (B, 3)
                pt[s] = [f1_score(yv, p, average='macro') for p in P]
            for s in S[1:]:
                rb = np.arange(B)[:, None]
                comb = per[s][rb, seedpick].mean(1) - per['none'][rb, rng.integers(0, 3, size=(B, 3))].mean(1)
                d_seed = np.array(pt[s]) - np.array(pt['none'])
                lo, hi = np.percentile(comb, [2.5, 97.5])
                rows.append(dict(task=t, version=v, model=m, strategy=s, delta=100 * d_seed.mean(), lo=100 * lo, hi=100 * hi,
                                 sig_combined=bool(lo > 0 or hi < 0), seeds_same_sign=bool((d_seed > 0).all() or (d_seed < 0).all()),
                                 seed_min=100 * d_seed.min(), seed_max=100 * d_seed.max()))
            print('done', t, v, m, flush=True)
sb = pd.DataFrame(rows); sb.to_csv(f'{A}/boot_delta_seedaware.csv', index=False)
sb['significant'] = sb.sig_combined & sb.seeds_same_sign
print(sb.round(2).to_string())
