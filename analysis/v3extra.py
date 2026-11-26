"""Additional analyses requested by the advisor (computed from saved v3 predictions; no retraining)."""
import numpy as np, pandas as pd, json, sys
from sklearn.metrics import precision_recall_fscore_support, f1_score
R, A = 'v3full', 'v3_analysis'
TEST_CSV = sys.argv[1]
r = pd.read_csv(f'{R}/results.csv'); yt = np.load(f'{R}/y_true.npz'); C = list(yt['classes'])
M, S, V, SEEDS = ['DT', 'RF', 'XGB'], ['none', 'class_weight', 'rus', 'rus_partial', 'smotenc'], ['original', 'dedup'], [0, 1, 2]
L = {'none': 'S0 None', 'class_weight': 'S1 Class weight', 'rus': 'S2 Full RUS', 'rus_partial': 'S3 Partial RUS', 'smotenc': 'S4 SMOTENC'}
P = lambda v, t, s, m, sd, e: np.load(f'{R}/preds/{v}__{t}__{s}__{m}__{sd}__{e}.npz')['y_pred'].astype(np.int64)
out = []
def say(x): out.append(str(x)); print(x, flush=True)
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 30)

# ---------- 1. scenarios A-D, mean ± SD, with Weighted-F1 and Balanced Accuracy (macro-recall = balanced accuracy)
SC = {'A': ('original', 'test_full'), 'B': ('original', 'test_clean'), 'C': ('dedup', 'test_full'), 'D': ('dedup', 'test_clean')}
rows = []
for t in ['binary', 'multiclass']:
    for sc, (v, e) in SC.items():
        y = yt[f'{e}_{t}'].astype(np.int64)
        for m in M:
            for s in S:
                mf, wf, ba = [], [], []
                for sd in SEEDS:
                    p = P(v, t, s, m, sd, e)
                    mf.append(f1_score(y, p, average='macro')); wf.append(f1_score(y, p, average='weighted'))
                    ba.append(r[(r.version == v) & (r.task == t) & (r.strategy == s) & (r.model == m) & (r.seed == sd) & (r.eval_set == e)].macro_recall.item())
                rows.append(dict(task=t, scenario=sc, train=v, test=e, model=m, strategy=s,
                                 macro_f1=np.mean(mf), macro_f1_sd=np.std(mf, ddof=1), weighted_f1=np.mean(wf), weighted_f1_sd=np.std(wf, ddof=1),
                                 balanced_acc=np.mean(ba), balanced_acc_sd=np.std(ba, ddof=1)))
sc = pd.DataFrame(rows); sc.to_csv(f'{A}/scenarios_ABCD_mean_sd.csv', index=False)
for t in ['binary', 'multiclass']:
    pv = sc[sc.task == t].pivot_table(index=['model', 'strategy'], columns='scenario', values='macro_f1')
    say(f'\nMACRO-F1 scenarios A-D ({t})\n{pv.round(3).to_string()}')
    d = 100 * (pv.C - pv.A); say(f'{t}: C-A (dedup training, test_full) range {d.min():.2f}..{d.max():.2f}; D-B range {(100*(pv.D-pv.B)).min():.2f}..{(100*(pv.D-pv.B)).max():.2f}')
say(f"max SD of macro-F1 over seeds (x100): {100*sc.macro_f1_sd.max():.2f}; median {100*sc.macro_f1_sd.median():.2f}")

# ---------- 2. per-class precision / recall / F1, multiclass, scenario D
rows = []
y = yt['test_clean_multiclass'].astype(np.int64); support = np.bincount(y, minlength=len(C))
for m in M:
    for s in S:
        prf = np.mean([precision_recall_fscore_support(y, P('dedup', 'multiclass', s, m, sd, 'test_clean'), labels=range(len(C)), zero_division=0)[:3] for sd in SEEDS], 0)
        for i, c in enumerate(C):
            rows.append(dict(model=m, strategy=s, cls=c, support=int(support[i]), precision=prf[0][i], recall=prf[1][i], f1=prf[2][i]))
pc = pd.DataFrame(rows); pc.to_csv(f'{A}/per_class_prf_multiclass_D.csv', index=False)
for m, s in [('XGB', 'none'), ('XGB', 'class_weight')]:
    say(f'\nPer-class P/R/F1, multiclass, dedup + test_clean, {m} {s}\n' + pc[(pc.model == m) & (pc.strategy == s)].set_index('cls')[['support', 'precision', 'recall', 'f1']].round(3).to_string())
heat = pc.pivot_table(index=['model', 'strategy'], columns='cls', values='recall'); heat.to_csv(f'{A}/per_class_recall_heatmap_D.csv')

# ---------- 3. Pareto-efficient binary configurations (maximise recall, minimise FPR), test_clean
m_ = pd.read_csv(f'{A}/mean_over_seeds.csv')
b = m_[(m_.task == 'binary') & (m_.eval_set == 'test_clean')][['version', 'model', 'strategy', 'recall', 'fpr', 'macro_f1']].reset_index(drop=True)
def pareto(df):
    keep = []
    for i, x in df.iterrows():
        dom = ((df.recall >= x.recall) & (df.fpr <= x.fpr) & ((df.recall > x.recall) | (df.fpr < x.fpr))).any()
        keep.append(not dom)
    return np.array(keep)
b['pareto_within_version'] = False
for v in V:
    idx = b.version == v; b.loc[idx, 'pareto_within_version'] = pareto(b[idx])
b['pareto_all'] = pareto(b)
b.sort_values(['version', 'fpr']).to_csv(f'{A}/pareto_binary_test_clean.csv', index=False)
say('\nPareto-efficient binary configurations (test_clean)\n' + b[b.pareto_within_version].sort_values(['version', 'fpr']).round(4).to_string(index=False))
# operating recommendations: best recall at FPR budgets (dedup)
for budget in [0.24, 0.25, 0.27]:
    x = b[(b.version == 'dedup') & (b.fpr <= budget)].sort_values('recall', ascending=False).head(1)
    say(f'dedup, FPR <= {budget}: best recall ' + (x[['model', 'strategy', 'recall', 'fpr']].round(4).to_string(index=False, header=False) if len(x) else 'none'))
# cases where macro-F1 rises but the operating point does not improve (recall down AND fpr not down) or recall and fpr both up
base = b[b.strategy == 'none'].set_index(['version', 'model'])
cases = []
for _, x in b[b.strategy != 'none'].iterrows():
    z = base.loc[(x.version, x.model)]
    cases.append(dict(version=x.version, model=x.model, strategy=x.strategy, d_macro_f1=100 * (x.macro_f1 - z.macro_f1), d_recall=100 * (x.recall - z.recall), d_fpr=100 * (x.fpr - z.fpr)))
cases = pd.DataFrame(cases); cases.to_csv(f'{A}/binary_operating_shift.csv', index=False)
say('\nBinary: Macro-F1 up but operating point not better (FPR not down by >=0.5 pt):\n' + cases[(cases.d_macro_f1 > 0) & (cases.d_fpr > -0.5)].round(2).to_string(index=False))

# ---------- 4. samples removed by RUS / synthesised by SMOTENC (seed 0; identical class totals across seeds)
dist = [json.loads(l) for l in open(f'{R}/class_distribution.jsonl')]
rows = []
for d in dist:
    if d['seed'] != 0: continue
    bef, aft = np.array(d['before']), np.array(d['after'])
    rows.append(dict(version=d['version'], task=d['task'], strategy=d['strategy'], n_before=int(bef.sum()), n_after=int(aft.sum()),
                     removed=int(np.clip(bef - aft, 0, None).sum()), synthesised=int(np.clip(aft - bef, 0, None).sum()),
                     kept_pct=100 * aft.sum() / bef.sum()))
cnt = pd.DataFrame(rows); cnt.to_csv(f'{A}/resampling_counts.csv', index=False)
say('\nResampling counts (seed 0)\n' + cnt[cnt.strategy.isin(['rus', 'rus_partial', 'smotenc'])].round(1).to_string(index=False))
# min class size check for SMOTENC k=5
mc = [d for d in dist if d['strategy'] == 'smotenc' and d['task'] == 'multiclass' and d['seed'] == 0]
say('smallest class before SMOTENC (multiclass): ' + str({d['version']: min(d['before']) for d in mc}) + ' -> k_neighbors = 5 is feasible')

# ---------- 5. group bootstrap by feature hash on test_clean (robustness check of the CIs)
te = pd.read_csv(TEST_CSV); te.columns = [c.strip().lower() for c in te.columns]; te = te.drop(columns=['id'])
te['attack_cat'] = te.attack_cat.astype(str).str.strip().replace({'Backdoors': 'Backdoor', '': 'Normal', 'nan': 'Normal'})
CAT = ['proto', 'service', 'state']; FEAT = [c for c in te.columns if c not in ('label', 'attack_cat')]
te[CAT] = te[CAT].astype(str); te[[c for c in FEAT if c not in CAT]] = te[[c for c in FEAT if c not in CAT]].astype(np.float64)
h = pd.util.hash_pandas_object(te[FEAT], index=False).values
clean = np.load(f'{R}/audit/masks.npz')['clean']; assert clean.sum() == 53915
hc = h[clean]; gid = pd.factorize(hc)[0]; G = gid.max() + 1
say(f'\ntest_clean: {len(hc)} records in {G} feature-hash groups (largest group {np.bincount(gid).max()})')
rng = np.random.default_rng(2026); B = 1000
W = np.stack([np.bincount(rng.integers(0, G, G), minlength=G)[gid] for _ in range(B)]).astype(np.uint8)   # (B, n) row weights
def f1w(y, p, k):
    code = y * k + p; outv = np.empty(B)
    for i in range(B):
        cm = np.bincount(code, weights=W[i].astype(np.float64), minlength=k * k).reshape(k, k); tp = np.diag(cm); den = 2 * tp + (cm.sum(0) - tp) + (cm.sum(1) - tp)
        outv[i] = np.mean(np.where(den > 0, 2 * tp / np.maximum(den, 1e-12), np.nan)[den > 0])
    return outv
old = pd.read_csv(f'{A}/boot_delta_seedaware.csv'); rows = []
for t in ['binary', 'multiclass']:
    k = 2 if t == 'binary' else len(C); y = yt[f'test_clean_{t}'].astype(np.int64)
    for v in V:
        for m in M:
            per = {s: np.stack([f1w(y, P(v, t, s, m, sd, 'test_clean'), k) for sd in SEEDS], 1) for s in S}
            for s in S[1:]:
                rb = np.arange(B)[:, None]
                comb = per[s][rb, rng.integers(0, 3, (B, 3))].mean(1) - per['none'][rb, rng.integers(0, 3, (B, 3))].mean(1)
                lo, hi = 100 * np.percentile(comb, [2.5, 97.5]); o = old[(old.task == t) & (old.version == v) & (old.model == m) & (old.strategy == s)].iloc[0]
                rows.append(dict(task=t, version=v, model=m, strategy=s, delta=o.delta, row_lo=o.lo, row_hi=o.hi, grp_lo=lo, grp_hi=hi,
                                 sig_row=bool(o.sig_combined and o.seeds_same_sign), sig_grp=bool((lo > 0 or hi < 0) and o.seeds_same_sign)))
        print('group boot done', t, v, flush=True)
gb = pd.DataFrame(rows); gb.to_csv(f'{A}/group_bootstrap_vs_row.csv', index=False)
say(f'Group vs row bootstrap: significance verdict differs in {(gb.sig_row != gb.sig_grp).sum()} of {len(gb)} comparisons; '
    f'max |CI bound difference| = {max((gb.grp_lo - gb.row_lo).abs().max(), (gb.grp_hi - gb.row_hi).abs().max()):.2f} points')
say(gb[gb.sig_row != gb.sig_grp].round(2).to_string(index=False))
open(f'{A}/extra_summary.txt', 'w', encoding='utf-8').write('\n'.join(out))
