"""v3 confirmatory analysis per Ke_hoach_phan_tich_v3 (H1, H2a, H2b, H3) + descriptive analyses."""
import numpy as np, pandas as pd, json, sys
from sklearn.metrics import f1_score, balanced_accuracy_score, precision_score
R = 'v3full'; A = 'v3_analysis'
import os; os.makedirs(A, exist_ok=True)
r = pd.read_csv(f'{R}/results.csv')
yt = np.load(f'{R}/y_true.npz'); C = list(yt['classes'])
mk = np.load(f'{R}/audit/masks.npz'); ov = mk['overlap']
M, S, V, SEEDS = ['DT', 'RF', 'XGB'], ['none', 'class_weight', 'rus', 'rus_partial', 'smotenc'], ['original', 'dedup'], [0, 1, 2]
RARE = ['Analysis', 'Backdoor', 'Shellcode', 'Worms']
P = lambda v, t, s, m, sd, e: np.load(f'{R}/preds/{v}__{t}__{s}__{m}__{sd}__{e}.npz')
out = []
def say(x): out.append(str(x)); print(x, flush=True)

g = r.groupby(['eval_set', 'task', 'version', 'model', 'strategy'])
mean = g.mean(numeric_only=True).reset_index(); sd = g.std(numeric_only=True).reset_index()
mean.to_csv(f'{A}/mean_over_seeds.csv', index=False); sd.to_csv(f'{A}/sd_over_seeds.csv', index=False)
def val(e, t, v, m, s, col):
    return mean[(mean.eval_set == e) & (mean.task == t) & (mean.version == v) & (mean.model == m) & (mean.strategy == s)][col].item()

# ---------------- main tables: macro-F1 mean ± SD on test_clean
for t in ['binary', 'multiclass']:
    tab = {}
    for v in V:
        for m in M:
            tab[(v, m)] = {s: f"{100*val('test_clean', t, v, m, s, 'macro_f1'):.2f} ± {100*sd[(sd.eval_set=='test_clean')&(sd.task==t)&(sd.version==v)&(sd.model==m)&(sd.strategy==s)]['macro_f1'].item():.2f}" for s in S}
    T = pd.DataFrame(tab).T; T.to_csv(f'{A}/macroF1_test_clean_{t}.csv'); say(f'\nMACRO-F1 x100 test_clean {t}\n{T.to_string()}')

# ---------------- H1
say('\n=== H1 (binary, test_clean, RF & XGB): max dedup gain < 50% of max original gain')
h1 = []
for m in ['RF', 'XGB']:
    gains = {v: {s: 100 * (val('test_clean', 'binary', v, m, s, 'macro_f1') - val('test_clean', 'binary', v, m, 'none', 'macro_f1')) for s in S[1:]} for v in V}
    go, gd = max(gains['original'].values()), max(gains['dedup'].values())
    ok = go > 0 and gd < 0.5 * go
    h1.append(ok); say(f'{m}: original gains {({k: round(x, 2) for k, x in gains["original"].items()})} max={go:.2f}; dedup gains {({k: round(x, 2) for k, x in gains["dedup"].items()})} max={gd:.2f}; ratio={gd/go:.2f} -> {"PASS" if ok else "FAIL"}')
say(f'H1: {"ACCEPTED" if all(h1) else "REJECTED"}')

# ---------------- H2a (multiclass, dedup, test_clean)
say('\n=== H2a (multiclass, dedup, test_clean): rare recall up AND attack FPR up, >= 9/12')
rows = []
for m in M:
    rr0 = np.mean([val('test_clean', 'multiclass', 'dedup', m, 'none', f'recall_{c}') for c in RARE]); f0 = val('test_clean', 'multiclass', 'dedup', m, 'none', 'fpr')
    for s in S[1:]:
        rr = np.mean([val('test_clean', 'multiclass', 'dedup', m, s, f'recall_{c}') for c in RARE]); f = val('test_clean', 'multiclass', 'dedup', m, s, 'fpr')
        rows.append(dict(model=m, strategy=s, rare_recall_S0=rr0, rare_recall=rr, d_rare=rr - rr0, fpr_S0=f0, fpr=f, d_fpr=f - f0, both=(rr > rr0) and (f > f0)))
h2a = pd.DataFrame(rows); h2a.to_csv(f'{A}/H2a.csv', index=False); say(h2a.round(4).to_string()); n = int(h2a.both.sum())
say(f'H2a: {n}/12 -> {"ACCEPTED" if n >= 9 else "REJECTED"}')

# ---------------- H2b (binary, dedup, test_clean)
say('\n=== H2b (binary, dedup, test_clean): FPR down AND attack recall not up, >= 9/12')
rows = []
for m in M:
    r0 = val('test_clean', 'binary', 'dedup', m, 'none', 'recall'); f0 = val('test_clean', 'binary', 'dedup', m, 'none', 'fpr')
    for s in S[1:]:
        rc = val('test_clean', 'binary', 'dedup', m, s, 'recall'); f = val('test_clean', 'binary', 'dedup', m, s, 'fpr')
        rows.append(dict(model=m, strategy=s, recall_S0=r0, recall=rc, d_recall=rc - r0, fpr_S0=f0, fpr=f, d_fpr=f - f0, both=(f < f0) and (rc <= r0)))
h2b = pd.DataFrame(rows); h2b.to_csv(f'{A}/H2b.csv', index=False); say(h2b.round(4).to_string()); n = int(h2b.both.sum())
say(f'H2b: {n}/12 -> {"ACCEPTED" if n >= 9 else "REJECTED"}')

# ---------------- H3
say('\n=== H3 (binary, RF/XGB, S0/S2, both versions)')
yf = yt['test_full_binary'].astype(int); yc = yt['test_clean_binary'].astype(int)
pi_c = (yc == 0).mean(); pi_f = (yf == 0).mean()
w = np.where(yf == 0, pi_c / pi_f, (1 - pi_c) / (1 - pi_f))           # exact re-weighting of test_full to test_clean's Normal share
say(f'Normal share test_full {pi_f:.4f}, test_clean {pi_c:.4f}')
rows = []
for v in V:
    for m in ['RF', 'XGB']:
        for s in ['none', 'rus']:
            acc = []
            for sd_ in SEEDS:
                pf = P(v, 'binary', s, m, sd_, 'test_full')['y_pred'].astype(int); pc = P(v, 'binary', s, m, sd_, 'test_clean')['y_pred'].astype(int)
                def rf(mask):
                    yy, pp = yf[mask], pf[mask]
                    return ((pp == 1) & (yy == 1)).sum() / (yy == 1).sum(), ((pp == 1) & (yy == 0)).sum() / (yy == 0).sum()
                acc.append([f1_score(yf, pf, average='macro'), f1_score(yf, pf, average='macro', sample_weight=w), f1_score(yc, pc, average='macro'), *rf(ov), *rf(~ov)])
            a = np.mean(acc, 0)
            rows.append(dict(version=v, model=m, strategy=s, f1_full=a[0], f1_full_rw=a[1], f1_clean=a[2], drop=a[0] - a[2], drop_rw=a[0] - a[1],
                             reproduced=(a[0] - a[1]) / (a[0] - a[2]), recall_ov=a[3], fpr_ov=a[4], recall_nonov=a[5], fpr_nonov=a[6],
                             overlap_easier=(a[3] > a[5]) and (a[4] < a[6])))
h3 = pd.DataFrame(rows); h3.to_csv(f'{A}/H3.csv', index=False); say(h3.round(4).to_string())
ra = h3.reproduced.mean(); rb = h3['drop_rw'].sum() / h3['drop'].sum(); ne = int(h3.overlap_easier.sum())
say(f'(a) mean reproduced fraction = {ra:.3f} (ratio of summed drops {rb:.3f}) -> {"PASS" if ra >= 0.7 else "FAIL"}; (b) configs where overlap easier: {ne} -> {"PASS" if ne == 0 else "FAIL"}')
say(f'H3: {"ACCEPTED" if (ra >= 0.7 and ne == 0) else "REJECTED"}')

# ---------------- descriptive: 4 eval sets (test_full/unique/nonoverlap/clean), binary & multiclass, S0
say('\n=== Sensitivity by eval set (macro-F1 x100, mean over seeds)')
for t in ['binary', 'multiclass']:
    d = mean[(mean.task == t)].pivot_table(index=['version', 'model', 'strategy'], columns='eval_set', values='macro_f1')[['test_full', 'test_unique', 'test_nonoverlap', 'test_clean']] * 100
    d.to_csv(f'{A}/evalsets_{t}.csv'); say(f'{t}\n{d.round(2).to_string()}')

# ---------------- prior correction of S0 (binary, test_clean)
say('\n=== Prior correction of S0 (binary, test_clean)')
rows = []
for v in V:
    trc = [json.loads(l) for l in open(f'{R}/class_distribution.jsonl')]
    b = next(x for x in trc if x['version'] == v and x['task'] == 'binary')['before']; ratio = b[0] / b[1]
    for m in M:
        f = []
        for sd_ in SEEDS:
            p = P(v, 'binary', 'none', m, sd_, 'test_clean')['proba'].astype(float); p = np.clip(p, 1e-6, 1 - 1e-6)
            f.append(f1_score(yc, (p / (1 - p) * ratio > 1).astype(int), average='macro'))
        g0, gp, gr = val('test_clean', 'binary', v, m, 'none', 'macro_f1'), np.mean(f), val('test_clean', 'binary', v, m, 'rus', 'macro_f1')
        rows.append(dict(version=v, model=m, none=g0, none_prior=gp, rus=gr, gain_prior=100 * (gp - g0), gain_rus=100 * (gr - g0), recovered=(gp - g0) / (gr - g0) if gr != g0 else np.nan))
pc = pd.DataFrame(rows); pc.to_csv(f'{A}/prior_correction.csv', index=False); say(pc.round(4).to_string())

# ---------------- extra metrics: weighted-F1, balanced accuracy, precision (macro) on test_clean
rows = []
for v in V:
    for t in ['binary', 'multiclass']:
        y = yt[f'test_clean_{t}'].astype(int)
        for m in M:
            for s in S:
                acc = []
                for sd_ in SEEDS:
                    p = P(v, t, s, m, sd_, 'test_clean')['y_pred'].astype(int)
                    acc.append([f1_score(y, p, average='weighted'), balanced_accuracy_score(y, p), precision_score(y, p, average='macro', zero_division=0),
                                f1_score(y, p, average='macro')])
                a = np.array(acc)
                rows.append(dict(version=v, task=t, model=m, strategy=s, weighted_f1=a[:, 0].mean(), weighted_f1_sd=a[:, 0].std(ddof=1),
                                 balanced_acc=a[:, 1].mean(), balanced_acc_sd=a[:, 1].std(ddof=1), macro_precision=a[:, 2].mean(), macro_f1=a[:, 3].mean()))
pd.DataFrame(rows).to_csv(f'{A}/extra_metrics_test_clean.csv', index=False)

# ---------------- v2 vs v3 (test_clean macro-F1)
r2 = pd.read_csv('v2full/results.csv'); r2 = r2[r2.eval_set == 'test_clean'].groupby(['task', 'version', 'model', 'strategy']).macro_f1.mean()
r3 = mean[mean.eval_set == 'test_clean'].set_index(['task', 'version', 'model', 'strategy']).macro_f1
cmp = pd.DataFrame({'v2': r2, 'v3': r3}); cmp['diff'] = 100 * (cmp.v3 - cmp.v2); cmp.to_csv(f'{A}/v2_vs_v3.csv')
say(f'\n=== v3 - v2 (macro-F1 points, test_clean): mean {cmp["diff"].mean():.2f}, |diff| max {cmp["diff"].abs().max():.2f}')
say(cmp.groupby(level=[0, 1])['diff'].describe().round(2).to_string())
say(f'Spearman rank corr per task: ' + str({t: round(cmp.loc[t].corr(method="spearman").loc["v2", "v3"], 3) for t in ['binary', 'multiclass']}))
open(f'{A}/summary.txt', 'w', encoding='utf-8').write('\n'.join(out))
