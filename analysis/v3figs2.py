"""Figures for the 5-section paper (advisor's list, Figures 1-10). Sizes in inches at final print width."""
import numpy as np, pandas as pd, json, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from matplotlib.lines import Line2D
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
R, A, OUTD = 'v3full', 'v3_analysis', 'figs_v4'
import os; os.makedirs(OUTD, exist_ok=True)
INK, MUTED, GRID = '#1f1f1e', '#52514e', '#e6e5e0'
plt.rcParams.update({'font.size': 7.5, 'font.family': 'DejaVu Sans', 'axes.edgecolor': '#bdbcb5', 'axes.labelcolor': INK,
                     'xtick.color': MUTED, 'ytick.color': MUTED, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.6, 'axes.titlesize': 8, 'legend.fontsize': 7})
S = ['none', 'class_weight', 'rus', 'rus_partial', 'smotenc']; M = ['DT', 'RF', 'XGB']
LAB = {'none': 'S0 None', 'class_weight': 'S1 Class weight', 'rus': 'S2 Full RUS', 'rus_partial': 'S3 Partial RUS', 'smotenc': 'S4 SMOTENC'}
SH = {'none': 'S0', 'class_weight': 'S1', 'rus': 'S2', 'rus_partial': 'S3', 'smotenc': 'S4'}
COL = {'none': '#6f6e69', 'class_weight': '#2a78d6', 'rus': '#eb6834', 'rus_partial': '#e87ba4', 'smotenc': '#1baf7a'}
MKM = {'DT': 'o', 'RF': 's', 'XGB': 'D'}
ORIG, DEDUP = '#eb6834', '#2a78d6'
def save(fig, name): fig.savefig(f'{OUTD}/{name}.png', dpi=300, bbox_inches='tight', facecolor='white'); plt.close(fig)
mean = pd.read_csv(f'{A}/mean_over_seeds.csv'); yt = np.load(f'{R}/y_true.npz'); C = list(yt['classes'])
def val(e, t, v, m, s, col):
    return mean[(mean.eval_set == e) & (mean.task == t) & (mean.version == v) & (mean.model == m) & (mean.strategy == s)][col].item()

# ---------- Fig 1: research framework (12 steps, three phases, RQ links)
steps = ['UNSW-NB15\ndataset', 'Data quality and\nleakage audit', 'Controlled dataset\nconstruction', 'Leakage-aware\npreprocessing',
         'Class imbalance\nhandling (S0–S4)', 'ML models\n(DT, RF, XGB)', 'Binary and 10-class\nclassification', 'Controlled factorial\nexperiments',
         'Predictive\nevaluation', 'Statistical\nanalysis', 'Overlap and class-\nprior shift analysis', 'Findings and security\nrecommendations']
notes = ['175,341 train / 82,332 test\n42 features', 'Feature & record hash;\nduplicates, overlap, conflicts', 'Train: original, dedup\nTest: 4 versions',
         'Fit on training folds;\ngrouped CV (feature hash)', 'Resampling inside\ntraining folds only', 'Tuned per version\n(12 candidates, 3 folds)',
         '2 tasks', '3×5×2×2×3 seeds\n= 180 runs × 4 test sets', 'Macro-F1, recall, FPR,\nPR-AUC, per-class', 'Paired bootstrap CIs;\nH1, H2a, H2b, H3',
         'Re-weighting, prior\ncorrection, 4 test sets', 'Operating points\nfor a SOC']
rq = {4: 'RQ1', 7: 'RQ1', 8: 'RQ2', 9: 'RQ1–RQ3', 10: 'RQ3', 2: 'RQ3'}
fig, ax = plt.subplots(figsize=(7.0, 2.85)); ax.axis('off'); ax.grid(False)
bw, bh, gx, gy = 1.55, 0.74, 0.27, 0.34
phases = ['Phase 1 – Data audit and dataset construction', 'Phase 2 – Leakage-aware modelling', 'Phase 3 – Evaluation and analysis']
pos = {}
for k in range(12):
    row, col = divmod(k, 4); col = col if row % 2 == 0 else 3 - col
    pos[k] = (col * (bw + gx), -row * (bh + gy), row)
for k, (st, nt) in enumerate(zip(steps, notes)):
    x, y, row = pos[k]; hl = k in (1, 2, 10)
    ax.add_patch(FancyBboxPatch((x, y), bw, bh, boxstyle='round,pad=0,rounding_size=0.05', fc='#E6F0FB' if hl else 'white',
                                ec='#2B6CC4' if hl else '#9a9993', lw=1.1 if hl else 0.7))
    ax.text(x + bw / 2, y + bh - 0.08, f'{k + 1}. ' + st, ha='center', va='top', fontsize=6.4, weight='bold', color=INK, linespacing=1.1)
    ax.text(x + bw / 2, y + 0.06, nt, ha='center', va='bottom', fontsize=5.5, color=MUTED, linespacing=1.12)
    if k in rq: ax.text(x + bw - 0.04, y - 0.03, rq[k], ha='right', va='top', fontsize=5.6, color='#b8501f', weight='bold')
    if k < 11:
        x2, y2, r2 = pos[k + 1]
        if r2 == row:
            sx, ex_ = (x + bw, x2) if x2 > x else (x, x2 + bw)
            ax.annotate('', xy=(ex_, y + bh / 2), xytext=(sx, y + bh / 2), arrowprops=dict(arrowstyle='-|>', color='#888', lw=0.8))
        else:
            ax.annotate('', xy=(x + bw / 2, y2 + bh), xytext=(x + bw / 2, y), arrowprops=dict(arrowstyle='-|>', color='#888', lw=0.8))
    if k % 4 == 0:
        ax.text(-0.02 if row != 1 else 0, y + bh + 0.04, phases[row], fontsize=6.5, color=INK, style='italic', va='bottom')
ax.set_xlim(-0.05, 4 * bw + 3 * gx + 0.05); ax.set_ylim(-2 * (bh + gy) - 0.2, bh + 0.22)
save(fig, 'fig1_framework')

# ---------- Fig 2: leakage-aware training pipeline (single column)
fig, ax = plt.subplots(figsize=(3.45, 3.9)); ax.axis('off'); ax.grid(False)
def box(x, y, w, h, t, fc='white', ec='#9a9993', bold=False, fs=6.5):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0,rounding_size=0.04', fc=fc, ec=ec, lw=0.8))
    ax.text(x + w / 2, y + h / 2, t, ha='center', va='center', fontsize=fs, color=INK, weight='bold' if bold else 'normal', linespacing=1.15)
def arr(x1, y1, x2, y2, c='#888'): ax.annotate('', xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle='-|>', color=c, lw=0.8))
box(0.2, 5.05, 3.0, 0.45, 'Training data (original or dedup)\nfeatures only: id, label, attack_cat removed', bold=True)
box(0.2, 4.3, 3.0, 0.45, 'StratifiedGroupKFold (3 folds)\ngroups = feature hash', fc='#E6F0FB', ec='#2B6CC4', bold=True)
arr(1.7, 5.05, 1.7, 4.75)
ax.text(0.2, 4.08, 'Training fold', fontsize=6.5, weight='bold', color=ORIG); ax.text(2.0, 4.08, 'Validation fold', fontsize=6.5, weight='bold', color=DEDUP)
tr = ['Ordinal encoding + scaling\n(fit)', 'Resampling S0–S4\n(training fold only)', 'One-hot encoding (fit)', 'Classifier fit\n(class weights for S1)']
va = ['Transform only', 'No resampling', 'Transform only', 'Predict → macro-F1']
for i, (a, b) in enumerate(zip(tr, va)):
    y = 3.4 - i * 0.62
    box(0.2, y, 1.6, 0.46, a, fc='#FDF0E9', ec=ORIG); box(2.0, y, 1.2, 0.46, b, fc='#EEF4FC', ec=DEDUP)
    if i < 3: arr(1.0, y, 1.0, y - 0.16); arr(2.6, y, 2.6, y - 0.16)
    ax.annotate('', xy=(2.0, y + 0.23), xytext=(1.8, y + 0.23), arrowprops=dict(arrowstyle='-|>', color='#bbb', lw=0.6, ls='--'))
arr(1.0, 4.3, 1.0, 3.86); arr(2.6, 4.3, 2.6, 3.86)
box(0.2, 0.62, 3.0, 0.42, 'Best of 12 candidates → refit on full training data, 3 seeds', bold=True, fs=5.8)
arr(1.7, 1.54, 1.7, 1.04)
box(0.2, 0.0, 3.0, 0.42, 'Evaluate on test_full, test_unique, test_nonoverlap, test_clean\n(transform only; no test data used for any choice)', fc='#f0efec', fs=5.8)
arr(1.7, 0.62, 1.7, 0.42)
ax.set_xlim(0.1, 3.3); ax.set_ylim(-0.05, 5.55)
save(fig, 'fig2_pipeline')

# ---------- Fig 4: duplicate and overlap analysis by class (single column)
tr_counts = pd.read_csv(f'{R}/tables/table1_class_distribution.csv', index_col=0)
rem_tr = pd.read_csv(f'{R}/audit/removed_train_duplicates.csv').attack_cat.value_counts()
mk = np.load(f'{R}/audit/masks.npz'); te_cat = np.array(C)[yt['test_full_multiclass']]
cls = [c for c in tr_counts.index]
dup_pct = [100 * rem_tr.get(c, 0) / tr_counts.loc[c, 'train_original'] for c in cls]
ov_pct = [100 * (mk['overlap'] & (te_cat == c)).sum() / (te_cat == c).sum() for c in cls]
dt_pct = [100 * (mk['dup_test'] & (te_cat == c)).sum() / (te_cat == c).sum() for c in cls]
fig, ax = plt.subplots(figsize=(3.45, 2.9)); yy = np.arange(len(cls)); h = 0.26
ax.barh(yy - h, dup_pct, h, color=ORIG, label='Train duplicates (% of class, train)')
ax.barh(yy, dt_pct, h, color='#f2a07a', label='Within-test duplicates (% of class, test)')
ax.barh(yy + h, ov_pct, h, color=DEDUP, label='Train–test overlap (% of class, test)')
ax.set_yticks(yy); ax.set_yticklabels(cls); ax.invert_yaxis(); ax.set_xlabel('% of records of the class'); ax.grid(axis='y', visible=False)
for i, v in enumerate(dup_pct): ax.text(v + 1, i - h, f'{v:.0f}', va='center', fontsize=5.5, color=MUTED)
ax.legend(loc='lower right', frameon=False, fontsize=5.8); ax.set_xlim(0, 100)
save(fig, 'fig4_duplicates_overlap')
pd.DataFrame({'class': cls, 'train_dup_pct': dup_pct, 'test_dup_pct': dt_pct, 'test_overlap_pct': ov_pct}).to_csv(f'{A}/dup_overlap_by_class.csv', index=False)

# ---------- Fig 5: binary macro-F1, scenarios A-D (wide)
sc = pd.read_csv(f'{A}/scenarios_ABCD_mean_sd.csv'); scb = sc[sc.task == 'binary']
SCS = {'A': ('Original train, test_full (A)', ORIG, 'none'), 'B': ('Original train, test_clean (B)', ORIG, ORIG),
       'C': ('Dedup train, test_full (C)', DEDUP, 'none'), 'D': ('Dedup train, test_clean (D)', DEDUP, DEDUP)}
fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.3), sharey=True)
for ax, m in zip(axs, M):
    for j, s in enumerate(S):
        for k, (scn, (lab, ec, fc)) in enumerate(SCS.items()):
            x = scb[(scb.model == m) & (scb.strategy == s) & (scb.scenario == scn)].iloc[0]
            ax.plot(j + (k - 1.5) * 0.15, x.macro_f1, 'o', ms=4.2, mec=ec, mfc='white' if fc == 'none' else fc, mew=1.1)
    ax.set_xticks(range(5)); ax.set_xticklabels([SH[s] for s in S]); ax.set_title(m, loc='left', weight='bold')
axs[0].set_ylabel('Binary macro-F1')
h_ = [Line2D([], [], marker='o', ls='none', ms=4.5, mec=ec, mfc='white' if fc == 'none' else fc, mew=1.1) for _, ec, fc in SCS.values()]
fig.legend(h_, [v[0] for v in SCS.values()], loc='upper center', ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.07))
plt.tight_layout(); save(fig, 'fig5_binary_performance')

# ---------- Fig 6: per-class recall heatmap (scenario D) + confusion matrix of best config (wide)
heat = pd.read_csv(f'{A}/per_class_recall_heatmap_D.csv', index_col=[0, 1])
order = ['Normal', 'Generic', 'Exploits', 'Fuzzers', 'DoS', 'Reconnaissance', 'Analysis', 'Backdoor', 'Shellcode', 'Worms']
rows = [(m, s) for m in M for s in S]; H = heat.loc[rows, order].values
cmap = LinearSegmentedColormap.from_list('b', ['#fcfcfb', '#cde2fb', '#86b6ef', '#2a78d6', '#184f95'])
fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.0, 2.95), gridspec_kw={'width_ratios': [1.15, 1]})
for ax in (a1, a2): ax.grid(False)
a1.imshow(H, cmap=cmap, vmin=0, vmax=1, aspect='auto')
for i in range(H.shape[0]):
    for j in range(H.shape[1]): a1.text(j, i, f'{H[i, j]:.2f}'[1:] if H[i, j] < 1 else '1.0', ha='center', va='center', fontsize=5, color='white' if H[i, j] > 0.6 else INK)
a1.set_xticks(range(10)); a1.set_xticklabels(order, rotation=40, ha='right', fontsize=6)
a1.set_yticks(range(15)); a1.set_yticklabels([f'{m} {SH[s]}' for m, s in rows], fontsize=6)
for k in (4.5, 9.5): a1.axhline(k, color='white', lw=2)
a1.set_title('(a) Recall per class, dedup + test_clean', loc='left')
cm = np.load(f'{A}/cm_xgb_cw_dedup.npy'); oi = [C.index(c) for c in order]; cm = cm[np.ix_(oi, oi)]
im = a2.imshow(cm, cmap=cmap, vmin=0, vmax=1)
for i in range(10):
    for j in range(10):
        if cm[i, j] >= 0.05: a2.text(j, i, f'{cm[i, j]:.2f}'[1:] if cm[i, j] < 1 else '1.0', ha='center', va='center', fontsize=5, color='white' if cm[i, j] > 0.6 else INK)
a2.set_xticks(range(10)); a2.set_xticklabels(order, rotation=40, ha='right', fontsize=6); a2.set_yticks(range(10)); a2.set_yticklabels(order, fontsize=6)
a2.set_xlabel('Predicted class'); a2.set_ylabel('True class'); a2.set_title('(b) Confusion matrix, XGB S1, seed 0', loc='left')
plt.tight_layout(); save(fig, 'fig6_multiclass_heatmap')

# ---------- Fig 7: recall vs FPR with Pareto front (wide, two panels)
par = pd.read_csv(f'{A}/pareto_binary_test_clean.csv')
fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.3), sharey=True)
for ax, v, ttl in zip(axs, ['original', 'dedup'], ['(a) Original training data', '(b) Deduplicated training data']):
    d = par[par.version == v]; f = d[d.pareto_within_version].sort_values('fpr')
    ax.step(f.fpr, f.recall, where='post', color='#bdbcb5', lw=1, zorder=1)
    for _, x in d.iterrows():
        ax.plot(x.fpr, x.recall, MKM[x.model], ms=5, color=COL[x.strategy], mec='white' if not x.pareto_within_version else INK,
                mew=0.4 if not x.pareto_within_version else 0.9, zorder=3)
    ax.set_title(ttl, loc='left'); ax.set_xlabel('False positive rate (lower is better)')
axs[0].set_ylabel('Attack recall (higher is better)')
h1 = [Line2D([], [], marker='o', ls='none', ms=5, color=COL[s]) for s in S]; h2 = [Line2D([], [], marker=MKM[m], ls='none', ms=5, color='#888') for m in M]
fig.legend(h1 + h2 + [Line2D([], [], color='#bdbcb5')], [LAB[s] for s in S] + M + ['Pareto front'], loc='upper center', ncol=9, frameon=False,
           bbox_to_anchor=(0.5, 1.07), fontsize=6, handletextpad=0.3, columnspacing=0.8)
plt.tight_layout(); save(fig, 'fig7_recall_fpr_pareto')

# ---------- Fig 8: rebalancing gain over S0, before and after deduplication (wide heat-table)
fig, axs = plt.subplots(1, 4, figsize=(7.0, 1.6))
norm = TwoSlopeNorm(vmin=-20, vcenter=0, vmax=6); dcm = LinearSegmentedColormap.from_list('d', ['#b8501f', '#f2a07a', '#f7f6f2', '#86b6ef', '#184f95'])
for ax, (t, v, ttl) in zip(axs, [('binary', 'original', 'Binary, original'), ('binary', 'dedup', 'Binary, dedup'),
                                ('multiclass', 'original', '10-class, original'), ('multiclass', 'dedup', '10-class, dedup')]):
    G = np.array([[100 * (val('test_clean', t, v, m, s, 'macro_f1') - val('test_clean', t, v, m, 'none', 'macro_f1')) for s in S[1:]] for m in M])
    ax.imshow(G, cmap=dcm, norm=norm, aspect='auto'); ax.grid(False)
    for i in range(3):
        for j in range(4): ax.text(j, i, f'{G[i, j]:+.1f}', ha='center', va='center', fontsize=6.2, color='white' if abs(G[i, j]) > 10 else INK)
    ax.set_xticks(range(4)); ax.set_xticklabels([SH[s] for s in S[1:]]); ax.set_yticks(range(3)); ax.set_yticklabels(M if ax is axs[0] else [])
    ax.set_title(ttl, fontsize=7)
plt.tight_layout(w_pad=0.6); save(fig, 'fig8_gain_before_after')

# ---------- Fig 9: overlap vs non-overlap (prior-free) and macro-F1 across four test sets (wide)
h3 = pd.read_csv(f'{A}/H3.csv')
fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(7.0, 2.2), gridspec_kw={'width_ratios': [1.25, 1, 1]})
lbl = [f"{'Orig' if r.version == 'original' else 'Dedup'} {r.model} {SH[r.strategy]}" for _, r in h3.iterrows()]; y = np.arange(len(h3))
for col, mk_, c, nm in [('fpr_ov', 'o', DEDUP, 'FPR, overlap'), ('fpr_nonov', 'o', '#9a9993', 'FPR, non-overlap')]:
    a1.plot(h3[col], y, mk_, ms=4.5, color=c, label=nm)
for i in y: a1.plot([h3.fpr_nonov[i], h3.fpr_ov[i]], [i, i], color='#ccc', lw=1, zorder=0)
a1.set_yticks(y); a1.set_yticklabels(lbl, fontsize=6); a1.invert_yaxis(); a1.set_xlabel('False positive rate'); a1.grid(axis='y', visible=False)
a1.set_xlim(0.12, 0.5); a1.legend(frameon=False, fontsize=5.8, loc='upper right'); a1.set_title('(a) FPR, overlapping vs. other records', loc='left', fontsize=7)
TS = ['test_full', 'test_nonoverlap', 'test_unique', 'test_clean']; TL = ['Full\n44.9%', 'Non-overlap\n48.1%', 'Unique\n61.1%', 'Clean\n62.4%']
for ax, t, ttl in [(a2, 'binary', '(b) Binary, S0'), (a3, 'multiclass', '(c) 10-class, S0')]:
    for m in M:
        for v, c, ls in [('original', ORIG, '--'), ('dedup', DEDUP, '-')]:
            ax.plot(range(4), [val(e, t, v, m, 'none', 'macro_f1') for e in TS], ls=ls, marker=MKM[m], ms=3.5, color=c, lw=0.9)
    ax.set_xticks(range(4)); ax.set_xticklabels(TL, fontsize=5.8); ax.set_title(ttl, loc='left', fontsize=7)
a2.set_ylabel('Macro-F1'); a2.text(0.02, 0.03, 'x-axis: test set, Normal share', transform=a2.transAxes, fontsize=5.5, color=MUTED)
hh = [Line2D([], [], color=ORIG, ls='--'), Line2D([], [], color=DEDUP)] + [Line2D([], [], marker=MKM[m], ls='none', color='#888', ms=3.5) for m in M]
a2.legend(hh, ['Original train', 'Dedup train'] + M, frameon=False, fontsize=5.5, loc='upper right')
plt.tight_layout(); save(fig, 'fig9_overlap_prior')

# ---------- Fig 10: paired differences with 95% CI (wide)
d = pd.read_csv(f'{A}/boot_delta_seedaware.csv')
fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.7), sharey=True)
ypos = {}; yy = 0
for m in M:
    for s in S[1:]: ypos[(m, s)] = yy; yy -= 1
    yy -= 0.6
for ax, t, ttl in zip(axs, ['binary', 'multiclass'], ['(a) Binary task', '(b) 10-class task']):
    for (m, s), yv in ypos.items():
        for off, v, c in [(0.17, 'original', ORIG), (-0.17, 'dedup', DEDUP)]:
            x = d[(d.task == t) & (d.version == v) & (d.model == m) & (d.strategy == s)].iloc[0]
            sig = x.sig_combined and x.seeds_same_sign
            ax.plot([x.lo, x.hi], [yv + off] * 2, color=c, lw=1.4, solid_capstyle='round')
            ax.plot(x.delta, yv + off, 'o', ms=4, color=c if sig else 'white', mec=c, mew=1, zorder=3)
    ax.axvline(0, color='#6f6e69', lw=0.9, zorder=1); ax.set_title(ttl, loc='left'); ax.grid(axis='y', visible=False)
    ax.set_xlabel('Δ macro-F1 vs. S0 (points), test_clean')
axs[0].set_yticks(list(ypos.values())); axs[0].set_yticklabels([f'{m} {LAB[s]}' for (m, s) in ypos], fontsize=6.3); axs[1].set_xlim(-21.5, 4)
h_ = [Line2D([], [], marker='o', color=c, lw=1.4, ms=4) for c in (ORIG, DEDUP)] + [Line2D([], [], marker='o', ls='none', ms=4, mfc='white', mec='#555')]
fig.legend(h_, ['Original training data', 'Deduplicated training data', 'Hollow = not significant'], loc='upper center', ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.05))
plt.tight_layout(); save(fig, 'fig10_paired_differences')
print('ok')
