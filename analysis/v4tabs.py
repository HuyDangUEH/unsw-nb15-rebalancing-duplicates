import numpy as np, pandas as pd
from sklearn.metrics import f1_score
R,A='v3full','v3_analysis'
yt=np.load(f'{R}/y_true.npz'); C=list(yt['classes'])
M=['DT','RF','XGB']; S=['none','class_weight','rus','rus_partial','smotenc']
L={'none':'S0','class_weight':'S1','rus':'S2','rus_partial':'S3','smotenc':'S4'}
sc=pd.read_csv(f'{A}/scenarios_ABCD_mean_sd.csv'); mean=pd.read_csv(f'{A}/mean_over_seeds.csv')
def mv(e,t,v,m,s,c): return mean[(mean.eval_set==e)&(mean.task==t)&(mean.version==v)&(mean.model==m)&(mean.strategy==s)][c].item()
def g(t,scn,m,s,c): return sc[(sc.task==t)&(sc.scenario==scn)&(sc.model==m)&(sc.strategy==s)][c].item()
out=[]
out.append('TABLE VI')
for m in M:
  for s in S:
    out.append(f"| {m} | {L[s]} | {g('binary','A',m,s,'macro_f1'):.3f} | {g('binary','B',m,s,'macro_f1'):.3f} | {g('binary','C',m,s,'macro_f1'):.3f} | {g('binary','D',m,s,'macro_f1'):.3f} ± {g('binary','D',m,s,'macro_f1_sd'):.3f} | {mv('test_clean','binary','dedup',m,s,'recall'):.3f} | {mv('test_clean','binary','dedup',m,s,'fpr'):.3f} | {mv('test_clean','binary','dedup',m,s,'pr_auc'):.3f} | {g('binary','D',m,s,'balanced_acc'):.3f} |")
out.append('TABLE VII')
for m in M:
  for s in S:
    out.append(f"| {m} | {L[s]} | {g('multiclass','A',m,s,'macro_f1'):.3f} | {g('multiclass','B',m,s,'macro_f1'):.3f} | {g('multiclass','C',m,s,'macro_f1'):.3f} | {g('multiclass','D',m,s,'macro_f1'):.3f} ± {g('multiclass','D',m,s,'macro_f1_sd'):.3f} | {g('multiclass','D',m,s,'weighted_f1'):.3f} | {g('multiclass','D',m,s,'balanced_acc'):.3f} | {mv('test_clean','multiclass','dedup',m,s,'fpr'):.3f} |")
pc=pd.read_csv(f'{A}/per_class_prf_multiclass_D.csv')
out.append('TABLE VIII')
for m in M:
  for s in S:
    x=pc[(pc.model==m)&(pc.strategy==s)].set_index('cls')
    out.append(f"| {m} | {L[s]} | "+' | '.join(f"{x.loc[c,'recall']:.2f} / {x.loc[c,'f1']:.2f}" for c in ['Analysis','Backdoor','Shellcode','Worms','DoS','Normal'])+' |')
print(pc.groupby('cls').support.first())
# Table X: re-weighting incl DT, S0
P=lambda v,s,m,sd,e: np.load(f'{R}/preds/{v}__binary__{s}__{m}__{sd}__{e}.npz')['y_pred'].astype(int)
yf=yt['test_full_binary'].astype(int); yc=yt['test_clean_binary'].astype(int)
pi_c=(yc==0).mean(); pi_f=(yf==0).mean(); w=np.where(yf==0,pi_c/pi_f,(1-pi_c)/(1-pi_f))
pcorr=pd.read_csv(f'{A}/prior_correction.csv')
out.append('TABLE X')
for v in ['original','dedup']:
  for m in M:
    a=np.mean([[f1_score(yf,P(v,'none',m,sd,'test_full'),average='macro'),f1_score(yf,P(v,'none',m,sd,'test_full'),average='macro',sample_weight=w),f1_score(yc,P(v,'none',m,sd,'test_clean'),average='macro')] for sd in [0,1,2]],0)
    pr=pcorr[(pcorr.version==v)&(pcorr.model==m)].iloc[0]
    out.append(f"| {v} | {m} | {a[0]:.3f} | {a[1]:.3f} | {a[2]:.3f} | {100*(a[0]-a[1])/(a[0]-a[2]):.0f}% | {pr.none_prior:.3f} | {mv('test_clean','binary',v,m,'class_weight','macro_f1'):.3f} | {pr.rus:.3f} |")
open('v4tabs.txt','w',encoding='utf-8').write('\n'.join(out)); print('\n'.join(out))
