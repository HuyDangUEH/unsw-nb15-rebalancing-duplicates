import numpy as np, pandas as pd, json
from sklearn.metrics import confusion_matrix, recall_score
R='v3full'; A='v3_analysis'
r=pd.read_csv(f'{R}/results.csv'); m=pd.read_csv(f'{A}/mean_over_seeds.csv')
yt=np.load(f'{R}/y_true.npz'); C=list(yt['classes']); ov=np.load(f'{R}/audit/masks.npz')['overlap']
M=['DT','RF','XGB']; S=['none','class_weight','rus','rus_partial','smotenc']
L={'none':'None','class_weight':'Class weight','rus':'Full RUS','rus_partial':'Partial RUS','smotenc':'SMOTENC'}
def v(e,t,ver,mo,s,c): return m[(m.eval_set==e)&(m.task==t)&(m.version==ver)&(m.model==mo)&(m.strategy==s)][c].item()
print('TABLE IV'); 
for mo in M:
  for s in S: print(f"| {mo} | {L[s]} | {v('test_full','binary','original',mo,s,'macro_f1'):.3f} | {v('test_clean','binary','original',mo,s,'macro_f1'):.3f} | {v('test_clean','binary','dedup',mo,s,'macro_f1'):.3f} | {v('test_clean','binary','dedup',mo,s,'recall'):.3f} | {v('test_clean','binary','dedup',mo,s,'fpr'):.3f} | {v('test_clean','binary','dedup',mo,s,'pr_auc'):.3f} |")
print('TABLE V')
for mo in M:
  for s in S: print(f"| {mo} | {L[s]} | {v('test_full','multiclass','original',mo,s,'macro_f1'):.3f} | {v('test_clean','multiclass','dedup',mo,s,'macro_f1'):.3f} | {v('test_clean','multiclass','dedup',mo,s,'macro_recall'):.3f} | {v('test_clean','multiclass','dedup',mo,s,'fpr'):.3f} | "+' | '.join(f"{v('test_clean','multiclass','dedup',mo,s,'recall_'+c):.2f}" for c in ['Normal','Analysis','Backdoor','DoS','Shellcode','Worms'])+' |')
pc=pd.read_csv(f'{A}/prior_correction.csv'); print('TABLE VII')
for _,x in pc.iterrows(): print(f"| {x.version} | {x.model} | {x.none:.3f} | {x.none_prior:.3f} | {v('test_clean','binary',x.version,x.model,'class_weight','macro_f1'):.3f} | {x.rus:.3f} |")
h3=pd.read_csv(f'{A}/H3.csv'); print('TABLE VI')
for _,x in h3.iterrows(): print(f"| {x.version} | {x.model} | {L[x.strategy]} | {x.recall_ov:.3f} | {x.recall_nonov:.3f} | {x.fpr_ov:.3f} | {x.fpr_nonov:.3f} | {x.f1_full:.3f} | {x.f1_full_rw:.3f} | {x.f1_clean:.3f} |")
# CV
c=pd.read_csv(f'{R}/tuning_cv_scores.csv'); print('CV max per model (binary):'); print(c[c.task=='binary'].groupby(['model','version']).best_cv_macro_f1.max().unstack().round(3))
print('CV none binary'); print(c[(c.task=='binary')&(c.strategy=='none')].set_index(['model','version']).best_cv_macro_f1.unstack().round(3))
print('tuning minutes', round(c.seconds.sum()/60,1))
print('train time mean', r.drop_duplicates('key').groupby('model').train_time_s.mean().round(1).to_dict())
# seed ranges
cl=r[r.eval_set=='test_clean']; rg=cl.groupby(['task','version','model','strategy']).macro_f1.agg(lambda s:100*(s.max()-s.min()))
print('seed range median %.2f max %.2f at %s'%(rg.median(),rg.max(),rg.idxmax()))
# eval-set sensitivity S0 & best
for t in ['binary','multiclass']:
  print(t); print((100*m[(m.task==t)&(m.strategy=='none')].pivot_table(index=['version','model'],columns='eval_set',values='macro_f1')[['test_full','test_unique','test_nonoverlap','test_clean']]).round(1))
# boot CI half widths
b=pd.read_csv(f'{A}/boot_delta_seedaware.csv')
# multiclass overlap per-class recall, XGB none original/dedup + XGB cw dedup
yf=yt['test_full_multiclass']
for ver,s in [('dedup','none'),('dedup','class_weight')]:
  p=np.load(f'{R}/preds/{ver}__multiclass__{s}__XGB__0__test_full.npz')['y_pred']
  for cname in ['DoS','Exploits','Fuzzers']:
    k=C.index(cname); a=(yf==k)
    print(ver,s,cname,'ov %.2f non %.2f'%((p[a&ov]==k).mean(),(p[a&~ov]==k).mean()))
# confusion best multiclass: XGB class_weight dedup seed0 test_clean
y=yt['test_clean_multiclass']; p=np.load(f'{R}/preds/dedup__multiclass__class_weight__XGB__0__test_clean.npz')['y_pred']
cm=confusion_matrix(y,p,labels=range(len(C)),normalize='true'); np.save(f'{A}/cm_xgb_cw_dedup.npy',cm)
print(pd.DataFrame(cm,index=C,columns=C).round(2))
p0=np.load(f'{R}/preds/dedup__multiclass__none__XGB__0__test_clean.npz')['y_pred']
print(pd.DataFrame(confusion_matrix(y,p0,labels=range(len(C)),normalize='true'),index=C,columns=C).round(2))
