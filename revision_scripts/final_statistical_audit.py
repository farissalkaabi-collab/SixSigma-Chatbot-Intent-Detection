"""Secondary sensitivity analysis of archived results; no model refitting.
Reproduces global Holm across the 16 original contrasts and exploratory gate-vs-fixed
fusion paired tests. Run with package root as current working directory.
"""
from pathlib import Path
from itertools import product
import numpy as np
import pandas as pd
from scipy.stats import t
root=Path(__file__).resolve().parents[1]
out=root/'revision_results'
def holm(values):
    p=np.asarray(values,float); order=np.argsort(p); adj=np.empty_like(p)
    adj[order]=np.minimum(1,np.maximum.accumulate((len(p)-np.arange(len(p)))*p[order]))
    return adj
base=pd.read_csv(root/'stage1_original/outputs/tables/paired_comparisons.csv')
assert len(base)==16
for _,g in base.groupby(['dataset','metric']):
    assert len(g)==4 and np.allclose(holm(g.exact_sign_flip_p),g.holm_adjusted_p)
base['global_holm_16']=holm(base.exact_sign_flip_p)
base.to_csv(out/'global_holm_sensitivity.csv',index=False)
rows=[]
for ds in ['atis','snips']:
    f=pd.read_csv(out/f'{ds}_workflow_replay.csv')
    for metric in ['accuracy','macro_f1']:
        p=f.pivot(index='seed',columns='method',values=metric)
        d=(p.validation_gate-p.fixed_equal_fusion).to_numpy(); n=len(d); assert n==10
        m=d.mean(); sd=d.std(ddof=1); h=t.ppf(.975,n-1)*sd/np.sqrt(n)
        null=[abs(np.mean(d*np.asarray(s))) for s in product([-1,1],repeat=n)]
        rows.append(dict(dataset=ds,metric=metric,mean_difference=m,ci_low=m-h,ci_high=m+h,positive=int((d>1e-12).sum()),negative=int((d<-1e-12).sum()),ties=int((abs(d)<=1e-12).sum()),exact_p=float(np.mean(np.asarray(null)>=abs(m)-1e-15))))
f=pd.DataFrame(rows);f['holm_p_4']=holm(f.exact_p);f.to_csv(out/'gate_vs_fixed_fusion_paired.csv',index=False)
print(base[['dataset','metric','comparison','global_holm_16']].to_string(index=False)); print(f.to_string(index=False))
