"""Exploratory revision: validation-derived targeted class reweighting of sparse teacher.
No change to original archived outputs. Validation selects pair and acceptance, test
is reused and only descriptive; no independent confirmation is claimed."""
import sys, time
from pathlib import Path
from collections import Counter
import numpy as np,pandas as pd
from sklearn.base import clone
from sklearn.metrics import f1_score,accuracy_score
root=Path(sys.argv[1]).resolve(); sys.path.insert(0,str(root/'src'))
from experiment import *
out=Path(sys.argv[2]);out.mkdir(exist_ok=True,parents=True); ds=sys.argv[3]; tr,va,te=load_splits(ds);rows=[]
for seed in SEEDS:
 set_seed(seed); base=build_teacher(ds,tr,seed); vp=base.predict(va.text); pair=sorted(Counter((a,b) for a,b in zip(va.label,vp) if a!=b).items(),key=lambda kv:(-kv[1],kv[0]))[0];(g,p),n=pair
 cand=clone(base);cand.set_params(classifier__n_jobs=1);weights=np.where(tr.label==g,2.,1.); cand.fit(tr.text,tr.label,classifier__sample_weight=weights)
 cp=cand.predict(va.text); test_b=base.predict(te.text);test_c=cand.predict(te.text)
 key=lambda y,z:(f1_score(y,z,average='macro',zero_division=0),accuracy_score(y,z))
 bkey=key(va.label,vp);ckey=key(va.label,cp); accepted=ckey>bkey; final=test_c if accepted else test_b
 def paircount(y,z):return int(((np.asarray(y)==g)&(np.asarray(z)==p)).sum())
 rows.append(dict(dataset=ds,seed=seed,gold=g,predicted=p,validation_pair_errors=n,candidate_validation_pair_errors=paircount(va.label,cp),validation_teacher_f1=bkey[0],validation_candidate_f1=ckey[0],accepted=accepted,test_teacher_macro_f1=key(te.label,test_b)[0],test_candidate_macro_f1=key(te.label,test_c)[0],test_accepted_macro_f1=key(te.label,final)[0],test_teacher_accuracy=key(te.label,test_b)[1],test_accepted_accuracy=key(te.label,final)[1],test_teacher_pair_errors=paircount(te.label,test_b),test_candidate_pair_errors=paircount(te.label,test_c),test_accepted_pair_errors=paircount(te.label,final)))
 print(ds,seed,g,p,accepted,flush=True)
 pd.DataFrame(rows).to_csv(out/(ds+"_targeted_revision.csv"),index=False)
pd.DataFrame(rows).to_csv(out/(ds+'_targeted_revision.csv'),index=False)
