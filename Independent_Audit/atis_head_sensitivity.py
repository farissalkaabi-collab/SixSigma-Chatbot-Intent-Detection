import numpy as np,pandas as pd,time
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score,precision_recall_fscore_support
from threadpoolctl import threadpool_limits
import argparse
parser=argparse.ArgumentParser(); parser.add_argument('--evidence',type=Path,required=True); parser.add_argument('--v3',type=Path,required=True); parser.add_argument('--out',type=Path,required=True); args=parser.parse_args()
O=args.v3/'stage1_original'; R=args.evidence/'new_pretrained_results'; A=args.out; A.mkdir(parents=True,exist_ok=True)
rows=[]; results=[]
for ds in ['atis']:
 tr,va,te=[pd.read_csv(O/'data/processed'/ds/(x+'.csv')) for x in ['train','validation','test']]; labs=sorted(tr.label.unique()); ids={x:i for i,x in enumerate(labs)}; ytr=tr.label.map(ids).to_numpy(); yv=va.label.map(ids).to_numpy(); e=np.load(R/f'{ds}_embeddings.npz'); X=e['train']; V=e['validation']; T=e['test']; best=None; choice=None
 with threadpool_limits(limits=4):
  for cw in [None,'balanced']:
   for C in [0.1,1,10,100]:
    s=time.perf_counter(); h=LogisticRegression(C=C,solver='lbfgs',max_iter=2000,class_weight=cw,random_state=13).fit(X,ytr); p=h.predict(V); pr,re,ff,_=precision_recall_fscore_support(yv,p,average='macro',zero_division=0); acc=accuracy_score(yv,p); print(ds,cw,C,ff,acc,time.perf_counter()-s,flush=True); rows.append(dict(dataset=ds,class_weight=cw or 'none',C=C,validation_macro_f1=ff,validation_accuracy=acc,n_iter=int(h.n_iter_.max()))); key=(ff,acc)
    if best is None or key>best: best=key; choice=(cw,C,h)
  cw,C,h=choice; p=h.predict(T); yt=te.label.map(ids).to_numpy(); pr,re,ff,_=precision_recall_fscore_support(yt,p,average='macro',zero_division=0); acc=accuracy_score(yt,p); print('selected',ds,cw,C,ff,acc,flush=True); results.append(dict(dataset=ds,class_weight=cw or 'none',C=C,validation_macro_f1=best[0],validation_accuracy=best[1],test_accuracy=acc,test_macro_precision=pr,test_macro_recall=re,test_macro_f1=ff,predicted_test_classes=len(np.unique(p)))); np.savez_compressed(A/f'{ds}_sensitivity_head_predictions.npz',gold=yt,pred=p,prob=h.predict_proba(T),val_gold=yv,val_pred=h.predict(V),val_prob=h.predict_proba(V),classes=np.asarray(labs))
pd.DataFrame(rows).to_csv(A/'atis_head_sensitivity_validation.csv',index=False);pd.DataFrame(results).to_csv(A/'atis_head_sensitivity_selected.csv',index=False)
