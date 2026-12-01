import sys, hashlib,json, pathlib,itertools
import pandas as pd, numpy as np
from scipy.stats import norm,t
from sklearn.metrics import accuracy_score,precision_recall_fscore_support
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits
import argparse
parser=argparse.ArgumentParser(); parser.add_argument('--evidence',type=pathlib.Path,required=True); parser.add_argument('--v3',type=pathlib.Path,required=True); parser.add_argument('--out',type=pathlib.Path,required=True); args=parser.parse_args()
P=args.evidence; R=P/'new_pretrained_results'; O=args.v3/'stage1_original'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
meta=json.loads((R/'execution.json').read_text()); mf=json.loads((P/'EVIDENCE_MANIFEST_SHA256.json').read_text()); print('manifest',len(mf),all(sha(P/i['path'])==i['sha256'] and (P/i['path']).stat().st_size==i['bytes'] for i in mf)); print('output hashes',len(meta['output_sha256']),all(sha(R/k)==v for k,v in meta['output_sha256'].items()));print('splits',len(meta['split_hashes']),all(sha(O/k)==v['sha256'] for k,v in meta['split_hashes'].items()));print('script matches',sha(P/'pretrained_extension/run_pretrained.py')==sha(O.parent/'pretrained_extension/run_pretrained.py'))
f=pd.read_csv(R/'run_metrics.csv'); rows=[]; seeds=meta['seeds']; methods=['teacher','pretrained','fixed_equal_fusion','validation_gate']; assert len(f)==80 and not f.duplicated(['dataset','seed','method']).any()
for ds in ['atis','snips']:
 tr,va,te=[pd.read_csv(O/'data/processed'/ds/(x+'.csv')) for x in ['train','validation','test']]; labs=sorted(tr.label.unique()); ids={x:i for i,x in enumerate(labs)}; yt=te.label.map(ids).to_numpy(); ytr=tr.label.map(ids).to_numpy(); yv=va.label.map(ids).to_numpy(); e=np.load(R/f'{ds}_embeddings.npz');print(ds,'embedding',[(k,e[k].shape,float(np.max(np.abs(np.linalg.norm(e[k],axis=1)-1)))) for k in e.files],flush=True); assert all(np.isfinite(e[k]).all() for k in e.files); assert [len(e[k]) for k in ['train','validation','test']]==[len(tr),len(va),len(te)]
 for s in seeds:
  z=np.load(R/f'{ds}_{s}_predictions.npz'); assert np.array_equal(z['gold'],yt)
  for m in methods:
   p=z[m+'_pred']; q=z[m+'_prob']; assert q.shape==(len(yt),len(labs)); assert np.isfinite(q).all() and q.min()>=0 and np.allclose(q.sum(1),1,atol=1e-6); assert np.array_equal(p,q.argmax(1)); a=accuracy_score(yt,p); pr,re,ff,_=precision_recall_fscore_support(yt,p,average='macro',zero_division=0); b=np.mean(np.sum((q-np.eye(len(labs))[yt])**2,axis=1)); c=q.max(1); ece=sum(sel.mean()*abs((p[sel]==yt[sel]).mean()-c[sel].mean()) for lo,hi in zip(np.linspace(0,1,16)[:-1],np.linspace(0,1,16)[1:]) if (sel:=(c>lo)&(c<=hi)).any()); vals=dict(accuracy=a,macro_precision=pr,macro_recall=re,macro_f1=ff,error_rate=1-a,dpmo=(1-a)*1e6,z_unshifted=norm.ppf(a),sigma_shifted_1_5=norm.ppf(a)+1.5,brier_score=b,ece_15=ece); orig=f[(f.dataset==ds)&(f.seed==s)&(f.method==m)].iloc[0]; assert all(np.isclose(v,orig[k],atol=2e-7,rtol=1e-7) for k,v in vals.items()),(ds,s,m,vals,orig); rows.append(dict(dataset=ds,seed=s,method=m,**vals))
  if s==13:
   with threadpool_limits(limits=4):
    head=LogisticRegression(C=1,solver='lbfgs',max_iter=2000,random_state=s).fit(e['train'],ytr); pred=head.predict(e['test']); print('independent head replay',ds,'agreement',np.mean(pred==z['pretrained_pred']),'accuracy',accuracy_score(yt,pred),'f1',precision_recall_fscore_support(yt,pred,average='macro',zero_division=0)[2],flush=True)
 print('gated lambda',ds,f[(f.dataset==ds)&(f.method=='validation_gate')].weight.tolist(),'embedding elapsed',f[f.dataset==ds].embedding_elapsed_s.iloc[0],flush=True)
re=pd.DataFrame(rows); print('metric rows',len(re)); pc=pd.read_csv(R/'paired_comparisons.csv'); ps=[]; pairs=[]
for _,r in pc.iterrows():
 pivot=re[re.dataset==r.dataset].pivot(index='seed',columns='method',values=r.metric); d=(pivot.validation_gate-pivot[r.comparator]).to_numpy(); p=np.mean([abs(np.mean(d*np.array(sg)))>=abs(d.mean())-1e-14 for sg in itertools.product([-1,1],repeat=10)]); half=t.ppf(.975,9)*d.std(ddof=1)/np.sqrt(10); assert np.allclose([d.mean(),d.mean()-half,d.mean()+half,p],[r.mean_difference,r.ci_low,r.ci_high,r.p]); assert [int((d>0).sum()),int((d<0).sum()),int((d==0).sum())]==[r.improved,r.regressed,r.tied]; ps.append(p); pairs.append(dict(dataset=r.dataset,metric=r.metric,comparator=r.comparator,mean_difference=d.mean(),ci_low=d.mean()-half,ci_high=d.mean()+half,p=p,paired_dz=d.mean()/d.std(ddof=1) if d.std(ddof=1)>0 else None,improved=int((d>0).sum()),regressed=int((d<0).sum()),tied=int((d==0).sum())))
idx=np.argsort(ps); adj=np.empty(len(ps)); adj[idx]=np.minimum(1,np.maximum.accumulate((len(ps)-np.arange(len(ps)))*np.array(ps)[idx])); assert np.allclose(adj,pc.holm_all_12); print('12 tests verified'); print(re.groupby(['dataset','method'])[['accuracy','macro_f1','dpmo','ece_15','brier_score','sigma_shifted_1_5']].mean().to_string()); out=args.out;out.mkdir(parents=True,exist_ok=True);re.to_csv(out/'recomputed_metrics.csv',index=False);pd.DataFrame(pairs).assign(holm_all_12=adj).to_csv(out/'recomputed_paired.csv',index=False)
