"""Prospective revision extension: frozen public encoder + supervised linear head.
No published results are embedded. Requires original governed splits and real weights.
"""
import argparse, hashlib, itertools, json, platform, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import t
from sklearn.linear_model import LogisticRegression

ROOT=Path(__file__).resolve().parents[1]
ORIG=ROOT/'stage1_original'
sys.path.insert(0,str(ORIG/'src'))
from experiment import (SEEDS, load_splits, build_teacher, decision_scores,
                        row_standardize, select_lambda, select_temperature,
                        softmax_np, metrics, set_seed)
from analyze_results import exact_sign_flip_p, holm
MODELS={
 'modernbert':('answerdotai/ModernBERT-base','fa3113d09d6dacfe5528708803dd92a62240237a'),
 'minilm':('sentence-transformers/all-MiniLM-L6-v2','1110a243fdf4706b3f48f1d95db1a4f5529b4d41')}

def digest(path): return hashlib.sha256(path.read_bytes()).hexdigest()

def verify_splits():
    manifest=json.loads((ORIG/'outputs/tables/data_manifest.json').read_text())
    for rel, info in manifest['processed_files'].items():
        if digest(ORIG/rel)!=info['sha256']: raise RuntimeError('Split hash mismatch: '+rel)
    return manifest['processed_files']

def evaluate_rules(tv,tt,pv,pt,yv,yt,weight):
    result=[]; predictions={}
    for name,w in [('teacher',0.),('pretrained',1.),('fixed_equal_fusion',.5),('validation_gate',weight)]:
        v=(1-w)*tv+w*pv; z=(1-w)*tt+w*pt
        temp=select_temperature(v,yv)
        probs=softmax_np(z,temp); pred=z.argmax(1)
        result.append(dict(method=name,weight=w,temperature=temp,
                           validation_macro_f1=metrics(yv,v.argmax(1))['macro_f1'],
                           **metrics(yt,pred,probs)))
        predictions[name]=(pred,probs)
    return result,predictions

def run(args):
    import torch, transformers, sklearn, scipy
    from transformers import AutoTokenizer, AutoModel
    from huggingface_hub import snapshot_download
    model_id,revision=MODELS[args.model]
    out=Path(args.out).resolve(); out.mkdir(parents=True,exist_ok=False)
    split_hashes=verify_splits()
    checkpoint=Path(snapshot_download(repo_id=model_id,revision=revision,allow_patterns=['*.json','*.safetensors','*.txt','*.model','*.tiktoken'],local_files_only=args.offline))
    if checkpoint.name!=revision: raise RuntimeError('Unexpected snapshot revision')
    weights=list(checkpoint.glob('*.safetensors'))
    if not weights: raise RuntimeError('Actual safetensors weights are required')
    meta=dict(status='RUNNING',model=model_id,revision=revision,weight_hashes={p.name:digest(p) for p in weights},split_hashes=split_hashes,seeds=SEEDS,python=sys.version,torch=torch.__version__,transformers=transformers.__version__,sklearn=sklearn.__version__,scipy=scipy.__version__,numpy=np.__version__,device='cuda' if torch.cuda.is_available() else 'cpu',platform=platform.platform(),max_length=128,head='LogisticRegression(C=1, solver=lbfgs, max_iter=2000)',pooling='attention-mask mean, L2-normalized',scope='exploratory revision on reused governed partitions; frozen encoder, not full fine-tuning')
    (out/'execution.json').write_text(json.dumps(meta,indent=2))
    device=torch.device(meta['device']); torch.set_num_threads(4)
    tok=AutoTokenizer.from_pretrained(checkpoint,local_files_only=True,trust_remote_code=False)
    model=AutoModel.from_pretrained(checkpoint,local_files_only=True,trust_remote_code=False,use_safetensors=True).to(device).eval()
    def embed(texts):
        vec=[]
        with torch.inference_mode():
            for i in range(0,len(texts),args.batch):
                x=tok(texts[i:i+args.batch],padding=True,truncation=True,max_length=128,return_tensors='pt').to(device)
                h=model(**x).last_hidden_state; m=x['attention_mask'].unsqueeze(-1).to(h.dtype)
                e=(h*m).sum(1)/m.sum(1).clamp(min=1)
                vec.append(torch.nn.functional.normalize(e,p=2,dim=1).float().cpu().numpy())
        return np.concatenate(vec)
    rows=[]
    for ds in ('atis','snips'):
        tr,va,te=load_splits(ds); classes=sorted(tr.label.unique()); ids={x:i for i,x in enumerate(classes)}
        ytr=tr.label.map(ids).to_numpy(); yv=va.label.map(ids).to_numpy(); yt=te.label.map(ids).to_numpy()
        start=time.perf_counter(); xtr=embed(tr.text.astype(str).tolist()); xv=embed(va.text.astype(str).tolist()); xt=embed(te.text.astype(str).tolist()); embed_time=time.perf_counter()-start
        np.savez_compressed(out/f'{ds}_embeddings.npz',train=xtr,validation=xv,test=xt)
        for seed in SEEDS:
            set_seed(seed); teacher=build_teacher(ds,tr,seed)
            assert list(teacher.classes_)==classes
            head=LogisticRegression(C=1.,solver='lbfgs',max_iter=2000,random_state=seed).fit(xtr,ytr)
            assert list(head.classes_)==list(range(len(classes)))
            tv=decision_scores(teacher,va.text.tolist()); tt=decision_scores(teacher,te.text.tolist()); pv=head.decision_function(xv); pt=head.decision_function(xt)
            lam,_=select_lambda(tv,pv,yv)
            rr,pred=evaluate_rules(*map(row_standardize,(tv,tt,pv,pt)),yv,yt,lam)
            for r in rr: rows.append(dict(dataset=ds,seed=seed,embedding_elapsed_s=embed_time,**r))
            np.savez_compressed(out/f'{ds}_{seed}_predictions.npz',gold=yt,**{k+'_pred':v[0] for k,v in pred.items()},**{k+'_prob':v[1] for k,v in pred.items()})
            pd.DataFrame(rows).to_csv(out/'run_metrics.csv',index=False)
            print(ds,seed,lam,flush=True)
    frame=pd.DataFrame(rows); assert len(frame)==80 and not frame.duplicated(['dataset','seed','method']).any()
    cols=['accuracy','macro_f1','dpmo','ece_15','brier_score','weight']
    frame.groupby(['dataset','method'])[cols].agg(['mean','std']).to_csv(out/'summary.csv')
    comparisons=[]
    for ds in ('atis','snips'):
        f=frame[frame.dataset==ds]
        for metric in ('accuracy','macro_f1'):
            pivot=f.pivot(index='seed',columns='method',values=metric)
            for comparator in ('teacher','pretrained','fixed_equal_fusion'):
                d=(pivot.validation_gate-pivot[comparator]).to_numpy(); avg=d.mean(); sd=d.std(ddof=1); half=t.ppf(.975,len(d)-1)*sd/np.sqrt(len(d))
                comparisons.append(dict(dataset=ds,metric=metric,comparator=comparator,mean_difference=avg,ci_low=avg-half,ci_high=avg+half,p=exact_sign_flip_p(d),improved=int((d>0).sum()),regressed=int((d<0).sum()),tied=int((d==0).sum())))
    adj=holm([r['p'] for r in comparisons])
    for r,p in zip(comparisons,adj): r['holm_all_12']=p
    pd.DataFrame(comparisons).to_csv(out/'paired_comparisons.csv',index=False)
    meta['status']='COMPLETE'; meta['records']=len(frame); meta['output_sha256']={p.name:digest(p) for p in out.iterdir() if p.is_file() and p.name!='execution.json'}
    (out/'execution.json').write_text(json.dumps(meta,indent=2)); print('COMPLETE:',out)

def main():
    p=argparse.ArgumentParser(); p.add_argument('--model',choices=MODELS,default='modernbert');p.add_argument('--out',required=True);p.add_argument('--batch',type=int,default=64);p.add_argument('--offline',action='store_true');run(p.parse_args())
if __name__=='__main__': main()
