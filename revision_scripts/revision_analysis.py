"""Revision audit. Uses frozen Stage I artifacts and refits the archived lexical models.
The new equal-fusion comparison, baseline calibration and CPU timings are exploratory
revision analyses on the already evaluated partitions, not independent confirmation.
"""
import sys,time,json,platform
from pathlib import Path
from collections import Counter
import numpy as np,pandas as pd,torch,sentencepiece as spm
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import SGDClassifier
from scipy.stats import t
root=Path(sys.argv[1]).resolve();out=Path(sys.argv[2]);out.mkdir(exist_ok=True,parents=True);sys.path.insert(0,str(root/'src'))
from experiment import *
from analyze_results import exact_sign_flip_p,holm
torch.serialization.add_safe_globals([np._core.multiarray.scalar,np.dtype,type(np.dtype("float64")),type(np.dtype("float32")),type(np.dtype("int64")),np.dtypes.StrDType])
source=pd.read_csv(root/'outputs/tables/component_run_results.csv'); ds=sys.argv[3]; rows=[]; pairs=[]; cal=[]; timings=[]; replays=[]; mapping=[]; validation_pairs=[]
df=source[source.dataset==ds]; v=df.pivot(index='seed',columns='component',values=['accuracy','macro_f1']); full=df[df.component=='full_dmaic'].set_index('seed')
for s in SEEDS:
    rows.append(dict(dataset=ds,seed=s,weight=full.loc[s,'lambda'],delta_accuracy=v.loc[s,('accuracy','full_dmaic')]-v.loc[s,('accuracy','sparse_teacher')],delta_macro_f1=v.loc[s,('macro_f1','full_dmaic')]-v.loc[s,('macro_f1','sparse_teacher')]))
for metric in ['accuracy','macro_f1']:
    d=(v[metric]['sparse_teacher']-v[metric]['word_baseline']).values; m=d.mean();sd=d.std(ddof=1);h=t.ppf(.975,9)*sd/np.sqrt(10); pairs.append(dict(dataset=ds,metric=metric,mean=m,lo=m-h,hi=m+h,p=exact_sign_flip_p(d)))
tr,va,te=load_splits(ds); cfg=DATASET_CONFIG[ds]; classes=sorted(tr.label.unique()); ids={c:i for i,c in enumerate(classes)}
for c in classes: mapping.append(dict(dataset=ds,label=c,id=ids[c],train=int((tr.label==c).sum()),validation=int((va.label==c).sum()),test=int((te.label==c).sum())))
sp=spm.SentencePieceProcessor(model_file=str(TOKENIZER_PATH)); yv=va.label.map(ids).to_numpy(); yt=te.label.map(ids).to_numpy()
for s in SEEDS:
    set_seed(s)
    start=time.perf_counter();base=Pipeline([('tfidf',TfidfVectorizer(ngram_range=(1,1),min_df=2,sublinear_tf=True,strip_accents='unicode',max_features=30000)),('classifier',SGDClassifier(loss='log_loss',alpha=3e-6,max_iter=1500,tol=1e-4,random_state=s,n_jobs=-1))]);base.fit(tr.text,tr.label); base_fit=time.perf_counter()-start
    prob=base.predict_proba(te.text); bp=base.predict(te.text);old=pd.read_csv(root/'outputs/runs'/ds/'word_baseline'/f'seed_{s}'/'predictions.csv'); match=float(np.mean(bp==old.prediction));bm=metrics(yt, np.array([ids[x] for x in bp]),prob);cal.append(dict(dataset=ds,seed=s,match=match,**bm))
    start=time.perf_counter(); teacher=build_teacher(ds,tr,s);teacher_fit=time.perf_counter()-start
    tv=decision_scores(teacher,va.text.tolist());tt=decision_scores(teacher,te.text.tolist())
    vv=tv.argmax(1); errors=Counter((classes[a],classes[b]) for a,b in zip(yv,vv) if a!=b)
    for (a,b),n in errors.items(): validation_pairs.append(dict(dataset=ds,seed=s,gold=a,pred=b,count=n))
    f=root/'outputs/runs'/ds/'full_dmaic'/f'seed_{s}'; ck=torch.load(f/'student_model.pt',map_location='cpu',weights_only=True)
    model=CompactIntentTransformer(sp.vocab_size(),len(classes),cfg['hidden'],cfg['heads'],cfg['layers'],cfg['ff'],cfg['max_len']);model.load_state_dict(ck['state_dict']);model.eval()
    val_dl=DataLoader(IntentDataset(va,ids,sp,cfg['max_len'],None,False),batch_size=cfg['eval_batch'],collate_fn=collate);test_dl=DataLoader(IntentDataset(te,ids,sp,cfg['max_len'],None,False),batch_size=cfg['eval_batch'],collate_fn=collate)
    vl,_=evaluate_model(model,val_dl); sl,_=evaluate_model(model,test_dl); lam,_=select_lambda(tv,vl,yv);arch=pd.read_csv(f/'predictions.csv')
    for name,l in [('teacher',0),('fixed_equal_fusion',.5),('validation_gate',lam)]:
        vp=((1-l)*row_standardize(tv)+l*row_standardize(vl)).argmax(1);tp=((1-l)*row_standardize(tt)+l*row_standardize(sl)).argmax(1);m=metrics(yt,tp);vm=metrics(yv,vp);replays.append(dict(dataset=ds,seed=s,method=name,weight=l,archived_weight=ck['lambda'],archived_prediction_match=float(np.mean(np.array(classes)[tp]==arch.final_pred)) if name=='validation_gate' else None,validation_macro_f1=vm['macro_f1'],**m))
    def bench(fn):
        fn(); vals=[]
        for _ in range(3):
            st=time.perf_counter();fn();vals.append((time.perf_counter()-st)*1000/len(te))
        return float(np.median(vals))
    def hybrid():
        a=decision_scores(teacher,te.text.tolist()); b,_=evaluate_model(model,test_dl);return ((1-lam)*row_standardize(a)+lam*row_standardize(b)).argmax(1)
    timings.append(dict(dataset=ds,seed=s,baseline_fit_s=base_fit,teacher_fit_s=teacher_fit,baseline_ms_per_utterance=bench(lambda:base.predict(te.text)),teacher_ms_per_utterance=bench(lambda:teacher.predict(te.text)),hybrid_ms_per_utterance=bench(hybrid),checkpoint_bytes=(f/'student_model.pt').stat().st_size))
    print(ds,s,'match',match,'gate',lam,flush=True)
    for n,x in [('baseline_calibration',cal),('workflow_replay',replays),('timings',timings),('validation_confusions',validation_pairs)]:pd.DataFrame(x).to_csv(out/(ds+'_'+n+'.csv'),index=False)
pd.DataFrame(rows).to_csv(out/(ds+'_seed_differences.csv'),index=False);pd.DataFrame(pairs).to_csv(out/(ds+'_teacher_vs_word.csv'),index=False);pd.DataFrame(mapping).to_csv(out/(ds+'_label_mapping.csv'),index=False)
(out/'environment.json').write_text(json.dumps(dict(python=sys.version,platform=platform.platform(),torch=torch.__version__,sklearn=__import__('sklearn').__version__,cpu=next((l.split(':',1)[1].strip() for l in open('/proc/cpuinfo') if l.startswith('model name')),'unknown'),threads=torch.get_num_threads()),indent=2))
