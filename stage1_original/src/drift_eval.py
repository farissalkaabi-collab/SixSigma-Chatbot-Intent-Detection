from __future__ import annotations
import argparse, json, random, sys
from pathlib import Path
import numpy as np,pandas as pd,torch,sentencepiece as spm
from sklearn.metrics import f1_score,accuracy_score
from experiment import *
ROOT=Path(__file__).resolve().parents[1]
REPL={'flight':'air trip','flights':'air trips','restaurant':'place to eat','restaurants':'places to eat','weather':'forecast','music':'audio','playlist':'play list','movie':'film','movies':'films','book':'reserve','booking':'reservation','price':'cost','cheap':'low cost','expensive':'high cost','schedule':'time table','information':'info','please':'pls'}
def transform(text:str,severity:float,rng:random.Random)->str:
 words=text.split();out=[]
 for w in words:
  lw=w.lower()
  if lw in REPL and rng.random()<severity: out.extend(REPL[lw].split())
  else: out.append(w)
 # character-level vocabulary drift, preserving readability
 candidates=[i for i,w in enumerate(out) if len(w)>=5]
 n=max(0,round(severity*2))
 for i in rng.sample(candidates,min(n,len(candidates))):
  w=out[i];j=rng.randrange(1,len(w)-1);c=list(w);c[j-1],c[j]=c[j],c[j-1];out[i]=''.join(c)
 if rng.random()<severity:
  out=['could','you','help','me','with']+out
 return ' '.join(out)
def perturb(frame,severity,seed):
 rng=random.Random(seed);out=frame.copy();out['text']=[transform(str(t),severity,rng) for t in frame.text];return out
def loader_for(frame,l2i,sp,cfg):
 return DataLoader(IntentDataset(frame,l2i,sp,cfg['max_len'],None,False),batch_size=cfg['eval_batch'],collate_fn=collate)
def load_student(dataset,seed,profile='full_dmaic'):
 ck=torch.load(ROOT/'outputs'/'runs'/dataset/profile/f'seed_{seed}'/'student_model.pt',map_location='cpu',weights_only=False);cfg=ck['architecture'];sp=spm.SentencePieceProcessor(model_file=str(TOKENIZER_PATH));m=CompactIntentTransformer(sp.vocab_size(),len(ck['classes']),cfg['hidden'],cfg['heads'],cfg['layers'],cfg['ff'],cfg['max_len']);m.load_state_dict(ck['state_dict']);m.eval();return m,ck,sp
def score_student(m,frame,l2i,sp,cfg):return evaluate_model(m,loader_for(frame,l2i,sp,cfg))[0]
def select_robust_lambda(tv,sv,yv,tvd,svd,yvd,tolerance=.003):
 tn=row_standardize(tv);sn=row_standardize(sv);td=row_standardize(tvd);sd=row_standardize(svd);teacher_clean=f1_score(yv,tn.argmax(1),average='macro',zero_division=0);best=(-1,-1,0)
 for l in np.linspace(0,1,41):
  cp=((1-l)*tn+l*sn).argmax(1);dp=((1-l)*td+l*sd).argmax(1);cf=f1_score(yv,cp,average='macro',zero_division=0);df=f1_score(yvd,dp,average='macro',zero_division=0)
  if cf>=teacher_clean-tolerance:
   score=.5*cf+.5*df;pair=(score,cf,l)
   if pair>best:best=pair
 return float(best[2]),{'robust_validation_score':best[0],'clean_validation_f1':best[1],'teacher_clean_validation_f1':teacher_clean}
def run(dataset,seed):
 tr,va,te=load_splits(dataset);teacher=build_teacher(dataset,tr,seed);classes=list(teacher.classes_);l2i={x:i for i,x in enumerate(classes)};m,ck,sp=load_student(dataset,seed);cfg=ck['architecture'];yv=va.label.map(l2i).to_numpy();yt=te.label.map(l2i).to_numpy()
 va_m=perturb(va,.25,seed+1000);tv=decision_scores(teacher,va.text.astype(str).tolist());sv=score_student(m,va,l2i,sp,cfg);tvd=decision_scores(teacher,va_m.text.astype(str).tolist());svd=score_student(m,va_m,l2i,sp,cfg);lam,sel=select_robust_lambda(tv,sv,yv,tvd,svd,yv)
 rows=[]
 for name,sev in [('clean',0),('mild',.15),('moderate',.30),('severe',.50)]:
  frame=te if sev==0 else perturb(te,sev,seed+int(sev*10000));ts=decision_scores(teacher,frame.text.astype(str).tolist());ss=score_student(m,frame,l2i,sp,cfg);fs=(1-lam)*row_standardize(ts)+lam*row_standardize(ss)
  for comp,logits in [('teacher',ts),('student',ss),('robust_hybrid',fs)]:
   pred=logits.argmax(1);rows.append({'dataset':dataset,'seed':seed,'drift':name,'severity':sev,'component':comp,'lambda':lam,'accuracy':accuracy_score(yt,pred),'macro_f1':f1_score(yt,pred,average='macro',zero_division=0)})
 out=pd.DataFrame(rows);d=ROOT/'outputs'/'drift'/dataset/f'seed_{seed}';d.mkdir(parents=True,exist_ok=True);atomic_csv(out,d/'drift_metrics.csv');atomic_json({'selection':sel,'lambda':lam},d/'selection.json');return out,sel
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('--dataset',required=True);ap.add_argument('--seed',type=int,required=True);a=ap.parse_args();o,s=run(a.dataset,a.seed);print(o.to_string(index=False));print(s)
