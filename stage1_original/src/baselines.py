from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import norm
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from sklearn.pipeline import Pipeline
from experiment import load_splits, atomic_json, atomic_csv, SEEDS
ROOT=Path(__file__).resolve().parents[1]
def run(dataset,seed):
 tr,va,te=load_splits(dataset)
 model=Pipeline([('tfidf',TfidfVectorizer(ngram_range=(1,1),min_df=2,sublinear_tf=True,strip_accents='unicode',max_features=30000)),('classifier',SGDClassifier(loss='log_loss',alpha=3e-6,max_iter=1500,tol=1e-4,random_state=seed,n_jobs=-1))])
 start=time.time();model.fit(tr.text.astype(str),tr.label.astype(str));pred=model.predict(te.text.astype(str));
 p,r,f,_=precision_recall_fscore_support(te.label,pred,average='macro',zero_division=0);acc=accuracy_score(te.label,pred);err=1-acc;z=float(norm.ppf(np.clip(acc,1e-12,1-1e-12)))
 out={'dataset':dataset,'seed':seed,'configuration':'word_tfidf_baseline','accuracy':acc,'macro_precision':p,'macro_recall':r,'macro_f1':f,'error_rate':err,'dpmo':err*1e6,'z_unshifted':z,'sigma_shifted_1_5':z+1.5,'fit_seconds':time.time()-start}
 d=ROOT/'outputs'/'runs'/dataset/'word_baseline'/f'seed_{seed}';d.mkdir(parents=True,exist_ok=True);atomic_json(out,d/'metrics.json');atomic_csv(pd.DataFrame({'text':te.text,'gold_label':te.label,'prediction':pred}),d/'predictions.csv');return out
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('--dataset',required=True);ap.add_argument('--seed',type=int,required=True);a=ap.parse_args();print(json.dumps(run(a.dataset,a.seed),indent=2))
