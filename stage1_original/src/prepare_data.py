from __future__ import annotations
import hashlib, json, re
from pathlib import Path
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
RAW=ROOT/'data'/'raw'
PROCESSED=ROOT/'data'/'processed'
TABLES=ROOT/'outputs'/'tables'
SPLIT_SEED=20260802

def sha256(path:Path)->str:
 h=hashlib.sha256()
 with path.open('rb') as f:
  for chunk in iter(lambda:f.read(1<<20),b''):h.update(chunk)
 return h.hexdigest()

def norm_text(text:str)->str:return re.sub(r'\s+',' ',str(text).strip().casefold())
def canonical_intent(label:str)->str:return '+'.join(sorted(x.strip() for x in str(label).split('+') if x.strip()))
def deduplicate(frame:pd.DataFrame,name:str):
 x=frame[['text','label']].copy();x['text']=x.text.astype(str).str.replace(r'\s+',' ',regex=True).str.strip();x['label']=x.label.astype(str).str.strip();x['_norm']=x.text.map(norm_text);before=len(x);conflicts=set(x.groupby('_norm').label.nunique().loc[lambda s:s>1].index);conflict_rows=int(x._norm.isin(conflicts).sum());x=x[~x._norm.isin(conflicts)].drop_duplicates('_norm',keep='first');after=len(x);return x.drop(columns='_norm').reset_index(drop=True),{'split':name,'rows_before':before,'conflicting_text_keys':len(conflicts),'rows_removed_due_to_conflict':conflict_rows,'duplicate_rows_removed':before-conflict_rows-after,'rows_after':after}
def remove_overlap(low,high):
 keys=set(high.text.map(norm_text));mask=low.text.map(norm_text).isin(keys);return low.loc[~mask].reset_index(drop=True),int(mask.sum())
def split_atis(frame):
 rng=np.random.default_rng(SPLIT_SEED);tr=[];va=[]
 for _,g in frame.groupby('label',sort=True):
  idx=g.index.to_numpy(copy=True);rng.shuffle(idx);n=len(idx);nva=max(1,int(round(n*.15))) if n>=5 else 0;va+=idx[:nva].tolist();tr+=idx[nva:].tolist()
 return frame.loc[tr].sample(frac=1,random_state=SPLIT_SEED).reset_index(drop=True),frame.loc[va].sample(frac=1,random_state=SPLIT_SEED).reset_index(drop=True)
def assert_disjoint(splits):
 names=list(splits)
 for i,a in enumerate(names):
  sa=set(splits[a].text.map(norm_text))
  for b in names[i+1:]:
   if sa & set(splits[b].text.map(norm_text)):raise RuntimeError(f'Overlap {a}/{b}')
def save(dataset,split,frame):
 d=PROCESSED/dataset;d.mkdir(parents=True,exist_ok=True);p=d/f'{split}.csv';frame[['text','label']].to_csv(p,index=False);return p

def main():
 audit=[]
 at_tr_raw=pd.read_csv(RAW/'atis_train.csv');at_te_raw=pd.read_csv(RAW/'atis_test.csv')
 at_tr=pd.DataFrame({'text':at_tr_raw.text,'label':at_tr_raw.intent.map(canonical_intent)});at_te=pd.DataFrame({'text':at_te_raw.text,'label':at_te_raw.intent.map(canonical_intent)})
 at_tr,a=deduplicate(at_tr,'atis_official_train');audit.append(a);at_te,a=deduplicate(at_te,'atis_official_test');audit.append(a);at_tr,n=remove_overlap(at_tr,at_te);audit.append({'split':'atis_train_vs_test','cross_split_overlap_removed':n});at_tr,at_va=split_atis(at_tr);seen=set(at_tr.label);unseen=at_te[~at_te.label.isin(seen)].copy();at_te=at_te[at_te.label.isin(seen)].reset_index(drop=True);assert_disjoint({'train':at_tr,'validation':at_va,'test':at_te})
 sn={}
 for split,tf,lf in [('train','snips_train_text.txt','snips_train_label.txt'),('validation','snips_valid_text.txt','snips_valid_label.txt'),('test','snips_test_text.txt','snips_test_label.txt')]:
  texts=(RAW/tf).read_text(encoding='utf-8').splitlines();labels=(RAW/lf).read_text(encoding='utf-8').splitlines();assert len(texts)==len(labels);sn[split],a=deduplicate(pd.DataFrame({'text':texts,'label':labels}),f'snips_{split}');audit.append(a)
 sn['validation'],n1=remove_overlap(sn['validation'],sn['test']);sn['train'],n2=remove_overlap(sn['train'],sn['test']);sn['train'],n3=remove_overlap(sn['train'],sn['validation']);audit += [{'split':'snips_validation_vs_test','cross_split_overlap_removed':n1},{'split':'snips_train_vs_test','cross_split_overlap_removed':n2},{'split':'snips_train_vs_validation','cross_split_overlap_removed':n3}];assert_disjoint(sn)
 datasets={'atis':{'train':at_tr,'validation':at_va,'test':at_te},'snips':sn};paths=[]
 for dataset,splits in datasets.items():
  for split,frame in splits.items():paths.append(save(dataset,split,frame))
 TABLES.mkdir(parents=True,exist_ok=True);pd.DataFrame(audit).fillna('').to_csv(TABLES/'data_cleaning_audit.csv',index=False);unseen.to_csv(TABLES/'atis_excluded_unseen_test_labels.csv',index=False)
 manifest={'split_seed':SPLIT_SEED,'deduplication_priority':'test > validation > train','atis_unseen_test_examples_excluded':len(unseen),'atis_unseen_labels':sorted(unseen.label.unique().tolist()),'raw_files':{p.name:{'bytes':p.stat().st_size,'sha256':sha256(p)} for p in sorted(RAW.iterdir()) if p.is_file()},'processed_files':{str(p.relative_to(ROOT)):{'bytes':p.stat().st_size,'sha256':sha256(p)} for p in paths}}
 (TABLES/'data_manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8');print(json.dumps(manifest,indent=2))
if __name__=='__main__':main()
