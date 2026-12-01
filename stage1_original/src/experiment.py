from __future__ import annotations
import argparse, hashlib, json, math, os, platform, random, time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sentencepiece as spm
import torch
from scipy.stats import norm
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, log_loss
from sklearn.pipeline import FeatureUnion, Pipeline
from torch import nn
from torch.utils.data import Dataset, DataLoader

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data' / 'processed'
TOKENIZER_PATH = ROOT / 'tokenizer' / 'intent_sp.model'
RUNS = ROOT / 'outputs' / 'runs'
RUNS.mkdir(parents=True, exist_ok=True)

SEEDS = [13, 29, 47, 71, 89, 107, 131, 151, 173, 197]
DATASET_CONFIG = {
    'atis': {'hidden': 64, 'heads': 4, 'layers': 2, 'ff': 160, 'max_len': 48, 'batch': 256, 'eval_batch': 512, 'epochs': 10, 'patience': 4, 'teacher_alpha': 3e-5},
    'snips': {'hidden': 48, 'heads': 4, 'layers': 2, 'ff': 128, 'max_len': 32, 'batch': 512, 'eval_batch': 1024, 'epochs': 6, 'patience': 3, 'teacher_alpha': 1e-4},
}
PROFILES = {
    'standard': {'distill': False, 'class_weight': False, 'augmentation': False, 'alpha': 1.0, 'resoften_teacher': False},
    'distilled_no_aug': {'distill': True, 'class_weight': True, 'augmentation': False, 'alpha': 0.65, 'resoften_teacher': False},
    'full_dmaic': {'distill': True, 'class_weight': True, 'augmentation': True, 'alpha': 0.65, 'resoften_teacher': False},
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def set_seed(seed: int) -> None:
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True, warn_only=True)


def atomic_json(payload: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True), encoding='utf-8')
    os.replace(tmp, path)


def atomic_csv(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    frame.to_csv(tmp, index=False)
    os.replace(tmp, path)


def load_splits(dataset: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    base = DATA / dataset
    frames = [pd.read_csv(base / f'{s}.csv') for s in ('train','validation','test')]
    for split, frame in zip(('train','validation','test'), frames):
        if list(frame.columns) != ['text','label']:
            raise ValueError(f'{dataset}/{split} columns must be text,label')
        if frame.isna().any().any() or (frame.text.astype(str).str.strip() == '').any():
            raise ValueError(f'{dataset}/{split} contains missing data')
    sets = [set(f.text.astype(str).str.lower().str.replace(r'\s+',' ',regex=True)) for f in frames]
    if sets[0]&sets[1] or sets[0]&sets[2] or sets[1]&sets[2]:
        raise ValueError(f'{dataset}: duplicate utterances across splits')
    train_labels = set(frames[0].label.astype(str))
    if set(frames[1].label.astype(str))-train_labels or set(frames[2].label.astype(str))-train_labels:
        raise ValueError(f'{dataset}: validation/test contains unseen labels')
    return tuple(frames)  # type: ignore


def build_teacher(dataset: str, train: pd.DataFrame, seed: int) -> Pipeline:
    cfg = DATASET_CONFIG[dataset]
    features = FeatureUnion([
        ('word', TfidfVectorizer(ngram_range=(1,2), min_df=2, sublinear_tf=True, strip_accents='unicode', max_features=40000)),
        ('character', TfidfVectorizer(analyzer='char_wb', ngram_range=(3,5), min_df=2, sublinear_tf=True, max_features=50000)),
    ])
    classifier = SGDClassifier(loss='hinge', alpha=cfg['teacher_alpha'], max_iter=1500, tol=1e-4, random_state=seed, n_jobs=-1)
    model = Pipeline([('features', features), ('classifier', classifier)])
    model.fit(train.text.astype(str), train.label.astype(str))
    return model


def decision_scores(model: Pipeline, texts: list[str]) -> np.ndarray:
    s = model.decision_function(texts)
    if s.ndim == 1:
        s = np.column_stack([-s, s])
    return np.asarray(s, dtype=np.float32)


def row_standardize(s: np.ndarray) -> np.ndarray:
    return (s - s.mean(axis=1, keepdims=True)) / (s.std(axis=1, keepdims=True) + 1e-6)


class IntentDataset(Dataset):
    def __init__(self, frame: pd.DataFrame, label2id: dict[str,int], sp: spm.SentencePieceProcessor, max_len: int, teacher_prob: np.ndarray|None, augment: bool):
        self.frame = frame.reset_index(drop=True)
        self.label2id = label2id; self.sp = sp; self.max_len = max_len; self.teacher_prob = teacher_prob; self.augment = augment
        self.mask_id = sp.piece_to_id('[MASK]')
    def __len__(self): return len(self.frame)
    def __getitem__(self, i: int):
        ids = [2] + self.sp.encode(str(self.frame.at[i,'text']), out_type=int)[:self.max_len-2] + [3]
        if self.augment and random.random() < 0.70:
            for j in range(1, len(ids)-1):
                if random.random() < 0.05:
                    ids[j] = self.mask_id
        soft = torch.tensor(self.teacher_prob[i], dtype=torch.float32) if self.teacher_prob is not None else torch.empty(0)
        return torch.tensor(ids, dtype=torch.long), self.label2id[str(self.frame.at[i,'label'])], soft


def collate(batch):
    n = max(len(x) for x,_,_ in batch)
    x = torch.zeros(len(batch), n, dtype=torch.long); mask = torch.zeros(len(batch), n, dtype=torch.bool)
    y=[]; soft=[]
    for i,(ids,label,t) in enumerate(batch):
        x[i,:len(ids)] = ids; mask[i,:len(ids)] = True; y.append(label); soft.append(t)
    return x, mask, torch.tensor(y), torch.stack(soft) if soft and soft[0].numel() else None


class CompactIntentTransformer(nn.Module):
    def __init__(self, vocab: int, classes: int, hidden: int, heads: int, layers: int, ff: int, max_len: int):
        super().__init__()
        self.token = nn.Embedding(vocab, hidden, padding_idx=0)
        self.position = nn.Embedding(max_len, hidden)
        layer = nn.TransformerEncoderLayer(hidden, heads, ff, 0.1, batch_first=True, norm_first=True, activation='gelu')
        self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(hidden)
        self.dropout = nn.Dropout(0.1)
        self.classifier = nn.Linear(hidden, classes)
    def forward(self, ids, mask):
        pos = torch.arange(ids.size(1), device=ids.device)[None,:]
        z = self.encoder(self.token(ids)+self.position(pos), src_key_padding_mask=~mask)
        h = self.norm(z[:,0])
        return self.classifier(self.dropout(h)), h


def metrics(y_true: np.ndarray, y_pred: np.ndarray, probabilities: np.ndarray|None=None) -> dict[str,float]:
    p,r,f,_ = precision_recall_fscore_support(y_true,y_pred,average='macro',zero_division=0)
    acc = accuracy_score(y_true,y_pred); err=1-acc; z=float(norm.ppf(np.clip(acc,1e-12,1-1e-12)))
    out={'accuracy':float(acc),'macro_precision':float(p),'macro_recall':float(r),'macro_f1':float(f),'error_rate':float(err),'dpmo':float(err*1_000_000),'z_unshifted':z,'sigma_shifted_1_5':z+1.5}
    if probabilities is not None:
        onehot=np.eye(probabilities.shape[1])[y_true]
        out['brier_score']=float(np.mean(np.sum((probabilities-onehot)**2,axis=1)))
        conf=probabilities.max(1); pred=probabilities.argmax(1); correct=(pred==y_true); ece=0.0
        edges=np.linspace(0,1,16)
        for lo,hi in zip(edges[:-1],edges[1:]):
            sel=(conf>lo)&(conf<=hi)
            if sel.any(): ece += sel.mean()*abs(correct[sel].mean()-conf[sel].mean())
        out['ece_15']=float(ece)
    return out


def softmax_np(logits: np.ndarray, temperature: float=1.0) -> np.ndarray:
    x=logits/temperature; x=x-x.max(1,keepdims=True); e=np.exp(x); return e/e.sum(1,keepdims=True)


def evaluate_model(model, loader):
    model.eval(); all_logits=[]; all_y=[]
    with torch.no_grad():
        for ids,mask,y,_ in loader:
            all_logits.append(model(ids,mask)[0].cpu().numpy()); all_y.extend(y.tolist())
    return np.concatenate(all_logits), np.asarray(all_y,dtype=int)


def select_lambda(teacher_val: np.ndarray, student_val: np.ndarray, y_val: np.ndarray) -> tuple[float,dict]:
    t=row_standardize(teacher_val); s=row_standardize(student_val)
    best=(-1.0,-1.0); best_l=0.0
    for lam in np.linspace(0,1,41):
        pred=((1-lam)*t+lam*s).argmax(1)
        pair=(float(precision_recall_fscore_support(y_val,pred,average='macro',zero_division=0)[2]),float(accuracy_score(y_val,pred)))
        if pair>best: best=pair; best_l=float(lam)
    return best_l, {'validation_macro_f1':best[0],'validation_accuracy':best[1]}


def select_temperature(logits: np.ndarray, y: np.ndarray) -> float:
    best=(float('inf'),1.0)
    for temp in np.linspace(0.5,3.0,51):
        prob=softmax_np(logits,float(temp)); nll=log_loss(y,prob,labels=list(range(prob.shape[1])))
        if nll<best[0]: best=(nll,float(temp))
    return best[1]


def run(dataset: str, seed: int, profile: str) -> dict:
    if dataset not in DATASET_CONFIG or profile not in PROFILES or seed not in SEEDS: raise ValueError('invalid dataset/profile/seed')
    set_seed(seed); start=time.time(); cfg=DATASET_CONFIG[dataset]; pcfg=PROFILES[profile]
    train,val,test=load_splits(dataset); teacher=build_teacher(dataset,train,seed); classes=list(teacher.classes_); label2id={x:i for i,x in enumerate(classes)}; id2label={i:x for x,i in label2id.items()}
    for frame in (val,test):
        if set(frame.label.astype(str))-set(classes): raise ValueError('label mismatch')
    t_train=decision_scores(teacher,train.text.astype(str).tolist()); t_val=decision_scores(teacher,val.text.astype(str).tolist()); t_test=decision_scores(teacher,test.text.astype(str).tolist())
    t_prob_train=softmax_np(row_standardize(t_train),2.0)
    sp=spm.SentencePieceProcessor(model_file=str(TOKENIZER_PATH))
    train_ds=IntentDataset(train,label2id,sp,cfg['max_len'],t_prob_train if pcfg['distill'] else None,pcfg['augmentation'])
    val_ds=IntentDataset(val,label2id,sp,cfg['max_len'],None,False); test_ds=IntentDataset(test,label2id,sp,cfg['max_len'],None,False)
    train_dl=DataLoader(train_ds,batch_size=cfg['batch'],shuffle=True,collate_fn=collate)
    val_dl=DataLoader(val_ds,batch_size=cfg['eval_batch'],collate_fn=collate); test_dl=DataLoader(test_ds,batch_size=cfg['eval_batch'],collate_fn=collate)
    model=CompactIntentTransformer(sp.vocab_size(),len(classes),cfg['hidden'],cfg['heads'],cfg['layers'],cfg['ff'],cfg['max_len'])
    opt=torch.optim.AdamW(model.parameters(),lr=9e-4,weight_decay=.01)
    counts=train.label.map(label2id).value_counts().sort_index().reindex(range(len(classes)),fill_value=1).values
    weights=(counts.sum()/counts)**0.5; weights=weights/weights.mean()
    ce=nn.CrossEntropyLoss(weight=torch.tensor(weights,dtype=torch.float32) if pcfg['class_weight'] else None,label_smoothing=.02)
    kd=nn.KLDivLoss(reduction='batchmean'); distill_temp=2.0
    best_f=-1.0; best_state=None; bad=0; history=[]
    for epoch in range(cfg['epochs']):
        model.train(); total=0.0
        for ids,mask,y,soft in train_dl:
            opt.zero_grad(); logits,_=model(ids,mask); hard=ce(logits,y)
            if pcfg['distill']:
                soft_loss=kd(torch.log_softmax(logits/distill_temp,dim=1),soft)*distill_temp*distill_temp
                loss=pcfg['alpha']*hard+(1-pcfg['alpha'])*soft_loss
            else: loss=hard
            loss.backward(); nn.utils.clip_grad_norm_(model.parameters(),1.0); opt.step(); total+=float(loss.detach())
        v_logits,v_y=evaluate_model(model,val_dl); v_pred=v_logits.argmax(1); v_f=float(precision_recall_fscore_support(v_y,v_pred,average='macro',zero_division=0)[2]); v_acc=float(accuracy_score(v_y,v_pred))
        history.append({'epoch':epoch+1,'train_loss':total/len(train_dl),'validation_macro_f1':v_f,'validation_accuracy':v_acc})
        if v_f>best_f+1e-5: best_f=v_f; best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}; bad=0
        else: bad+=1
        if bad>=cfg['patience']: break
    if best_state is None: raise RuntimeError('no checkpoint')
    model.load_state_dict(best_state); v_logits,v_y=evaluate_model(model,val_dl); s_logits,y_test=evaluate_model(model,test_dl)
    y_val=np.array([label2id[str(x)] for x in val.label]); y_true=np.array([label2id[str(x)] for x in test.label])
    assert np.array_equal(v_y,y_val) and np.array_equal(y_test,y_true)
    teacher_val_pred=t_val.argmax(1); teacher_test_pred=t_test.argmax(1); student_test_pred=s_logits.argmax(1)
    lam,selection=select_lambda(t_val,v_logits,y_val)
    final_val=(1-lam)*row_standardize(t_val)+lam*row_standardize(v_logits)
    final_test=(1-lam)*row_standardize(t_test)+lam*row_standardize(s_logits)
    temp=select_temperature(final_val,y_val); final_prob=softmax_np(final_test,temp); teacher_prob=softmax_np(row_standardize(t_test),select_temperature(row_standardize(t_val),y_val)); student_prob=softmax_np(s_logits,select_temperature(v_logits,y_val))
    final_pred=final_test.argmax(1)
    outdir=RUNS/dataset/profile/f'seed_{seed}'; outdir.mkdir(parents=True,exist_ok=True)
    pred_df=pd.DataFrame({'text':test.text,'gold_label':test.label,'teacher_pred':[id2label[int(i)] for i in teacher_test_pred],'student_pred':[id2label[int(i)] for i in student_test_pred],'final_pred':[id2label[int(i)] for i in final_pred],'teacher_confidence':teacher_prob.max(1),'student_confidence':student_prob.max(1),'final_confidence':final_prob.max(1)})
    atomic_csv(pred_df,outdir/'predictions.csv'); atomic_csv(pd.DataFrame(history),outdir/'training_history.csv')
    torch.save({'state_dict':best_state,'classes':classes,'dataset':dataset,'profile':profile,'seed':seed,'architecture':cfg,'lambda':lam,'temperature':temp},outdir/'student_model.pt')
    result={'dataset':dataset,'profile':profile,'seed':seed,'lambda':lam,'temperature':temp,'epochs_completed':len(history),'fit_seconds':time.time()-start,'selection':selection,'teacher':metrics(y_true,teacher_test_pred,teacher_prob),'student':metrics(y_true,student_test_pred,student_prob),'final':metrics(y_true,final_pred,final_prob),'architecture':cfg,'profile_settings':pcfg,'classes':classes,'data_hashes':{s:sha256(DATA/dataset/f'{s}.csv') for s in ('train','validation','test')}}
    atomic_json(result,outdir/'metrics.json')
    return result


def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--dataset',choices=DATASET_CONFIG,required=True); ap.add_argument('--seed',type=int,choices=SEEDS,required=True); ap.add_argument('--profile',choices=PROFILES,required=True); args=ap.parse_args()
    print(json.dumps(run(args.dataset,args.seed,args.profile),indent=2))
if __name__=='__main__': main()
