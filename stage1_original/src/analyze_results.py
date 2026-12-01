from __future__ import annotations

import hashlib
import itertools
import json
import math
import os
import platform
import random
import sys
from pathlib import Path
from typing import Iterable

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy
import sklearn
import torch
from scipy import stats
from scipy.stats import binomtest, norm
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / 'outputs' / 'runs'
DRIFT = ROOT / 'outputs' / 'drift'
TABLES = ROOT / 'outputs' / 'tables'
FIGURES = ROOT / 'outputs' / 'figures'
DOCS = ROOT / 'docs'
for d in (TABLES, FIGURES, DOCS):
    d.mkdir(parents=True, exist_ok=True)

DATASETS = ['atis', 'snips']
SEEDS = [13, 29, 47, 71, 89, 107, 131, 151, 173, 197]
PROFILES = ['standard', 'distilled_no_aug', 'full_dmaic']
COMPONENT_LABELS = {
    'word_baseline': 'Word TF-IDF baseline',
    'sparse_teacher': 'Sparse word+character teacher',
    'transformer_student': 'Compact Transformer student',
    'standard_fusion': 'Standard validation-gated fusion',
    'distilled_weighted': 'Distilled and class-weighted hybrid',
    'full_dmaic': 'Full DMAIC-guided hybrid',
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def t_summary(values: Iterable[float], confidence: float = 0.95) -> dict[str, float]:
    x = np.asarray(list(values), dtype=float)
    n = len(x)
    if n < 2:
        raise ValueError('At least two observations are required')
    mean = float(x.mean())
    sd = float(x.std(ddof=1))
    crit = float(stats.t.ppf((1 + confidence) / 2, n - 1))
    half = crit * sd / math.sqrt(n)
    return {'n': n, 'mean': mean, 'sd': sd, 'ci_low': mean - half, 'ci_high': mean + half}


def exact_sign_flip_p(diff: np.ndarray) -> float:
    diff = np.asarray(diff, dtype=float)
    observed = abs(float(diff.mean()))
    values = []
    for signs in itertools.product([-1.0, 1.0], repeat=len(diff)):
        values.append(abs(float(np.mean(diff * np.asarray(signs)))))
    return float(np.mean(np.asarray(values) >= observed - 1e-15))


def cohen_dz(diff: np.ndarray) -> float:
    diff = np.asarray(diff, dtype=float)
    sd = float(diff.std(ddof=1))
    if sd == 0:
        return 0.0 if float(diff.mean()) == 0 else float('inf')
    return float(diff.mean() / sd)


def holm(p_values: list[float]) -> list[float]:
    p = np.asarray(p_values, dtype=float)
    order = np.argsort(p)
    adjusted = np.zeros_like(p)
    running = 0.0
    m = len(p)
    for rank, idx in enumerate(order):
        running = max(running, (m - rank) * p[idx])
        adjusted[idx] = min(1.0, running)
    return adjusted.tolist()


def metric_dict(y_true, y_pred) -> dict[str, float]:
    p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, average='macro', zero_division=0)
    acc = accuracy_score(y_true, y_pred)
    z = float(norm.ppf(np.clip(acc, 1e-12, 1 - 1e-12)))
    return {
        'accuracy': float(acc),
        'macro_precision': float(p),
        'macro_recall': float(r),
        'macro_f1': float(f),
        'error_rate': float(1 - acc),
        'dpmo': float((1 - acc) * 1_000_000),
        'z_unshifted': z,
        'sigma_shifted_1_5': z + 1.5,
    }


def load_run_components() -> pd.DataFrame:
    rows = []
    for dataset in DATASETS:
        for seed in SEEDS:
            # Standard word-only baseline.
            base = json.loads((RUNS / dataset / 'word_baseline' / f'seed_{seed}' / 'metrics.json').read_text())
            rows.append({
                'dataset': dataset, 'seed': seed, 'component': 'word_baseline',
                **{k: float(base[k]) for k in ['accuracy','macro_precision','macro_recall','macro_f1','error_rate','dpmo','z_unshifted','sigma_shifted_1_5']},
                'lambda': np.nan, 'temperature': np.nan, 'epochs_completed': np.nan, 'fit_seconds': float(base['fit_seconds']),
            })

            profile_payloads = {}
            for profile in PROFILES:
                payload = json.loads((RUNS / dataset / profile / f'seed_{seed}' / 'metrics.json').read_text())
                profile_payloads[profile] = payload
            full = profile_payloads['full_dmaic']
            for component, block in [('sparse_teacher', full['teacher']), ('transformer_student', full['student'])]:
                rows.append({
                    'dataset': dataset, 'seed': seed, 'component': component,
                    **{k: float(block[k]) for k in ['accuracy','macro_precision','macro_recall','macro_f1','error_rate','dpmo','z_unshifted','sigma_shifted_1_5']},
                    'brier_score': float(block.get('brier_score', np.nan)), 'ece_15': float(block.get('ece_15', np.nan)),
                    'lambda': float(full['lambda']), 'temperature': float(full['temperature']),
                    'epochs_completed': int(full['epochs_completed']), 'fit_seconds': float(full['fit_seconds']),
                })
            for profile, component in [('standard','standard_fusion'), ('distilled_no_aug','distilled_weighted'), ('full_dmaic','full_dmaic')]:
                payload = profile_payloads[profile]
                block = payload['final']
                rows.append({
                    'dataset': dataset, 'seed': seed, 'component': component,
                    **{k: float(block[k]) for k in ['accuracy','macro_precision','macro_recall','macro_f1','error_rate','dpmo','z_unshifted','sigma_shifted_1_5']},
                    'brier_score': float(block.get('brier_score', np.nan)), 'ece_15': float(block.get('ece_15', np.nan)),
                    'lambda': float(payload['lambda']), 'temperature': float(payload['temperature']),
                    'epochs_completed': int(payload['epochs_completed']), 'fit_seconds': float(payload['fit_seconds']),
                })
    frame = pd.DataFrame(rows)
    frame.to_csv(TABLES / 'component_run_results.csv', index=False)
    return frame


def aggregate_components(frame: pd.DataFrame) -> pd.DataFrame:
    metrics = ['accuracy','macro_precision','macro_recall','macro_f1','error_rate','dpmo','z_unshifted','sigma_shifted_1_5','brier_score','ece_15','lambda','fit_seconds']
    rows = []
    for (dataset, component), group in frame.groupby(['dataset','component'], sort=False):
        row = {'dataset': dataset, 'component': component, 'component_label': COMPONENT_LABELS[component], 'n_runs': len(group)}
        for metric in metrics:
            values = group[metric].dropna()
            if len(values) >= 2:
                s = t_summary(values)
                for key, val in s.items():
                    row[f'{metric}_{key}'] = val
        rows.append(row)
    out = pd.DataFrame(rows)
    out.to_csv(TABLES / 'component_summary.csv', index=False)
    return out


def paired_comparisons(frame: pd.DataFrame) -> pd.DataFrame:
    pairs = [
        ('full_dmaic','word_baseline','Primary: full vs word baseline'),
        ('full_dmaic','sparse_teacher','Strong comparator: full vs sparse teacher'),
        ('full_dmaic','transformer_student','Full vs Transformer student'),
        ('full_dmaic','distilled_weighted','Full vs distilled/no augmentation'),
    ]
    rows = []
    for dataset in DATASETS:
        for metric in ['accuracy','macro_f1']:
            group_rows = []
            for left, right, label in pairs:
                pivot = frame[(frame.dataset == dataset) & (frame.component.isin([left,right]))].pivot(index='seed', columns='component', values=metric).loc[SEEDS]
                diff = pivot[left].to_numpy() - pivot[right].to_numpy()
                s = t_summary(diff)
                group_rows.append({
                    'dataset': dataset, 'metric': metric, 'comparison': label,
                    'left_component': left, 'right_component': right,
                    'mean_difference': s['mean'], 'sd_difference': s['sd'],
                    'ci_low': s['ci_low'], 'ci_high': s['ci_high'],
                    'exact_sign_flip_p': exact_sign_flip_p(diff),
                    'cohen_dz': cohen_dz(diff),
                    'n_pairs': len(diff),
                })
            adjusted = holm([r['exact_sign_flip_p'] for r in group_rows])
            for row, adj in zip(group_rows, adjusted):
                row['holm_adjusted_p'] = adj
                rows.append(row)
    out = pd.DataFrame(rows)
    out.to_csv(TABLES / 'paired_comparisons.csv', index=False)
    return out


def choose_representative_seeds(frame: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for dataset in DATASETS:
        subset = frame[(frame.dataset == dataset) & (frame.component == 'full_dmaic')]
        mean_f1 = subset.macro_f1.mean()
        row = subset.iloc[(subset.macro_f1 - mean_f1).abs().argmin()]
        rows.append({'dataset': dataset, 'seed': int(row.seed), 'full_macro_f1': row.macro_f1, 'group_mean_macro_f1': mean_f1})
    out = pd.DataFrame(rows)
    out.to_csv(TABLES / 'representative_seeds.csv', index=False)
    return out


def _macro_f1_fast(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int) -> float:
    cm = np.bincount(y_true * n_classes + y_pred, minlength=n_classes*n_classes).reshape(n_classes,n_classes)
    tp = np.diag(cm).astype(float)
    fp = cm.sum(axis=0) - tp
    fn = cm.sum(axis=1) - tp
    denom = 2*tp + fp + fn
    f1 = np.divide(2*tp, denom, out=np.zeros_like(tp), where=denom>0)
    return float(f1.mean())


def bootstrap_difference(y_true, pred_a, pred_b, statistic=None, seed=20260802, n_boot=2000):
    labels = sorted(set(np.asarray(y_true).tolist()) | set(np.asarray(pred_a).tolist()) | set(np.asarray(pred_b).tolist()))
    mapping = {label:i for i,label in enumerate(labels)}
    y = np.asarray([mapping[x] for x in y_true], dtype=int)
    a = np.asarray([mapping[x] for x in pred_a], dtype=int)
    b = np.asarray([mapping[x] for x in pred_b], dtype=int)
    n = len(y); k = len(labels)
    observed = _macro_f1_fast(y,a,k) - _macro_f1_fast(y,b,k)
    rng = np.random.default_rng(seed)
    vals = np.empty(n_boot, dtype=float)
    for i in range(n_boot):
        idx = rng.integers(0,n,n)
        vals[i] = _macro_f1_fast(y[idx],a[idx],k) - _macro_f1_fast(y[idx],b[idx],k)
    return float(observed), float(np.quantile(vals,.025)), float(np.quantile(vals,.975))


def mcnemar_exact(y, a, b) -> dict:
    ca = np.asarray(a) == np.asarray(y)
    cb = np.asarray(b) == np.asarray(y)
    b_count = int(np.sum(ca & ~cb))
    c_count = int(np.sum(~ca & cb))
    n = b_count + c_count
    p = 1.0 if n == 0 else float(binomtest(min(b_count,c_count), n=n, p=.5, alternative='two-sided').pvalue)
    return {'a_correct_b_wrong': b_count, 'a_wrong_b_correct': c_count, 'discordant_total': n, 'exact_p': p}


def representative_evidence(representative: pd.DataFrame):
    stats_rows = []
    for r in representative.itertuples():
        dataset, seed = r.dataset, int(r.seed)
        full = pd.read_csv(RUNS / dataset / 'full_dmaic' / f'seed_{seed}' / 'predictions.csv')
        word = pd.read_csv(RUNS / dataset / 'word_baseline' / f'seed_{seed}' / 'predictions.csv')
        assert full.text.tolist() == word.text.tolist()
        assert full.gold_label.tolist() == word.gold_label.tolist()
        y = np.asarray(full.gold_label.astype(str))
        pred_full = np.asarray(full.final_pred.astype(str))
        pred_teacher = np.asarray(full.teacher_pred.astype(str))
        pred_student = np.asarray(full.student_pred.astype(str))
        pred_word = np.asarray(word.prediction.astype(str))
        for comparator_name, comparator in [('word_baseline',pred_word),('sparse_teacher',pred_teacher),('transformer_student',pred_student)]:
            mc = mcnemar_exact(y, pred_full, comparator)
            obs, lo, hi = bootstrap_difference(y, pred_full, comparator, seed=seed+999)
            stats_rows.append({
                'dataset': dataset, 'seed': seed, 'comparison': f'full_dmaic_vs_{comparator_name}',
                **mc, 'macro_f1_difference': obs, 'bootstrap_ci_low': lo, 'bootstrap_ci_high': hi,
                'bootstrap_replicates': 2000,
            })

        labels = sorted(set(y))
        p, rec, f, supp = precision_recall_fscore_support(y, pred_full, labels=labels, average=None, zero_division=0)
        per_intent = pd.DataFrame({'intent':labels,'precision':p,'recall':rec,'f1':f,'support':supp})
        per_intent.to_csv(TABLES / f'{dataset}_representative_per_intent.csv', index=False)
        cm = pd.DataFrame(confusion_matrix(y,pred_full,labels=labels),index=labels,columns=labels)
        cm.to_csv(TABLES / f'{dataset}_representative_confusion_matrix.csv')
        errors = pd.DataFrame({'gold':y,'predicted':pred_full})
        errors = errors[errors.gold != errors.predicted]
        pairs = errors.groupby(['gold','predicted']).size().reset_index(name='count').sort_values('count',ascending=False)
        pairs['percentage_of_errors'] = pairs['count']/pairs['count'].sum()*100 if len(pairs) else 0
        pairs['cumulative_percentage'] = pairs.percentage_of_errors.cumsum()
        pairs.to_csv(TABLES / f'{dataset}_confusion_pair_pareto.csv', index=False)
    out = pd.DataFrame(stats_rows)
    out.to_csv(TABLES / 'representative_prediction_tests.csv', index=False)
    return out


def load_drift() -> pd.DataFrame:
    frames = []
    for dataset in DATASETS:
        for seed in SEEDS:
            df = pd.read_csv(DRIFT / dataset / f'seed_{seed}' / 'drift_metrics.csv')
            frames.append(df)
    out = pd.concat(frames, ignore_index=True)
    out.to_csv(TABLES / 'drift_run_results.csv', index=False)
    rows=[]
    for keys, g in out.groupby(['dataset','drift','severity','component'], sort=False):
        row=dict(zip(['dataset','drift','severity','component'],keys)); row['n_runs']=len(g)
        for metric in ['accuracy','macro_f1']:
            s=t_summary(g[metric]);
            for k,v in s.items(): row[f'{metric}_{k}']=v
        rows.append(row)
    summary=pd.DataFrame(rows)
    summary.to_csv(TABLES / 'drift_summary.csv', index=False)
    return out, summary


def model_parameter_table():
    # Recreate exact dataset-specific architectures without loading a checkpoint.
    sys.path.insert(0, str(ROOT/'src'))
    from experiment import CompactIntentTransformer, DATASET_CONFIG
    import sentencepiece as spm
    sp=spm.SentencePieceProcessor(model_file=str(ROOT/'tokenizer'/'intent_sp.model'))
    rows=[]
    for dataset in DATASETS:
        train=pd.read_csv(ROOT/'data'/'processed'/dataset/'train.csv')
        classes=sorted(train.label.astype(str).unique())
        cfg=DATASET_CONFIG[dataset]
        model=CompactIntentTransformer(sp.vocab_size(),len(classes),cfg['hidden'],cfg['heads'],cfg['layers'],cfg['ff'],cfg['max_len'])
        total=sum(p.numel() for p in model.parameters())
        trainable=sum(p.numel() for p in model.parameters() if p.requires_grad)
        rows.append({'dataset':dataset,'vocabulary_size':sp.vocab_size(),'number_of_classes':len(classes),'hidden_size':cfg['hidden'],'attention_heads':cfg['heads'],'encoder_layers':cfg['layers'],'feed_forward_size':cfg['ff'],'max_sequence_length':cfg['max_len'],'trainable_parameters':trainable,'total_parameters':total})
    out=pd.DataFrame(rows); out.to_csv(TABLES/'model_parameters.csv',index=False); return out


def dataset_audit():
    rows=[]; hashes=[]; distributions=[]
    for dataset in DATASETS:
        for split in ['train','validation','test']:
            path=ROOT/'data'/'processed'/dataset/f'{split}.csv'; frame=pd.read_csv(path)
            rows.append({'dataset':dataset,'split':split,'utterances':len(frame),'intents':frame.label.nunique(),'minimum_class_count':int(frame.label.value_counts().min()),'maximum_class_count':int(frame.label.value_counts().max()),'median_tokens':float(frame.text.astype(str).str.split().str.len().median()),'sha256':sha256(path)})
            hashes.append({'path':str(path.relative_to(ROOT)),'bytes':path.stat().st_size,'sha256':sha256(path)})
            vc=frame.label.value_counts().reset_index();vc.columns=['intent','count'];vc.insert(0,'split',split);vc.insert(0,'dataset',dataset);distributions.append(vc)
    audit=pd.DataFrame(rows);audit.to_csv(TABLES/'dataset_audit.csv',index=False)
    dist=pd.concat(distributions,ignore_index=True);dist.to_csv(TABLES/'class_distribution.csv',index=False)
    return audit,dist,hashes


def create_pchart_predictions(representative: pd.DataFrame):
    sys.path.insert(0, str(ROOT/'src'))
    import drift_eval
    from experiment import load_splits, build_teacher, decision_scores, row_standardize
    rows=[]; alarm_rows=[]
    phase_order=[('clean',0.0),('mild',.15),('moderate',.30),('severe',.50)]
    for rep in representative.itertuples():
        dataset,seed=rep.dataset,int(rep.seed)
        tr,va,te=load_splits(dataset); teacher=build_teacher(dataset,tr,seed); classes=list(teacher.classes_);l2i={x:i for i,x in enumerate(classes)}
        model,ck,sp=drift_eval.load_student(dataset,seed);cfg=ck['architecture'];yv=va.label.map(l2i).to_numpy();yt=te.label.map(l2i).to_numpy()
        va_m=drift_eval.perturb(va,.25,seed+1000);tv=decision_scores(teacher,va.text.astype(str).tolist());sv=drift_eval.score_student(model,va,l2i,sp,cfg);tvd=decision_scores(teacher,va_m.text.astype(str).tolist());svd=drift_eval.score_student(model,va_m,l2i,sp,cfg);lam,_=drift_eval.select_robust_lambda(tv,sv,yv,tvd,svd,yv)
        prediction_rows=[]
        global_index=0
        for phase,severity in phase_order:
            frame=te if severity==0 else drift_eval.perturb(te,severity,seed+int(severity*10000))
            ts=decision_scores(teacher,frame.text.astype(str).tolist());ss=drift_eval.score_student(model,frame,l2i,sp,cfg);fs=(1-lam)*row_standardize(ts)+lam*row_standardize(ss);pred=fs.argmax(1)
            for i,(gold,pred_i,text) in enumerate(zip(yt,pred,frame.text.astype(str))):
                prediction_rows.append({'dataset':dataset,'seed':seed,'phase':phase,'severity':severity,'phase_index':i,'global_index':global_index,'text':text,'gold_label':classes[int(gold)],'predicted_label':classes[int(pred_i)],'defect':int(gold!=pred_i),'lambda':lam});global_index+=1
        pred_df=pd.DataFrame(prediction_rows);pred_df.to_csv(TABLES/f'{dataset}_representative_drift_predictions.csv',index=False)
        clean=pred_df[pred_df.phase=='clean'];pbar=clean.defect.mean();batch_size=50
        batch_id=0
        for phase,_ in phase_order:
            phase_df=pred_df[pred_df.phase==phase].reset_index(drop=True)
            for start in range(0,len(phase_df),batch_size):
                batch=phase_df.iloc[start:start+batch_size];n=len(batch);p=batch.defect.mean();se=math.sqrt(pbar*(1-pbar)/n);ucl=min(1,pbar+3*se);lcl=max(0,pbar-3*se);batch_id+=1
                rows.append({'dataset':dataset,'seed':seed,'batch':batch_id,'phase':phase,'n':n,'defects':int(batch.defect.sum()),'p':p,'center_line':pbar,'ucl':ucl,'lcl':lcl,'out_of_control':bool(p>ucl or p<lcl)})
        chart=pd.DataFrame([r for r in rows if r['dataset']==dataset]); chart.to_csv(TABLES/f'{dataset}_pchart.csv',index=False)
        for phase,g in chart.groupby('phase',sort=False):
            alarm_rows.append({'dataset':dataset,'seed':seed,'phase':phase,'batches':len(g),'out_of_control_batches':int(g.out_of_control.sum()),'mean_defect_proportion':float(np.average(g.p,weights=g.n))})
    all_chart=pd.DataFrame(rows);all_chart.to_csv(TABLES/'pchart_all.csv',index=False)
    alarms=pd.DataFrame(alarm_rows);alarms.to_csv(TABLES/'pchart_alarm_summary.csv',index=False)
    return all_chart,alarms


def figure_dataset_distribution(dist):
    for dataset in DATASETS:
        subset=dist[(dist.dataset==dataset)&(dist.split=='train')].sort_values('count')
        fig,ax=plt.subplots(figsize=(9, max(4, .28*len(subset)+1)))
        ax.barh(subset.intent,subset['count']);ax.set_xlabel('Training utterances');ax.set_ylabel('Intent');ax.set_title(f'{dataset.upper()} training-set class distribution');fig.tight_layout();fig.savefig(FIGURES/f'figure_dataset_distribution_{dataset}.png',dpi=220,bbox_inches='tight');plt.close(fig)


def figure_components(summary):
    for dataset in DATASETS:
        order=['word_baseline','sparse_teacher','transformer_student','standard_fusion','distilled_weighted','full_dmaic']
        sub=summary[(summary.dataset==dataset)&(summary.component.isin(order))].set_index('component').loc[order].reset_index()
        labels=[COMPONENT_LABELS[x].replace('Compact Transformer student','Transformer student').replace('Standard validation-gated fusion','Standard fusion').replace('Distilled and class-weighted hybrid','Distilled hybrid').replace('Full DMAIC-guided hybrid','Full DMAIC') for x in sub.component]
        x=np.arange(len(sub));w=.37
        fig,ax=plt.subplots(figsize=(10,5.5));ax.bar(x-w/2,sub.accuracy_mean*100,w,label='Accuracy');ax.bar(x+w/2,sub.macro_f1_mean*100,w,label='Macro-F1');ax.set_xticks(x,labels,rotation=24,ha='right');ax.set_ylabel('Performance (%)');ax.set_ylim(max(0,min(sub.macro_f1_mean.min(),sub.accuracy_mean.min())*100-8),100);ax.set_title(f'{dataset.upper()} component and ablation performance (ten-seed mean)');ax.legend();fig.tight_layout();fig.savefig(FIGURES/f'figure_component_performance_{dataset}.png',dpi=220,bbox_inches='tight');plt.close(fig)
        fig,ax=plt.subplots(figsize=(9,5));ax.bar(labels,sub.dpmo_mean);ax.set_ylabel('Defects per million opportunities');ax.set_title(f'{dataset.upper()} defect density by component');ax.tick_params(axis='x',rotation=24);fig.tight_layout();fig.savefig(FIGURES/f'figure_dpmo_{dataset}.png',dpi=220,bbox_inches='tight');plt.close(fig)


def figure_training_history(representative):
    for r in representative.itertuples():
        fig,ax=plt.subplots(figsize=(8.5,5))
        for profile,label in [('standard','Standard Transformer'),('distilled_no_aug','Distilled/weighted Transformer'),('full_dmaic','Full DMAIC Transformer')]:
            hist=pd.read_csv(RUNS/r.dataset/profile/f'seed_{int(r.seed)}'/'training_history.csv')
            ax.plot(hist.epoch,hist.validation_macro_f1,marker='o',label=label)
        ax.set_xlabel('Epoch');ax.set_ylabel('Validation macro-F1');ax.set_title(f'{r.dataset.upper()} representative-seed validation trajectories (seed {int(r.seed)})');ax.legend();fig.tight_layout();fig.savefig(FIGURES/f'figure_training_history_{r.dataset}.png',dpi=220,bbox_inches='tight');plt.close(fig)


def figure_confusion_and_pareto(representative):
    for r in representative.itertuples():
        dataset=r.dataset
        cm=pd.read_csv(TABLES/f'{dataset}_representative_confusion_matrix.csv',index_col=0)
        fig,ax=plt.subplots(figsize=(10 if dataset=='atis' else 7,9 if dataset=='atis' else 6));im=ax.imshow(cm.values,aspect='auto');ax.set_xticks(range(len(cm.columns)));ax.set_xticklabels(cm.columns,rotation=90,fontsize=6 if dataset=='atis' else 8);ax.set_yticks(range(len(cm.index)));ax.set_yticklabels(cm.index,fontsize=6 if dataset=='atis' else 8);ax.set_xlabel('Predicted intent');ax.set_ylabel('True intent');ax.set_title(f'{dataset.upper()} full DMAIC confusion matrix (representative seed {int(r.seed)})');fig.colorbar(im,ax=ax,fraction=.046,pad=.04);fig.tight_layout();fig.savefig(FIGURES/f'figure_confusion_matrix_{dataset}.png',dpi=220,bbox_inches='tight');plt.close(fig)
        pairs=pd.read_csv(TABLES/f'{dataset}_confusion_pair_pareto.csv').head(12)
        if not pairs.empty:
            labels=pairs.gold+' → '+pairs.predicted
            fig,ax=plt.subplots(figsize=(10,6));ax.bar(labels,pairs['count']);ax.set_ylabel('Misclassifications');ax.set_title(f'{dataset.upper()} dominant confusion pairs');ax.tick_params(axis='x',rotation=35);ax2=ax.twinx();ax2.plot(labels,pairs.cumulative_percentage,marker='o');ax2.set_ylabel('Cumulative percentage of all errors');ax2.set_ylim(0,105);fig.tight_layout();fig.savefig(FIGURES/f'figure_confusion_pareto_{dataset}.png',dpi=220,bbox_inches='tight');plt.close(fig)


def figure_lambda(frame):
    sub=frame[frame.component=='full_dmaic']
    fig,ax=plt.subplots(figsize=(8,5));data=[sub[sub.dataset==d].sort_values('seed')['lambda'].to_numpy() for d in DATASETS];ax.boxplot(data,tick_labels=[d.upper() for d in DATASETS],showmeans=True);ax.set_ylabel('Validation-selected Transformer fusion weight');ax.set_title('Distribution of validation-selected fusion weights');fig.tight_layout();fig.savefig(FIGURES/'figure_fusion_weights.png',dpi=220,bbox_inches='tight');plt.close(fig)


def figure_drift(summary):
    order=['clean','mild','moderate','severe']
    for dataset in DATASETS:
        sub=summary[(summary.dataset==dataset)&(summary.component.isin(['teacher','student','robust_hybrid']))]
        fig,ax=plt.subplots(figsize=(8.5,5))
        for comp,label in [('teacher','Sparse teacher'),('student','Transformer student'),('robust_hybrid','Robust hybrid')]:
            g=sub[sub.component==comp].set_index('drift').loc[order]
            ax.plot(order,g.macro_f1_mean*100,marker='o',label=label)
        ax.set_ylabel('Macro-F1 (%)');ax.set_xlabel('Operational drift level');ax.set_title(f'{dataset.upper()} performance under deterministic drift');ax.legend();fig.tight_layout();fig.savefig(FIGURES/f'figure_drift_{dataset}.png',dpi=220,bbox_inches='tight');plt.close(fig)


def figure_pcharts(chart):
    phase_order=['clean','mild','moderate','severe']
    for dataset in DATASETS:
        sub=chart[chart.dataset==dataset].copy()
        fig,ax=plt.subplots(figsize=(10,5));ax.plot(sub.batch,sub.p,marker='o',label='Batch defect proportion');ax.plot(sub.batch,sub.center_line,linestyle='--',label='Clean-reference center line');ax.plot(sub.batch,sub.ucl,linestyle=':',label='Upper control limit');ax.plot(sub.batch,sub.lcl,linestyle=':',label='Lower control limit');alarms=sub[sub.out_of_control];ax.scatter(alarms.batch,alarms.p,marker='x',s=55,label='Out-of-control signal');
        boundaries=[]
        for phase in phase_order[:-1]: boundaries.append(sub[sub.phase==phase].batch.max()+.5)
        for b in boundaries: ax.axvline(b,linewidth=.8)
        for phase,g in sub.groupby('phase',sort=False): ax.text(g.batch.mean(),ax.get_ylim()[1]*.96,phase,ha='center',va='top',fontsize=9)
        ax.set_xlabel('Sequential batch');ax.set_ylabel('Misclassification proportion');ax.set_title(f'{dataset.upper()} p-chart for the robust hybrid (representative seed)');ax.legend(fontsize=8,ncol=2);fig.tight_layout();fig.savefig(FIGURES/f'figure_pchart_{dataset}.png',dpi=220,bbox_inches='tight');plt.close(fig)


def create_manifests(hashes):
    files=[]
    for path in sorted(ROOT.rglob('*')):
        if path.is_file() and '.pytest_cache' not in path.parts and '__pycache__' not in path.parts and path.suffix not in {'.pt'}:
            if 'thesis_chapters' in path.parts or 'qa' in path.parts:
                continue
            files.append({'path':str(path.relative_to(ROOT)),'bytes':path.stat().st_size,'sha256':sha256(path)})
    manifest={'created_utc':pd.Timestamp.utcnow().isoformat(),'python':sys.version,'platform':platform.platform(),'processor':platform.processor(),'torch':torch.__version__,'torch_cuda_available':torch.cuda.is_available(),'numpy':np.__version__,'pandas':pd.__version__,'scipy':scipy.__version__,'scikit_learn':sklearn.__version__,'files':files,'data_files':hashes}
    (DOCS/'environment_and_file_manifest.json').write_text(json.dumps(manifest,indent=2,ensure_ascii=False),encoding='utf-8')
    return manifest


def main():
    frame=load_run_components();summary=aggregate_components(frame);comparisons=paired_comparisons(frame);representative=choose_representative_seeds(frame);representative_tests=representative_evidence(representative);drift,drift_summary=load_drift();params=model_parameter_table();audit,dist,hashes=dataset_audit();chart,alarms=create_pchart_predictions(representative)
    figure_dataset_distribution(dist);figure_components(summary);figure_training_history(representative);figure_confusion_and_pareto(representative);figure_lambda(frame);figure_drift(drift_summary);figure_pcharts(chart)
    manifest=create_manifests(hashes)
    overview={'component_rows':len(frame),'transformer_training_runs':sum(1 for p in RUNS.glob('*/*/seed_*/metrics.json') if p.parent.parent.name != 'word_baseline'),'word_baseline_runs':sum(1 for p in RUNS.glob('*/word_baseline/seed_*/metrics.json')),'drift_evaluation_runs':sum(1 for p in DRIFT.glob('*/seed_*/drift_metrics.csv')),'representative_seeds':representative.to_dict('records'),'figures':len(list(FIGURES.glob('*.png'))),'tables':len(list(TABLES.glob('*.csv')))}
    (DOCS/'analysis_overview.json').write_text(json.dumps(overview,indent=2),encoding='utf-8')
    print(json.dumps(overview,indent=2))

if __name__=='__main__':
    main()
