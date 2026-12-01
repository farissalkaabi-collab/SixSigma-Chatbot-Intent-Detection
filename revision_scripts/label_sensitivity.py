from pathlib import Path
import sys
import pandas as pd
from sklearn.metrics import f1_score
import numpy as np
root=Path(sys.argv[1]); out=Path(sys.argv[2]);out.mkdir(exist_ok=True,parents=True)
sys.path.insert(0,str(root/'src'))
from experiment import load_splits, SEEDS
from analyze_results import holm
for ds in ('atis','snips'):
    tr,va,te=load_splits(ds); train_labels=sorted(set(tr.label));gold_labels=sorted(set(te.label));rows=[]
    for s in SEEDS:
        f=root/'outputs/runs'/ds/'full_dmaic'/f'seed_{s}'/'predictions.csv'
        b=root/'outputs/runs'/ds/'word_baseline'/f'seed_{s}'/'predictions.csv'
        full=pd.read_csv(f);word=pd.read_csv(b)
        assert np.array_equal(full.gold,word.gold) if 'gold' in full and 'gold' in word else True
        for name,p in [('word',word.prediction),('teacher',full.teacher_pred),('full',full.final_pred)]:
            y=te.label; union=sorted(set(y)|set(p))
            rows.append(dict(dataset=ds,seed=s,component=name,union_label_count=len(union),union_f1=f1_score(y,p,average='macro',zero_division=0),fixed_training_label_f1=f1_score(y,p,labels=train_labels,average='macro',zero_division=0),fixed_gold_label_f1=f1_score(y,p,labels=gold_labels,average='macro',zero_division=0)))
    pd.DataFrame(rows).to_csv(out/f'{ds}_label_sensitivity.csv',index=False)
if all((out/f'{ds}_teacher_vs_word.csv').exists() for ds in ('atis','snips')):
    d=pd.concat([pd.read_csv(out/f'{ds}_teacher_vs_word.csv') for ds in ('atis','snips')],ignore_index=True)
    d['holm_p']=holm(d.p.to_numpy());d.to_csv(out/'teacher_vs_word_holm.csv',index=False)
