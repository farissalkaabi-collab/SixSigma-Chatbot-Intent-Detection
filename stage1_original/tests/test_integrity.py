from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

ROOT=Path(__file__).resolve().parents[1]
DATASETS=['atis','snips']
SEEDS=[13,29,47,71,89,107,131,151,173,197]
PROFILES=['standard','distilled_no_aug','full_dmaic']

def norm_text(s):
    return set(s.astype(str).str.lower().str.replace(r'\s+',' ',regex=True).str.strip())

def test_dataset_splits_are_disjoint_and_schema_locked():
    for dataset in DATASETS:
        frames={s:pd.read_csv(ROOT/'data'/'processed'/dataset/f'{s}.csv') for s in ['train','validation','test']}
        for split,frame in frames.items():
            assert list(frame.columns)==['text','label']
            assert not frame.isna().any().any()
            assert (frame.text.astype(str).str.strip()!='').all()
        assert not (norm_text(frames['train'].text)&norm_text(frames['validation'].text))
        assert not (norm_text(frames['train'].text)&norm_text(frames['test'].text))
        assert not (norm_text(frames['validation'].text)&norm_text(frames['test'].text))
        train_labels=set(frames['train'].label.astype(str))
        assert set(frames['validation'].label.astype(str))<=train_labels
        assert set(frames['test'].label.astype(str))<=train_labels

def test_tokenizer_and_special_tokens_exist():
    import sentencepiece as spm
    path=ROOT/'tokenizer'/'intent_sp.model'
    assert path.exists() and path.stat().st_size>0
    sp=spm.SentencePieceProcessor(model_file=str(path))
    assert sp.vocab_size()==3000
    assert sp.piece_to_id('[MASK]')>=0

def test_all_core_outputs_exist():
    for dataset in DATASETS:
        for seed in SEEDS:
            word=ROOT/'outputs'/'runs'/dataset/'word_baseline'/f'seed_{seed}'
            assert (word/'metrics.json').exists()
            assert (word/'predictions.csv').exists()
            for profile in PROFILES:
                d=ROOT/'outputs'/'runs'/dataset/profile/f'seed_{seed}'
                for name in ['metrics.json','predictions.csv','training_history.csv','student_model.pt']:
                    assert (d/name).exists(), f'Missing {d/name}'

def test_prediction_metrics_recompute_exactly():
    for dataset in DATASETS:
        for seed in SEEDS:
            for profile in PROFILES:
                d=ROOT/'outputs'/'runs'/dataset/profile/f'seed_{seed}'
                m=json.loads((d/'metrics.json').read_text())
                p=pd.read_csv(d/'predictions.csv')
                acc=accuracy_score(p.gold_label,p.final_pred)
                f1=f1_score(p.gold_label,p.final_pred,average='macro',zero_division=0)
                assert np.isclose(acc,m['final']['accuracy'])
                assert np.isclose(f1,m['final']['macro_f1'])
                assert np.isclose(m['final']['dpmo'],(1-acc)*1_000_000)
                assert 0<=m['lambda']<=1

def test_word_baseline_metrics_recompute_exactly():
    for dataset in DATASETS:
        for seed in SEEDS:
            d=ROOT/'outputs'/'runs'/dataset/'word_baseline'/f'seed_{seed}'
            m=json.loads((d/'metrics.json').read_text())
            p=pd.read_csv(d/'predictions.csv')
            acc=accuracy_score(p.gold_label,p.prediction)
            f1=f1_score(p.gold_label,p.prediction,average='macro',zero_division=0)
            assert np.isclose(acc,m['accuracy'])
            assert np.isclose(f1,m['macro_f1'])
            assert np.isclose(m['dpmo'],(1-acc)*1_000_000)

def test_test_row_order_is_identical_across_components():
    for dataset in DATASETS:
        test=pd.read_csv(ROOT/'data'/'processed'/dataset/'test.csv')
        for seed in SEEDS:
            word=pd.read_csv(ROOT/'outputs'/'runs'/dataset/'word_baseline'/f'seed_{seed}'/'predictions.csv')
            assert word.text.tolist()==test.text.tolist()
            assert word.gold_label.tolist()==test.label.tolist()
            for profile in PROFILES:
                p=pd.read_csv(ROOT/'outputs'/'runs'/dataset/profile/f'seed_{seed}'/'predictions.csv')
                assert p.text.tolist()==test.text.tolist()
                assert p.gold_label.tolist()==test.label.tolist()

def test_no_obsolete_complementary_profile_is_packaged():
    assert not (ROOT/'outputs'/'runs'/'atis'/'complementary_kd').exists()
    assert not (ROOT/'src'/'experiment_seeded_teacher_backup.py').exists()

def test_all_drift_outputs_exist_after_control_phase():
    for dataset in DATASETS:
        for seed in SEEDS:
            d=ROOT/'outputs'/'drift'/dataset/f'seed_{seed}'
            assert (d/'drift_metrics.csv').exists(), f'Missing {d/"drift_metrics.csv"}'
            assert (d/'selection.json').exists(), f'Missing {d/"selection.json"}'
            frame=pd.read_csv(d/'drift_metrics.csv')
            assert len(frame)==12
            assert set(frame['drift'])=={'clean','mild','moderate','severe'}
            assert set(frame['component'])=={'teacher','student','robust_hybrid'}
