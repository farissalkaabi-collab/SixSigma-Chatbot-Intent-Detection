from pathlib import Path
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]

def test_primary_analysis_tables_exist_and_are_nonempty():
    names=['dataset_audit.csv','model_parameters.csv','component_run_results.csv','component_summary.csv','paired_comparisons.csv','representative_seeds.csv','representative_prediction_tests.csv','drift_run_results.csv','drift_summary.csv','pchart_alarm_summary.csv']
    for name in names:
        path=ROOT/'outputs'/'tables'/name
        assert path.exists() and path.stat().st_size>0
        assert not pd.read_csv(path).empty

def test_full_dmaic_improves_word_baseline_mean():
    s=pd.read_csv(ROOT/'outputs'/'tables'/'component_summary.csv')
    for dataset in ['atis','snips']:
        full=s[(s.dataset==dataset)&(s.component=='full_dmaic')].iloc[0]
        base=s[(s.dataset==dataset)&(s.component=='word_baseline')].iloc[0]
        assert full.macro_f1_mean>base.macro_f1_mean
        assert full.dpmo_mean<base.dpmo_mean

def test_pchart_has_clean_reference_without_false_alarm():
    s=pd.read_csv(ROOT/'outputs'/'tables'/'pchart_alarm_summary.csv')
    clean=s[s.phase=='clean']
    assert (clean.out_of_control_batches==0).all()
