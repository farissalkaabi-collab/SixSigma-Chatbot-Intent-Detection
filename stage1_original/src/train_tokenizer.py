from __future__ import annotations
import argparse
from pathlib import Path
import pandas as pd
import sentencepiece as spm

ROOT=Path(__file__).resolve().parents[1]

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--output-prefix',default=str(ROOT/'tokenizer'/'intent_sp_rebuilt'));args=ap.parse_args()
 corpus=ROOT/'tokenizer'/'training_corpus.txt'
 lines=[]
 for dataset in ['atis','snips']:
  lines.extend(pd.read_csv(ROOT/'data'/'processed'/dataset/'train.csv').text.astype(str).tolist())
 corpus.write_text('\n'.join(lines)+'\n',encoding='utf-8')
 spm.SentencePieceTrainer.train(input=str(corpus),model_prefix=args.output_prefix,vocab_size=3000,model_type='bpe',pad_id=0,unk_id=1,bos_id=2,eos_id=3,user_defined_symbols=['[MASK]'],character_coverage=1.0,shuffle_input_sentence=False,num_threads=1,hard_vocab_limit=True)
 print(args.output_prefix+'.model')
if __name__=='__main__':main()
