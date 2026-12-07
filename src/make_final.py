"""Final blend -> submission (CPU, ~1 min). Run from the repository root:

    python src/make_final.py

Needs:
  data/harvest*.csv, data/test.csv            (not in the repo)
  model_outputs/llm_fold0.npz                 (from notebooks/02_qwen25_7b_lora.ipynb)
  model_outputs/test_xlmr.npy, test_tfidf.npy (from notebooks/01_xlmr_tfidf_5fold.ipynb)

final = argmax(0.4 * Qwen + 0.4 * xlm-roberta-large + 0.2 * TF-IDF), no class bias.
"""
import os, sys, json
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__))))
sys.stdout.reconfigure(encoding='utf-8')
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
from datetime import datetime
from common import load, LABELS

W = (0.4, 0.4, 0.2)                      # Qwen, xlm-r, TF-IDF - fixed (tuned weights overfit, see docs/REPORT.md)
MO = 'model_outputs'

df, test, folds = load()
QT = np.load(f'{MO}/llm_fold0.npz')['test'][-1]          # Qwen, epoch 2
TX = np.load(f'{MO}/test_xlmr.npy')                        # xlm-r, 5-fold average, epoch 4
TT = np.load(f'{MO}/test_tfidf.npy')                       # TF-IDF, 5-fold average
pred = (W[0] * QT + W[1] * TX + W[2] * TT).argmax(1)

sub = pd.DataFrame({'id': test.id, 'sentiment': [LABELS[i] for i in pred]})
assert list(sub.columns) == ['id', 'sentiment'] and len(sub) == len(test) and sub.id.is_unique
assert set(sub.sentiment) <= set(LABELS)
os.makedirs('outputs', exist_ok=True)
sub.to_csv('outputs/submission.csv', index=False)

mix = np.round(np.bincount(pred, minlength=3) / len(pred), 3)
print('test mix neg/neu/pos =', mix.tolist())
for s in ['latin', 'arabic', 'arabizi', 'mixed']:
    m = (test.script == s).values
    print(f'  {s:8} n={m.sum():4d} mix={np.round(np.bincount(pred[m], minlength=3) / m.sum(), 2).tolist()}')
json.dump({'created': datetime.now().isoformat(), 'weights': W, 'test_mix': mix.tolist()},
          open('outputs/make_final_log.json', 'w'), indent=2)
print('written outputs/submission.csv')
