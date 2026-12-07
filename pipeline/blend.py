"""Step C (CPU, ~1 min): blend Qwen + xlm-roberta + TF-IDF exactly like our LB 0.87405 submission.
  final = 0.4 * mean(Qwen fold0, Qwen full) + 0.4 * xlmr(5-fold avg, best OOF epoch) + 0.2 * TF-IDF(5-fold avg), argmax, no bias.
Writes out/submission_kongo_vps.csv and prints a SUMMARY block.
Usage: python blend.py"""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
LOG = setup_log('blend')
import numpy as np, pandas as pd
from datetime import datetime

W = (0.4, 0.4, 0.2)
df, test, folds, DH, HARV = load_data(); y = df.y.values
log(f'=== blend start  harvest={HARV} rows={len(df)} data_hash={DH}')

X = np.load(os.path.join(OUT_DIR, 'xlmr_tfidf.npz'))
assert str(X['data_hash']) == DH, 'xlmr_tfidf.npz was built on different data - rerun train_xlmr_tfidf.py'
ep_f1 = [macro_f1(y, X['oof_x'][e].argmax(1)) for e in range(X['oof_x'].shape[0])]
BE = int(np.argmax(ep_f1))
OX, TX, OT, TT = X['oof_x'][BE], X['test_x'][BE], X['oof_t'], X['test_t']
log(f'xlmr OOF F1 per epoch {[round(f, 4) for f in ep_f1]} -> using epoch {BE+1}; tfidf OOF F1 {macro_f1(y, OT.argmax(1)):.4f}')

qwen_test, used = [], []
val_report = {}
for mode in ['fold0', 'full']:
    f = os.path.join(OUT_DIR, f'qwen_{mode}.npz')
    if not os.path.exists(f): log(f'qwen_{mode}.npz missing -> skipped'); continue
    d = np.load(f)
    if str(d['data_hash']) != DH: log(f'qwen_{mode}.npz built on different data -> skipped'); continue
    if len(d['test']) < 2: log(f'qwen_{mode}.npz has only {len(d["test"])} epoch -> skipped'); continue
    qwen_test.append(d['test'][-1]); used.append(mode)
    if mode == 'fold0':
        va = d['va_idx']; assert np.array_equal(va, folds[0][1])
        QV = d['val'][-1]; yv = y[va]
        val_report = {'qwen': macro_f1(yv, QV.argmax(1)), 'xlmr': macro_f1(yv, OX[va].argmax(1)),
                      'tfidf': macro_f1(yv, OT[va].argmax(1)), 'xlmr+tfidf .55/.45': macro_f1(yv, (.55 * OX[va] + .45 * OT[va]).argmax(1)),
                      'BLEND .4/.4/.2': macro_f1(yv, (W[0] * QV + W[1] * OX[va] + W[2] * OT[va]).argmax(1))}
        for k, v in val_report.items(): log(f'  fold0 rows (n={len(va)}) {k:20} F1 = {v:.4f}')

if qwen_test:
    QT = np.mean(qwen_test, axis=0)
    p = W[0] * QT + W[1] * TX + W[2] * TT
    method = f'0.4*Qwen{used} + 0.4*xlmr + 0.2*tfidf'
else:
    p = 0.55 * TX + 0.45 * TT
    method = 'NO QWEN AVAILABLE -> 0.55*xlmr + 0.45*tfidf (weaker fallback)'
pred = p.argmax(1)
sub = pd.DataFrame({'id': test.id, 'sentiment': [LABELS[i] for i in pred]})
orig = pd.read_csv(find_files()[1])
assert list(sub.columns) == ['id', 'sentiment'], 'bad columns'
assert len(sub) == len(orig) and sub.id.is_unique and set(sub.id) == set(orig.id), 'ids do not match test.csv'
assert sub.sentiment.notna().all() and set(sub.sentiment) <= set(LABELS), 'bad labels'
OUTF = os.path.join(OUT_DIR, 'submission_kongo_vps.csv')
sub.to_csv(OUTF, index=False)
np.save(os.path.join(OUT_DIR, 'final_test_probs.npy'), p)
mix = np.round(np.bincount(pred, minlength=3) / len(pred), 3)
json.dump({'created': datetime.now().isoformat(), 'harvest': HARV, 'data_hash': DH, 'rows': len(df), 'method': method,
           'xlmr_epoch': BE + 1, 'fold0_val': val_report, 'test_mix': mix.tolist(), 'file': OUTF},
          open(os.path.join(OUT_DIR, 'run_log_blend.json'), 'w'), indent=2)
print('=' * 60); print('SUMMARY'); print('=' * 60)
print(f'Harvest:       {HARV}  ({len(df)} unique reviews, hash {DH})')
print(f'Method:        {method}')
print(f'xlmr epoch:    {BE+1}  (OOF F1 {ep_f1[BE]:.4f})')
if val_report: print(f'fold0 val F1:  qwen {val_report["qwen"]:.4f} | xlmr+tfidf {val_report["xlmr+tfidf .55/.45"]:.4f} | BLEND {val_report["BLEND .4/.4/.2"]:.4f}')
print(f'Test mix:      neg/neu/pos = {mix.tolist()}  (train ~0.28/0.11/0.61)')
print(f'Submission:    {OUTF}')
print('Note: our previous blend had fold0 val F1 0.815 -> LB 0.874. Val F1 is a guide, not the LB.')
