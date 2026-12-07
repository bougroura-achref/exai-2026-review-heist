"""Step A: xlm-roberta-large 5-fold (4 epochs each) + TF-IDF/LogReg 5-fold.
Output: out/xlmr_tfidf.npz  (OOF + test probabilities, per epoch for xlmr). Resumable per fold.
Usage: CUDA_VISIBLE_DEVICES=0 python train_xlmr_tfidf.py"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
LOG = setup_log('train_xlmr_tfidf')

import time, random, json
from datetime import datetime
import numpy as np, torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModelForSequenceClassification, DataCollatorWithPadding, get_linear_schedule_with_warmup

MODEL = 'xlm-roberta-large'
MAXLEN, BS, LR, EPOCHS, WARM, WD = 256, 16, 1e-5, 4, 0.1, 0.01
NF = 5
DEV = 'cuda'
MODE, MEM = gpu_mode()
AMP = torch.bfloat16 if MODE == 'bf16' else torch.float16
log(f'=== train_xlmr_tfidf start  gpu_mode={MODE} mem={MEM:.0f}GB  torch={torch.__version__}')

df, test, folds, DH, HARV = load_data()
log(f'harvest={HARV}  rows(after dedup)={len(df)}  contra={int(df.contra.sum())}  test={len(test)}  data_hash={DH}')

tok = AutoTokenizer.from_pretrained(MODEL)
collate = DataCollatorWithPadding(tok)


class DS(Dataset):
    def __init__(self, texts, ys=None):
        self.enc = tok(list(texts), truncation=True, max_length=MAXLEN); self.ys = None if ys is None else list(ys)
    def __len__(self): return len(self.enc['input_ids'])
    def __getitem__(self, i):
        d = {k: v[i] for k, v in self.enc.items()}
        if self.ys is not None: d['labels'] = self.ys[i]
        return d


@torch.no_grad()
def predict(model, texts):
    model.eval(); out = []
    for b in DataLoader(DS(texts), batch_size=64, collate_fn=collate):
        b = {k: v.to(DEV) for k, v in b.items()}
        with torch.autocast('cuda', dtype=AMP):
            out.append(torch.softmax(model(**b).logits.float(), -1).cpu().numpy())
    model.train(); return np.concatenate(out)


def train_fold(tr_text, tr_y, va_text, va_y, seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL, num_labels=3).to(DEV)
    cnt = np.bincount(tr_y, minlength=3)
    lossf = torch.nn.CrossEntropyLoss(weight=torch.tensor((len(tr_y) / (3 * cnt)) ** 0.5, dtype=torch.float, device=DEV))
    dl = DataLoader(DS(tr_text, tr_y), batch_size=BS, shuffle=True, collate_fn=collate)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
    steps = len(dl) * EPOCHS
    sch = get_linear_schedule_with_warmup(opt, int(WARM * steps), steps)
    scaler = torch.amp.GradScaler('cuda', enabled=(AMP == torch.float16))
    vals, tests, f1s = [], [], []
    for ep in range(1, EPOCHS + 1):
        t0, tot = time.time(), 0.0
        for b in dl:
            b = {k: v.to(DEV) for k, v in b.items()}; y = b.pop('labels')
            with torch.autocast('cuda', dtype=AMP):
                logits = model(**b).logits
            loss = lossf(logits.float(), y)
            opt.zero_grad(); scaler.scale(loss).backward()
            scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update(); sch.step(); tot += loss.item()
        pv = predict(model, va_text); pt = predict(model, test.text)
        f = macro_f1(va_y, pv.argmax(1)); vals.append(pv); tests.append(pt); f1s.append(f)
        log(f'  seed {seed} epoch {ep}: loss={tot/len(dl):.4f} val_F1={f:.4f} ({time.time()-t0:.0f}s)')
        if ep == 1 and f < 0.5:
            log('  COLLAPSE (val F1 < 0.5 after epoch 1) -> retry with another seed')
            del model; torch.cuda.empty_cache(); return None
    del model; torch.cuda.empty_cache()
    return np.stack(vals), np.stack(tests), f1s


y_all = df.y.values
oof_x = np.zeros((EPOCHS, len(df), 3)); test_x = np.zeros((EPOCHS, len(test), 3))
oof_t = np.zeros((len(df), 3)); test_t = np.zeros((len(test), 3))
info = {'model': MODEL, 'data_hash': DH, 'harvest': HARV, 'start': datetime.now().isoformat(), 'folds': {}}
for k, (tr, va) in enumerate(folds):
    trd = df.iloc[tr]; trd = trd[~trd.contra]; vad = df.iloc[va]
    pv, pt = tfidf_fit_predict(trd.text, trd.y, [vad.text, test.text])
    oof_t[va] = pv; test_t += pt / NF
    ck = os.path.join(OUT_DIR, f'xlmr_fold{k}.npz')
    if os.path.exists(ck) and str(np.load(ck)['data_hash']) == DH:
        d = np.load(ck); oof_x[:, va] = d['val']; test_x += d['test'] / NF
        log(f'fold {k}: loaded checkpoint {ck}'); continue
    t0 = datetime.now(); seed = SEED + k; res = None
    for attempt in range(3):
        res = train_fold(trd.text, trd.y.values, vad.text, vad.y.values, seed)
        if res is not None: break
        seed += 100
    assert res is not None, f'fold {k} collapsed 3 times'
    val, tst, f1s = res
    np.savez(ck, val=val, test=tst, data_hash=DH)
    oof_x[:, va] = val; test_x += tst / NF
    info['folds'][k] = {'start': t0.isoformat(), 'end': datetime.now().isoformat(), 'seed': seed, 'val_f1_per_epoch': [round(x, 4) for x in f1s]}
    log(f'fold {k} done: val F1 per epoch {info["folds"][k]["val_f1_per_epoch"]}')

ep_f1 = [macro_f1(y_all, oof_x[e].argmax(1)) for e in range(EPOCHS)]
info.update(end=datetime.now().isoformat(), xlmr_oof_f1_per_epoch=ep_f1, tfidf_oof_f1=macro_f1(y_all, oof_t.argmax(1)))
np.savez(os.path.join(OUT_DIR, 'xlmr_tfidf.npz'), oof_x=oof_x, test_x=test_x, oof_t=oof_t, test_t=test_t, data_hash=DH)
json.dump(info, open(os.path.join(OUT_DIR, 'run_log_xlmr_tfidf.json'), 'w'), indent=2)
log(f'xlmr OOF F1 per epoch {[round(x, 4) for x in ep_f1]} | tfidf OOF F1 {info["tfidf_oof_f1"]:.4f}')
log('ALL DONE train_xlmr_tfidf')
