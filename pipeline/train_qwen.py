"""Step B: Qwen2.5-7B-Instruct + LoRA sequence classifier (same recipe as our LB 0.87405 run).
  mode fold0 : train on folds 1-4, validate on fold 0  -> out/qwen_fold0.npz (val + test probs per epoch)
  mode full  : train on 100% of the data               -> out/qwen_full.npz  (test probs per epoch)
Big GPU (>=30GB, bf16): plain bf16 LoRA, fast.  Small GPU (T4/V100): 4-bit NF4 QLoRA (needs bitsandbytes).
Usage: CUDA_VISIBLE_DEVICES=1 python train_qwen.py fold0 42
       CUDA_VISIBLE_DEVICES=1 python train_qwen.py full 7"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
MODE_RUN = sys.argv[1] if len(sys.argv) > 1 else 'fold0'
SEED_RUN = int(sys.argv[2]) if len(sys.argv) > 2 else 42
assert MODE_RUN in ('fold0', 'full'), 'mode must be fold0 or full'
LOG = setup_log(f'train_qwen_{MODE_RUN}')

import time, random, json
from datetime import datetime
import numpy as np, torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModelForSequenceClassification, DataCollatorWithPadding, get_linear_schedule_with_warmup
from peft import LoraConfig, get_peft_model

MODEL = os.environ.get('QWEN_MODEL', 'Qwen/Qwen2.5-7B-Instruct')
MAXLEN, LR, EPOCHS, WARM = 256, 1e-4, 2, 0.05
EFFECTIVE_BATCH = 16
DEV = 'cuda'
GM, MEM = gpu_mode()
log(f'=== train_qwen {MODE_RUN} seed={SEED_RUN} start  gpu_mode={GM} mem={MEM:.0f}GB  torch={torch.__version__}')

df, test, folds, DH, HARV = load_data()
if MODE_RUN == 'full':
    trd = df[~df.contra]; vad = None; va_idx = np.array([], int)
else:
    tr_idx, va_idx = folds[0]; trd = df.iloc[tr_idx]; trd = trd[~trd.contra]; vad = df.iloc[va_idx]
log(f'harvest={HARV} rows={len(df)} train={len(trd)} val={0 if vad is None else len(vad)} test={len(test)} data_hash={DH}')

tok = AutoTokenizer.from_pretrained(MODEL)
if tok.pad_token is None: tok.pad_token = tok.eos_token
tok.padding_side = 'right'
def fmt(t): return f"Restaurant review (French/English/Arabic/Darija): {t}\nSentiment:"
def enc(texts): return tok([fmt(t) for t in texts], truncation=True, max_length=MAXLEN)

if GM == 'bf16':
    AMP = torch.bfloat16; BS = 16; ACC = 1
    model = AutoModelForSequenceClassification.from_pretrained(MODEL, num_labels=3, dtype=torch.bfloat16, device_map={'': 0})
    if MEM < 70:
        model.gradient_checkpointing_enable(); model.enable_input_require_grads()
else:
    from transformers import BitsAndBytesConfig
    from peft import prepare_model_for_kbit_training
    AMP = torch.float16; BS = 8; ACC = 2
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4', bnb_4bit_use_double_quant=True,
                             bnb_4bit_compute_dtype=torch.float16, llm_int8_skip_modules=['score'])
    model = AutoModelForSequenceClassification.from_pretrained(MODEL, num_labels=3, quantization_config=bnb,
                                                               dtype=torch.float16, device_map={'': 0})
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
model.config.pad_token_id = tok.pad_token_id; model.config.use_cache = False
model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, task_type='SEQ_CLS',
        target_modules=['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj']))
for n, p in model.named_parameters():
    if 'score' in n: p.requires_grad = True
    if p.requires_grad: p.data = p.data.float()
ntr = sum(p.numel() for p in model.parameters() if p.requires_grad)
log(f'model loaded ({GM}); trainable params {ntr/1e6:.1f}M; batch {BS}x{ACC}')


class DS(Dataset):
    def __init__(self, texts, ys=None): self.e = enc(list(texts)); self.ys = None if ys is None else list(ys)
    def __len__(self): return len(self.e['input_ids'])
    def __getitem__(self, i):
        d = {k: v[i] for k, v in self.e.items()}
        if self.ys is not None: d['labels'] = self.ys[i]
        return d
collate = DataCollatorWithPadding(tok)


@torch.no_grad()
def predict(texts):
    model.eval(); texts = list(texts); order = np.argsort([len(t) for t in texts]); out = np.zeros((len(texts), 3)); res = []
    for b in DataLoader(DS([texts[i] for i in order]), batch_size=32, collate_fn=collate):
        b = {k: v.to(DEV) for k, v in b.items()}
        with torch.autocast('cuda', dtype=AMP):
            res.append(torch.softmax(model(**b).logits.float(), -1).cpu().numpy())
    out[order] = np.concatenate(res); model.train(); return out


random.seed(SEED_RUN); np.random.seed(SEED_RUN); torch.manual_seed(SEED_RUN)
ytr = trd.y.values; cnt = np.bincount(ytr, minlength=3)
lossf = torch.nn.CrossEntropyLoss(weight=torch.tensor((len(ytr) / (3 * cnt)) ** 0.5, dtype=torch.float, device=DEV))
dl = DataLoader(DS(trd.text, ytr), batch_size=BS, shuffle=True, collate_fn=collate)
params = [p for p in model.parameters() if p.requires_grad]
opt = torch.optim.AdamW(params, lr=LR, weight_decay=0.0)
steps = len(dl) * EPOCHS // ACC
sch = get_linear_schedule_with_warmup(opt, int(WARM * steps), steps)
scaler = torch.amp.GradScaler('cuda', enabled=(AMP == torch.float16))
info = {'mode': MODE_RUN, 'seed': SEED_RUN, 'model': MODEL, 'gpu_mode': GM, 'data_hash': DH, 'harvest': HARV,
        'train_rows': len(trd), 'train_start': datetime.now().isoformat()}
hv, ht, hf = [], [], []
model.train()
for ep in range(1, EPOCHS + 1):
    t0 = time.time(); tot = 0.0
    for i, b in enumerate(dl):
        b = {k: v.to(DEV) for k, v in b.items()}; y = b.pop('labels')
        with torch.autocast('cuda', dtype=AMP):
            logits = model(**b).logits
        loss = lossf(logits.float(), y) / ACC
        scaler.scale(loss).backward(); tot += loss.item() * ACC
        if (i + 1) % ACC == 0 or i + 1 == len(dl):
            scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(opt); scaler.update(); opt.zero_grad(); sch.step()
        if (i + 1) % 50 == 0:
            el = time.time() - t0
            log(f'Epoch {ep} step {i+1}/{len(dl)} loss={tot/(i+1):.4f} eta_epoch={el/(i+1)*(len(dl)-i-1)/60:.1f} min')
    ht.append(predict(test.text))
    if vad is not None:
        pv = predict(vad.text); hv.append(pv); hf.append(macro_f1(vad.y.values, pv.argmax(1)))
        log(f'Epoch {ep} val_F1 = {hf[-1]:.4f}')
    np.savez(os.path.join(OUT_DIR, f'qwen_{MODE_RUN}.npz'), test=np.stack(ht), val=np.stack(hv) if hv else np.zeros((0,)),
             va_idx=va_idx, f1=np.array(hf), data_hash=DH)
    log(f'Epoch {ep} done ({(time.time()-t0)/60:.1f} min) - saved qwen_{MODE_RUN}.npz')
info.update(train_end=datetime.now().isoformat(), val_f1_per_epoch=[float(x) for x in hf])
json.dump(info, open(os.path.join(OUT_DIR, f'run_log_qwen_{MODE_RUN}.json'), 'w'), indent=2)
log(f'ALL DONE train_qwen {MODE_RUN}')
