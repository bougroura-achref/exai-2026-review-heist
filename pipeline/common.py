"""Shared code for the KONGO Review Heist pipeline (data prep, folds, TF-IDF, logging).
Every script imports this, so all of them see exactly the same rows, folds and labels."""
import os, re, sys, glob, hashlib, unicodedata
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.environ.get('KONGO_DATA', os.path.join(HERE, '..', 'data'))   # repo-level data/
OUT_DIR = os.environ.get("KONGO_OUT", os.path.join(HERE, "out"))
os.makedirs(OUT_DIR, exist_ok=True)

LABELS = ['negative', 'neutral', 'positive']
L2I = {l: i for i, l in enumerate(LABELS)}
SEED = 42


def setup_log(name):
    """Send stdout+stderr to out/<name>.log (line-buffered). Call before heavy imports."""
    path = os.path.join(OUT_DIR, f'{name}.log')
    f = open(path, 'a', buffering=1, encoding='utf-8')
    sys.stdout = f; sys.stderr = f
    return path


def log(msg):
    from datetime import datetime
    print(f'[{datetime.now():%H:%M:%S}] {msg}', flush=True)


INVIS = re.compile(r'[​-‏‪-‮⁠-⁤﻿­]')


def clean(s):
    s = unicodedata.normalize('NFKC', str(s))
    s = INVIS.sub('', s)
    return re.sub(r'\s+', ' ', s).strip()


def script(s):
    ar = len(re.findall(r'[؀-ۿ]', s)); la = len(re.findall(r'[A-Za-zÀ-ÿ]', s))
    if ar > la: return 'arabic'
    if ar > 0: return 'mixed'
    if re.search(r'\b\w*[2379]\w*[a-z]\w*\b|\b\w*[a-z]\w*[2379]\w*\b', s.lower()): return 'arabizi'
    return 'latin'


def find_files():
    files = glob.glob(os.path.join(DATA_DIR, '**', '*.csv'), recursive=True)
    harv = sorted([f for f in files if 'harvest' in os.path.basename(f).lower()], key=os.path.getmtime)
    test = [f for f in files if os.path.basename(f).lower() == 'test.csv']
    assert harv, f'no harvest*.csv in {DATA_DIR}'
    assert test, f'no test.csv in {DATA_DIR}'
    return harv[-1], test[0]          # newest harvest file wins


def tfidf_fit_predict(tr_text, tr_y, pred_list):
    from scipy.sparse import hstack
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    v1 = TfidfVectorizer(analyzer='char_wb', ngram_range=(2, 5), min_df=2, sublinear_tf=True)
    v2 = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, token_pattern=r'\S+')
    X = hstack([v1.fit_transform(tr_text), v2.fit_transform(tr_text)]).tocsr()
    clf = LogisticRegression(C=5, max_iter=3000, class_weight='balanced').fit(X, tr_y)
    return [clf.predict_proba(hstack([v1.transform(t), v2.transform(t)]).tocsr()) for t in pred_list]


def load_data():
    """Returns df (deduplicated train), test, folds, data_hash, harvest_path."""
    from sklearn.model_selection import StratifiedKFold
    harv_path, test_path = find_files()
    raw = pd.read_csv(harv_path)
    assert {'review_text', 'sentiment'} <= set(raw.columns), f'unexpected columns {list(raw.columns)}'
    raw = raw[raw.sentiment.isin(LABELS)].copy()
    raw['text'] = raw.review_text.map(clean)
    raw = raw[raw.text.str.len() > 0]
    raw['key'] = raw.text.str.lower()
    rows = []
    for _, g in raw.groupby('key', sort=False):               # exact duplicates: majority label, ties dropped
        vc = g.sentiment.value_counts()
        if len(vc) > 1 and vc.iloc[0] == vc.iloc[1]: continue
        rows.append({'text': g.text.iloc[0], 'label': vc.index[0]})
    df = pd.DataFrame(rows)
    df['y'] = df.label.map(L2I); df['script'] = df.text.map(script)
    # strong positive<->negative contradictions (out-of-fold TF-IDF) -> dropped from TRAIN folds only
    oof = np.zeros((len(df), 3))
    for tr, va in StratifiedKFold(5, shuffle=True, random_state=0).split(df, df.y):
        oof[va] = tfidf_fit_predict(df.text.iloc[tr], df.y.iloc[tr], [df.text.iloc[va]])[0]
    p_true = oof[np.arange(len(df)), df.y]; pred = oof.argmax(1)
    df['contra'] = (df.y != 1) & (pred != 1) & (pred != df.y) & (p_true < 0.1) & (oof.max(1) > 0.8)
    folds = list(StratifiedKFold(5, shuffle=True, random_state=SEED).split(df, df.label + '_' + df.script))
    test = pd.read_csv(test_path)
    test['text'] = test.review.map(clean); test['script'] = test.text.map(script)
    h = hashlib.sha256(('\n'.join(df.text + '\t' + df.label)).encode('utf-8')).hexdigest()[:16]
    return df, test, folds, h, harv_path


def macro_f1(y, p):
    cm = np.bincount(np.asarray(y) * 3 + np.asarray(p), minlength=9).reshape(3, 3); tp = np.diag(cm)
    return float(np.mean(2 * tp / np.maximum(cm.sum(0) + cm.sum(1), 1)))


def gpu_mode():
    """'bf16' on big modern GPUs (A100/H100/L40/A6000...), else 'fp16-4bit' (T4/V100/small cards)."""
    import torch
    assert torch.cuda.is_available(), 'No GPU visible - check CUDA_VISIBLE_DEVICES'
    mem = torch.cuda.get_device_properties(0).total_memory / 2**30
    return ('bf16' if torch.cuda.is_bf16_supported() and mem >= 30 else 'fp16-4bit'), mem
