"""Data preparation shared by src/ scripts: cleaning, deduplication, contradiction flags, 5 folds.
Identical to the code inside the notebooks. Run scripts from the repository root; data goes in data/."""
import re, unicodedata, numpy as np, pandas as pd
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score
LABELS = ['negative', 'neutral', 'positive']; L2I = {l: i for i, l in enumerate(LABELS)}
SEED = 42
INVIS = re.compile(r'[\u200b-\u200f\u202a-\u202e\u2060-\u2064\ufeff\u00ad]')
def clean(s):
    s = unicodedata.normalize('NFKC', str(s)); s = INVIS.sub('', s)
    return re.sub(r'\s+', ' ', s).strip()
def script(s):
    ar = len(re.findall(r'[\u0600-\u06FF]', s)); la = len(re.findall(r'[A-Za-zÀ-ÿ]', s))
    if ar > la: return 'arabic'
    if ar > 0: return 'mixed'
    if re.search(r'\b\w*[2379]\w*[a-z]\w*\b|\b\w*[a-z]\w*[2379]\w*\b', s.lower()): return 'arabizi'
    return 'latin'
def tfidf_fit_predict(tr_text, tr_y, pred_list):
    v1 = TfidfVectorizer(analyzer='char_wb', ngram_range=(2, 5), min_df=2, sublinear_tf=True)
    v2 = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, token_pattern=r'\S+')
    X = hstack([v1.fit_transform(tr_text), v2.fit_transform(tr_text)]).tocsr()
    clf = LogisticRegression(C=5, max_iter=3000, class_weight='balanced').fit(X, tr_y)
    return [clf.predict_proba(hstack([v1.transform(t), v2.transform(t)]).tocsr()) for t in pred_list]
def apply_bias(p, b): return (np.log(p + 1e-9) + np.asarray(b)).argmax(1)
def mf1(y, p): return f1_score(y, p, average='macro')

def load():
    import glob, os
    H = [f for f in glob.glob('data/*.csv') if 'harvest' in os.path.basename(f).lower()]
    assert H and os.path.exists('data/test.csv'), 'put harvest*.csv and test.csv in data/'
    raw = pd.read_csv(H[0]); test = pd.read_csv('data/test.csv')
    raw = raw[raw.sentiment.isin(LABELS)].copy()
    raw['text'] = raw.review_text.map(clean); raw = raw[raw.text.str.len() > 0]
    raw['key'] = raw.text.str.lower()
    rows = []
    for k, g in raw.groupby('key', sort=False):
        vc = g.sentiment.value_counts()
        if len(vc) > 1 and vc.iloc[0] == vc.iloc[1]: continue
        rows.append({'text': g.text.iloc[0], 'label': vc.index[0]})
    df = pd.DataFrame(rows); df['y'] = df.label.map(L2I); df['script'] = df.text.map(script)
    test['text'] = test.review.map(clean); test['script'] = test.text.map(script)
    oof = np.zeros((len(df), 3))
    for tr, va in StratifiedKFold(5, shuffle=True, random_state=0).split(df, df.y):
        oof[va] = tfidf_fit_predict(df.text.iloc[tr], df.y.iloc[tr], [df.text.iloc[va]])[0]
    p_true = oof[np.arange(len(df)), df.y]; pred = oof.argmax(1)
    df['contra'] = (df.y != 1) & (pred != 1) & (pred != df.y) & (p_true < 0.1) & (oof.max(1) > 0.8)
    folds = list(StratifiedKFold(5, shuffle=True, random_state=SEED).split(df, df.label + '_' + df.script))
    return df, test, folds
