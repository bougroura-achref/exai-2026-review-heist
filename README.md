# Review Heist: multilingual sentiment classification (Team KONGO, EXAI 2026)

This is our solution to **Review Heist**, a challenge of ETC EXAI 2026 (ENSIA Tech Community). It was a two-part pipeline challenge:

1. **Collect the training data yourself.** There was no train file: our scraper rebuilt the training set from a protected archive that used chained tokens, scrambled text and rate limits. This part counted for **70%** of the score. See [docs/DATA_COLLECTION.md](docs/DATA_COLLECTION.md).
2. **Classify the sentiment** of 1,069 test reviews as `negative`, `neutral` or `positive`, scored by macro F1. This part counted for **30%**.

The reviews mix **French, English, Arabic and Algerian Darija**. Darija appears both in Arabic script and in Latin letters with digits ("Arabizi", e.g. *"makla bnina"*, *"3adi"*), and languages often switch inside a single review.

| Result | |
|---|---|
| Training set = scraped reviews | 4,224 / 4,449 (94.9%) used for the final model; ~99% collected by the deadline |
| Best public macro F1 | **0.87405** |
| Final model | **Qwen2.5-7B (LoRA) + xlm-roberta-large + TF-IDF**, a probability blend |

---

## Method

```
                 ┌────────────────────────────────────────┐
 scraped reviews │ light cleaning · dedup · 5 strat. folds │
                 └───────────────┬────────────────────────┘
          ┌──────────────────────┼──────────────────────────┐
          ▼                      ▼                          ▼
 Qwen2.5-7B-Instruct     xlm-roberta-large           TF-IDF char+word
 4-bit + LoRA classifier  5-fold, 4 epochs            + LogReg, 5-fold
   val F1 0.808            OOF F1 0.793                OOF F1 0.724
          └──────── 0.4 ─────────┼──────── 0.4 ────────── 0.2 ┘
                                 ▼
                   argmax of blended probabilities
                 held-out F1 0.816  ·  public LB 0.87405
```

- **Light cleaning only:** Unicode NFKC normalisation, removal of invisible characters and whitespace normalisation. Emojis, Arabic and Arabizi are kept as written. Exact duplicates get the majority label. 16 strong positive↔negative label contradictions are removed from the *training* folds only.
- **Validation:** 5-fold stratified by *label × script* (Latin / Arabic / Arabizi / mixed). Blend choices were judged by tuning on one half of the out-of-fold rows and scoring on the other half.
- **Why three models:** Qwen understands meaning and code-switching best; xlm-r is a strong, different encoder; character n-grams handle Arabizi spelling. The models disagree on about 8% of reviews, so averaging fixes errors that each makes alone.

### What worked and what didn't

| Experiment | Held-out F1 | Public LB |
|---|---|---|
| xlm-r large + TF-IDF + tuned class bias | 0.792 | 0.843–0.849 |
| Qwen2.5-7B LoRA alone | 0.808 | — |
| **Qwen + xlm-r + TF-IDF (fixed 0.4/0.4/0.2)** | **0.816** | **0.874** |
| Class-bias / threshold tuning, per-script biases | +0.0004 (noise) | — |
| Stacking meta-model | −0.01 | — |
| Epoch averaging, geometric mean, temperature, 5 TF-IDF variants | ±0.003 | — |

**Main lesson:** after the base model was fixed, no post-processing beat **a stronger model**. The jump came from adding an LLM classifier.

---

## Repository layout

```
notebooks/
  01_xlmr_tfidf_5fold.ipynb   xlm-roberta-large 5-fold + TF-IDF 5-fold (Kaggle, T4 GPU)
  02_qwen25_7b_lora.ipynb     Qwen2.5-7B-Instruct 4-bit LoRA classifier (Kaggle, T4 GPU)
src/
  common.py                   data preparation (cleaning, dedup, folds), shared by the scripts
  make_final.py               blends the saved model outputs and writes the submission (CPU)
pipeline/                     the same method as standalone scripts for any GPU server
  run_all.sh                  one command: check -> train both models in parallel -> blend
  check_env.py, train_xlmr_tfidf.py, train_qwen.py, blend.py, common.py
docs/REPORT.md                full technical report
docs/DATA_COLLECTION.md       how the training set was scraped (API flow, decoder, rate limits)
data/harvest.csv              scraped training set (4,224 reviews, 94.9% of the archive)
data/test.csv                 1,069 test reviews
model_outputs/                test probabilities from the notebooks (Qwen, xlm-r, TF-IDF)
submissions/                  the selected submission (public LB 0.87405)
```

## How to run

**Quick check (CPU, 1 min): rebuild the submitted file from the saved model outputs.**
```bash
pip install -r requirements.txt
python src/make_final.py          # -> outputs/submission.csv, identical to submissions/submission_v3_LB_0.87405.csv
```

**Option A: retrain on Kaggle (what we did).**
1. Upload `data/` as a Kaggle dataset, select **GPU T4**, turn internet ON.
2. Run `notebooks/01_…`, then `notebooks/02_…`.
3. Copy `test_xlmr.npy`, `test_tfidf.npy` and `llm_fold0.npz` into `model_outputs/`, then run `python src/make_final.py`.

**Option B: any GPU server, one command.** The pipeline reads the data from the repo-level `data/` folder.
```bash
cd pipeline
PY=python GPU_A=0 GPU_B=1 nohup bash run_all.sh > out/run_all.txt 2>&1 &
grep -A8 SUMMARY out/blend.log
```
- With two GPUs, xlm-r and Qwen train in parallel.
- On GPUs of 30 GB or more, Qwen runs in bf16; on smaller ones it falls back to 4-bit QLoRA automatically.
- About 40 min on A100-class GPUs, and about 2.5 h on a T4.

## Requirements

Python 3.11+, PyTorch with CUDA, transformers 5.x, peft, bitsandbytes (only for GPUs under 30 GB), scikit-learn, pandas, numpy and scipy. See `requirements.txt`.

## Rules and data

- All models are open-weights and were fine-tuned and run locally. No external LLM API was used.
- `data/` contains the reviews we scraped from the challenge archive and the challenge test set. They are shared for reproducibility; the original content belongs to the challenge organisers and the review authors.

## Team

**Team KONGO**: EXAI 2026, ENSIA Tech Community.
