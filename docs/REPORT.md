# Review Heist: technical report (Team KONGO)

**Challenge:** ETC EXAI 2026, *Review Heist*. Three-class sentiment classification (negative / neutral / positive) of multilingual restaurant reviews in French, English, Arabic and Darija (Arabic script and Latin-script "Arabizi"), scored by macro F1.

**Final selected submission:** Qwen + xlm-roberta-large + TF-IDF blend. **Public leaderboard: 0.87405.**

---

## Part A: Training data collection

The training data was collected by scraping the challenge archive  through the same API flow its web interface uses. That flow has three parts: login, archive bootstrap, and per-card reveal with chained flow tokens. Revealed texts arrive scrambled and are decoded client-side, so we ported the page's decoder to Python. The rate limits we hit were handled with fixed request gaps, re-syncing and back-off. The "premium export" endpoint was a honeypot and was never called.

The full method is in `docs/DATA_COLLECTION.md`. The scraped data is the training set: the dataset used for the selected submission is `harvest.csv`: 4,224 reviews with unique review IDs (about 95% of the archive), with columns `review_id, place, sentiment, review_text`.

---

## Part B: Producing the sentiment predictions

### B1. Data analysis (what shaped the method)

| Observation | Consequence |
|---|---|
| Scripts: 78% Latin (mostly French, some English), 12–13% Arabic script, 7% Arabizi, 1–2% mixed. Train and test have the **same** mix. | One multilingual model for all reviews. There's no per-language routing, because code-switching inside a review is common. |
| Labels: 61% positive, 28% negative, **11% neutral**. Labels look derived from star ratings, so "neutral" is mostly mixed "good but…" reviews. | Neutral is the hardest class and dominates macro F1. We used mild class weights, and the label noise sets a ceiling. |
| Arabizi is 53% negative, against 24% for Latin. | Script is informative. We stratified the folds by label × script. |
| Exact duplicate texts, some with conflicting labels ("Good", "Pas mal"). | Duplicates were merged with the majority label; 3 tied texts were dropped. |
| About 2% of rows contradict their label strongly (e.g. "Très bon coin" labelled negative). | 16 strong positive↔negative contradictions, flagged by out-of-fold TF-IDF, were removed **from training folds only**. Validation rows are never altered. Neutral rows were kept even when they read as positive, because the test set contains the same kind of rows. |

Cleaning is deliberately light: NFKC normalisation, removal of invisible characters and whitespace normalisation. Emojis, Arabic and Arabizi spelling are kept as written. The result is **4,170 training rows**.

### B2. Validation protocol

We used **5-fold StratifiedKFold** (shuffle, `random_state=42`), stratified on label × script, with the same folds in every run. Any blending weight was judged with repeated 50/50 splits of out-of-fold rows: tune on one half, score on the other. This gives an honest estimate and prevents us from fooling ourselves with tuned thresholds.

### B3. Models (all open-weights, trained and run locally in a Kaggle notebook)

| Component | Details | Out-of-fold macro F1 |
|---|---|---|
| **TF-IDF + logistic regression** | char_wb 2–5-grams plus word 1–2-grams (whitespace tokens, so emojis are kept), C = 5, balanced class weights. 5-fold; the test prediction is the average of the 5 fold models. | 0.7235 (best on Arabizi) |
| **xlm-roberta-large** | max length 256, lr 1e-5, batch 16, 4 epochs, 10% warm-up, fp16, mild class weights (inverse frequency)^0.5, collapse guard with automatic reseed. 5-fold (seeds 42–46); the test prediction is the average of the 5 fold models at epoch 4. | 0.7934 |
| **Qwen2.5-7B-Instruct + LoRA** (sequence-classification head) | 4-bit NF4 quantisation, LoRA r = 16, α = 32, dropout 0.05 on all attention and MLP projections, lr 1e-4, effective batch 16, 2 epochs, max length 256. Prompt: `Restaurant review (French/English/Arabic/Darija): {text}\nSentiment:`. Trained on folds 1–4 and validated on fold 0. | 0.8079 on fold 0 (xlm-r gets 0.789 on the same rows) |

### B4. Ensemble (final submission)

```
final = argmax( 0.4 · P_Qwen + 0.4 · P_xlmr + 0.2 · P_tfidf )       (no class bias)
```

| Method | Held-out macro F1 on the 834 fold-0 rows | Public leaderboard |
|---|---|---|
| xlm-r single split + TF-IDF + tuned bias (v1) | — | 0.84884 |
| xlm-r 5-fold + TF-IDF + tuned bias (v2) | 0.792 | 0.84264 |
| Qwen alone | 0.808 | — |
| **Qwen + xlm-r + TF-IDF, fixed 0.4/0.4/0.2 (v3, selected)** | **0.816** | **0.87405** |

Weights were fixed rather than optimised, because tuned weights and class biases scored *lower* on the held-out halves (0.800–0.804). The xlm-r and Qwen models disagree on 8% of reviews, which is why averaging them helps.

### B5. What did not help

These were all tested with the same held-out protocol:
- class-bias or threshold tuning, overall or per script: +0.0004, which is noise;
- stacking a meta-model: worse;
- averaging epochs, geometric-mean blending, temperature scaling: within ±0.003;
- TF-IDF variants: no gain.

---

## Rules compliance

- **No external LLM APIs.** Every model is open-weights and was fine-tuned and run inside the Kaggle notebook or on our own hardware. The internet was used only to download public weights from Hugging Face.
- **No manual edits** to predictions and no hard-coded test rows. Test labels were never used.
- **Data:** the scraped training set and the test set are in `data/` for reproducibility.

## Reproducibility

See the repository `README.md`. The training runs were on Kaggle T4 x2 (torch 2.11, transformers 5.20): xlm-r 5-fold took 46 min, and Qwen LoRA took 65 min (2 epochs, 32 min each).

The final blend can be rebuilt **without a GPU**, from the saved model outputs. This rebuild was verified to be identical to the submitted file, row for row.
