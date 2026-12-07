Test probabilities saved by the notebooks. Class order: negative, neutral, positive.

- `test_xlmr.npy` (1069×3) and `test_tfidf.npy` (1069×3): from `notebooks/01_xlmr_tfidf_5fold.ipynb`, averaged over the 5 fold models
- `llm_fold0.npz`: from `notebooks/02_qwen25_7b_lora.ipynb`. Holds `test` (per epoch), `val` (per epoch), `va_idx` and `f1`.

`src/make_final.py` blends these into `outputs/submission.csv`.
