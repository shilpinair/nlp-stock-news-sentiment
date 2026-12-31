# Stock News Sentiment Analysis with NLP

Can the tone of daily stock news be classified automatically? This project takes 349 days of news about a NASDAQ-listed company (January–April 2019), labels each day's news as negative (-1), neutral (0), or positive (1), and compares three ways of turning text into features for a classifier. A final section uses a local large language model to summarise each week's news into its key positive and negative events.

Originally completed in 2025 as a course project for the Great Learning / UT Austin AIML programme.

## Approach

1. **Exploratory analysis** — price/volume distributions, news length (mean ~48 words, range 18–60), and how sentiment labels relate to price and volume. Labels are imbalanced: 170 neutral, 99 negative, 80 positive.
2. **Time-based split** — no shuffling, to respect the time series: train on news before 2019-04-01 (286 rows), validate on 2019-04-01 to 2019-04-15 (21 rows), test from 2019-04-16 (42 rows).
3. **Three text representations**, each feeding the same classifier so the comparison is about the embeddings:
   - **Word2Vec** (gensim, 300-dim, trained on the news corpus itself), averaged per article.
   - **GloVe** (Stanford `glove.6B.100d`, pre-trained), averaged per article.
   - **Sentence Transformer** (`sentence-transformers/all-MiniLM-L6-v2`, 384-dim sentence embeddings).
4. **Classification** — AdaBoost (scikit-learn) as the base model for each representation, then a grid search over `n_estimators` and `learning_rate` (5-fold CV, weighted F1) for a tuned version of each. Random Forest, Gradient Boosting, and Decision Tree variants are left commented in the notebook.
5. **Weekly summarisation** — news is grouped by week and passed to Mistral-7B-Instruct (GGUF Q6_K quantisation, run locally with llama.cpp), prompted to return JSON with the week's top positive and negative events.

## Results

Validation-set performance (21 rows, weighted precision/recall/F1), as recorded in the original notebook run:

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| Word2Vec + AdaBoost (base) | 0.333 | 0.267 | 0.333 | 0.296 |
| GloVe + AdaBoost (base) | 0.524 | 0.490 | 0.524 | 0.503 |
| Sentence Transformer + AdaBoost (base) | 0.571 | 0.503 | 0.571 | **0.535** |
| Word2Vec + AdaBoost (tuned) | 0.333 | 0.267 | 0.333 | 0.296 |
| GloVe + AdaBoost (tuned) | 0.524 | 0.490 | 0.524 | 0.503 |
| Sentence Transformer + AdaBoost (tuned) | **0.571** | **0.608** | **0.571** | 0.513 |

Takeaways:

- Pre-trained sentence embeddings clearly beat both averaged word-vector approaches; Word2Vec trained on only 349 short articles is too data-starved to compete.
- Tuning AdaBoost barely moved validation scores but pushed training accuracy for the Sentence Transformer model to 0.951 — a classic overfitting signature on a small dataset. The untuned Sentence Transformer model has the best validation F1 and is arguably the safer choice.
- With a 21-row validation set these numbers are indicative, not precise. More labelled data and a larger hold-out would be the first improvements to make.

> **Correction note:** in the original notebook, the final "test data" evaluation cells accidentally passed the training data, so the 0.951 accuracy originally quoted as test performance was actually the training score. The notebook in this repo fixes those cells to use the test split.

### Verified re-run (2026-12-31, Python 3.12, CPU)

The core pipeline (everything except the Mistral summarisation section) was
re-executed end to end with the pinned `requirements.txt` in about 5
minutes on a 4-core CPU, including the corrected test evaluation.
Validation F1 (21 rows) this run: Word2Vec base 0.418 / tuned 0.418, GloVe
base 0.327 / tuned **0.454**, Sentence Transformer base 0.369 / tuned 0.406
(accuracy 0.524 for both tuned GloVe and tuned Sentence Transformer).
These differ from the original run's table above — with only 21 validation
rows, a couple of flipped predictions move F1 by ~0.1, and library/model
versions have changed since the original Colab run.

**Genuine test performance** of the final (tuned Sentence Transformer)
model on the 42-row test split: **accuracy 0.452, precision 0.445, recall
0.452, F1 0.361** — well below its 0.888 training accuracy, confirming the
overfitting concern. This is a small-data result to learn from, not a
deployable sentiment classifier.

## Repository layout

```
nlp_stock_news_sentiment.ipynb   # the full analysis
data/stock_news.csv              # 349 rows: Date, News, Open, High, Low, Close, Volume, Label
requirements.txt
```

## How to run

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
jupyter notebook nlp_stock_news_sentiment.ipynb
```

Notes:

- **GloVe file (not included, ~347 MB):** download `glove.6B.zip` from the [Stanford GloVe page](https://nlp.stanford.edu/projects/glove/) (direct link: https://nlp.stanford.edu/data/glove.6B.zip), unzip `glove.6B.100d.txt`, and convert it to word2vec format where the notebook expects it:

  ```python
  from gensim.scripts.glove2word2vec import glove2word2vec
  glove2word2vec("glove.6B.100d.txt", "data/glove.6B.100d.txt.word2vec")
  ```

- **Sentence Transformer** downloads the `all-MiniLM-L6-v2` weights (~90 MB) from Hugging Face on first run. A GPU speeds this up but is not required.
- **Weekly summarisation section** downloads Mistral-7B-Instruct GGUF (~5.9 GB) from Hugging Face and needs `llama-cpp-python` (commented out in `requirements.txt` because it compiles native code; GPU builds need extra CMake flags). Run this section separately — the original was executed on a Colab T4 GPU with high RAM, and running everything in one session risks running out of memory.
- Requires Python 3.10–3.12; verified on 3.12 (CPU-only) with the pinned `requirements.txt`. For a smaller CPU-only torch install, see the comment at the top of `requirements.txt`. The core pipeline took about 5 minutes on a 4-core CPU in verification (plus the one-time GloVe/model downloads). scikit-learn is pinned below 1.6 because AdaBoost's SAMME.R algorithm was removed in 1.6.
- The Mistral summarisation section was **not** exercised in verification (it needs `llama-cpp-python`, a ~5.9 GB model download, and ideally a GPU/high-RAM runtime); treat it as optional/untested.

## Data notes

`data/stock_news.csv` was provided as part of the course project; its original source and redistribution terms were not documented in the notebook, so check before reusing it commercially. The GloVe vectors are distributed by Stanford under the terms on the GloVe page; the Mistral model weights are subject to their own licence on Hugging Face.

## License

MIT — see [LICENSE](LICENSE). The dataset in `data/` is not covered by this license; its redistribution terms should be confirmed with the source.
