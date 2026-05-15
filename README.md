# News Intelligence Studio

**Fake-news classification, topic discovery, summarization, and evidence-based fact verification — in one Python pipeline.**

An end-to-end NLP system that takes a news article as input and returns:
- A **FAKE / REAL** classification (LinearSVC, **98% accuracy** on a 22K balanced test split)
- The closest **topic / theme** (NMF, selected over LDA and KMeans on coherence + diversity)
- An **extractive summary** of the article's salient sentences
- **Per-claim verification** with `SUPPORTED` / `REFUTED` / `NOT ENOUGH EVIDENCE` verdicts and retrieved evidence

Three execution surfaces: a notebook (`notebooks/demo.ipynb`), a CLI runner (`demo.py`), and an interactive Streamlit dashboard (`streamlit_app.py`).

📄 **Project report:** [`Report _Team_116.pdf`](./Report%20_Team_116.pdf) — full methodology, benchmarks, and discussion.

---

## Results

### Classifier benchmark (held-out test split, 3,300 rows, balanced)

| Model | Accuracy | Precision | Recall | Macro F1 | Weighted F1 |
|---|---|---|---|---|---|
| **LinearSVC** (selected) | **0.98** | **0.98** | **0.98** | **0.98** | **0.98** |
| SGD (log loss) | 0.97 | 0.97 | 0.97 | 0.97 | 0.97 |
| Logistic Regression | 0.97 | 0.97 | 0.97 | 0.97 | 0.97 |
| Multinomial NB | 0.85 | 0.87 | 0.84 | 0.85 | 0.86 |

### Topic-model benchmark

| Model | Coherence Proxy | Topic Diversity | Confidence Norm | Quality |
|---|---|---|---|---|
| **NMF** (selected) | −3.28 | 0.91 | 0.00 | **0.77** |
| KMeans | −3.28 | 0.76 | 0.06 | 0.61 |
| LDA | −4.10 | 0.98 | 1.00 | 0.40 |

### Selection policy

- **Classifier:** highest macro F1 → weighted F1 → accuracy
- **Topic model:** composite quality score combining coherence proxy and topic diversity

---

## Architecture

```
┌─────────────────┐
│   Raw datasets  │   Kaggle Fake/Real + FakeNewsNet + News Category
└────────┬────────┘
         │ load, normalize, merge
         ▼
┌─────────────────────────────────────────────────────────┐
│                    Preprocessing                        │
│            TF-IDF (unigrams + bigrams)                  │
└────────┬───────────────────────────────────┬────────────┘
         │                                   │
         ▼                                   ▼
┌─────────────────────┐           ┌─────────────────────┐
│ Classifier branch   │           │ Topic model branch  │
│ LinearSVC / SGD /   │           │ NMF / LDA / KMeans  │
│ LogReg / NB         │           │ (quality scoring)   │
└──────────┬──────────┘           └──────────┬──────────┘
           │                                 │
           └──────────────┬──────────────────┘
                          ▼
         ┌────────────────────────────────────┐
         │       Inference pipeline           │
         │  FAKE/REAL  +  theme  +  summary   │
         └────────────────────────────────────┘
                          │
                          ▼
         ┌────────────────────────────────────┐
         │     Fact verification module       │
         │ claim extraction → TF-IDF retrieval│
         │ → verdict (supported/refuted/NEE)  │
         └────────────────────────────────────┘
```

---

## Project structure

```
News-Intelligence-Studio/
├── demo.py                     # Standalone CLI runner: trains, analyzes, verifies
├── streamlit_app.py            # Interactive UI (tabs for training, analysis, verification)
├── train_pipeline.py           # Shortcut entrypoint to src/train_pipeline.py
├── requirements.txt
│
├── src/                        # Classification + topic modeling pipeline
│   ├── data_loader.py          # Reads + merges raw datasets into a common schema
│   ├── train_pipeline.py       # Benchmarks classifiers and topic models
│   ├── pipeline.py             # Inference: FAKE/REAL + topic + summary
│   ├── classifier.py
│   ├── summarizer.py
│   └── text_utils.py
│
├── fact_verify/                # Evidence-based claim verification
│   ├── claim_extractor.py      # Splits articles into scored claim-like sentences
│   ├── loaders.py              # Builds + caches evidence corpus from raw data
│   ├── retriever.py            # TF-IDF + cosine similarity over corpus
│   ├── verifier.py             # Lexical overlap, negation checks, verdict + rationale
│   └── pipeline.py             # End-to-end orchestration
│
├── notebooks/
│   └── demo.ipynb              # Primary submission entrypoint
│
├── tests/                      # pytest unit tests
├── data/
│   └── raw/                    # NOT committed — see "Datasets" section below
├── models/                     # Trained artifacts (generated)
├── results/                    # Metrics, predictions, figures (generated)
│
├── Report _Team_116.pdf        # Full project report
└── Team 116_NLP.pdf            # Presentation deck
```

---

## Datasets

The three raw datasets used by this project are not committed to this repository — they're publicly available from the original sources and total ~200 MB.

Place the files at exactly these paths before training:

```
data/raw/kaggle_fake_real/Fake.csv
data/raw/kaggle_fake_real/True.csv
data/raw/fakenewsnet/BuzzFeed_fake_news_content.csv
data/raw/fakenewsnet/BuzzFeed_real_news_content.csv
data/raw/fakenewsnet/PolitiFact_fake_news_content.csv
data/raw/fakenewsnet/PolitiFact_real_news_content.csv
data/raw/news_category/News_Category_Dataset_v3.json
```

| Dataset | Rows | Source |
|---|---|---|
| Fake and Real News | 44,898 | [Kaggle: clementbisaillon/fake-and-real-news-dataset](https://www.kaggle.com/datasets/clementbisaillon/fake-and-real-news-dataset) |
| FakeNewsNet | 422 | [github.com/KaiDMML/FakeNewsNet](https://github.com/KaiDMML/FakeNewsNet) |
| News Category Dataset | 209,527 | [Kaggle: rmisra/news-category-dataset](https://www.kaggle.com/datasets/rmisra/news-category-dataset) |

---

## Setup

```bash
# Clone
git clone https://github.com/Killol392/News-Intelligence-Studio.git
cd News-Intelligence-Studio

# Virtual environment
python -m venv .venv
source .venv/bin/activate    # On Windows: .venv\Scripts\activate

# Dependencies
pip install -r requirements.txt
```

Tested on Python 3.11 and 3.12.

---

## Run

### Notebook (primary entrypoint)

```bash
jupyter notebook notebooks/demo.ipynb
```

Rebuilds the project from `data/raw/`, displays benchmark outputs and saved figures, and exposes a custom-article cell for analysis.

### CLI demo

```bash
python demo.py
```

Loads data, benchmarks models, saves artifacts to `models/`, writes outputs to `results/`.

### Streamlit dashboard

```bash
streamlit run streamlit_app.py
```

Interactive UI with tabs for training, article analysis, fact verification, and output inspection.

### Tests

```bash
pytest -q
```

---

## How fact verification works

Worth a closer look since it's the most distinctive piece:

1. **Claim extraction** (`fact_verify/claim_extractor.py`)
   - Splits the article into sentences, scores each on claim-likeness, keeps top-k.

2. **Evidence corpus** (`fact_verify/loaders.py`)
   - Built once from the raw datasets and cached at `data/processed/evidence_corpus_from_raw.csv`.
   - Each record: `doc_id`, `title`, `passage`, `source`.

3. **Retrieval** (`fact_verify/retriever.py`)
   - TF-IDF over unigrams + bigrams, cosine similarity between claim and corpus, returns top-k evidence passages.

4. **Verdict** (`fact_verify/verifier.py`)
   - Combines lexical overlap with retrieval score, checks negation mismatch, outputs one of `SUPPORTED` / `REFUTED` / `NOT ENOUGH EVIDENCE` with a confidence value and a rationale string.

5. **Orchestration** (`fact_verify/pipeline.py`)
   - Returns summary + per-claim verdicts + supporting evidence in one call.

This is FEVER-style in structure — claim → evidence → verdict — but intentionally not a large neural FEVER benchmark model. The goal is something explainable and reproducible inside a notebook.

---

## Strengths and limitations

**Strengths**
- Reproducible from raw data — no opaque pretrained-only step
- Clear, documented model-selection logic
- Multiple output forms: article label, theme, summary, per-claim verdict
- Submission package with tests, runnable notebook, CLI runner, and UI

**Limitations**
- Domain bias: political/general news classifies more reliably than entertainment or very short snippets. The strongest supervision came from news-heavy corpora.
- Topic labels are approximate, not editorial ground truth — KMeans/NMF clusters are simplified into broader "closest theme" categories.
- Verification is a lexical-retrieval baseline, not a SOTA neural fact-checker.

---

## Team

| Member | Main responsibilities |
|---|---|
| Chaman Kumar | Topic modeling research, LDA/NMF/KMeans comparison, theme label review |
| Satyam Priyam | Data preparation and preprocessing, classification experiments, benchmark outputs |
| Killol Rajgor | Project integration, notebook/demo workflow, app integration, submission packaging, report + presentation |

> _This repository lives on my GitHub account as a portfolio archive. The work is the team's; the report PDF documents each member's contribution in detail._

---

## References

1. Blei, Ng, Jordan. *Latent Dirichlet Allocation.* JMLR 3, 2003.
2. Lee, Seung. *Learning the parts of objects by non-negative matrix factorization.* Nature 401, 1999.
3. Mihalcea, Tarau. *TextRank: Bringing Order into Text.* EMNLP 2004.
4. Shu et al. *FakeNewsNet: A Data Repository for Studying Fake News on Social Media.* Big Data 8(3), 2020.
5. Thorne et al. *FEVER: A Large-scale Dataset for Fact Extraction and VERification.* NAACL-HLT 2018.
6. Misra. *News Category Dataset.* Kaggle, 2022.
7. Bisaillon. *Fake and Real News Dataset.* Kaggle, 2018.
