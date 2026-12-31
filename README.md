# InformationRetrieval - arXiv cs.CL Search Engine with Learning to Rank (Phase 2)

A literature-search engine over **494 arXiv cs.CL papers** (machine translation, summarization, sentiment analysis,
named entity recognition, question answering). Phase 1 fuses **BM25** and a **dense retriever** with a fixed formula.
Phase 2 adds a **learned ranker** and a toggle to compare the two.

## Run it (one command)

Needs only [Docker](https://docs.docker.com/get-docker/).

```bash
git clone https://github.com/bananassadd/InformationRetrieval.git && cd InformationRetrieval && docker compose up --build
```

Open **http://localhost:8501**. The first build downloads PyTorch and the embedding model and embeds the corpus, so it
takes several minutes. Later starts need no internet.

**Demo video:** _add link here_

## Phase 2 result

Mean over 20 judged queries. The learned ranker is always tested on a query it was not trained on.

| | P@10 | Recall@10 | Recall@50 | MAP | nDCG@10 |
|---|---|---|---|---|---|
| Phase 1 fusion (RRF) | 0.840 | 0.271 | 0.719 | 0.667 | 0.786 |
| **Learned (gradient-boosted trees)** | **0.900** | **0.291** | **0.739** | **0.702** | **0.869** |

The nDCG@10, MAP and Recall@10 gains are significant at 5%; the P@10 and Recall@50 gains are not. Learning to rank hurts
on some queries, mostly by trusting title matches too much. See [phase2_report.pdf](phase2_report.pdf).

## Retrain and re-evaluate

```bash
docker compose run --rm app python -m ltr.train        # prints all results
```

Retraining on another platform can change the third decimal.

Or without Docker: `pip install -r requirements.txt`, then `python -m ltr.train`, `python make_phase2_report.py`,
and `python -m streamlit run app.py`.

| Phase 2 file | Purpose |
|---|---|
| `engine.py` | Phase 1 engine as a class, shared by the GUI, training and evaluation |
| `ltr/features.py` | the 21 ranking features |
| `ltr/models.py` | logistic regression, gradient-boosted regression, LambdaMART |
| `ltr/train.py` | leave-one-query-out training, evaluation, ablation, significance tests |
| `ltr/ranker.py` | learned ranking and explanations for the GUI |
| `ltr/model.json`, `ltr/folds.json` | trained model, and the 20 held-out models used for evaluation queries |
| `eval_data/` | queries, relevance judgments, feature table, all results |
| `make_phase2_report.py`, `phase2_report.pdf` | evaluation report |
| `test_ltr.py` | tests for metrics, features, models and Phase 1 compatibility |
| `docs/evaluation_method.md`, `docs/demo_script.md` | how relevance was judged; video script |
| `Dockerfile`, `docker-compose.yml`, `requirements-docker.txt` | one-command packaging |
| `ai-logs/phase2/` | AI usage disclosure |

---

# Phase 1

## What the engine does

| Feature | How |
|---|---|
| BM25 | `rank_bm25` over a regex tokenizer (punctuation stripped, lower-cased) |
| Dense retrieval | MiniLM embeddings of title + start of the abstract, cosine similarity |
| Fusion | **Reciprocal Rank Fusion** (k = 60) or **weighted score fusion** (0.5 / 0.5 on min-max normalised scores) |
| Model selector | Hybrid (RRF), Hybrid (Weighted), BM25, Dense |
| Case insensitivity | everything is lower-cased |
| Abbreviation expansion | e.g. `NER`, `NLP`, `NMT`, `QA`, `LLM`, `RAG` are expanded and the abbreviation is kept too |
| Spelling correction | only words the corpus has (almost) never seen are corrected, so `LSTM`, `BLEU`, `GPT` are left alone |
| Phrase matching | `"quoted text"` must appear exactly (filter); an unquoted multi-word query gets a ranking bonus for exact-phrase hits |
| GUI | search box, model selector, top-10 results with title, arXiv link, ~200-character snippet with highlighted terms, and scores |

## Repository contents

| File | Purpose |
|---|---|
| `app.py` | Streamlit GUI and search pipeline |
| `style.css` | Custom UI styling and CSS animations for the web interface |
| `search_utils.py` | query handling, fusion, snippets, highlighting (unit-tested) |
| `test_search_utils.py` | tests for the query handling (`python test_search_utils.py`) |
| `download_corpus.py` | collects papers from the arXiv API and extracts PDF text |
| `clean_corpus.py` | cleans the raw download (see `docs/corpus_method.md`) |
| `cleaned_arxiv_corpus.csv` | the final cleaned corpus (494 papers) |
| `make_report.py`, `corpus_report.pdf` | corpus statistics report |
| `docs/corpus_method.md` | exact queries, tier rule, cleaning steps |
| `requirements.txt` | Python library dependencies |
| `ai-logs/phase1/` | AI usage disclosure |
