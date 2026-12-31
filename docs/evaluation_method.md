# Evaluation method (Phase 2)

**Queries:** 20, in `eval_data/queries.json` (5 keyword, 5 natural-language, 5 ambiguous, 5 noisy). Each entry has the information need and why the query is challenging.

**Judgments:** `eval_data/qrels.csv`, generated from the lists in `eval_data/build_qrels.py`.
Grade 2 = mainly about the need, 1 = partly, not listed = not relevant.

How they were made:

1. All 494 titles were read.
2. For each query, papers whose abstract matched a hand-written pattern for the need, plus the top 20 of all four Phase 1 rankings, were checked against abstract excerpts.
3. A grade was assigned from the content. Ranker scores were never used as labels.

Limits: the judgments were drafted by an AI assistant acting as a single judge, from titles and abstracts rather than full papers. The team should spot-check them before the discussion. To change one, edit the lists in `build_qrels.py` and run:

```bash
python eval_data/build_qrels.py
python -m ltr.train
python make_phase2_report.py
```

**Protocol:** leave-one-query-out. Each query is ranked by a model trained on the other 19.

**Metrics:** P@10, Recall@10, Recall@50, MAP (both grades count as relevant), nDCG@10 (gain 2^grade - 1).

**Optional track:** `python -m bonus.evaluate` writes `eval_data/bonus_arabic.json`, `bonus_diversity.json` and `bonus_session.json`. It reuses the same judgments and held-out models. Arabic queries are in `eval_data/queries_ar.json`; simulated sessions are the `SESSIONS` table in `bonus/evaluate.py`.

**Picture search:** 14 queries (`eval_data/queries_figures.json`) were fixed before any result was seen. The top 5 of the three methods were pooled, shuffled and judged without showing the method (`eval_data/qrels_figures.csv`, 165 judgments by the AI assistant). A figure is relevant when both its type and its topic fit. `python -m bonus.evaluate_images` writes `bonus_figures.json`.
