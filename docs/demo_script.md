# Demo video script (5-7 minutes)

Start with `docker compose up` and open http://localhost:8501. The green and orange badges show the ground truth for the 20 evaluation queries.

| Time | Do | Say |
|---|---|---|
| 0:00-0:40 | Show the terminal with `docker compose up`, then the home page | 494 arXiv cs.CL papers, five sub-topics. Phase 1 fused BM25 and dense retrieval with a fixed formula. Phase 2 learns the combination from 20 judged queries. |
| 0:40-1:40 | Search `twitter sentiment analysis`. Switch between **Phase 1 fusion ranking** and **Learned ranking** | The toggle changes only the ranking; retrieval and query handling are the same. The arrow badge shows where the paper was in the other ranking. |
| 1:40-3:10 | **Strong result.** Search `litrature survay and reveiw papers`. Fusion first: 6 of 10 relevant. Then learned: 9 of 10. Open "Why the learned ranker scored it this way" on *Neural Machine Translation: A Review and Survey* (#57 to #3) | Typos are corrected first. Fusion finds papers that mention "review" somewhere in the body. The learned model also sees that the word is in the title (`bm25_title`). |
| 3:10-4:50 | **Failure.** Search `How can a system write a summary in its own words instead of copying sentences?` Fusion: 9 of 10. Learned: 7 of 10. Open the explanation on *Multi-Document Summarization via Discriminative Summary Reranking* (#120 to #9) | The model learned that title matches are good. Here the title matches "summary", but the paper extracts sentences, which is the opposite of the question. No feature understands "instead of". |
| 4:50-5:40 | Show Table 4 and Figure 1 of `phase2_report.pdf` | nDCG@10 rises from 0.786 to 0.869 on queries the model never saw. P@10 also rises, but not significantly with 20 queries. |
| 5:40-6:30 | **Bonus.** Search `تحليل المشاعر في تويتر`. Then search `text summarization`, then `speech`, and turn on **Personalize from my session** | Arabic queries are translated, then ranked as usual. With the session on, speech summarization papers move up, because the previous search was about summarization. |
| 6:30-6:50 | Close | The demo ranks evaluation queries with the model trained without that query, so the failure is genuine and not hidden by memorisation. |

## Likely discussion questions

- **Why gradient-boosted trees?** Best held-out nDCG@10 (0.869). LambdaMART is tied (0.863). Logistic regression is weaker (0.817) because it cannot learn interactions between features.
- **Why leave-one-query-out and not a random split?** Pairs from one query resemble each other. A random split leaks the test query into training.
- **Why is the sub-topic not a feature?** It comes from the arXiv query used to collect the paper, not from the text.
- **Is it overfitting?** Partly: 0.932 on training queries against 0.869 held out.
- **Which features matter most?** The BM25 rank and dense similarity. Removing the sparse group costs 0.071 nDCG@10, the dense group 0.054, every other group 0.02 or less.
- **What is in the explanation?** TreeSHAP values: how far each feature moved this score from the average pair.
- **Why translate Arabic instead of using multilingual embeddings?** We tested both: 0.813 against 0.518 nDCG@10. Translation keeps BM25 and all 21 features working.
- **Where does Arabic search fail?** Single words. `الكلام` (speech) becomes "Talking." and P@10 falls from 1.0 to 0.3.
- **Does diversity help?** Only a little, and not significantly. The learned top 10 already covers most sub-topics.
- **How does picture search work?** CLIP turns pictures and words into comparable vectors, and the captions are compared with the dense model; the two rankings are fused. Precision@5 is 0.46. It fails when the corpus has no such picture (`map of the world`), because something is always shown.
- **How was personalization tested without users?** With 28 simulated users. It gains 0.160 when the session matches the need and loses 0.061 when it does not, which is why it is a switch.
