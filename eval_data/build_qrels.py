"""Writes queries.json and qrels.csv.   Usage: python eval_data/build_qrels.py

The relevance decisions live here as plain lists so that they can be read, challenged and edited.
Numbers are row positions in cleaned_arxiv_corpus.csv; the output uses arXiv IDs.
Grade 2 = the paper is mainly about the information need, 1 = it covers it partly, 0 = everything not listed.
How the lists were made and what their limits are: docs/evaluation_method.md
"""
import csv
import json
import os

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))

# id: (type, query, information need, why it is challenging, grade-2 rows, grade-1 rows)
Q = {
"q01": ("keyword", "low-resource named entity recognition",
  "NER for languages or domains with little annotated data.",
  "100 papers match 'named entity recognition', so the ranking depends entirely on 'low-resource'. Many relevant papers never say it: they just name the language (Nepali, Tshivenda, Kazakh).",
  [295,298,300,303,305,310,317,319,320,329,333,341,347,355,357,363,368,371,372,375,389,393],
  [314,321,322,323,332,342,352,354,377,378,381,382,385,386,390]),
"q02": ("keyword", "twitter sentiment analysis",
  "Sentiment classification of tweets.",
  "All 98 sentiment papers match two of the three words. Survey papers mention Twitter often in passing, and some tweet papers write 'tweets' or 'microblog' instead of 'Twitter'.",
  [197,199,200,203,204,206,207,208,209,217,218,220,235,237,246,260,272,284,288],
  [198,212,213,224,227,245,261,266,274,287,293,349]),
"q03": ("keyword", "machine translation evaluation",
  "Papers about how to judge MT quality: metrics, human evaluation, quality estimation, test suites.",
  "Every MT paper has an evaluation section, so all query words occur in nearly all 99 MT papers. The need is evaluation as the topic, not as a section.",
  [5,6,8,12,27,32,33,41,42,52,56,60,66,67,68,73,74,76,82,98],
  [15,35,36,69,77,94]),
"q04": ("keyword", "dialogue meeting summarization",
  "Summarising conversations: dialogues, meetings, calls, threads.",
  "Vocabulary mismatch: relevant papers say dialog, dialogue, conversation, meeting or thread, and rarely use two of these together.",
  [99,103,120,126,130,146,147,150,155,156,171,173,180,181,194],
  [118,158,187,189,191,196]),
"q05": ("keyword", "extractive multi-document summarization",
  "Sentence-selection summarisation and summarising several documents at once.",
  "'multi-document' is tokenised as one hyphenated word, so 'multidocument' or 'multiple documents' do not match; 'extractive' is also mentioned as contrast in abstractive papers.",
  [100,101,102,104,106,108,110,115,124,128,131,132,159,160,177,182],
  [107,111,114,117,118,141,143,154,164,166,167,169,170,171,172,183,185,186,189]),
"q06": ("natural-language", "How can we translate languages that have very little parallel training data?",
  "MT with scarce parallel data: transfer, back-translation, pivoting, zero-resource MT.",
  "The papers call this 'low-resource', a term the question never uses. Function words (how, can, we, that, have) add BM25 noise on full texts.",
  [1,16,31,37,43,45,47,53,57,65,72,75,83,87,89],
  [2,7,9,11,17,20,24,26,30,90]),
"q07": ("natural-language", "How well do large language models like ChatGPT handle language processing tasks?",
  "Papers that apply or evaluate LLMs (GPT-3.5/4, ChatGPT, open LLMs) on any NLP task.",
  "The need cuts across all five sub-topics, and 'language', 'models', 'processing' and 'tasks' occur in almost every cs.CL paper.",
  [14,51,69,77,83,112,116,125,142,146,154,160,168,213,228,245,249,254,262,266,273,275,299,311,342,402,404,409,418,420,423,426,468],
  [41,44,48,58,99,100,141,148,192,223,246,323,403,421,424,431,450,479,488]),
"q08": ("natural-language", "Which datasets were created for languages other than English?",
  "Papers that introduce a dataset or corpus in a non-English language.",
  "Relevant papers name a language (Korean, Hebrew, Kazakh) instead of saying 'other than English', and the word 'English' pulls in the wrong papers. Neither retriever handles the negation.",
  [65,75,91,114,116,180,183,213,218,267,282,286,293,305,317,320,333,355,357,363,368,371,377,385,386,427,433,437,446,455,473,479,482,488],
  [31,113,144,161,193,197,207,262,287,291,307,310,336,349,350,369,398,402,414,461,466]),
"q09": ("natural-language", "How can a model learn a task from only a few labelled examples or none at all?",
  "Few-shot, zero-shot and other learning without (many) labels, in any task.",
  "A paraphrase of 'few-shot / zero-shot' that contains neither term, so BM25 sees only generic words (model, learn, task, examples).",
  [53,125,146,157,213,274,294,322,332,342,372,378,381,393,423,450,469],
  [72,77,116,118,129,150,151,154,170,181,192,193,254,276,319,323,341,363,382,409,421]),
"q10": ("natural-language", "How can a system write a summary in its own words instead of copying sentences?",
  "Abstractive summarisation.",
  "Describes 'abstractive' without using the word, and 'copying sentences' describes the opposite (extractive) approach.",
  [101,107,111,117,126,136,138,139,140,141,143,144,145,165,178,179,181,188,190,193,194,195,196],
  [105,112,113,120,123,125,127,150,152,154,157,161,164,166,170,174,183,187,189,191]),
"q11": ("ambiguous", "MSA",
  "Both field meanings count: multimodal sentiment analysis, and Modern Standard Arabic / Arabic NLP.",
  "Overloaded acronym with two unrelated meanings in cs.CL. It is not in our abbreviation list, and three bare letters give the dense model little to go on.",
  [215,219,231,233,236,249,250,257,263,285,218,248,256,264,288],
  [11,132,207,272,398,402,414,416,433]),
"q12": ("ambiguous", "KB",
  "Use of a structured knowledge base or knowledge graph (DBpedia, Freebase, ontologies).",
  "KB also means kilobyte and appears in model names (KB-BERT). It is expanded to 'knowledge base', but many relevant papers say knowledge graph, linked data or ontology.",
  [324,335,373,406,409,421,423,426,441,449,452,463,470,475,484,486],
  [301,303,313,392,418,428,431,435,472,481]),
"q13": ("ambiguous", "CRF",
  "Conditional random fields as part of the proposed or evaluated system.",
  "Also 'case report form' in clinical text. One token, not expanded, and present in nearly every NER related-work section, so occurrence does not imply relevance.",
  [295,296,298,302,312,318,320,324,328,329,334,346,351,355,356,358,361,373,374,388,390,408],
  [303,307,310,314,315,317,319,321,325,343,345,359,360,365,366,372,375,378,382,386,387,391]),
"q14": ("ambiguous", "speech",
  "Spoken language and audio: speech translation, meetings, audio QA, transcripts.",
  "Three senses compete: spoken audio (wanted), 'part-of-speech' tagging and 'hate speech'. 'Spoken languages' in sign-language papers is a further trap.",
  [40,61,93,103,158,187,215,219,230,236,362,392,412,436,444],
  [46,59,126,155,163,171,173,180,231,250]),
"q15": ("ambiguous", "IR",
  "Information retrieval as a component: passage retrieval, RAG, cross-language IR, answer ranking.",
  "Two letters that also occur in e-mail domains and affiliations. The expansion 'information retrieval' is boilerplate in NER introductions ('NER is useful for information retrieval').",
  [86,304,402,404,418,420,433,456,459,461,462,469,489],
  [139,184,185,192,331,383,398,409,411,414,416,419,431,447,457,472,479]),
"q16": ("noisy", "sentimant anaylsis in diffrent langauges",
  "Sentiment analysis for non-English or multiple languages.",
  "Four of five words are misspelled. After correction, 'different languages' is still vague, while relevant papers name one language (Persian, Turkish, Bambara).",
  [197,198,211,213,217,218,222,223,224,225,226,227,232,235,246,248,256,261,262,264,267,272,274,276,278,282,286,287,288,289,291,293],
  [80,207,221,268]),
"q17": ("noisy", "biomedcal and clincal txt procesing",
  "Any NLP task on biomedical, clinical or health text.",
  "Three typos plus the SMS abbreviation 'txt', which the corrector does not repair. The need spans four sub-topics.",
  [4,14,118,169,172,175,299,318,323,361,370,386,429,457,458,462,479,485],
  [100,309,311,327,346,366,464,484]),
"q18": ("noisy", "litrature survay and reveiw papers",
  "Survey and review articles on any topic.",
  "Asks for a document type, not a topic. 'review' also means product/movie review in sentiment papers, and every paper has a literature section.",
  [18,61,97,141,158,164,167,169,170,172,179,223,240,248,249,250,251,256,264,265,279,281,292,310,332,365,431,435,437,464],
  [122,205,209,271,430]),
"q19": ("noisy", "domian adaptaion and transfr lerning",
  "Domain adaptation and transfer learning in any task.",
  "Every content word is misspelled. If correction fails nothing matches; after it succeeds, 'learning' and 'domain' are still frequent words.",
  [1,3,21,29,37,90,96,107,150,261,263,280,309,319,354,377,382,393,395,476],
  [10,14,45,46,53,57,75,77,151,275,294,316,336,342,363,371,372,378,385,389,413,419,420]),
"q20": ("noisy", "vizual questoin anwsering with imges and vidoes",
  "Question answering over images, videos or visual documents.",
  "Five typos. After correction the query mixes the two terms papers use separately (visual QA, video QA), and 'images' and 'videos' pull in multimodal translation and sentiment.",
  [396,397,403,407,415,417,422,428,434,438,442,444,446,448,460,464,487,488,490,491],
  [431,445,451]),
}

if __name__ == "__main__":
    df = pd.read_csv(os.path.join(HERE, "..", "cleaned_arxiv_corpus.csv"))
    queries = []
    with open(os.path.join(HERE, "qrels.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["query_id", "arxiv_id", "grade", "sub_topic", "title"])
        for qid, (typ, q, need, why, g2, g1) in Q.items():
            assert len(set(g2) | set(g1)) == len(g2) + len(g1) >= 20, qid
            queries.append(dict(id=qid, type=typ, query=q, need=need, challenge=why,
                                relevant=len(g2) + len(g1), highly_relevant=len(g2)))
            for grade, rows in ((2, g2), (1, g1)):
                for i in sorted(rows):
                    r = df.iloc[i]
                    w.writerow([qid, r.arxiv_id, grade, r.sub_topic, r.title])
    with open(os.path.join(HERE, "queries.json"), "w", encoding="utf-8") as f:
        json.dump(queries, f, indent=2, ensure_ascii=False)
    for q in queries:
        print(q["id"], q["type"], q["relevant"], q["highly_relevant"], q["query"])
