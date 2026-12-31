"""Builds phase2_report.pdf from eval_data/results.json and eval_data/bonus_*.json.   Usage: python make_phase2_report.py"""
import json
from textwrap import shorten
from xml.sax.saxutils import escape

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import Image, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from ltr.features import FEATURES

R = json.load(open("eval_data/results.json", encoding="utf-8"))
Q, PQ, BASE, BEST = R["queries"], R["per_query"], R["baseline"], R["chosen"]
IDX = {q["id"]: i for i, q in enumerate(Q)}
METRICS = R["metrics"]
FUSION, LEARNED, INK, MUTED = "#2a78d6", "#8C2D4A", "#261B20", "#7A5361"
avg = lambda rows, m: float(np.mean([r[m] for r in rows]))
val = lambda model, qid, m: PQ[model][IDX[qid]][m]

# The case studies below are written by hand; stop if a re-run no longer supports them.
for qid in ("q03", "q18"):
    assert val(BEST, qid, "nDCG@10") > val(BASE, qid, "nDCG@10") + .1, f"{qid} is no longer a clear win"
for qid in ("q08", "q10"):
    assert val(BEST, qid, "P@10") < val(BASE, qid, "P@10"), f"{qid} is no longer a loss"

# ---------- charts ----------
plt.rcParams.update({"font.size": 8.5, "text.color": INK, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.spines.left": False, "axes.edgecolor": "#C9B8BE"})
order = sorted(range(len(Q)), key=lambda i: PQ[BEST][i]["nDCG@10"] - PQ[BASE][i]["nDCG@10"])
fig, ax = plt.subplots(figsize=(6.6, 5.0))
for y, i in enumerate(order):
    a, b = PQ[BASE][i]["nDCG@10"], PQ[BEST][i]["nDCG@10"]
    ax.plot([a, b], [y, y], color="#C9B8BE", lw=2, zorder=1)
    ax.scatter(a, y, s=48, color=FUSION, edgecolor="white", lw=1.2, zorder=2, label="Phase 1 fusion (RRF)" if y == 0 else None)
    ax.scatter(b, y, s=48, color=LEARNED, edgecolor="white", lw=1.2, zorder=3, label="Learned (held out)" if y == 0 else None)
ax.set_yticks(range(len(Q)), [f"{Q[i]['id']}  {Q[i]['query'][:38]}{'...' if len(Q[i]['query']) > 38 else ''}" for i in order])
ax.set_xlabel("nDCG@10"); ax.set_xlim(.5, 1.02); ax.grid(axis="x", color="#EFE6E9", lw=.8); ax.set_axisbelow(True)
ax.tick_params(length=0); ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(.4, 1.0), ncol=2)
plt.tight_layout(); plt.savefig("chart_ltr_queries.png", dpi=170); plt.close()

imp = sorted(R["importance"].items(), key=lambda x: x[1])
fig, ax = plt.subplots(figsize=(6.6, 3.9))
ax.barh([k for k, _ in imp], [v for _, v in imp], color=LEARNED, height=.62)
ax.set_xlabel("mean |contribution| to the score, over all query-document pairs")
ax.grid(axis="x", color="#EFE6E9", lw=.8); ax.set_axisbelow(True); ax.tick_params(length=0)
plt.tight_layout(); plt.savefig("chart_ltr_features.png", dpi=170); plt.close()

# ---------- layout ----------
ss = getSampleStyleSheet()
H1 = ParagraphStyle("H1", parent=ss["Heading1"], fontSize=16, spaceAfter=6)
H2 = ParagraphStyle("H2", parent=ss["Heading2"], fontSize=12, spaceBefore=11, spaceAfter=4, keepWithNext=1)
H3 = ParagraphStyle("H3", parent=ss["Heading3"], fontSize=10, spaceBefore=7, spaceAfter=2, keepWithNext=1)
B = ParagraphStyle("B", parent=ss["BodyText"], fontSize=9.5, leading=13, spaceAfter=4)
SM = ParagraphStyle("SM", parent=B, fontSize=8, leading=10, spaceBefore=6, keepWithNext=1)
KEEP = ParagraphStyle("KEEP", parent=B, keepWithNext=1)      # stays with the table below it
C = ParagraphStyle("C", parent=B, fontSize=7.6, leading=9.4, spaceAfter=0)
P = lambda t, s=B: Paragraph(t, s)
cell = lambda t: Paragraph(escape(str(t)), C)


def tbl(data, widths, left=(0,), bold_rows=()):
    t = Table(data, colWidths=[w * cm for w in widths], hAlign="LEFT", repeatRows=1)
    t.setStyle(TableStyle(
        [("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#8C2D4A")), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
         ("FONTSIZE", (0, 0), (-1, -1), 8), ("GRID", (0, 0), (-1, -1), .4, colors.HexColor("#CCAAB5")),
         ("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("TOPPADDING", (0, 0), (-1, -1), 2.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5),
         ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#FCEEF2")]), ("ALIGN", (1, 0), (-1, -1), "CENTER")]
        + [("ALIGN", (c, 0), (c, -1), "LEFT") for c in left]
        + [("FONTNAME", (0, r), (-1, r), "Helvetica-Bold") for r in bold_rows]))
    return t


s, lab = R["stats"][BASE], R["labels"]
ins, held = avg(R["in_sample"], "nDCG@10"), avg(PQ[BEST], "nDCG@10")

# Short reasons why each query is hard; the longer versions are in eval_data/queries.json
WHY = {
    "q01": "Many papers match 'named entity recognition'. Few say 'low-resource'; they just name the language.",
    "q02": "All sentiment papers match two of the three words. Some say 'tweets' and never 'Twitter'.",
    "q03": "Every translation paper has an evaluation section, so almost all of them match.",
    "q04": "Papers use different words: dialogue, conversation, meeting, thread.",
    "q05": "'multi-document', 'multidocument' and 'multiple documents' do not match each other.",
    "q06": "Papers call this 'low-resource', a word the question never uses.",
    "q07": "The words 'language', 'models' and 'tasks' are in almost every paper.",
    "q08": "'Other than English' is a negation, and the word 'English' brings the wrong papers.",
    "q09": "Describes 'few-shot' and 'zero-shot' without using those words.",
    "q10": "Describes 'abstractive' without using the word, and mentions the opposite method.",
    "q11": "Two meanings: multimodal sentiment analysis and Modern Standard Arabic.",
    "q12": "Can mean knowledge base or kilobyte, and is part of model names such as KB-BERT.",
    "q13": "Mentioned in nearly every named-entity paper, even when it is not the topic.",
    "q14": "Also matches 'part-of-speech' and 'hate speech', which are not wanted.",
    "q15": "Only two letters, which also appear in e-mail addresses.",
    "q16": "Four of the five words are misspelled, and papers name one language instead.",
    "q17": "Three typos, plus 'txt', which the spelling corrector does not fix.",
    "q18": "Asks for a type of paper, not a topic. 'Review' also means a product review.",
    "q19": "Every important word is misspelled.",
    "q20": "Five typos, and it mixes image questions with video questions.",
}
assert set(WHY) == set(IDX) and all(q["relevant"] >= 20 for q in Q)

E = [P("Phase 2 - Does learning to rank help?", H1),
     P("arXiv cs.CL search engine. Information Retrieval, Princess Sumaya University for Technology."),
     P("1. Short answer", H2),
     P(f"<b>Yes, mostly at the top of the list.</b> Phase 1 combined two searches with a fixed formula. In Phase 2, a model learned from examples how to combine them. "
       f"On searches it had not seen, the main score (nDCG@10) went from <b>{avg(PQ[BASE], 'nDCG@10'):.3f}</b> to <b>{held:.3f}</b>. "
       f"It was better on {s['nDCG@10']['better']} of the 20 queries and worse on {s['nDCG@10']['worse']}. "
       "Its main weakness is that it trusts words in the title too much (section 6)."),
     P("Words used in this report", H3),
     P("- <b>BM25:</b> finds papers that contain the same words as the search.<br/>"
       "- <b>Dense:</b> finds papers with a similar meaning, even if the words differ.<br/>"
       "- <b>Fusion (RRF):</b> the Phase 1 formula that combines the two.<br/>"
       "- <b>P@10:</b> how many of the first 10 results are relevant. <b>Recall@10 / @50:</b> how many of all relevant papers are in the first 10 or 50.<br/>"
       "- <b>MAP:</b> how early all the relevant papers appear. <b>nDCG@10:</b> whether the best papers are at the top of the first 10.")]

E += [P("2. The 20 test queries", H2),
      P("There are five queries of each type, and each has at least 20 relevant papers. A paper gets <b>2</b> if it is mainly about the search, <b>1</b> if it is partly about it, and <b>0</b> if it is not relevant."),
      P("Table 1 - the queries and why each one is hard", ParagraphStyle("T1", parent=SM, keepWithNext=0))]
rows = [["ID", "Type", "Query", "Relevant", "Why it is hard"]]
for q in Q:
    rows.append([q["id"], cell(q["type"].replace("-", " ")), cell(q["query"]), q["relevant"], cell(WHY[q["id"]])])
E += [tbl(rows, [0.9, 1.9, 5.1, 1.9, 7.4], left=(0, 1, 2, 4)), Spacer(1, 5),
      P(f"<b>How we decided what is relevant.</b> We looked at the titles of all {R['n_docs']} papers for every query, and then at the abstracts of the likely ones. We did not use any search score as an answer, because the model would then only learn to copy that score. "
        "An AI assistant drafted these judgments, so some of them can be debated. They are all in <font face='Courier'>eval_data/build_qrels.py</font>.")]

GROUPS = {"Sparse": "How well the words match (BM25), also in the title and abstract alone", "Dense": "How close the meaning is",
          "Overlap": "How many of the search words are in the title, abstract or text", "Phrase": "Whether the words appear next to each other",
          "Fields": "In how many parts of the paper the words appear, and how often", "Length": "How long the paper is compared with the search"}
count = {}
for g, _ in FEATURES.values():
    count[g] = count.get(g, 0) + 1
assert set(count) == set(GROUPS) == set(R["ablation"])
E += [P("3. Features", H2),
      P(f"For every query and paper we calculate {len(FEATURES)} numbers, called features. The model uses them to decide the order."),
      P("Table 2 - feature groups, and the score when a group is removed", SM)]
rows = [["Group", "Features", "What it tells the model", "nDCG@10 without it"]]
for g, text in GROUPS.items():
    v = avg(R["ablation"][g], "nDCG@10")
    rows.append([g, count[g], cell(text), f"{v:.3f} ({v - held:+.3f})"])
E += [tbl(rows, [2.0, 1.8, 9.6, 3.8], left=(0, 2)), Spacer(1, 5),
      P("<b>Why these.</b> The Phase 1 formula only knows a paper's position in two lists. It does not know <i>where</i> a word was found. A word in the title usually means more than a word in the references."),
      P("<b>What matters most.</b> The BM25 and dense groups. The other groups add only a little. "
        "We did not use the sub-topic label as a feature, because it comes from how we collected the papers, not from their text.")]

E += [P("4. Training", H2),
      P(f"The training data is {len(Q)} queries x {R['n_docs']} papers = {R['n_pairs']:,} pairs, and {R['n_relevant']} of them are relevant. "
        "To test fairly, we train on 19 queries and test on the one left out, and repeat this for all 20. The model never sees the query it is tested on."),
      P("Table 3 - average over the 20 queries", SM)]
rows = [["Ranking"] + METRICS]
for m in PQ:
    rows.append([lab.get(m, "Phase 1: " + m)] + [f"{avg(PQ[m], k):.3f}" for k in METRICS])
E += [tbl(rows, [6.6, 2, 2.1, 2.1, 2, 2.1], bold_rows=(list(PQ).index(BASE) + 1, list(PQ).index(BEST) + 1)), Spacer(1, 5),
      P(f"<b>We chose gradient-boosted regression.</b> It has the best nDCG@10, and its scores are easy to explain. LambdaMART is almost the same ({avg(PQ['lambdamart'], 'nDCG@10'):.3f}). "
        f"Logistic regression is weaker ({avg(PQ['logistic'], 'nDCG@10'):.3f}) because it cannot learn rules that combine features.")]
assert BEST not in ("lambdamart", "logistic")

E += [P("5. Fusion compared with learned ranking", H2),
      P("Table 4 - is the improvement real, or could it be luck?", SM)]
rows = [["Metric", "Fusion", "Learned", "Change", "Better / worse queries", "p-value", "Clear improvement?"]]
for m in METRICS:
    rows.append([m, f"{avg(PQ[BASE], m):.3f}", f"{avg(PQ[BEST], m):.3f}", f"{s[m]['diff']:+.3f}", f"{s[m]['better']} / {s[m]['worse']}", f"{s[m]['p']:.3f}", "Yes" if s[m]["p"] < .05 else "Not sure"])
E += [tbl(rows, [2.3, 1.9, 1.9, 1.9, 3.9, 1.9, 3.4]),
      P("A p-value below 0.05 means the change is unlikely to be luck. With only 20 queries, small changes cannot be proven.", SM),
      P("Table 5 - results per topic, fusion to learned", SM)]
to = lambda ids, m: f"{avg([PQ[BASE][i] for i in ids], m):.2f} to {avg([PQ[BEST][i] for i in ids], m):.2f}"
rows = [["Topic", "Queries"] + METRICS]
for g in dict.fromkeys(q["sub_topic"] for q in Q):
    ids = [i for i, q in enumerate(Q) if q["sub_topic"] == g]
    rows.append([g, len(ids)] + [to(ids, m) for m in METRICS])
E += [tbl(rows, [3.9, 1.8] + [2.3] * 5), P("'Cross-topic' means the relevant papers come from several topics. Some topics have very few queries, so read these rows with care.", SM),
      P("Figure 1 - nDCG@10 for each query, largest gain at the top", SM), Image("chart_ltr_queries.png", width=13 * cm, height=13 * cm * 5.0 / 6.6)]


def case(result, qid, text, moved, n_rows=2):
    q = Q[IDX[qid]]
    out = [P(f"{result} - {qid}: \"{escape(q['query'])}\"", H3),
           P(f"Relevant papers in the top 10: <b>{10 * val(BASE, qid, 'P@10'):.0f} with fusion, {10 * val(BEST, qid, 'P@10'):.0f} with learned ranking.</b> " + text, KEEP)]
    rows = [["Paper", "Grade", "Fusion rank", "Learned rank", "Features that moved it most"]]
    for t in [t for t in q["top_learned"] if moved(t)][:n_rows]:
        rows.append([cell(shorten(t["title"], 95, placeholder="...")), t["grade"], t["rrf_rank"], t["learned_rank"],
                     cell(", ".join(f"{n} {c:+.2f}" for n, c, _ in t["why"][:2]))])
    return out + [tbl(rows, [6.9, 1.2, 1.9, 2.1, 5.1], left=(0, 4)), Spacer(1, 4)]


promoted = lambda t: t["grade"] > 0 and t["rrf_rank"] > 10
wrong = lambda t: t["grade"] == 0
E += [P("6. Where it helped and where it hurt", H2)]
E += case("Helped", "q18", "The user wants survey papers. Fusion returned papers that only mention 'review' somewhere in the text. The learned ranker saw the word in the title.", promoted)
E += case("Helped", "q03", "Fusion gave extra points to the exact phrase 'machine translation evaluation', so papers titled 'evaluation of machine translation' were near rank 40. The learned ranker brought them up.", promoted)
E += case("Hurt", "q10", "The user wants summaries written in <i>new words</i>. The model moved up papers with 'summary' in the title, but these <i>copy</i> sentences, which is the opposite. No feature understands 'instead of'.", wrong, 3)
E += case("Hurt", "q08", "The user wants languages <i>other than</i> English. The model saw 'English' in the title and moved up Polish-English translation papers. The word matches, but the meaning is reversed.", wrong)
E += [P("Other weaknesses", H3),
      P(f"- <b>Overfitting:</b> the model scores {ins:.3f} on queries it was trained on, but {held:.3f} on new ones. Part of what it learned is memory. In the app, each of the 20 queries is therefore ranked by a model that never saw it.<br/>"
        f"- <b>Too little information:</b> for a one-word search such as 'MSA', the phrase features are always 0. Its top 10 did not improve ({10 * val(BASE, 'q11', 'P@10'):.0f} relevant papers before and after).")]
assert val(BASE, "q11", "P@10") == val(BEST, "q11", "P@10")

# ---------- optional track ----------
AR, DV, SE, FG = (json.load(open(f"eval_data/bonus_{n}.json", encoding="utf-8")) for n in ("arabic", "diversity", "session", "figures"))
from bonus.rerank import BETA, LAMBDA
arv = lambda name, qid, m="P@10": AR["rows"][name][AR["ids"].index(qid)][m]
dv = {x["lam"]: x["rows"] for x in DV["sweep"]}
fq, fm, ft = {x["id"]: x for x in FG["queries"]}, FG["mean_precision"], FG["tests"]
# hand-written claims below must still hold
assert AR["texts"]["q14"]["translation"].startswith("Talking") and arv("translate", "q14") < .5
assert AR["stats"]["multilingual > translate"]["p"] < .05
assert DV["stats"]["alpha-nDCG"]["p"] > .05 and DV["stats"]["similarity"]["p"] < .05
assert SE["stats"]["match"]["p"] < .05 and SE["stats"]["wrong"]["diff"] < 0
assert dv[LAMBDA]["q09"]["P@10"] < dv[1.0]["q09"]["P@10"] and dv[LAMBDA]["q18"]["P@10"] > dv[1.0]["q18"]["P@10"]
assert min(t["p"] for t in ft.values()) > .05 and fm["both"] == max(fm.values()) and fq["f08"]["both"] == 0

E += [P("7. Bonus features", H2),
      P("We built all four. The last three are switches that are off by default, so they do not affect the results above.", KEEP),
      P("Table 6 - the four bonus features", SM)]
rows = [["Feature", "How it works", "Result", "Where it fails"],
        [cell("Arabic search"), cell("Translates the Arabic search to English, then ranks as usual."),
         cell(f"nDCG@10 {avg(AR['rows']['translate'], 'nDCG@10'):.3f}, against {avg(AR['rows']['english'], 'nDCG@10'):.3f} for the same {len(AR['ids'])} searches in English. A multilingual model without translation got {avg(AR['rows']['multilingual'], 'nDCG@10'):.3f}."),
         cell(f"Single words. The Arabic word for 'speech' becomes 'Talking', and relevant results drop from {10 * arv('english', 'q14'):.0f} to {10 * arv('translate', 'q14'):.0f}.")],
        [cell("Diversity"), cell(f"Avoids near-identical papers (MMR: {LAMBDA:.0%} relevance, {1 - LAMBDA:.0%} variety)."),
         cell(f"Results are slightly less alike. The gain in topics covered is too small to prove (p = {DV['stats']['alpha-nDCG']['p']:.3f})."),
         cell(f"q09: relevant results drop from {10 * dv[1.0]['q09']['P@10']:.0f} to {10 * dv[LAMBDA]['q09']['P@10']:.0f}.")],
        [cell("Session personalization"), cell("Prefers papers close to the user's earlier searches and liked papers."),
         cell(f"{SE['stats']['match']['diff']:+.3f} nDCG@10 when the earlier searches fit. Tested with {len(SE['users'])} simulated users, not real ones."),
         cell(f"{SE['stats']['wrong']['diff']:+.3f} when the user has moved to another topic.")],
        [cell("Picture search"), cell(f"Compares the search with {FG['figures']:,} figures from the papers, by look (CLIP) and by caption."),
         cell(f"{fm['both']:.0%} of the top 5 are correct on {len(fq)} searches. Captions alone: {fm['caption']:.0%}. Looks alone: {fm['look']:.0%}. The difference is too small to prove."),
         cell("'Map of the world': no figure fits, but the closest ones are still shown.")]]
E += [tbl(rows, [2.6, 4.7, 5.6, 4.3], left=(0, 1, 2, 3))]

E += [P("8. Limits", H2),
      P("- 20 queries is a small test, so another set could give different numbers.<br/>"
        "- The relevance judgments, Arabic queries and picture judgments were made with an AI assistant.<br/>"
        f"- We rank all {R['n_docs']} papers every time. A much larger collection would need a faster first step."),
      P("9. Run it again", H2),
      P("<font face='Courier'>python -m ltr.train</font> repeats the main results, and <font face='Courier'>python make_phase2_report.py</font> builds this report. "
        "All numbers are read from <font face='Courier'>eval_data/</font>. More tables are in <font face='Courier'>docs/phase2_report_detailed.pdf</font>.")]


def footer(c, d):
    c.setFont("Helvetica", 7.5); c.setFillColor(colors.HexColor(MUTED)); c.drawRightString(A4[0] - 2 * cm, 1 * cm, str(d.page))


if __name__ == "__main__":
    SimpleDocTemplate("phase2_report.pdf", pagesize=A4, leftMargin=1.9 * cm, rightMargin=1.9 * cm, topMargin=1.7 * cm, bottomMargin=1.7 * cm,
                      title="Phase 2 - Does learning to rank help?", author="").build(E, onFirstPage=footer, onLaterPages=footer)
    print("phase2_report.pdf written")
