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
from reportlab.platypus import Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from ltr.features import FEATURES

R = json.load(open("eval_data/results.json", encoding="utf-8"))
Q, PQ, BASE, WF, BEST = R["queries"], R["per_query"], R["baseline"], "Hybrid (Weighted)", R["chosen"]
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


def pair(rows_idx, m):
    a, b = avg([PQ[BASE][i] for i in rows_idx], m), avg([PQ[BEST][i] for i in rows_idx], m)
    return f"{a:.2f} > {b:.2f}"


s, sw = R["stats"][BASE], R["stats"][WF]
ins, held = avg(R["in_sample"], "nDCG@10"), avg(PQ[BEST], "nDCG@10")
sig = [m for m in METRICS if s[m]["p"] < .05]
notsig = [m for m in METRICS if s[m]["p"] >= .05]
E = [P("Phase 2 - Does learning to rank help?", H1),
     P("Fusion versus learned ranking on an arXiv cs.CL search engine. Information Retrieval, Princess Sumaya University for Technology."),
     P("1. Answer", H2),
     P(f"<b>Yes, mostly at the top of the list.</b> On queries it was not trained on, the learned ranker raises nDCG@10 from "
       f"<b>{avg(PQ[BASE], 'nDCG@10'):.3f}</b> to <b>{held:.3f}</b> compared with Phase 1 Reciprocal Rank Fusion "
       f"(95% interval of the gain {s['nDCG@10']['low']:+.3f} to {s['nDCG@10']['high']:+.3f}, p = {s['nDCG@10']['p']:.3f}). "
       f"It is better on {s['nDCG@10']['better']} of 20 queries and worse on {s['nDCG@10']['worse']}. "
       f"Differences are significant at 5% for {', '.join(sig)}, but <b>not</b> for {', '.join(notsig)}: with 20 queries we cannot claim those gains are real."),
     P(f"It also fails in a consistent way: it trusts title matches too much, which cost two natural-language queries "
       f"(q08, q10) two or more relevant papers in the top 10 (section 7).")]

E += [P("2. Evaluation queries", H2),
      P("20 queries, five per type, each with at least 20 relevant papers. Relevance is graded: 2 = the paper is mainly about the need, "
        "1 = it covers it partly. Precision, Recall and MAP count both grades as relevant; nDCG uses the grades."),
      P("Table 1 - queries, relevant papers (of which grade 2), and why each is challenging", ParagraphStyle("T1", parent=SM, keepWithNext=0))]
rows = [["ID", "Query and information need", "Relevant", "Why it is challenging"]]
last = None
for q in Q:
    rows.append([q["id"], Paragraph(f"<b>{escape(q['query'])}</b><br/>{escape(q['type'])}. {escape(q['need'])}", C),
                 f"{q['relevant']} ({q['highly_relevant']})", cell(q["challenge"])])
E.append(tbl(rows, [1.0, 6.4, 1.8, 7.9], left=(0, 1, 3)))
E += [P("How relevance was judged", H3),
      P("The whole corpus (494 papers) was considered for every query, not only what our engine returned. All titles were read; for each query, "
        "papers whose abstract matched a hand-written pattern for the need, plus the top 20 of each of the four Phase 1 rankings, were then checked "
        "against abstract excerpts. Papers not listed are treated as not relevant. No ranker score was used as a label, because training on labels "
        "derived from BM25 would only teach the model to imitate BM25."),
      P("<b>Limits.</b> The judgments were drafted with an AI assistant from titles and abstracts, by a single judge, so there is no inter-annotator agreement figure, "
        "and borderline grade-1 decisions are debatable. They are plain lists in <font face='Courier'>eval_data/build_qrels.py</font> so that any decision can be checked and changed.")]

E += [P("3. Features", H2),
      P(f"Each query-document pair gets {len(FEATURES)} features, built from Phase 1 signals (<font face='Courier'>ltr/features.py</font>)."),
      P("Table 2 - features by group", SM)]
rows = [["Group", "Feature", "Meaning"]] + [[g, n, cell(d)] for n, (g, d) in FEATURES.items()]
E += [tbl(rows, [1.9, 3.4, 11.8], left=(0, 1, 2)), Spacer(1, 5),
      P("<b>Why these.</b> RRF sees only two ranks. It does not know <i>where</i> a word matched, so a paper that mentions 'survey' once in its references looks like a survey. "
        "The field, overlap and phrase features supply this. BM25 is divided by the query's best score because raw BM25 values are not comparable between a one-word and a twelve-word query. "
        "Plurals are stripped and PDF line-break hyphens repaired ('transla- tion'), two mismatches Phase 1 BM25 suffers from."),
      P("<b>What we left out on purpose.</b> (1) The sub-topic label: it comes from the arXiv query that collected the paper, not from its text. "
        "(2) Anything constant within a query, such as query length alone: with 20 queries, trees could use it to recognise a query and memorise its answers.")]

lab = R["labels"]
E += [P("4. Training and model choice", H2),
      P(f"Training data: {len(Q)} queries x {R['n_docs']} papers = {R['n_pairs']:,} pairs, {R['n_relevant']} of them relevant. "
        "<b>Leave-one-query-out:</b> each query is ranked by a model trained on the other 19. Splitting pairs at random instead would put pairs of the same query in both training and test data and inflate the result. "
        "Hyperparameters were set once to conservative values (7 leaves, at least 40 pairs per leaf, 120 trees, L2 penalty) and not tuned, because tuning on 20 queries would overfit them. "
        "Every query has equal total weight, so a query with 55 relevant papers does not dominate."),
      P("Table 3 - mean over 20 queries; learned models are always held out", SM)]
rows = [["Ranking"] + METRICS]
for m in PQ:
    rows.append([lab.get(m, "Phase 1: " + m)] + [f"{avg(PQ[m], k):.3f}" for k in METRICS])
E += [tbl(rows, [6.6, 2, 2.1, 2.1, 2, 2.1], bold_rows=(list(PQ).index(BASE) + 1, list(PQ).index(BEST) + 1)), Spacer(1, 5),
      P(f"<b>Selected: {lab[BEST]}.</b> It has the best nDCG@10. LambdaMART is practically tied ({avg(PQ['lambdamart'], 'nDCG@10'):.3f}), so the choice between them is not a finding; "
        "we prefer the pointwise model because its score is roughly the expected relevance grade, which makes the explanations in the GUI easy to read. "
        f"Logistic regression is clearly weaker ({avg(PQ['logistic'], 'nDCG@10'):.3f}): it can only add features up, and cannot learn 'a title match counts only if the dense score is also high'."),
      P(f"<b>Selection check.</b> Picking the best of three models on the same 20 queries is slightly optimistic. When the model for each query is picked using only the other 19 queries, nDCG@10 is {avg(R['nested'], 'nDCG@10'):.3f}, so the conclusion holds.")]

E += [P("5. Fusion versus learned ranking", H2),
      P("Table 4 - gain of the learned ranker, paired over 20 queries", SM)]
rows = [["Metric", "vs RRF", "95% interval", "p", "better / worse", "vs weighted fusion", "p"]]
for m in METRICS:
    a, b = s[m], sw[m]
    rows.append([m, f"{a['diff']:+.3f}", f"{a['low']:+.3f} to {a['high']:+.3f}", f"{a['p']:.3f}", f"{a['better']} / {a['worse']}", f"{b['diff']:+.3f}", f"{b['p']:.3f}"])
E += [tbl(rows, [2.3, 1.8, 3.6, 1.5, 2.6, 3.4, 1.5]),
      P("Bootstrap interval and paired randomisation test over queries, not corrected for testing several metrics. "
        "Weighted fusion is the stronger Phase 1 baseline; against it, only nDCG@10 is significant." if [m for m in METRICS if sw[m]["p"] < .05] == ["nDCG@10"]
        else "Bootstrap interval and paired randomisation test over queries, not corrected for testing several metrics.", SM),
      P("Figure 1 - nDCG@10 per query, largest gain at the top", SM), Image("chart_ltr_queries.png", width=15.2 * cm, height=15.2 * cm * 5.0 / 6.6),
      P("Table 5 - every query, fusion (RRF) > learned", SM)]
show = ["P@10", "Recall@10", "Recall@50", "MAP", "nDCG@10"]
rows = [["Query", "Topic"] + show]
for i, q in enumerate(Q):
    rows.append([f"{q['id']} {q['type']}", q["sub_topic"]] + [pair([i], m) for m in show])
E.append(tbl(rows, [3.3, 3.7, 2.0, 2.0, 2.0, 2.0, 2.0], left=(0, 1)))
for title, key in (("Table 6 - by sub-topic (a query belongs to a sub-topic when at least 80% of its relevant papers do)", "sub_topic"),
                   ("Table 7 - by query type", "type")):
    rows = [["", "Queries"] + show]
    for g in dict.fromkeys(q[key] for q in Q):
        ids = [i for i, q in enumerate(Q) if q[key] == g]
        rows.append([g, len(ids)] + [pair(ids, m) for m in show])
    E += [P(title, SM), tbl(rows, [4.4, 1.6, 2.2, 2.2, 2.2, 2.2, 2.2])]
E.append(P("Groups have one to ten queries, so these rows describe our queries and should not be generalised. Recall@10 cannot reach 1 when a query has more than ten relevant papers, so compare it between systems, not with 1."))


def case(qid, text, moved, header):
    q = Q[IDX[qid]]
    out = [P(f"{qid}: \"{escape(q['query'])}\"", H3),
           P(f"P@10 {val(BASE, qid, 'P@10'):.1f} > {val(BEST, qid, 'P@10'):.1f}, nDCG@10 {val(BASE, qid, 'nDCG@10'):.2f} > {val(BEST, qid, 'nDCG@10'):.2f}, "
             f"MAP {val(BASE, qid, 'MAP'):.2f} > {val(BEST, qid, 'MAP'):.2f}. " + text)]
    rows = [[header, "Grade", "Fusion rank", "Learned rank", "Largest contributions"]]
    for t in [t for t in q["top_learned"] if moved(t)][:3]:
        rows.append([cell(shorten(t["title"], 95, placeholder="...")), t["grade"], t["rrf_rank"], t["learned_rank"],
                     cell(", ".join(f"{n} {c:+.2f}" for n, c, _ in t["why"][:3]))])
    return out + [tbl(rows, [6.9, 1.2, 1.9, 2.0, 5.1], left=(0, 4)), Spacer(1, 4)]


promoted = lambda t: t["grade"] > 0 and t["rrf_rank"] > 10
wrong = lambda t: t["grade"] == 0
E += [P("6. Where learning to rank helped", H2)]
E += case("q18", "The user wants a type of document, not a topic. Fusion returns papers that merely contain 'review' and 'literature' in the running text: a diary corpus, a Turkish sentiment benchmark. "
          "The learned ranker separates 'survey' in the title or abstract from 'survey' somewhere in the body.", promoted, "Promoted correctly")
E += case("q03", "Every MT paper has an evaluation section, so full-text BM25 cannot tell papers <i>about</i> evaluation from papers that <i>report</i> one. "
          "Phase 1 also gives a bonus for the exact phrase 'machine translation evaluation'. Papers titled 'evaluation of machine translation' miss it and sat near rank 40; title BM25 brings them back.", promoted, "Promoted correctly")
E += [P("7. Where it hurt", H2)]
E += case("q10", "The query describes abstractive summarisation without naming it. Most training queries reward title matches, so the model promotes titles containing 'summary' and 'sentence'. "
          "These are <i>extractive</i> multi-document papers, which is the opposite of the need. Fusion had them at ranks 28 to 120. No feature represents the negation 'instead of'.", wrong, "Promoted wrongly")
E += case("q08", "The model rewards 'English' in the title, although the query asks for languages <i>other than</i> English. Three Polish-English translation systems enter the top 10, while a Vietnamese and a Russian dataset paper drop out. "
          "The word overlap is real, but its meaning is reversed.", wrong, "Promoted wrongly")
E += [P("Other weaknesses", H3),
      P(f"<b>Overfitting.</b> On its own training queries the final model reaches nDCG@10 {ins:.3f}, against {held:.3f} on held-out queries. The gap of {ins - held:.3f} is memorised. "
        "This is why the GUI ranks the 20 evaluation queries with the model trained without that query: otherwise the failures above would disappear in the demo."),
      P(f"<b>Deeper ranks.</b> q16 improves at the top (nDCG@10 {val(BASE, 'q16', 'nDCG@10'):.2f} > {val(BEST, 'q16', 'nDCG@10'):.2f}) but loses MAP ({val(BASE, 'q16', 'MAP'):.2f} > {val(BEST, 'q16', 'MAP'):.2f}): "
        "papers that name one language, such as Arabic, Persian or Vietnamese, do not match 'different languages' and sink (one Arabic dataset paper goes from rank 21 to 46)."),
      P(f"<b>Feature sparsity.</b> For one-token queries such as q11 (MSA), all bigram features are 0 and overlap is 0 or 1. Little is left beyond the Phase 1 signals, and P@10 does not change ({val(BASE, 'q11', 'P@10'):.1f} > {val(BEST, 'q11', 'P@10'):.1f}).")]

E += [P("8. Which features matter", H2),
      P("Figure 2 - average size of each feature's contribution in the final model", SM), Image("chart_ltr_features.png", width=14 * cm, height=14 * cm * 3.9 / 6.6),
      P("Table 8 - held-out result when one feature group is removed and the model retrained", SM)]
rows = [["Removed", "P@10", "MAP", "nDCG@10", "Change in nDCG@10"], ["nothing"] + [f"{avg(PQ[BEST], m):.3f}" for m in ("P@10", "MAP", "nDCG@10")] + [""]]
for g, v in R["ablation"].items():
    rows.append([g] + [f"{avg(v, m):.3f}" for m in ("P@10", "MAP", "nDCG@10")] + [f"{avg(v, 'nDCG@10') - held:+.3f}"])
E += [tbl(rows, [3.5, 2.2, 2.2, 2.4, 3.8]), Spacer(1, 5),
      P("The two Phase 1 retrievers carry the model: without either one, most of the gain over fusion is lost. Learning to rank here is a better way of <i>combining</i> BM25 and dense retrieval with evidence about where words match, not a replacement for them. "
        "The overlap, phrase, field and length groups each add a small amount that is within the noise of 20 queries; we keep them because they cost almost nothing and make the explanations concrete.")]

# ---------- optional track ----------
AR, DV, SE = (json.load(open(f"eval_data/bonus_{n}.json", encoding="utf-8")) for n in ("arabic", "diversity", "session"))
from bonus.rerank import BETA, LAMBDA, POOL
sg = lambda x: f"{x['diff']:+.3f}, 95% interval {x['low']:+.3f} to {x['high']:+.3f}, p = {x['p']:.3f}"
arv = lambda name, qid, m="P@10": AR["rows"][name][AR["ids"].index(qid)][m]
dv = {x["lam"]: x["rows"] for x in DV["sweep"]}
se = {x["beta"]: x for x in SE["sweep"]}
dm = lambda lam, m, ks: float(np.mean([dv[lam][k][m] for k in ks]))
# hand-written claims below must still hold
assert AR["texts"]["q14"]["translation"].startswith("Talking") and arv("translate", "q14") < .5
assert AR["stats"]["translate > translate_glossary"]["diff"] <= 0 and AR["stats"]["multilingual > translate"]["p"] < .05
assert DV["stats"]["alpha-nDCG"]["p"] > .05 and DV["stats"]["similarity"]["p"] < .05
assert SE["stats"]["match"]["p"] < .05 and SE["stats"]["wrong"]["diff"] < 0
assert dv[LAMBDA]["q18"]["P@10"] > dv[1.0]["q18"]["P@10"] and dv[LAMBDA]["q09"]["P@10"] < dv[1.0]["q09"]["P@10"]

E += [P("9. Optional track: Arabic, diversity, personalization and picture search", H2),
      P("All four optional topics are built into the GUI. "
        "Diversity, personalization and picture search are switches that are <b>off</b> by default, so nothing in sections 1 to 8 is affected by them."),
      P("9.1 Arabic queries over English papers", H3),
      P(f"An Arabic query is translated to English by a small neural model (OPUS-MT) and then takes the normal route. We translated {len(AR['ids'])} of the 20 queries into Arabic; "
        "the relevant papers stay the same, so the same judgments apply. The four acronym queries (MSA, KB, CRF, IR) are left out because they are written in Latin letters in Arabic text too."),
      P(f"Table 9 - Arabic search, mean over {len(AR['ids'])} queries (learned rankings are held out)", SM)]
rows = [["Query", "Method"] + METRICS]
for lang, n, label in (("English", "english", "Learned ranking (upper reference)"), ("Arabic", "arabic_raw", "Phase 1 dense model, no translation"),
                       ("Arabic", "multilingual", "Multilingual dense model"), ("Arabic", "translate_fusion", "Translate, then Phase 1 fusion"),
                       ("Arabic", "translate", "Translate, then learned (in the GUI)"), ("Arabic", "translate_glossary", "Same, plus a glossary of field terms")):
    rows.append([lang, label] + [f"{avg(AR['rows'][n], m):.3f}" for m in METRICS])
E += [tbl(rows, [1.6, 6.1, 1.7, 1.9, 1.9, 1.7, 1.9], left=(0, 1), bold_rows=(5,)), Spacer(1, 5),
      P(f"<b>Why translation.</b> BM25 and most of our features need English words; a multilingual embedding alone gives up all of them. Translating beats it clearly on nDCG@10 ({sg(AR['stats']['multilingual > translate'])}), "
        f"and the learned ranker still beats fusion on translated queries ({sg(AR['stats']['translate_fusion > translate'])}). Compared with the English queries, Arabic costs {-AR['stats']['english > translate']['diff']:.3f} nDCG@10 (p = {AR['stats']['english > translate']['p']:.3f})."),
      P(f"<b>Failure.</b> The one-word query for 'speech' (q14) is translated as 'Talking.', and P@10 falls from {arv('english', 'q14'):.1f} to {arv('translate', 'q14'):.1f}. One word gives the translator no context. "
        f"<b>Tried and rejected:</b> the translator misses field terms ('named entities' becomes 'entities designated'), so we added the correct English terms from a glossary. "
        f"It did not help ({AR['stats']['translate > translate_glossary']['diff']:+.3f} nDCG@10), so the GUI does not use it."),
      P("<b>Limits.</b> The Arabic queries were written with an AI assistant in Modern Standard Arabic, without typos, even where the English query is noisy. Dialect and misspelled Arabic were not tested."),
      P("9.2 Diversity-aware re-ranking", H3),
      P(f"Maximal Marginal Relevance picks the top 10 one by one from the best {POOL} papers: score = {LAMBDA} x relevance - {1 - LAMBDA:.1f} x similarity to the closest paper already picked. "
        f"alpha-nDCG rewards relevant papers from sub-topics not yet shown; it is computed on the {len(DV['cross'])} queries whose relevant papers span at least three sub-topics. The other columns use all 20 queries."),
      P(f"Table 10 - effect of the diversity weight (lambda = 1 is no diversity, {LAMBDA} is used in the GUI)", SM)]
rows = [["lambda", "alpha-nDCG@10", "Relevant sub-topics in top 10", "Similarity within top 10", "P@10", "nDCG@10"]]
for lam in dv:
    rows.append([f"{lam:.1f}", f"{dm(lam, 'alpha-nDCG', DV['cross']):.3f}", f"{dm(lam, 'topics', DV['cross']):.2f}"] + [f"{dm(lam, m, list(dv[lam])):.3f}" for m in ("similarity", "P@10", "nDCG@10")])
E += [tbl(rows, [1.6, 2.7, 4.6, 3.9, 2.0, 2.2], bold_rows=(list(dv).index(LAMBDA) + 1,)), Spacer(1, 5),
      P(f"<b>Result: small.</b> The results become less alike (similarity {DV['stats']['similarity']['diff']:+.3f}, p = {DV['stats']['similarity']['p']:.3f}), but the alpha-nDCG gain is <b>not significant</b> "
        f"({sg(DV['stats']['alpha-nDCG'])}), and neither is the nDCG@10 cost ({DV['stats']['nDCG@10']['diff']:+.3f}). The learned ranking already covers {dm(1.0, 'topics', DV['cross']):.1f} of 5 sub-topics on these queries, so little is left to gain. "
        f"It helps q18 (P@10 {dv[1.0]['q18']['P@10']:.1f} > {dv[LAMBDA]['q18']['P@10']:.1f}) and hurts q09 ({dv[1.0]['q09']['P@10']:.1f} > {dv[LAMBDA]['q09']['P@10']:.1f}), where a different paper is simply a less relevant one. "
        "Below 0.6 relevance drops quickly."),
      P("9.3 Session personalization", H3),
      P(f"The session profile is the average embedding of the user's last five queries, newer ones counting more, and of papers marked 'More like this'. The best {POOL} papers are re-ordered by {1 - BETA:.1f} x relevance + {BETA} x similarity to the profile. "
        "The profile lives in memory only and can be cleared with a button."),
      P(f"We have no real users, so we <b>simulate</b> them: each of {len(SE['users'])} simulated users types a query that spans several sub-topics but cares about one of them, and has made two earlier searches about it, such as 'text summarization' before 'speech'. "
        "For this user, only the relevant papers of that sub-topic count."),
      P(f"Table 11 - nDCG@10 by weight of the session (0 is no personalization, {BETA} is used in the GUI)", SM)]
rows = [["Session weight", "Session matches the need", "Session about another sub-topic", "All relevant papers count"]]
for beta, x in se.items():
    rows.append([f"{beta:.1f}"] + [f"{np.mean(x[n]):.3f}" for n in ("match", "wrong", "whole")])
E += [tbl(rows, [2.9, 4.6, 5.2, 4.3], bold_rows=(list(se).index(BETA) + 1,)), Spacer(1, 5),
      P(f"<b>It helps when the session fits, and hurts when it does not.</b> Averaged per query, a matching session adds {sg(SE['stats']['match'])}. When the user has moved on to another sub-topic, the old session changes it by {sg(SE['stats']['wrong'])}. "
        f"Larger weights look better in the first column but at least double the damage in the others, so we kept {BETA} and left the switch to the user. "
        "The simulation is optimistic: earlier searches name the sub-topic directly, and the target papers are defined by the same sub-topic labels."),
      P("The weights 0.7 and 0.3 were set before the evaluation and not tuned on it."),
      P("9.4 Picture search (text to image)", H3)]
FG = json.load(open("eval_data/bonus_figures.json", encoding="utf-8"))
fq, fm, ft = {x["id"]: x for x in FG["queries"]}, FG["mean_precision"], FG["tests"]
assert fq["f04"]["both"] == fq["f06"]["both"] == 1 and fq["f08"]["both"] == 0 and fq["f02"]["look"] == 1 > fq["f02"]["both"]
assert min(t["p"] for t in ft.values()) > .05 and fm["both"] == max(fm.values())
E += [P(f"We cut {FG['figures']} numbered figures out of the papers' PDFs by finding each caption and rendering the graphics next to it, which also catches figures drawn as vectors. "
        "A query is compared with what a figure <b>looks</b> like (CLIP) and with its <b>caption</b> and paper title (the Phase 1 dense model); the two rankings are combined with reciprocal rank fusion."),
      P(f"Table 12 - Precision@5 on {len(fq)} picture queries, fixed before seeing any result", SM)]
rows = [["Method", "All queries", "'confusion matrix'", "'attention heatmap'", "'pie chart'", "'map of the world'"]]
for m, label in (("caption", "Caption only"), ("look", "Look only (CLIP)"), ("both", "Both (in the GUI)")):
    rows.append([label, f"{fm[m]:.3f}"] + [f"{fq[k][m]:.1f}" for k in ("f04", "f03", "f02", "f08")])
E += [tbl(rows, [3.6, 2.1, 3.1, 3.2, 1.9, 3.1], bold_rows=(3,)), Spacer(1, 5),
      P(f"<b>Result.</b> Using both is best on average, but with {len(fq)} queries the gain is <b>not significant</b> (p = {ft['both_vs_caption']['p']:.3f} against captions, {ft['both_vs_look']['p']:.3f} against looks). "
        f"<b>Failures.</b> CLIP alone finds five pie charts, but their captions never say 'pie chart', so fusion drops to {fq['f02']['both']:.1f}. For 'map of the world' nothing fits, yet the closest figures are still shown. "
        "Some figures are missed or cut with nearby text. The figures were judged by the AI assistant from shuffled results, without seeing which method found them.")]
E += [P("10. Limitations", H2),
      P("- 20 queries is a small sample. The intervals in Table 4 are wide, and a 21st query could behave differently.<br/>"
        "- Relevance comes from one AI-assisted judge reading titles and abstracts (section 2).<br/>"
        "- Queries were written after looking at the corpus, which guarantees 20 relevant papers but favours needs the corpus covers well.<br/>"
        "- Both rankers score all 494 papers. A larger corpus would need a candidate stage first, and Recall would then depend on it."),
      P("11. Reproduce", H2),
      P("<font face='Courier'>python eval_data/build_qrels.py</font>, then <font face='Courier'>python -m ltr.train</font> (about 20 seconds after the first start), then "
        "<font face='Courier'>python -m bonus.evaluate</font> (section 9), then <font face='Courier'>python make_phase2_report.py</font>. Seeds are fixed. All numbers in this report are read from <font face='Courier'>eval_data/results.json</font> and <font face='Courier'>eval_data/bonus_*.json</font>.")]


def footer(c, d):
    c.setFont("Helvetica", 7.5); c.setFillColor(colors.HexColor(MUTED)); c.drawRightString(A4[0] - 2 * cm, 1 * cm, str(d.page))


if __name__ == "__main__":
    SimpleDocTemplate("phase2_report.pdf", pagesize=A4, leftMargin=1.9 * cm, rightMargin=1.9 * cm, topMargin=1.7 * cm, bottomMargin=1.7 * cm,
                      title="Phase 2 - Does learning to rank help?", author="").build(E, onFirstPage=footer, onLaterPages=footer)
    print("phase2_report.pdf written")
