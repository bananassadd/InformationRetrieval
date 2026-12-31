import html
import time

import streamlit as st

import search_utils as su
from bonus import arabic, images, rerank
from engine import PHASE1_MODES, SearchEngine
from ltr.features import STOPWORDS
from ltr.ranker import LearnedRanker

# Page Configuration
st.set_page_config(
    page_title="ArXiv Search",
    page_icon="🔍",
    layout="centered",
    initial_sidebar_state="collapsed"
)

# Load external CSS (Ensure you have saved your CSS inside style.css in the same folder)
try:
    with open("style.css", encoding="utf-8") as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)
except FileNotFoundError:
    pass # App will still run if style.css is missing, just without the custom styling

# Engine and learned ranker (loaded once per server)
@st.cache_resource(show_spinner="Loading the search engine...")
def load_system():
    engine = SearchEngine()
    return engine, LearnedRanker(engine)

engine, ranker = load_system()

@st.cache_resource(show_spinner="Loading the Arabic translator...")
def load_translator():
    return arabic.Translator()

@st.cache_resource(show_spinner="Loading the picture search...")
def load_figures():
    return images.FigureSearch(engine.encoder, engine.links)

@st.cache_data(show_spinner=False)
def arabic_evaluation_queries():
    """Arabic version of an evaluation query -> its English original (for the judgments and the held-out model)."""
    english = {q["id"]: q["query"] for q, _ in ranker.truth.values()}
    return {arabic.clean(text): english[k] for k, text in arabic.load_queries().items()}

# Header Section
st.markdown("""
<div class="search-hero">
    <div class="search-title">arXiv Search</div>
    <div class="search-subtitle">Computer Science & Computational Linguistics Papers</div>
</div>
""", unsafe_allow_html=True)

# Session state query management
if "search_query" not in st.session_state:
    st.session_state.search_query = ""
st.session_state.setdefault("history", [])      # this session's queries: [(text, embedding)], kept in memory only
st.session_state.setdefault("liked", [])        # papers marked "More like this"

def set_query(text):
    st.session_state.search_query = text

# Train Station Ticker for the 5 Suggested Topics
SUGGESTED_TOPICS = [
    ("Machine Translation", "Machine Translation"),
    ("Question Answering", "Question Answering"),
    ("Named Entity Recognition", "Named Entity Recognition"),
    ("Attention Mechanisms", "Attention Mechanisms"),
    ("Text Summarization", "Text Summarization"),
]

if not st.session_state.search_query:
    st.markdown('<div class="popular-topics-label">Popular Topics</div>', unsafe_allow_html=True)

    # 2 sets of topics for continuous seamless automatic marquee loop (0% to -50%)
    ticker_topics = SUGGESTED_TOPICS + SUGGESTED_TOPICS

    with st.container(key="train_station"):
        t_cols = st.columns(len(ticker_topics))
        for idx, (t_label, t_q) in enumerate(ticker_topics):
            with t_cols[idx]:
                if st.button(t_label, key=f"topic_btn_{idx}"):
                    set_query(t_q)
                    st.rerun()

# Search Input Bar
query_input = st.text_input(
    label="Search",
    value=st.session_state.search_query,
    placeholder="Search research papers, topics, or questions...",
    label_visibility="collapsed"
)

# Ranking toggle: Phase 1 fusion vs. the learned ranker
FUSION, LEARNED = "Phase 1 fusion ranking", "Learned ranking"
ranking = st.segmented_control(
    label="Ranking", options=[FUSION, LEARNED], default=LEARNED, key="ranking", label_visibility="collapsed"
) or LEARNED                 # clicking the active option deselects it -> fall back to the default

mode = "Hybrid (RRF)"
if ranking == FUSION:
    mode = st.pills(label="Model", options=PHASE1_MODES, default="Hybrid (RRF)",
                    label_visibility="collapsed") or "Hybrid (RRF)"

top_k = 10

# Optional re-rankers, off by default so that the fusion / learned comparison stays clean
col_div, col_me, col_fig = st.columns(3)
use_diversity = col_div.toggle("Diversify results", help="Avoids showing near-identical papers (MMR re-ranking of the top 50).")
use_session = col_me.toggle("Personalize from my session", help="Prefers papers close to your earlier searches and to papers "
                                                               "you marked 'More like this'. Nothing is stored after you close the page.")
use_figures = images.available() and col_fig.toggle("Show figures", help="Also finds matching pictures (charts, diagrams, screenshots) inside the papers.")


def like(d):
    if d not in st.session_state.liked:
        st.session_state.liked.append(d)


def forget_session():
    st.session_state.history, st.session_state.liked = st.session_state.history[-1:], []


def rank_change(here, there, other):
    """Badge text comparing this result's position with the other ranking, or with the order before re-ranking (other="")."""
    if not other:
        return ("same", "= not moved") if there == here else (("up", f"\u25b2 was #{there}") if there > here else ("down", f"\u25bc was #{there}"))
    if there == here:
        return "same", f"= same rank in {other}"
    return ("up", f"\u25b2 #{there} in {other}") if there > here else ("down", f"\u25bc #{there} in {other}")


def explanation_html(rows):
    widest = max(abs(r[3]) for r in rows) or 1
    out = []
    for name, group, text, contribution, value in rows:
        sign = "plus" if contribution >= 0 else "minus"
        out.append(
            f'<div class="why-row"><div class="why-text"><b>{name}</b> = {value:.3g}<br><span>{html.escape(text)}</span></div>'
            f'<div class="why-track"><div class="why-bar {sign}" style="width:{100 * abs(contribution) / widest:.0f}%"></div></div>'
            f'<div class="why-num">{contribution:+.2f}</div></div>')
    return "".join(out)


# Search Execution
from_arabic = arabic.is_arabic(query_input or "")
if query_input and (from_arabic or su.tokenize(query_input)):
    t_start = time.time()
    english_query = load_translator().translate(query_input) if from_arabic else query_input
    # an Arabic evaluation query uses the judgments and the held-out model of its English original
    original = arabic_evaluation_queries().get(arabic.clean(query_input), english_query) if from_arabic else query_input
    qs = engine.analyse(english_query)
    phase1 = engine.phase1_scores(qs, mode)
    learned, contributions, features = ranker.score(qs, held_out_for=original)
    main, other = (learned, phase1) if ranking == LEARNED else (phase1, learned)

    candidates, phrase_note = engine.phrase_candidates(qs)
    ranked = engine.order(main, candidates)
    other_rank = {d: r for r, d in enumerate(engine.order(other, candidates), 1)}
    other_name = "fusion" if ranking == LEARNED else "learned"

    # Session: earlier queries (not this one) and liked papers
    history = st.session_state.history
    if not history or history[-1][0] != query_input:
        history[:] = [h for h in history if h[0] != query_input][-5:] + [(query_input, qs.vec)]
    liked = st.session_state.liked
    prof = rerank.profile([v for _, v in history[:-1]], [engine.doc_emb[d] for d in liked])
    personal = use_session and prof is not None
    if personal or use_diversity:       # the badges now compare with the order before re-ranking
        other_rank, other_name = {d: r for r, d in enumerate(ranked, 1)}, ""
        order_score = main
        if personal:
            ranked, order_score = rerank.personalize(ranked, main, engine.doc_emb, prof)
        if use_diversity:
            ranked, _ = rerank.diversify(ranked, order_score, engine.doc_emb, k=top_k)
    ranked = ranked[:top_k]
    elapsed = time.time() - t_start

    # Result summary (shows what the query handling did)
    notes = [f"translated to: {english_query}"] if from_arabic else []
    if qs.expansions:
        notes.append("expanded " + ", ".join(f"{a.upper()} \u2192 {b}" for a, b in qs.expansions.items()))
    if qs.corrections:
        notes.append("corrected " + ", ".join(f"{a} \u2192 {b}" for a, b in qs.corrections.items()))
    note_html = f" ({'; '.join(notes)})" if notes else ""
    st.markdown(f"""
    <div class="results-meta">
        {ranking}{" + session" * personal}{" + diversity" * use_diversity}: top {len(ranked)} results in {elapsed:.2f}s for <b>"{html.escape(query_input)}"</b>{html.escape(note_html)}{html.escape(phrase_note)}
    </div>
    """, unsafe_allow_html=True)

    if use_session:
        if personal:
            seen = [f'"{html.escape(q)}"' for q, _ in history[:-1]] + ([f"{len(liked)} liked paper{'s' * (len(liked) > 1)}"] if liked else [])
            st.markdown(f'<div class="truth-note">Personalized from: {", ".join(seen)}</div>', unsafe_allow_html=True)
            st.button("Forget my session", on_click=forget_session)
        else:
            st.markdown('<div class="truth-note">No session yet: search for something else first, or press "More like this" '
                        'on a paper.</div>', unsafe_allow_html=True)

    truth = ranker.ground_truth(original)
    if truth:
        info, grades = truth
        hits = sum(d in grades for d in ranked)
        st.markdown(f"""<div class="truth-note">Evaluation query {info['id']} ({info['type']}).
        <b>{hits} of {len(ranked)}</b> results shown are relevant; sub-topics covered: {len({engine.sub_topics[d] for d in ranked if d in grades})}. The learned ranking here comes from the model trained
        without this query.</div>""", unsafe_allow_html=True)

    # Picture search: an extra section, it does not change the ranking of the papers
    if use_figures:
        found = load_figures().search(qs.shown if qs.corrections else english_query)
        with st.container(key="figures"):
            st.markdown('<div class="truth-note"><b>Matching figures</b> from the papers, found by how they look (CLIP) and by '
                        'their captions. The closest ones are always shown, even when none really fits.</div>', unsafe_allow_html=True)
            for row in (found[:3], found[3:]):
                for col, f in zip(st.columns(3), row):
                    col.image(images.path(f["file"]))
                    caption = f["caption"] if len(f["caption"]) <= 130 else f["caption"][:130].rsplit(" ", 1)[0] + " ..."
                    source = html.escape(engine.titles[f["doc"]])
                    col.markdown(f'<div class="figure-note">{html.escape(caption)}<br><a href="{engine.links[f["doc"]]}" '
                                 f'target="_blank">{source}</a>, page {f["page"]}</div>', unsafe_allow_html=True)

    # Render result cards
    for rank, d in enumerate(ranked, 1):
        link = engine.links[d]
        st.write("DEBUG LINK:", repr(link))
        words = [w for w in qs.tokens if w not in STOPWORDS] or qs.tokens
        snippet = su.highlight(su.make_snippet(engine.documents[d], words), words)
        direction, change = rank_change(rank, other_rank[d], other_name)
        verdict = ""        # stays on the line of the last badge: a blank line would make Markdown print "</div>"
        if truth:
            grade = truth[1].get(d, 0)
            verdict = f'<span class="badge-truth g{grade}">{["Not relevant", "Partly relevant", "Relevant"][grade]}</span>'

        st.markdown(f"""
        <div class="result-card">
            <div class="result-link-preview">{link}</div>
            <div class="result-title">
                <a href="{link}" target="_blank">{rank}. {html.escape(engine.titles[d])}</a>
            </div>
            <div class="result-snippet">{snippet}</div>
            <div>
                <span class="badge-topic">{html.escape(engine.sub_topics[d])}</span>
                <span class="badge-score">Score: {main[d]:.4f}</span>
                <span class="badge-change {direction}">{change}</span>
                <span class="badge-score">BM25: {qs.bm25[d]:.2f}</span>
                <span class="badge-score">Dense: {qs.dense[d]:.3f}</span>{verdict}
            </div>
        </div>
        """, unsafe_allow_html=True)

        st.button("\u2713 Liked" if d in liked else "More like this", key=f"like_{d}", on_click=like, args=(d,), disabled=d in liked)
        with st.expander("Why the learned ranker scored it this way"):
            st.markdown(explanation_html(ranker.explain(contributions[d], features[d]))
                        + f'<div class="why-foot">Learned score {learned[d]:.3f}. Bars show how far each feature moved the '
                          'score up or down from the average pair (TreeSHAP). The five largest are shown.</div>',
                        unsafe_allow_html=True)
        with st.expander("Read Full Document Text"):
            st.markdown(f'<div class="paper-full-text">{html.escape(engine.documents[d].strip())}</div>',
                        unsafe_allow_html=True)
