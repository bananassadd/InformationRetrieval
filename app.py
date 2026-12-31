import html
import time

import streamlit as st

import search_utils as su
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


def rank_change(here, there, other):
    """Badge text comparing this result's position with its position in the other ranking."""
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
if query_input and su.tokenize(query_input):
    t_start = time.time()
    qs = engine.analyse(query_input)
    phase1 = engine.phase1_scores(qs, mode)
    learned, contributions, features = ranker.score(qs)
    main, other = (learned, phase1) if ranking == LEARNED else (phase1, learned)

    candidates, phrase_note = engine.phrase_candidates(qs)
    ranked = engine.order(main, candidates)[:top_k]
    other_rank = {d: r for r, d in enumerate(engine.order(other, candidates), 1)}
    other_name = "fusion" if ranking == LEARNED else "learned"
    elapsed = time.time() - t_start

    # Result summary (shows what the query handling did)
    notes = []
    if qs.expansions:
        notes.append("expanded " + ", ".join(f"{a.upper()} \u2192 {b}" for a, b in qs.expansions.items()))
    if qs.corrections:
        notes.append("corrected " + ", ".join(f"{a} \u2192 {b}" for a, b in qs.corrections.items()))
    note_html = f" ({'; '.join(notes)})" if notes else ""
    st.markdown(f"""
    <div class="results-meta">
        {ranking}: top {len(ranked)} results in {elapsed:.2f}s for <b>"{html.escape(query_input)}"</b>{html.escape(note_html)}{html.escape(phrase_note)}
    </div>
    """, unsafe_allow_html=True)

    truth = ranker.ground_truth(query_input)
    if truth:
        info, grades = truth
        hits = sum(d in grades for d in ranked)
        st.markdown(f"""<div class="truth-note">Evaluation query {info['id']} ({info['type']}).
        <b>{hits} of {len(ranked)}</b> results shown are relevant. The learned ranking here comes from the model trained
        without this query.</div>""", unsafe_allow_html=True)

    # Render result cards
    for rank, d in enumerate(ranked, 1):
        link = engine.links[d]
        words = [w for w in qs.tokens if w not in STOPWORDS] or qs.tokens
        snippet = su.highlight(su.make_snippet(engine.documents[d], words), words)
        direction, change = rank_change(rank, other_rank[d], other_name)
        verdict = ""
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
                <span class="badge-score">Dense: {qs.dense[d]:.3f}</span>
                {verdict}
            </div>
        </div>
        """, unsafe_allow_html=True)

        with st.expander("Why the learned ranker scored it this way"):
            st.markdown(explanation_html(ranker.explain(contributions[d], features[d]))
                        + f'<div class="why-foot">Learned score {learned[d]:.3f}. Bars show how far each feature moved the '
                          'score up or down from the average pair (TreeSHAP). The five largest are shown.</div>',
                        unsafe_allow_html=True)
        with st.expander("Read Full Document Text"):
            st.markdown(f'<div class="paper-full-text">{html.escape(engine.documents[d].strip())}</div>',
                        unsafe_allow_html=True)
