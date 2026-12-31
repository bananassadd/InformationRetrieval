"""Run with: python test_app.py   Searches through the real GUI code, without a browser."""
from streamlit.testing.v1 import AppTest

app = AppTest.from_file("app.py", default_timeout=120).run()
# an ordinary query (no relevance badge), an evaluation query, an Arabic query, one with no known word
for query in ["question answering datasets", "twitter sentiment analysis", "الترجمة الآلية", "zzzzqqq"]:
    for ranking in ["Learned ranking", "Phase 1 fusion ranking"]:
        app.text_input[0].set_value(query)
        app.session_state["ranking"] = ranking
        app.run()
        assert not app.exception, app.exception
        cards = [m.value for m in app.markdown if 'class="result-card"' in m.value]
        assert len(cards) == 10, (query, ranking, len(cards))
        # Markdown ends an HTML block at a blank line and then prints the remaining tags as text
        assert all(line.strip() for c in cards for line in c.strip().splitlines()), f"blank line in a card: {query}"
        print("PASS", ranking, "|", query.encode("ascii", "replace").decode())

from bonus import images
if images.available():
    app.toggle[2].set_value(True)
    for query in ["confusion matrix", "الترجمة الآلية", "confusoin matrix"]:
        app.text_input[0].set_value(query).run()
        assert not app.exception, app.exception
        notes = [m.value for m in app.markdown if 'class="figure-note"' in m.value]
        assert len(notes) == 6 and sum('class="result-card"' in m.value for m in app.markdown) == 10, (query, len(notes))
        assert query == "الترجمة الآلية" or "onfusion" in notes[0], notes[0]
        print("PASS figures |", query.encode("ascii", "replace").decode())
print("\nALL TESTS PASSED")
