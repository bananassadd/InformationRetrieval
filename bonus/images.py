"""Picture search: type words, get matching figures from the papers.

Two views of every figure are compared with the query:
  look     CLIP (clip-ViT-B-32) puts pictures and words in one space, so it can match what a figure looks like
  caption  the Phase 1 dense model (MiniLM) compares the query with the figure's caption and its paper's title
They are combined with reciprocal rank fusion, as in Phase 1.  Build the vectors with: python -m bonus.images
"""
import os

import numpy as np
import pandas as pd

import search_utils as su
from bonus.figures import FOLDER

CLIP = "sentence-transformers/clip-ViT-B-32"
REVISION = "327ab6726d33c0e22f920c83f2ff9e4bd38ca37f"
VECTORS = os.path.join(FOLDER, "vectors.npz")
METHODS = ["caption", "look", "both"]


def available():
    return os.path.exists(VECTORS)


def load_clip():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(CLIP, revision=REVISION)


class FigureSearch:
    def __init__(self, encoder, links):
        """encoder: the engine's MiniLM; links: arXiv link per document, to connect a figure to its paper."""
        self.table = pd.read_csv(os.path.join(FOLDER, "figures.csv"), dtype={"arxiv_id": str})
        with np.load(VECTORS) as v:
            self.look, self.caption = v["look"].astype(np.float32), v["caption"].astype(np.float32)
        if not len(self.table) == len(self.look) == len(self.caption):
            raise ValueError("figures.csv and vectors.npz do not match: run python -m bonus.images again")
        self.encoder, self.clip = encoder, load_clip()
        position = {link.rsplit("/abs/", 1)[1]: d for d, link in enumerate(links)}
        self.table["doc"] = [position.get(i, -1) for i in self.table["arxiv_id"]]

    def scores(self, query):
        words = lambda model: model.encode(query, normalize_embeddings=True, show_progress_bar=False)
        caption, look = self.caption @ words(self.encoder), self.look @ words(self.clip)
        return {"caption": caption, "look": look, "both": np.array(su.rrf(caption.tolist(), look.tolist(), k=60))}

    def search(self, query, k=6, method="both"):
        """The k best figures as dicts: file, caption, figure, page, doc."""
        best = np.argsort(-self.scores(query)[method], kind="stable")[:k]
        return self.table.iloc[best].to_dict("records")


def path(file):
    return os.path.join(FOLDER, file)


if __name__ == "__main__":
    from PIL import Image
    from sentence_transformers import SentenceTransformer

    from engine import CORPUS, MODEL_NAME
    table = pd.read_csv(os.path.join(FOLDER, "figures.csv"), dtype={"arxiv_id": str})
    papers = pd.read_csv(CORPUS)
    titles = {link.rsplit("/abs/", 1)[1]: t for link, t in zip(papers["arxiv_id"], papers["title"])}
    pictures = []
    for file in table["file"]:
        with Image.open(path(file)) as im:
            pictures.append(im.convert("RGB"))
    look = load_clip().encode(pictures, batch_size=32, normalize_embeddings=True, show_progress_bar=False)
    caption = SentenceTransformer(MODEL_NAME).encode([f"{c} {titles[i]}" for c, i in zip(table["caption"], table["arxiv_id"])],
                                                     normalize_embeddings=True, show_progress_bar=False)
    np.savez_compressed(VECTORS, look=look.astype(np.float16), caption=caption.astype(np.float16))
    print(f"{len(table)} figures, vectors {look.shape} and {caption.shape}")
