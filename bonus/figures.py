"""Cuts every numbered figure and its caption out of the PDFs in pdfs/ (run download_pdfs.py first).

Usage: python -m bonus.figures      writes figures/*.webp and figures/figures.csv

Many figures are drawings, not embedded pictures, so extracting images from the PDF misses them. Instead we find
the caption ("Figure 3: ..."), take the graphics directly above it (or below it when there are none), and render
that part of the page.
"""
import os
import re
from concurrent.futures import ProcessPoolExecutor

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PDFS, FOLDER = os.path.join(ROOT, "pdfs"), os.path.join(ROOT, "figures")
CAPTION = re.compile(r"^\s*(?:Figure|Fig\.?|FIGURE|FIG\.?)\s*(\d+)\s*[:.|\u2014\u2013-]\s*\S")
WIDTH, MIN_SIDE = 640, 40           # saved width in pixels; smallest figure side in PDF points


def region(caption, blocks, graphics, page):
    """The rectangle of the figure that belongs to this caption, or None."""
    import pymupdf
    overlaps = lambda r: min(r.x1, caption.x1) - max(r.x0, caption.x0) > 0.3 * min(r.width, caption.width)
    inside = lambda r: any((r & g).get_area() > 0.6 * r.get_area() for g in graphics if not (r & g).is_empty)
    # paragraphs and other captions end the search; short labels belong to the figure
    walls = [r for r, text in blocks if r != caption and overlaps(r) and not inside(r)
             and (len(text.split()) > 15 or CAPTION.match(text))]
    above = max([w.y1 for w in walls if w.y1 <= caption.y0 + 3] + [page.y0 + 20])
    below = min([w.y0 for w in walls if w.y0 >= caption.y1 - 3] + [page.y1 - 20])
    for top, bottom in ((above, caption.y0), (caption.y1, below)):
        parts = [g for g in graphics if overlaps(g) and g.y0 >= top - 8 and g.y1 <= bottom + 8]
        if not parts:
            continue
        box = pymupdf.Rect(parts[0])
        for g in parts[1:]:
            box |= g
        for r, _ in blocks:         # axis names and labels around the drawing
            if r != caption and r.y0 >= top - 2 and r.y1 <= bottom + 2 and not (r & (box + (-15, -15, 15, 15))).is_empty:
                box |= r
        box = pymupdf.Rect(box.x0 - 4, max(box.y0 - 4, top), box.x1 + 4, min(box.y1 + 4, bottom)) & page
        if box.width >= MIN_SIDE and box.height >= MIN_SIDE:
            return box
    return None


def extract(arxiv_id):
    import pymupdf
    from PIL import Image
    pymupdf.TOOLS.mupdf_display_errors(False)
    name, rows, seen = arxiv_id.replace("/", "_"), [], set()
    try:
        with pymupdf.open(os.path.join(PDFS, name + ".pdf")) as pdf:
            for page in pdf:
                blocks = [(pymupdf.Rect(b[:4]), " ".join(b[4].split())) for b in page.get_text("blocks") if b[6] == 0]
                captions = [(r, t, CAPTION.match(t).group(1)) for r, t in blocks if CAPTION.match(t)]
                if not captions:
                    continue
                graphics = [pymupdf.Rect(i["bbox"]) for i in page.get_image_info()]
                drawings = page.get_drawings()
                if len(drawings) < 20000:
                    graphics += page.cluster_drawings(drawings=drawings, x_tolerance=8, y_tolerance=8)
                graphics = [g & page.rect for g in graphics if g.width > 5 and g.height > 5 and g.height < 0.9 * page.rect.height]
                for r, text, number in captions:
                    box = None if number in seen else region(r, blocks, graphics, page.rect)
                    if box is None:
                        continue
                    seen.add(number)
                    zoom = min(WIDTH / box.width, 3)
                    pix = page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), clip=box)
                    file = f"{name}_{number}.webp"
                    Image.frombytes("RGB", (pix.width, pix.height), pix.samples).save(os.path.join(FOLDER, file), quality=70)
                    rows.append((arxiv_id, int(number), page.number + 1, file, text[:600]))
    except Exception as e:          # one damaged PDF must not stop the run
        print(f"{arxiv_id}: {type(e).__name__}: {e}")
    return rows


if __name__ == "__main__":
    os.makedirs(FOLDER, exist_ok=True)
    links = pd.read_csv(os.path.join(ROOT, "cleaned_arxiv_corpus.csv"))["arxiv_id"].drop_duplicates()
    ids = [link.rsplit("/abs/", 1)[1] for link in links]
    with ProcessPoolExecutor(min(8, os.cpu_count() or 1)) as pool:
        rows = [row for found in pool.map(extract, ids, chunksize=4) for row in found]
    table = pd.DataFrame(rows, columns=["arxiv_id", "figure", "page", "file", "caption"])
    table.to_csv(os.path.join(FOLDER, "figures.csv"), index=False)
    print(f"{len(table)} figures from {table.arxiv_id.nunique()} of {len(ids)} papers")
