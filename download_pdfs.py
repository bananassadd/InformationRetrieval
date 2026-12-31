"""Downloads the PDF of every paper in the corpus into pdfs/.   Usage: python download_pdfs.py [how many]

Safe to stop with Ctrl+C and start again: papers that are already there are skipped. arXiv asks for at least
3 seconds between requests, so please do not remove the pause.
"""
import os
import sys
import time

import pandas as pd
import requests

FOLDER, PAUSE = "pdfs", 3
os.makedirs(FOLDER, exist_ok=True)
ids = [link.rsplit("/abs/", 1)[1] for link in pd.read_csv("cleaned_arxiv_corpus.csv")["arxiv_id"].drop_duplicates()]
path = lambda i: os.path.join(FOLDER, i.replace("/", "_") + ".pdf")
missing = [i for i in ids if not os.path.exists(path(i))]
print(f"{len(ids) - len(missing)} of {len(ids)} papers are already downloaded.")
if len(sys.argv) > 1:
    missing = missing[:int(sys.argv[1])]

failed = []
try:
    for n, i in enumerate(missing, 1):
        try:
            r = requests.get(f"https://arxiv.org/pdf/{i}", headers={"User-Agent": "Python-urllib/3.0"}, timeout=60)
            r.raise_for_status()
            if not r.content.startswith(b"%PDF"):
                raise ValueError("arXiv did not send a PDF")
            with open(path(i) + ".part", "wb") as f:        # renamed only when complete
                f.write(r.content)
            os.replace(path(i) + ".part", path(i))
            print(f"[{n}/{len(missing)}] {i}  {len(r.content) / 1e6:.1f} MB", flush=True)
        except (requests.RequestException, ValueError) as e:
            failed.append(i)
            print(f"[{n}/{len(missing)}] {i}  FAILED: {e}", flush=True)
        time.sleep(PAUSE)
except KeyboardInterrupt:
    print("\nStopped. Run the same command to continue.")
if failed:
    print(f"{len(failed)} failed. Run the same command to try them again.")
print(f"{sum(os.path.exists(path(i)) for i in ids)} of {len(ids)} papers in {FOLDER}/")
