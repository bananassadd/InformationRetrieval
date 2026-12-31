"""Cross-lingual search: an Arabic query is translated to English, then takes the normal route.

Translating the query (rather than only comparing multilingual embeddings) keeps BM25, all 21 ranking features and the
explanations working, because they all need English words. bonus/evaluate.py compares both approaches.
"""
import json
import os
import re

from ltr.data import EVAL

MODEL = "Helsinki-NLP/opus-mt-ar-en"
REVISION = "6e2ed5028f700114811bdd233f748e751bfae59a"     # the safetensors copy made by Hugging Face's conversion bot
ARABIC = re.compile(r"[\u0600-\u06FF\u0750-\u077F]")
MARKS = re.compile(r"[\u0610-\u061A\u064B-\u065F\u0670\u0640]")     # short vowels and the stretching character


def is_arabic(text):
    return bool(ARABIC.search(text))


def clean(text):
    """Drop vowel marks and unify the letter forms people type interchangeably (for comparing queries)."""
    text = re.sub("[أإآ]", "ا", MARKS.sub("", text)).replace("ى", "ي").replace("ة", "ه")
    return " ".join(text.split())


class Translator:
    def __init__(self):
        from transformers import MarianMTModel, MarianTokenizer
        self.tok = MarianTokenizer.from_pretrained(MODEL, revision=REVISION)
        self.model = MarianMTModel.from_pretrained(MODEL, revision=REVISION, use_safetensors=True).eval()

    def translate(self, text):
        import torch
        batch = self.tok([MARKS.sub("", text)], return_tensors="pt", truncation=True, max_length=128)
        with torch.no_grad():
            out = self.model.generate(**batch, num_beams=4, max_length=128)
        return self.tok.decode(out[0], skip_special_tokens=True).strip()


def load_queries():
    """{query id: Arabic version} for the evaluation queries that have one."""
    with open(os.path.join(EVAL, "queries_ar.json"), encoding="utf-8") as f:
        return json.load(f)
