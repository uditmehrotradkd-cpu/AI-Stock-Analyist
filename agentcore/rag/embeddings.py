"""Embedding models built from scratch.

* HashingTfidfEmbedder: sparse lexical TF-IDF (unigrams + bigrams) hashed into a fixed
  dense vector. No training needed beyond IDF statistics; strong for keyword search.
* BitNetEmbedder: mean-pooled hidden states of our own Transformer. Semantic quality
  depends on how well the model is trained.
"""

import math
import re
import zlib

import numpy as np

_WORD = re.compile(r"[a-z0-9]+(?:['.][a-z0-9]+)*")
_STOPWORDS = set(
    "a an and are as at be but by for from has have how i in is it its of on or that the this "
    "to was what when where which who why will with you your do does can me tell explain about".split()
)


def _stem(word: str) -> str:
    if len(word) > 4 and word.endswith("ies"):
        return word[:-3] + "y"
    if len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
        return word[:-1]
    return word


def tokenize_terms(text: str) -> list[str]:
    words = [_stem(w) for w in _WORD.findall(text.lower()) if w not in _STOPWORDS]
    return words + [f"{a}_{b}" for a, b in zip(words, words[1:])]


def _l2_normalize(m: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(m, axis=-1, keepdims=True)
    return m / np.maximum(norms, 1e-12)


class HashingTfidfEmbedder:
    kind = "hashing_tfidf"
    heading_weight = 3.0  # markdown headings say what a chunk is about

    def __init__(self, dim: int = 4096):
        self.dim = dim
        self.idf = np.ones(dim, dtype=np.float32)

    def _bucket(self, term: str) -> int:
        return zlib.crc32(term.encode("utf-8")) % self.dim

    def _counts(self, text: str) -> np.ndarray:
        v = np.zeros(self.dim, dtype=np.float32)
        for line in text.splitlines() or [text]:
            weight = self.heading_weight if line.lstrip().startswith("#") else 1.0
            for term in tokenize_terms(line):
                v[self._bucket(term)] += weight
        return v

    def fit(self, texts: list[str]) -> "HashingTfidfEmbedder":
        df = np.zeros(self.dim, dtype=np.float32)
        for t in texts:
            df[list({self._bucket(term) for term in tokenize_terms(t)})] += 1.0
        n = len(texts)
        self.idf = (np.log((1 + n) / (1 + df)) + 1.0).astype(np.float32)
        return self

    def _embed(self, text: str) -> np.ndarray:
        counts = self._counts(text)
        tf = np.where(counts > 0, 1.0 + np.log(np.maximum(counts, 1.0)), 0.0)
        return (tf * self.idf).astype(np.float32)

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return _l2_normalize(np.stack([self._embed(t) for t in texts]))

    def embed_query(self, text: str) -> np.ndarray:
        return _l2_normalize(self._embed(text)[None])[0]

    def state_dict(self) -> dict:
        return {"kind": self.kind, "dim": self.dim}

    def save_arrays(self) -> dict:
        return {"idf": self.idf}

    @classmethod
    def from_state(cls, state: dict, arrays: dict) -> "HashingTfidfEmbedder":
        e = cls(state["dim"])
        e.idf = arrays["idf"]
        return e


class BitNetEmbedder:
    kind = "bitnet"

    def __init__(self, model, tokenizer, max_tokens: int = 256):
        self.model = model
        self.tokenizer = tokenizer
        self.max_tokens = max_tokens

    def _embed(self, text: str) -> np.ndarray:
        import torch

        ids = self.tokenizer.encode(text, allow_special=False)[: self.max_tokens] or [self.tokenizer.eos_id]
        with torch.no_grad():
            h = self.model(torch.tensor([ids], device=self.model.device), return_hidden=True)
        return h[0].mean(dim=0).float().cpu().numpy()

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return _l2_normalize(np.stack([self._embed(t) for t in texts]))

    def embed_query(self, text: str) -> np.ndarray:
        return _l2_normalize(self._embed(text)[None])[0]


def cosine_scores(matrix: np.ndarray, query: np.ndarray) -> np.ndarray:
    if math.prod(matrix.shape) == 0:
        return np.zeros(0, dtype=np.float32)
    return matrix @ query
