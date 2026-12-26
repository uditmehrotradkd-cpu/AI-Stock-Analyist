"""Okapi BM25 keyword index (inverted index, from scratch) and reciprocal-rank-fusion
hybrid retrieval. BM25 scales to thousands of documents with tiny memory because it
stores only postings for the terms each document actually contains."""

import json
import math
from collections import Counter, defaultdict
from pathlib import Path

from ..chain.runnables import Runnable
from .documents import Document
from .embeddings import tokenize_terms


class BM25Index:
    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.docs: list[Document] = []
        self.doc_len: list[int] = []
        self.postings: dict[str, list[tuple[int, int]]] = defaultdict(list)

    def __len__(self):
        return len(self.docs)

    def add_documents(self, docs: list[Document]):
        for doc in docs:
            i = len(self.docs)
            terms = Counter(tokenize_terms(doc.page_content))
            self.docs.append(doc)
            self.doc_len.append(sum(terms.values()))
            for term, tf in terms.items():
                self.postings[term].append((i, tf))

    def search(self, query: str, k: int = 4, filter: dict | None = None) -> list[tuple[Document, float]]:
        n = len(self.docs)
        if not n:
            return []
        avg_len = sum(self.doc_len) / n
        scores: dict[int, float] = defaultdict(float)
        for term in set(tokenize_terms(query)):
            postings = self.postings.get(term)
            if not postings:
                continue
            idf = math.log(1 + (n - len(postings) + 0.5) / (len(postings) + 0.5))
            for i, tf in postings:
                norm = tf + self.k1 * (1 - self.b + self.b * self.doc_len[i] / avg_len)
                scores[i] += idf * tf * (self.k1 + 1) / norm
        ranked = sorted(scores.items(), key=lambda kv: -kv[1])
        out = []
        for i, score in ranked:
            doc = self.docs[i]
            if filter and any(doc.metadata.get(key) != val for key, val in filter.items()):
                continue
            out.append((doc, score))
            if len(out) >= k:
                break
        return out

    def as_retriever(self, k: int = 4, filter: dict | None = None) -> "BM25Retriever":
        return BM25Retriever(self, k, filter)

    def save(self, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        data = {"k1": self.k1, "b": self.b,
                "docs": [{"page_content": d.page_content, "metadata": d.metadata} for d in self.docs]}
        Path(path).write_text(json.dumps(data), encoding="utf-8")

    @classmethod
    def load(cls, path) -> "BM25Index":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        index = cls(data["k1"], data["b"])
        index.add_documents([Document(d["page_content"], d["metadata"]) for d in data["docs"]])
        return index


class BM25Retriever(Runnable):
    def __init__(self, index: BM25Index, k: int = 4, filter: dict | None = None):
        self.index, self.k, self.filter = index, k, filter

    def invoke(self, input, config=None) -> list[Document]:
        return [d for d, _ in self.index.search(str(input), self.k, self.filter)]


class HybridRetriever(Runnable):
    """Fuse several retrievers with Reciprocal Rank Fusion: score(d) = sum 1 / (c + rank).
    Ties keep the order of ``retrievers``, so list the most trusted source first."""

    def __init__(self, retrievers: list, k: int = 4, c: int = 60):
        self.retrievers, self.k, self.c = retrievers, k, c

    def invoke(self, input, config=None) -> list[Document]:
        scores: dict[tuple, float] = {}
        docs: dict[tuple, Document] = {}
        for retriever in self.retrievers:
            for rank, doc in enumerate(retriever.invoke(input, config)):
                key = (doc.page_content, json.dumps(doc.metadata, sort_keys=True, default=str))
                docs.setdefault(key, doc)
                scores[key] = scores.get(key, 0.0) + 1.0 / (self.c + rank + 1)
        ranked = sorted(scores, key=lambda key: -scores[key])  # stable: earlier retrievers win ties
        return [docs[key] for key in ranked[: self.k]]
