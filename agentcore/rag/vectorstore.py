import json
from pathlib import Path

import numpy as np

from ..chain.runnables import Runnable
from .documents import Document
from .embeddings import HashingTfidfEmbedder, cosine_scores


class VectorStore:
    """In-memory vector index with cosine similarity search and disk persistence."""

    def __init__(self, embedder=None):
        self.embedder = embedder or HashingTfidfEmbedder()
        self.docs: list[Document] = []
        self.matrix = np.zeros((0, 0), dtype=np.float32)

    def __len__(self):
        return len(self.docs)

    def add_documents(self, docs: list[Document]):
        self.docs.extend(docs)
        if hasattr(self.embedder, "fit"):
            # corpus statistics (IDF) change with every addition, so re-embed everything
            texts = [d.page_content for d in self.docs]
            self.embedder.fit(texts)
            self.matrix = self.embedder.embed_documents(texts)
        else:
            new = self.embedder.embed_documents([d.page_content for d in docs])
            self.matrix = new if self.matrix.size == 0 else np.vstack([self.matrix, new])

    def add_texts(self, texts: list[str], metadatas: list[dict] | None = None):
        metadatas = metadatas or [{} for _ in texts]
        self.add_documents([Document(t, m) for t, m in zip(texts, metadatas)])

    def similarity_search_with_score(self, query: str, k: int = 4, filter: dict | None = None):
        if not self.docs:
            return []
        scores = cosine_scores(self.matrix, self.embedder.embed_query(query))
        results = []
        for i in np.argsort(-scores):
            doc = self.docs[i]
            if filter and any(doc.metadata.get(key) != val for key, val in filter.items()):
                continue
            results.append((doc, float(scores[i])))
            if len(results) >= k:
                break
        return results

    def similarity_search(self, query: str, k: int = 4, filter: dict | None = None) -> list[Document]:
        return [d for d, _ in self.similarity_search_with_score(query, k, filter)]

    def as_retriever(self, k: int = 4, min_score: float = 0.0, filter: dict | None = None) -> "Retriever":
        return Retriever(self, k, min_score, filter)

    def save(self, directory):
        d = Path(directory)
        d.mkdir(parents=True, exist_ok=True)
        docs = [{"page_content": doc.page_content, "metadata": doc.metadata} for doc in self.docs]
        (d / "docs.json").write_text(json.dumps(docs, indent=1), encoding="utf-8")
        arrays = {"matrix": self.matrix}
        meta = {"embedder": {"kind": getattr(self.embedder, "kind", "custom")}}
        if isinstance(self.embedder, HashingTfidfEmbedder):
            meta["embedder"] = self.embedder.state_dict()
            arrays.update(self.embedder.save_arrays())
        np.savez(d / "index.npz", **arrays)
        (d / "meta.json").write_text(json.dumps(meta), encoding="utf-8")

    @classmethod
    def load(cls, directory, embedder=None) -> "VectorStore":
        d = Path(directory)
        meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
        arrays = dict(np.load(d / "index.npz"))
        if embedder is None:
            if meta["embedder"]["kind"] != HashingTfidfEmbedder.kind:
                raise ValueError("pass the embedder used to build this store")
            embedder = HashingTfidfEmbedder.from_state(meta["embedder"], arrays)
        store = cls(embedder)
        store.docs = [Document(x["page_content"], x["metadata"]) for x in
                      json.loads((d / "docs.json").read_text(encoding="utf-8"))]
        store.matrix = arrays["matrix"]
        return store


class Retriever(Runnable):
    def __init__(self, store: VectorStore, k: int = 4, min_score: float = 0.0, filter: dict | None = None):
        self.store, self.k, self.min_score, self.filter = store, k, min_score, filter

    def invoke(self, input, config=None) -> list[Document]:
        hits = self.store.similarity_search_with_score(str(input), self.k, self.filter)
        return [doc for doc, score in hits if score >= self.min_score]


def format_docs(docs: list[Document]) -> str:
    return "\n\n".join(f"[{d.metadata.get('source', i)}] {d.page_content}" for i, d in enumerate(docs))
