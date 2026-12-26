import re

from .documents import Document


class RecursiveTextSplitter:
    """Split on paragraphs, then lines, sentences, words and finally characters until
    pieces fit ``chunk_size``; adjacent chunks share ``chunk_overlap`` characters."""

    def __init__(self, chunk_size: int = 500, chunk_overlap: int = 80, separators=None):
        if chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size")
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.separators = separators or ["\n\n", "\n", ". ", " ", ""]

    def _split(self, text: str, separators: list[str]) -> list[str]:
        if len(text) <= self.chunk_size:
            return [text]
        sep = next(s for s in separators if s == "" or s in text)
        if sep == "":
            return [text[i : i + self.chunk_size] for i in range(0, len(text), self.chunk_size)]
        parts = text.split(sep)
        parts = [p + sep for p in parts[:-1]] + [parts[-1]]
        rest = separators[separators.index(sep) + 1 :]
        out = []
        for p in parts:
            out.extend(self._split(p, rest) if len(p) > self.chunk_size else [p])
        return out

    def split_text(self, text: str) -> list[str]:
        chunks, current = [], ""
        for piece in self._split(text, self.separators):
            if len(current) + len(piece) <= self.chunk_size:
                current += piece
                continue
            if current.strip():
                chunks.append(current.strip())
            tail = current[-self.chunk_overlap :] if self.chunk_overlap else ""
            boundary = re.search(r"\s", tail)
            tail = tail[boundary.end() :] if boundary else ""  # start the overlap on a word boundary
            current = tail + piece if len(tail) + len(piece) <= self.chunk_size else piece
        if current.strip():
            chunks.append(current.strip())
        return chunks

    def split_documents(self, docs: list[Document]) -> list[Document]:
        out = []
        for doc in docs:
            for i, chunk in enumerate(self.split_text(doc.page_content)):
                out.append(Document(chunk, {**doc.metadata, "chunk": i}))
        return out
