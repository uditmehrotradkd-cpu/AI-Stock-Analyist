from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Document:
    page_content: str
    metadata: dict = field(default_factory=dict)


def load_directory(path, extensions=(".md", ".txt")) -> list[Document]:
    docs = []
    for p in sorted(Path(path).rglob("*")):
        if p.is_file() and p.suffix.lower() in extensions:
            text = p.read_text(encoding="utf-8", errors="replace")
            docs.append(Document(text, {"source": p.name}))
    return docs
