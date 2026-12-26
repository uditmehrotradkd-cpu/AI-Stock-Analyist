"""Wires the pieces together: default paths, tools, knowledge stores, skills and agent."""

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from .agent.react import ReActAgent
from .rag import BM25Index, HybridRetriever, RecursiveTextSplitter, VectorStore, load_directory
from .tools import calculator, make_knowledge_tool, make_stock_tools

ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class Paths:
    root: Path = ROOT

    @property
    def prices(self) -> Path:
        return self.root / "data" / "prices"

    @property
    def knowledge(self) -> Path:
        return self.root / "data" / "knowledge"

    @property
    def corpus(self) -> Path:
        return self.root / "data" / "corpus"

    @property
    def sft(self) -> Path:
        return self.root / "data" / "sft" / "agent.jsonl"

    @property
    def store(self) -> Path:
        return self.root / "stores" / "knowledge"

    @property
    def skills_root(self) -> Path:
        return self.root / "third_party" / "claude-trading-skills"

    @property
    def skills_index(self) -> Path:
        return self.root / "stores" / "skills_bm25.json"

    @property
    def reports(self) -> Path:
        return self.root / "reports"

    @property
    def tokenizer(self) -> Path:
        return self.root / "checkpoints" / "tokenizer.json"

    @property
    def model(self) -> Path:
        return self.root / "checkpoints" / "model.pt"


@lru_cache(maxsize=4)
def load_skills(skills_root: Path):
    from .skills import SkillRegistry

    return SkillRegistry(skills_root) if (skills_root / "skills").is_dir() else None


def build_store(paths: Paths, chunk_size: int = 400, chunk_overlap: int = 60) -> VectorStore:
    """Index the curated knowledge base (TF-IDF) and the skills library (BM25)."""
    docs = RecursiveTextSplitter(chunk_size, chunk_overlap).split_documents(load_directory(paths.knowledge))
    store = VectorStore()
    store.add_documents(docs)
    store.save(paths.store)
    registry = load_skills(paths.skills_root)
    if registry is not None:
        from .skills import skill_documents

        index = BM25Index()
        index.add_documents(RecursiveTextSplitter(800, 100).split_documents(skill_documents(registry)))
        index.save(paths.skills_index)
    return store


def build_retriever(paths: Paths, k: int = 2):
    """Curated definitions first (if relevant), fused with the skills library via RRF."""
    retrievers = []
    if (paths.store / "meta.json").exists():
        retrievers.append(VectorStore.load(paths.store).as_retriever(k=k, min_score=0.15))
    if paths.skills_index.exists():
        retrievers.append(BM25Index.load(paths.skills_index).as_retriever(k=k))
    if not retrievers:
        return None
    return retrievers[0] if len(retrievers) == 1 else HybridRetriever(retrievers, k=k)


def build_tools(paths: Paths, k: int = 2):
    tools = [calculator, *make_stock_tools(paths.prices)]
    retriever = build_retriever(paths, k)
    if retriever is not None:
        tools.append(make_knowledge_tool(retriever))
    registry = load_skills(paths.skills_root)
    if registry is not None:
        from .skills import make_skill_tools

        tools += make_skill_tools(registry, output_dir=paths.reports / "skills")
    return tools


def build_agent(llm, paths: Paths | None = None, **kwargs) -> ReActAgent:
    return ReActAgent(llm, build_tools(paths or Paths()), **kwargs)
