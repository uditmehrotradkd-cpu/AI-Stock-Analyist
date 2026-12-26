import re
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from ..rag.bm25 import BM25Index
from ..rag.documents import Document

# integration types that need an external data provider / API key / broker
EXTERNAL_TYPES = {"market_data", "web", "broker", "screener"}
_HEADING = re.compile(r"^(#{1,6})\s+(.*)$", re.M)


def parse_skill_md(text: str) -> tuple[dict, str]:
    """Split ``---\\nyaml\\n---\\nbody`` into (frontmatter, body)."""
    if text.startswith("---"):
        parts = text.split("---", 2)
        if len(parts) == 3:
            return yaml.safe_load(parts[1]) or {}, parts[2].lstrip()
    return {}, text


def first_sentence(text: str, limit: int = 160) -> str:
    text = re.sub(r"\s+", " ", text).strip()
    m = re.search(r"(.+?[.!?])(\s|$)", text)
    s = m.group(1) if m else text
    return s if len(s) <= limit else s[: limit - 3].rstrip() + "..."


@dataclass
class Skill:
    id: str
    description: str
    path: Path
    body: str
    display_name: str = ""
    category: str = ""
    summary: str = ""
    status: str = ""
    integrations: list = field(default_factory=list)
    inputs: list = field(default_factory=list)
    outputs: list = field(default_factory=list)

    @property
    def short_description(self) -> str:
        return first_sentence(self.description)

    @property
    def requirements(self) -> list[str]:
        return [f"{i.get('type')}: {i.get('note') or i.get('id')}" for i in self.integrations
                if i.get("requirement") == "required" and i.get("type") in EXTERNAL_TYPES]

    @property
    def needs_api(self) -> bool:
        return bool(self.requirements)

    @property
    def scripts(self) -> list[Path]:
        d = self.path / "scripts"
        if not d.is_dir():
            return []
        return sorted(p for p in d.glob("*.py")
                      if not p.name.startswith(("_", "test_", "conftest")))

    @property
    def references(self) -> list[Path]:
        d = self.path / "references"
        return sorted(d.rglob("*.md")) if d.is_dir() else []

    def _masked_body(self) -> str:
        """Body with '#' at the start of fenced-code lines blanked, so comments aren't headings."""
        out, in_fence = [], False
        for line in self.body.splitlines(keepends=True):
            if line.lstrip().startswith("```"):
                in_fence = not in_fence
            elif in_fence and line.startswith("#"):
                line = " " + line[1:]
            out.append(line)
        return "".join(out)

    def headings(self) -> list[str]:
        return [m.group(2).strip() for m in _HEADING.finditer(self._masked_body())]

    def section(self, title: str) -> str:
        """Text of the first section whose heading contains ``title`` (case-insensitive)."""
        matches = list(_HEADING.finditer(self._masked_body()))
        for i, m in enumerate(matches):
            if title.lower() in m.group(2).lower():
                level = len(m.group(1))
                end = len(self.body)
                for n in matches[i + 1:]:
                    if len(n.group(1)) <= level:
                        end = n.start()
                        break
                return self.body[m.end(): end].strip()
        return ""


@dataclass
class Workflow:
    id: str
    display_name: str
    cadence: str
    when_to_run: str
    required_skills: list
    optional_skills: list
    steps: list
    path: Path

    def describe(self) -> str:
        lines = [f"{self.display_name} ({self.cadence}): {' '.join(self.when_to_run.split())}"]
        for s in self.steps:
            gate = " [decision gate]" if s.get("decision_gate") else ""
            lines.append(f"  {s.get('step')}. {s.get('name')} -> {s.get('skill')}{gate}")
        return "\n".join(lines)


def normalize_name(name: str) -> str:
    return re.sub(r"[\s_]+", "-", name.strip().lower())


class SkillRegistry:
    def __init__(self, root):
        self.root = Path(root)
        self.skills: dict[str, Skill] = {}
        self.workflows: dict[str, Workflow] = {}
        index_path = self.root / "skills-index.yaml"
        meta = {}
        if index_path.exists():
            data = yaml.safe_load(index_path.read_text(encoding="utf-8")) or {}
            meta = {s["id"]: s for s in data.get("skills", [])}
        for md in sorted((self.root / "skills").glob("*/SKILL.md")):
            front, body = parse_skill_md(md.read_text(encoding="utf-8", errors="replace"))
            sid = front.get("name") or md.parent.name
            m = meta.get(sid, {})
            self.skills[sid] = Skill(
                id=sid, description=str(front.get("description", "")).strip(), path=md.parent, body=body,
                display_name=m.get("display_name", sid), category=m.get("category", ""),
                summary=m.get("summary", ""), status=m.get("status", ""),
                integrations=m.get("integrations", []) or [], inputs=m.get("inputs", []) or [],
                outputs=m.get("outputs", []) or [],
            )
        for wf in sorted((self.root / "workflows").glob("*.yaml")):
            d = yaml.safe_load(wf.read_text(encoding="utf-8")) or {}
            if "id" in d:
                self.workflows[d["id"]] = Workflow(
                    d["id"], d.get("display_name", d["id"]), d.get("cadence", ""), d.get("when_to_run", ""),
                    d.get("required_skills", []) or [], d.get("optional_skills", []) or [],
                    d.get("steps", []) or [], wf)
        self._router = BM25Index()
        self._router.add_documents([
            Document(f"{s.id.replace('-', ' ')} {s.display_name} {s.description} {s.summary} {s.category}",
                     {"id": s.id}) for s in self.skills.values()])

    def __len__(self):
        return len(self.skills)

    def get(self, name: str) -> Skill:
        key = normalize_name(name)
        for candidate in (key, key.removesuffix("-skill")):
            if candidate in self.skills:
                return self.skills[candidate]
        suggestions = [s.id for s, _ in self.find(name, k=3)]
        raise KeyError(f"unknown skill {name!r}; did you mean: {', '.join(suggestions) or 'none'}")

    def find(self, query: str, k: int = 3) -> list[tuple[Skill, float]]:
        return [(self.skills[d.metadata["id"]], score) for d, score in self._router.search(query, k)]

    def list(self, category: str | None = None, no_api: bool = False) -> list[Skill]:
        out = [s for s in self.skills.values() if category in (None, s.category)]
        return [s for s in out if not s.needs_api] if no_api else out

    @property
    def categories(self) -> list[str]:
        return sorted({s.category for s in self.skills.values() if s.category})
