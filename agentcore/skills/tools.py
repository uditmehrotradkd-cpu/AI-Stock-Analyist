import importlib.util
import sys
from pathlib import Path

from ..rag.documents import Document
from ..tools.base import Tool, tool
from .registry import SkillRegistry, first_sentence
from .runner import run_skill_script

_MODULES: dict[Path, object] = {}


def load_script_module(path: Path):
    """Import a skill script as a module (cached) so pure functions can be called in-process."""
    path = Path(path).resolve()
    if path not in _MODULES:
        name = f"_skill_{path.parent.parent.name.replace('-', '_')}_{path.stem}"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module  # dataclasses look the module up while it executes
        sys.path.insert(0, str(path.parent))
        try:
            spec.loader.exec_module(module)
        finally:
            sys.path.remove(str(path.parent))
        _MODULES[path] = module
    return _MODULES[path]


def skill_documents(registry: SkillRegistry) -> list[Document]:
    """SKILL.md files, reference docs and workflow manifests as documents for RAG."""
    docs = []
    for s in registry.skills.values():
        docs.append(Document(f"# {s.display_name}\n{s.description}\n\n{s.body}",
                             {"source": f"{s.id}/SKILL.md", "skill": s.id, "kind": "skill"}))
        for ref in s.references:
            docs.append(Document(ref.read_text(encoding="utf-8", errors="replace"),
                                 {"source": f"{s.id}/{ref.relative_to(s.path).as_posix()}", "skill": s.id,
                                  "kind": "reference"}))
    for wf in registry.workflows.values():
        docs.append(Document(f"# Workflow {wf.display_name}\n{wf.describe()}",
                             {"source": f"workflows/{wf.path.name}", "kind": "workflow"}))
    return docs


def make_skill_tools(registry: SkillRegistry, output_dir=None) -> list[Tool]:
    @tool
    def find_skill(query: str) -> dict:
        """Find the trading skills (expert workflows) that match a task."""
        return {"skills": [{"name": s.id, "about": s.short_description, "needs_api": s.needs_api}
                           for s, _ in registry.find(query, k=3)]}

    @tool
    def read_skill(name: str, section: str = "") -> dict:
        """Read a skill's instructions; optionally a section such as Workflow."""
        s = registry.get(name)
        text = s.section(section) if section else (s.section("Overview") or s.body)
        return {
            "name": s.id,
            "description": first_sentence(s.description, 200),
            "needs_api": s.needs_api,
            "requires": s.requirements,
            "scripts": [p.name for p in s.scripts],
            "sections": s.headings()[1:6],
            "text": " ".join(text.split())[:250] if text else f"no section matching {section!r}",
        }

    @tool
    def run_skill(name: str, script: str = "", args: dict = None) -> dict:
        """Run a skill's script with CLI arguments given as a JSON object."""
        return run_skill_script(registry.get(name), script or None, args or {}, output_dir=output_dir)

    tools = [find_skill, read_skill, run_skill]
    if "position-sizer" in registry.skills:
        sizer = registry.get("position-sizer")

        @tool
        def position_size(account_size: float, entry: float, stop: float, risk_pct: float = 1.0,
                          max_position_pct: float = 0.0) -> dict:
            """Shares to buy so a stop-out loses only risk_pct of the account."""
            m = load_script_module(sizer.path / "scripts" / "position_sizer.py")
            r = m.calculate_position(m.SizingParameters(
                account_size=account_size, entry_price=entry, stop_price=stop, risk_pct=risk_pct,
                max_position_pct=max_position_pct or None))
            return {"shares": r["final_recommended_shares"], "position_value": r["final_position_value"],
                    "risk_dollars": r["final_risk_dollars"], "risk_pct": r["final_risk_pct"],
                    "risk_per_share": round(entry - stop, 2), "binding_constraint": r.get("binding_constraint")}

        tools.append(position_size)
    return tools
