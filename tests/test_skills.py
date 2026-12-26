import json
import textwrap
from pathlib import Path

import pytest

from agentcore.rag import BM25Index, Document, HybridRetriever
from agentcore.skills import SkillRegistry, make_skill_tools, run_skill_script, skill_documents
from agentcore.skills.runner import args_to_argv

VENDORED = Path(__file__).resolve().parent.parent / "third_party" / "claude-trading-skills"


def write(path: Path, text: str):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(textwrap.dedent(text).lstrip(), encoding="utf-8")


@pytest.fixture
def skills_root(tmp_path):
    write(tmp_path / "skills" / "echo-skill" / "SKILL.md", """
        ---
        name: echo-skill
        description: Echo arguments back. Use when testing script execution.
        ---
        # Echo

        ## Overview
        Prints its arguments.

        ```bash
        # not a heading
        python echo_skill.py --word hi
        ```

        ## Workflow
        Run the script.
        """)
    write(tmp_path / "skills" / "echo-skill" / "scripts" / "echo_skill.py", """
        import sys
        if __name__ == "__main__":
            print("ARGS", " ".join(sys.argv[1:]))
        """)
    write(tmp_path / "skills" / "echo-skill" / "scripts" / "_helper.py", "X = 1\n")
    write(tmp_path / "skills" / "echo-skill" / "references" / "guide.md", "# Guide\nKelly criterion details.\n")
    write(tmp_path / "skills" / "breadth-skill" / "SKILL.md", """
        ---
        name: breadth-skill
        description: Score market breadth participation from public CSV data.
        ---
        Body.
        """)
    write(tmp_path / "skills-index.yaml", """
        skills:
        - id: breadth-skill
          category: market-regime
          integrations:
          - id: fmp
            type: market_data
            requirement: required
            note: FMP API key
        """)
    write(tmp_path / "workflows" / "daily.yaml", """
        id: daily
        display_name: Daily Check
        cadence: daily
        when_to_run: Before the open.
        steps:
          - step: 1
            name: Breadth
            skill: breadth-skill
            decision_gate: true
        """)
    return tmp_path


def test_registry_parses_skills_index_and_workflows(skills_root):
    reg = SkillRegistry(skills_root)
    assert set(reg.skills) == {"echo-skill", "breadth-skill"}
    echo, breadth = reg.get("Echo Skill"), reg.get("breadth_skill")
    assert [p.name for p in echo.scripts] == ["echo_skill.py"]  # private helpers hidden
    assert echo.headings() == ["Echo", "Overview", "Workflow"]  # code comments are not headings
    assert echo.section("workflow") == "Run the script."
    assert not echo.needs_api and breadth.needs_api and breadth.category == "market-regime"
    assert reg.find("market breadth participation", k=1)[0][0].id == "breadth-skill"
    assert "[decision gate]" in reg.workflows["daily"].describe()
    with pytest.raises(KeyError, match="did you mean"):
        reg.get("breadth checker")
    sources = {d.metadata["source"] for d in skill_documents(reg)}
    assert {"echo-skill/SKILL.md", "echo-skill/references/guide.md", "workflows/daily.yaml"} <= sources


def test_run_skill_script_passes_flags_and_rejects_unknown_scripts(skills_root):
    reg = SkillRegistry(skills_root)
    out = run_skill_script(reg.get("echo-skill"), args={"word": "hi", "dry_run": True, "skip": False})
    assert out["returncode"] == 0 and "ARGS --word hi --dry-run" in out["stdout"]
    with pytest.raises(ValueError, match="no script"):
        run_skill_script(reg.get("echo-skill"), script="../../evil")
    with pytest.raises(ValueError, match="instructions-only"):
        run_skill_script(reg.get("breadth-skill"))
    assert args_to_argv(["--a", 1]) == ["--a", "1"]


def test_skill_tools(skills_root):
    tools = {t.name: t for t in make_skill_tools(SkillRegistry(skills_root))}
    assert json.loads(tools["find_skill"].run({"query": "echo arguments"}))["skills"][0]["name"] == "echo-skill"
    info = json.loads(tools["read_skill"].run({"name": "echo-skill"}))
    assert info["scripts"] == ["echo_skill.py"] and info["text"].startswith("Prints its arguments.")
    assert "position_size" not in tools


def test_bm25_and_rank_fusion():
    index = BM25Index()
    index.add_documents([Document("kelly criterion sizing", {"id": 1}), Document("market breadth", {"id": 2}),
                         Document("kelly kelly kelly bet sizing formula", {"id": 3})])
    hits = index.search("kelly criterion", k=2)
    assert hits[0][0].metadata["id"] == 1 and len(hits) == 2
    assert index.search("unrelated words") == []

    class Fixed:
        def __init__(self, docs):
            self.docs = docs

        def invoke(self, q, config=None):
            return self.docs

    a, b, c = Document("a"), Document("b"), Document("c")
    fused = HybridRetriever([Fixed([a, b]), Fixed([b, c])], k=3).invoke("q")
    assert fused == [b, a, c]  # b appears in both lists


@pytest.mark.skipif(not (VENDORED / "skills" / "position-sizer").exists(), reason="skills library not vendored")
def test_vendored_position_sizer_tool():
    tools = {t.name: t for t in make_skill_tools(SkillRegistry(VENDORED))}
    out = json.loads(tools["position_size"].run({"account_size": 50000, "entry": 100, "stop": 95}))
    assert out["shares"] == 100 and out["risk_dollars"] == 500.0
