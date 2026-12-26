"""Skills: packaged expert workflows (SKILL.md instructions + references + scripts),
compatible with the Claude Skills format. The agent discovers them with ``find_skill``,
reads instructions with ``read_skill`` (progressive disclosure) and executes their
scripts with ``run_skill``."""

from .registry import Skill, SkillRegistry, Workflow
from .runner import run_skill_script
from .tools import make_skill_tools, skill_documents

__all__ = ["Skill", "SkillRegistry", "Workflow", "run_skill_script", "make_skill_tools", "skill_documents"]
