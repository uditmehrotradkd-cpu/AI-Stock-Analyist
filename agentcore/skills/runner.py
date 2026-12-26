"""Run a skill's helper script in a subprocess (scripts expect to be run as CLIs)."""

import os
import shlex
import subprocess
import sys
from pathlib import Path

from .registry import Skill


def args_to_argv(args) -> list[str]:
    """{"account_size": 1e5, "fractional": True} -> ["--account-size", "100000.0", "--fractional"]."""
    if args is None or args == "":
        return []
    if isinstance(args, str):
        return shlex.split(args, posix=os.name != "nt")
    if isinstance(args, (list, tuple)):
        return [str(a) for a in args]
    argv = []
    for key, value in args.items():
        flag = key if key.startswith("-") else "--" + key.replace("_", "-")
        if value is True:
            argv.append(flag)
        elif value in (False, None):
            continue
        elif isinstance(value, (list, tuple)):
            argv += [flag, *map(str, value)]
        else:
            argv += [flag, str(value)]
    return argv


def pick_script(skill: Skill, script: str | None = None) -> Path:
    scripts = skill.scripts
    if not scripts:
        raise ValueError(f"skill {skill.id} has no scripts; it is an instructions-only skill (use read_skill)")
    if script:
        name = Path(script).name
        name = name if name.endswith(".py") else name + ".py"
        for p in scripts:
            if p.name == name:
                return p
        raise ValueError(f"no script {name} in {skill.id}; available: {', '.join(p.name for p in scripts)}")
    if len(scripts) == 1:
        return scripts[0]
    stem = skill.id.replace("-", "_")
    for p in scripts:
        if p.stem == stem:
            return p
    entrypoints = [p for p in scripts if "__main__" in p.read_text(encoding="utf-8", errors="ignore")]
    if len(entrypoints) == 1:
        return entrypoints[0]
    choices = entrypoints or scripts
    raise ValueError(f"skill {skill.id} has several scripts; choose one of: {', '.join(p.name for p in choices)}")


def run_skill_script(skill: Skill, script: str | None = None, args=None, timeout: int = 120,
                     output_dir=None, max_chars: int = 2000) -> dict:
    path = pick_script(skill, script).resolve()
    if path.parent != (skill.path / "scripts").resolve():
        raise ValueError("script must live in the skill's scripts/ folder")
    argv = args_to_argv(args)
    if output_dir and "--output-dir" not in argv and "--output-dir" in path.read_text(encoding="utf-8", errors="ignore"):
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        argv += ["--output-dir", str(Path(output_dir).resolve())]
    env = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1"}
    try:
        proc = subprocess.run([sys.executable, str(path), *argv], cwd=path.parent, capture_output=True,
                              text=True, encoding="utf-8", errors="replace", timeout=timeout, env=env)
    except subprocess.TimeoutExpired:
        return {"skill": skill.id, "script": path.name, "error": f"timed out after {timeout}s"}
    return {
        "skill": skill.id,
        "script": path.name,
        "returncode": proc.returncode,
        "stdout": proc.stdout[-max_chars:],
        "stderr": proc.stderr[-max_chars // 2:],
    }
