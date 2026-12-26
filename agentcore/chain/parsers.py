import json
import re
from dataclasses import dataclass, field
from typing import Any

from .messages import Message
from .runnables import Runnable


class OutputParserError(ValueError):
    pass


def _text(value) -> str:
    return value.content if isinstance(value, Message) else str(value)


def extract_json(text: str):
    """Return the first balanced JSON object/array found in ``text``."""
    for start, ch in enumerate(text):
        if ch not in "{[":
            continue
        close = "}" if ch == "{" else "]"
        depth, in_str, escape = 0, False, False
        for end in range(start, len(text)):
            c = text[end]
            if in_str:
                if escape:
                    escape = False
                elif c == "\\":
                    escape = True
                elif c == '"':
                    in_str = False
            elif c == '"':
                in_str = True
            elif c == ch:
                depth += 1
            elif c == close:
                depth -= 1
                if depth == 0:
                    try:
                        return json.loads(text[start : end + 1])
                    except json.JSONDecodeError:
                        break
    raise OutputParserError(f"no JSON found in: {text[:200]!r}")


class StrOutputParser(Runnable):
    def invoke(self, input, config=None) -> str:
        return _text(input)


class JsonOutputParser(Runnable):
    def invoke(self, input, config=None):
        return extract_json(_text(input))


@dataclass
class AgentAction:
    tool: str
    tool_input: Any
    log: str = ""


@dataclass
class AgentFinish:
    output: str
    log: str = field(default="")


_ACTION = re.compile(r"Action\s*:\s*([^\n]+)")
_ACTION_INPUT = re.compile(r"Action Input\s*:\s*(.*)", re.S)
_FINAL = re.compile(r"Final Answer\s*:\s*(.*)", re.S)


class ReActOutputParser(Runnable):
    """Parses ``Thought/Action/Action Input`` or ``Final Answer`` blocks."""

    def parse(self, text: str) -> AgentAction | AgentFinish:
        action = _ACTION.search(text)
        final = _FINAL.search(text)
        if action and (final is None or action.start() < final.start()):
            tool = action.group(1).strip().strip("`'\"")
            raw = _ACTION_INPUT.search(text, action.end())
            tool_input: Any = {}
            if raw:
                raw_text = raw.group(1).strip()
                try:
                    tool_input = extract_json(raw_text)
                except OutputParserError:
                    tool_input = raw_text.splitlines()[0].strip() if raw_text else {}
            return AgentAction(tool, tool_input, text)
        if final:
            return AgentFinish(final.group(1).strip(), text)
        return AgentFinish(text.strip(), text)

    def invoke(self, input, config=None):
        return self.parse(_text(input))
