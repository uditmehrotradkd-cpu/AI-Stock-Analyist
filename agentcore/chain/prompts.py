import re
import string

from .messages import Message, to_messages
from .runnables import Runnable


def _template_variables(template: str) -> list[str]:
    names = []
    for _, field, _, _ in string.Formatter().parse(template):
        if field:
            root = re.split(r"[.\[]", field, maxsplit=1)[0]
            if root and root not in names:
                names.append(root)
    return names


class PromptTemplate(Runnable):
    """``PromptTemplate("Explain {topic} simply")`` — use ``{{``/``}}`` for literal braces."""

    def __init__(self, template: str, partial_variables: dict | None = None):
        self.template = template
        self.partial_variables = dict(partial_variables or {})

    @classmethod
    def from_template(cls, template: str) -> "PromptTemplate":
        return cls(template)

    @property
    def input_variables(self) -> list[str]:
        return [v for v in _template_variables(self.template) if v not in self.partial_variables]

    def partial(self, **kwargs) -> "PromptTemplate":
        return PromptTemplate(self.template, {**self.partial_variables, **kwargs})

    def format(self, **kwargs) -> str:
        values = {k: (v() if callable(v) else v) for k, v in self.partial_variables.items()}
        values.update(kwargs)
        missing = [v for v in _template_variables(self.template) if v not in values]
        if missing:
            raise KeyError(f"missing prompt variables: {missing}")
        return self.template.format(**values)

    def invoke(self, input, config=None) -> str:
        if isinstance(input, dict):
            return self.format(**input)
        if len(self.input_variables) == 1:
            return self.format(**{self.input_variables[0]: input})
        raise TypeError("PromptTemplate.invoke expects a dict of variables")


class MessagesPlaceholder:
    """Inserts a list of messages (e.g. chat history) stored under ``variable_name``."""

    def __init__(self, variable_name: str, optional: bool = False):
        self.variable_name = variable_name
        self.optional = optional


class ChatPromptTemplate(Runnable):
    def __init__(self, parts: list):
        self.parts = parts

    @classmethod
    def from_messages(cls, messages: list) -> "ChatPromptTemplate":
        parts = []
        for m in messages:
            if isinstance(m, MessagesPlaceholder):
                parts.append(m)
            elif isinstance(m, Message):
                parts.append((m.role, PromptTemplate(m.content.replace("{", "{{").replace("}", "}}"))))
            else:
                role, template = m
                parts.append((role, template if isinstance(template, PromptTemplate) else PromptTemplate(template)))
        return cls(parts)

    @property
    def input_variables(self) -> list[str]:
        names = []
        for p in self.parts:
            vs = [p.variable_name] if isinstance(p, MessagesPlaceholder) else p[1].input_variables
            names.extend(v for v in vs if v not in names)
        return names

    def format_messages(self, **kwargs) -> list[Message]:
        out = []
        for p in self.parts:
            if isinstance(p, MessagesPlaceholder):
                if p.variable_name not in kwargs:
                    if p.optional:
                        continue
                    raise KeyError(f"missing messages for placeholder {p.variable_name!r}")
                out.extend(to_messages(kwargs[p.variable_name] or []))
            else:
                role, template = p
                out.append(Message(role, template.format(**kwargs)))
        return out

    def invoke(self, input, config=None) -> list[Message]:
        if not isinstance(input, dict):
            names = self.input_variables
            if len(names) != 1:
                raise TypeError("ChatPromptTemplate.invoke expects a dict of variables")
            input = {names[0]: input}
        return self.format_messages(**input)
