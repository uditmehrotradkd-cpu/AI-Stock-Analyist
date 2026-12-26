from dataclasses import dataclass, field

ROLES = ("system", "user", "assistant", "observation")


@dataclass
class Message:
    role: str
    content: str
    metadata: dict = field(default_factory=dict)

    def __post_init__(self):
        if self.role not in ROLES:
            raise ValueError(f"unknown role {self.role!r}; expected one of {ROLES}")

    def to_dict(self) -> dict:
        return {"role": self.role, "content": self.content}

    def __str__(self) -> str:
        return f"{self.role}: {self.content}"


def system(content: str) -> Message:
    return Message("system", content)


def user(content: str) -> Message:
    return Message("user", content)


def assistant(content: str) -> Message:
    return Message("assistant", content)


def observation(content: str) -> Message:
    return Message("observation", content)


def to_messages(value) -> list[Message]:
    """Coerce a str / Message / (role, content) / {"role","content"} / list thereof to messages."""
    if isinstance(value, str):
        return [user(value)]
    if isinstance(value, Message):
        return [value]
    if isinstance(value, dict) and "role" in value:
        return [Message(value["role"], value["content"])]
    if isinstance(value, tuple) and len(value) == 2:
        return [Message(*value)]
    if isinstance(value, (list, tuple)):
        out = []
        for v in value:
            out.extend(to_messages(v))
        return out
    raise TypeError(f"cannot convert {type(value).__name__} to messages")
