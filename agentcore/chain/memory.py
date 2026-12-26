from .messages import Message, assistant, user


class ConversationMemory:
    """Sliding-window chat history."""

    def __init__(self, max_messages: int | None = 20):
        self.max_messages = max_messages
        self.messages: list[Message] = []

    def add(self, message: Message):
        self.messages.append(message)
        if self.max_messages and len(self.messages) > self.max_messages:
            self.messages = self.messages[-self.max_messages :]

    def add_turn(self, user_text: str, assistant_text: str):
        self.add(user(user_text))
        self.add(assistant(assistant_text))

    def load(self) -> list[Message]:
        return list(self.messages)

    def clear(self):
        self.messages.clear()
