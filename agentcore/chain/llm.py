"""Chat-model wrappers exposing the Runnable interface."""

from typing import Callable, Iterator

from .messages import Message, assistant, to_messages
from .runnables import Runnable


class BaseChatModel(Runnable):
    def _stream(self, messages: list[Message], **kwargs) -> Iterator[str]:
        raise NotImplementedError

    def _generate(self, messages: list[Message], **kwargs) -> str:
        return "".join(self._stream(messages, **kwargs))

    def invoke(self, input, config=None) -> Message:
        return assistant(self._generate(to_messages(input), **(config or {}).get("llm", {})))

    def stream(self, input, config=None) -> Iterator[str]:
        yield from self._stream(to_messages(input), **(config or {}).get("llm", {}))


class ScriptedChatModel(BaseChatModel):
    """Deterministic model for tests and demos: returns scripted replies in order, or
    computes them with a function ``fn(messages) -> str``."""

    def __init__(self, responses: list[str] | Callable[[list[Message]], str]):
        self.responses = responses
        self.calls: list[list[Message]] = []

    def _stream(self, messages, **kwargs):
        self.calls.append(messages)
        if callable(self.responses):
            yield self.responses(messages)
        else:
            yield self.responses[(len(self.calls) - 1) % len(self.responses)]


class BitNetChatModel(BaseChatModel):
    """Chat model backed by our from-scratch BitNet Transformer."""

    def __init__(self, model, tokenizer, max_new_tokens=200, temperature=0.2, top_k=40, top_p=0.9,
                 repetition_penalty=1.0):
        self.model = model
        self.tokenizer = tokenizer
        self.defaults = dict(max_new_tokens=max_new_tokens, temperature=temperature, top_k=top_k,
                             top_p=top_p, repetition_penalty=repetition_penalty)

    @classmethod
    def from_checkpoint(cls, path, device: str | None = None, **kwargs) -> "BitNetChatModel":
        from ..model.train import load_checkpoint

        model, tokenizer, _ = load_checkpoint(path, device)
        return cls(model, tokenizer, **kwargs)

    def _prompt_ids(self, messages: list[Message], max_new_tokens: int) -> list[int]:
        from ..model.chat_format import encode_chat

        ids, _ = encode_chat(self.tokenizer, messages, add_generation_prompt=True)
        budget = self.model.cfg.block_size - max_new_tokens
        if len(ids) > budget and messages and messages[0].role == "system":
            prefix, _ = encode_chat(self.tokenizer, messages[:1], add_generation_prompt=False)
            ids = prefix + ids[-max(1, budget - len(prefix)) :]
        return ids[-budget:]

    def _stream(self, messages, **kwargs):
        opts = {**self.defaults, **kwargs}
        ids = self._prompt_ids(messages, opts["max_new_tokens"])
        generated: list[int] = []
        emitted = ""
        for tok in self.model.stream_generate(ids, stop_ids=[self.tokenizer.eos_id], **opts):
            generated.append(tok)
            text = self.tokenizer.decode(generated, skip_special=True)
            if not text.endswith("\ufffd"):  # wait for complete UTF-8 characters
                yield text[len(emitted) :]
                emitted = text
        text = self.tokenizer.decode(generated, skip_special=True)
        if len(text) > len(emitted):
            yield text[len(emitted) :]
