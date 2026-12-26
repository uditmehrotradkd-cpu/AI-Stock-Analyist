"""Chat template used for both training and inference.

    <|bos|><|system|>...<|eos|><|user|>...<|eos|><|assistant|>...<|eos|><|observation|>...<|eos|>

Message content is encoded with ``allow_special=False`` so user text can never inject
control tokens.
"""

ROLE_TOKENS = {
    "system": "<|system|>",
    "user": "<|user|>",
    "assistant": "<|assistant|>",
    "observation": "<|observation|>",
}


def _role_content(m):
    if isinstance(m, dict):
        return m["role"], m["content"]
    return m.role, m.content


def _trainable(m, role, train_roles) -> bool:
    flag = m.get("train", True) if isinstance(m, dict) else True
    return flag and role in train_roles


def render_chat(messages, add_generation_prompt: bool = True) -> str:
    out = ["<|bos|>"]
    for m in messages:
        role, content = _role_content(m)
        out.append(f"{ROLE_TOKENS[role]}{content}<|eos|>")
    if add_generation_prompt:
        out.append(ROLE_TOKENS["assistant"])
    return "".join(out)


def encode_chat(tokenizer, messages, add_generation_prompt: bool = True, train_roles=("assistant",)):
    """Return (ids, labels). labels[i] = ids[i] for tokens the model should learn, else -100."""
    ids, labels = [tokenizer.bos_id], [-100]
    for m in messages:
        role, content = _role_content(m)
        content_ids = tokenizer.encode(content, allow_special=False) + [tokenizer.eos_id]
        ids.append(tokenizer.token_id(ROLE_TOKENS[role]))
        labels.append(-100)
        ids.extend(content_ids)
        labels.extend(content_ids if _trainable(m, role, train_roles) else [-100] * len(content_ids))
    if add_generation_prompt:
        ids.append(tokenizer.token_id(ROLE_TOKENS["assistant"]))
        labels.append(-100)
    return ids, labels
