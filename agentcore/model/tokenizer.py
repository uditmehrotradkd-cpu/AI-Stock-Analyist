"""Byte-level Byte-Pair-Encoding tokenizer trained from scratch.

Id layout: [special tokens][256 raw bytes][learned merges]. Because every byte has an
id, any UTF-8 text can be encoded without unknown tokens.
"""

import json
import re
from collections import Counter, defaultdict
from pathlib import Path

SPECIAL_TOKENS = [
    "<|pad|>",
    "<|bos|>",
    "<|eos|>",
    "<|system|>",
    "<|user|>",
    "<|assistant|>",
    "<|observation|>",
]

# GPT-2 style pre-tokenization: words keep their leading space, punctuation and whitespace are
# separate pieces. "digits" (default) makes every digit its own token with no leading space, so a
# number is tokenized identically in "of 240" and "*240" and can be copied digit by digit.
# "digits3" (groups of up to 3 digits) is kept so older tokenizers load unchanged.
PRETOKENIZERS = {
    "digits": re.compile(r"""'(?:[sdmt]|ll|ve|re)| ?[^\W\d_]+|\d| ?[^\s\w]+| ?_+|\s+(?!\S)|\s+"""),
    "digits3": re.compile(r"""'(?:[sdmt]|ll|ve|re)| ?[^\W\d_]+| ?\d{1,3}| ?[^\s\w]+| ?_+|\s+(?!\S)|\s+"""),
}


def _merge(ids: list[int], pair: tuple[int, int], new_id: int) -> list[int]:
    out, i, n = [], 0, len(ids)
    while i < n:
        if i < n - 1 and ids[i] == pair[0] and ids[i + 1] == pair[1]:
            out.append(new_id)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return out


class BPETokenizer:
    def __init__(self, merges=None, special_tokens=None, pretokenizer: str = "digits"):
        self.special_tokens = list(special_tokens or SPECIAL_TOKENS)
        self.special_to_id = {t: i for i, t in enumerate(self.special_tokens)}
        self.byte_offset = len(self.special_tokens)
        self.pretokenizer = pretokenizer
        self._pre = PRETOKENIZERS[pretokenizer]
        self.vocab: dict[int, bytes] = {self.byte_offset + b: bytes([b]) for b in range(256)}
        self.merges: dict[tuple[int, int], int] = {}
        for a, b in merges or []:
            self._add_merge(a, b)
        self._special_re = re.compile(
            "(" + "|".join(re.escape(t) for t in sorted(self.special_tokens, key=len, reverse=True)) + ")"
        )
        self._cache: dict[str, list[int]] = {}

    def _add_merge(self, a: int, b: int) -> int:
        new_id = self.byte_offset + 256 + len(self.merges)
        self.merges[(a, b)] = new_id
        self.vocab[new_id] = self.vocab[a] + self.vocab[b]
        return new_id

    @property
    def vocab_size(self) -> int:
        return self.byte_offset + 256 + len(self.merges)

    def token_id(self, special: str) -> int:
        return self.special_to_id[special]

    @property
    def pad_id(self) -> int:
        return self.special_to_id["<|pad|>"]

    @property
    def bos_id(self) -> int:
        return self.special_to_id["<|bos|>"]

    @property
    def eos_id(self) -> int:
        return self.special_to_id["<|eos|>"]

    @classmethod
    def train(cls, text: str, vocab_size: int, special_tokens=None, min_frequency: int = 2, verbose=False,
              pretokenizer: str = "digits"):
        tok = cls(special_tokens=special_tokens, pretokenizer=pretokenizer)
        n_merges = vocab_size - tok.vocab_size
        if n_merges < 0:
            raise ValueError(f"vocab_size must be >= {tok.vocab_size}")
        text = tok._special_re.sub(" ", text)
        counts = Counter(tok._pre.findall(text))
        words = [[tok.byte_offset + b for b in w.encode("utf-8")] for w in counts]
        freqs = list(counts.values())

        pair_counts: dict[tuple[int, int], int] = defaultdict(int)
        where: dict[tuple[int, int], set[int]] = defaultdict(set)
        for wi, w in enumerate(words):
            for p in zip(w, w[1:]):
                pair_counts[p] += freqs[wi]
                where[p].add(wi)

        for step in range(n_merges):
            if not pair_counts:
                break
            pair, count = max(pair_counts.items(), key=lambda kv: kv[1])
            if count < min_frequency:
                break
            new_id = tok._add_merge(*pair)
            for wi in where.pop(pair, ()):
                w = words[wi]
                new_w = _merge(w, pair, new_id)
                if len(new_w) == len(w):
                    continue
                f = freqs[wi]
                for p in zip(w, w[1:]):
                    c = pair_counts[p] - f
                    if c > 0:
                        pair_counts[p] = c
                    else:
                        pair_counts.pop(p, None)
                for p in zip(new_w, new_w[1:]):
                    pair_counts[p] += f
                    where[p].add(wi)
                words[wi] = new_w
            pair_counts.pop(pair, None)
            if verbose and (step + 1) % 500 == 0:
                print(f"  merge {step + 1}/{n_merges}: {tok.vocab[new_id]!r} (count {count})")
        return tok

    def _encode_piece(self, piece: str) -> list[int]:
        cached = self._cache.get(piece)
        if cached is not None:
            return cached
        ids = [self.byte_offset + b for b in piece.encode("utf-8")]
        while len(ids) >= 2:
            pair = min(zip(ids, ids[1:]), key=lambda p: self.merges.get(p, float("inf")))
            if pair not in self.merges:
                break
            ids = _merge(ids, pair, self.merges[pair])
        if len(self._cache) < 200_000:
            self._cache[piece] = ids
        return ids

    def encode(self, text: str, allow_special: bool = True) -> list[int]:
        """Encode text. With allow_special=False, special-token strings are treated as plain text."""
        out: list[int] = []
        parts = self._special_re.split(text) if allow_special else [text]
        for part in parts:
            if not part:
                continue
            if allow_special and part in self.special_to_id:
                out.append(self.special_to_id[part])
                continue
            for piece in self._pre.findall(part):
                out.extend(self._encode_piece(piece))
        return out

    def decode(self, ids, skip_special: bool = False) -> str:
        buf = bytearray()
        for i in ids:
            i = int(i)
            if i < self.byte_offset:
                if not skip_special:
                    buf += self.special_tokens[i].encode("utf-8")
            else:
                buf += self.vocab[i]
        return buf.decode("utf-8", errors="replace")

    def to_dict(self) -> dict:
        ordered = sorted(self.merges.items(), key=lambda kv: kv[1])
        return {"special_tokens": self.special_tokens, "pretokenizer": self.pretokenizer,
                "merges": [list(p) for p, _ in ordered]}

    @classmethod
    def from_dict(cls, d: dict) -> "BPETokenizer":
        # tokenizers saved before the "pretokenizer" field existed used 3-digit number groups
        return cls(merges=[tuple(m) for m in d["merges"]], special_tokens=d["special_tokens"],
                   pretokenizer=d.get("pretokenizer", "digits3"))

    def save(self, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(self.to_dict()), encoding="utf-8")

    @classmethod
    def load(cls, path) -> "BPETokenizer":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))
