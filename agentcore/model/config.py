from dataclasses import asdict, dataclass, fields


@dataclass
class ModelConfig:
    vocab_size: int = 4096
    block_size: int = 512
    n_layer: int = 4
    n_head: int = 4
    n_embd: int = 256
    ffn_mult: float = 8 / 3
    dropout: float = 0.0
    rope_theta: float = 10000.0
    bitnet: bool = True  # use BitNet b1.58 ternary BitLinear for every projection layer
    tie_weights: bool = True

    def __post_init__(self):
        if self.n_embd % self.n_head:
            raise ValueError("n_embd must be divisible by n_head")
        if self.head_dim % 2:
            raise ValueError("head_dim must be even for rotary embeddings")

    @property
    def head_dim(self) -> int:
        return self.n_embd // self.n_head

    @property
    def ffn_hidden(self) -> int:
        hidden = int(self.ffn_mult * self.n_embd)
        return 64 * ((hidden + 63) // 64)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "ModelConfig":
        names = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in names})


PRESETS = {
    # ~4M params: trains on a laptop CPU; 1024 context fits the 13-tool prompt + tool calls
    "tiny": dict(n_layer=4, n_head=4, n_embd=256, block_size=1024),
    # ~30M params: use a GPU
    "small": dict(n_layer=8, n_head=8, n_embd=512, block_size=1024),
    # ~110M params: GPT-2-small sized
    "base": dict(n_layer=12, n_head=12, n_embd=768, block_size=1024),
}
