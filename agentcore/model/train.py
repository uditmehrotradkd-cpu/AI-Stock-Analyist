"""Training loop: language-model pretraining on raw text mixed with supervised
fine-tuning (SFT) on chat/agent conversations."""

import json
import math
import random
import time
from dataclasses import dataclass
from pathlib import Path

import torch

from .bitlinear import TernaryLinear, convert_to_ternary
from .chat_format import encode_chat
from .config import ModelConfig
from .tokenizer import BPETokenizer
from .transformer import GPT


@dataclass
class TrainConfig:
    steps: int = 2000
    batch_size: int = 16
    grad_accum: int = 1  # micro-batches per optimizer step; effective batch = batch_size * grad_accum
    lr: float = 2e-3  # BitNet tolerates (and benefits from) larger learning rates
    min_lr_ratio: float = 0.1
    warmup: int = 100
    weight_decay: float = 0.05
    grad_clip: float = 1.0
    sft_ratio: float = 0.8  # fraction of steps drawn from SFT data when both sources exist
    log_every: int = 20
    eval_every: int = 250
    seed: int = 1337
    device: str | None = None
    out: str = "checkpoints/model.pt"


def default_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def save_checkpoint(path, model: GPT, tokenizer: BPETokenizer, extra: dict | None = None, ternary=False):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    state = model.state_dict()
    if ternary:
        halves = {}  # tied weights (embedding / lm_head) must stay one shared tensor, not two copies

        def to_half(v):
            if not (v.is_floating_point() and v.ndim > 0):
                return v
            key = (v.untyped_storage().data_ptr(), v.storage_offset(), tuple(v.shape))
            if key not in halves:
                halves[key] = v.half()
            return halves[key]

        state = {k: to_half(v) for k, v in state.items()}
    torch.save(
        {
            "format": "ternary" if ternary else "bitlinear",
            "config": model.cfg.to_dict(),
            "model": state,
            "tokenizer": tokenizer.to_dict(),
            "extra": extra or {},
        },
        path,
    )


def load_checkpoint(path, device: str | None = None):
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    cfg = ModelConfig.from_dict(ckpt["config"])
    model = GPT(cfg)
    if ckpt.get("format") == "ternary":
        convert_to_ternary(model)
    state = {k: v.float() if v.is_floating_point() else v for k, v in ckpt["model"].items()}
    model.load_state_dict(state)
    model.to(device or default_device())
    model.eval()
    return model, BPETokenizer.from_dict(ckpt["tokenizer"]), ckpt


def export_ternary(src, dst, device="cpu") -> dict:
    """Convert a trained BitLinear checkpoint to packed 2-bit ternary weights."""
    model, tok, ckpt = load_checkpoint(src, device)
    convert_to_ternary(model)
    save_checkpoint(dst, model, tok, extra=ckpt.get("extra"), ternary=True)
    n_ternary = sum(m.in_features * m.out_features for m in model.modules() if isinstance(m, TernaryLinear))
    return {
        "src_bytes": Path(src).stat().st_size,
        "dst_bytes": Path(dst).stat().st_size,
        "ternary_params": n_ternary,
        "total_params": model.num_params() + n_ternary,
    }


def load_sft_examples(paths, tokenizer, block_size):
    examples = []
    for path in paths:
        with open(path, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                messages = json.loads(line)["messages"]
                ids, labels = encode_chat(tokenizer, messages, add_generation_prompt=False)
                ids, labels = ids[: block_size + 1], labels[: block_size + 1]
                if any(l != -100 for l in labels[1:]):
                    examples.append((ids, labels))
    return examples


def load_text_tokens(paths, tokenizer):
    tokens = []
    for path in paths:
        text = Path(path).read_text(encoding="utf-8", errors="replace")
        tokens.extend(tokenizer.encode(text, allow_special=False))
        tokens.append(tokenizer.eos_id)
    return torch.tensor(tokens, dtype=torch.long)


def sft_batch(examples, batch_size, pad_id, rng: random.Random):
    batch = [examples[rng.randrange(len(examples))] for _ in range(batch_size)]
    T = max(len(ids) for ids, _ in batch) - 1
    x = torch.full((batch_size, T), pad_id, dtype=torch.long)
    y = torch.full((batch_size, T), -100, dtype=torch.long)
    for i, (ids, labels) in enumerate(batch):
        n = len(ids) - 1
        x[i, :n] = torch.tensor(ids[:-1])
        y[i, :n] = torch.tensor(labels[1:])
    return x, y


def text_batch(tokens, batch_size, block_size, rng: random.Random):
    T = min(block_size, len(tokens) - 1)
    starts = [rng.randrange(0, len(tokens) - T) for _ in range(batch_size)]
    x = torch.stack([tokens[s : s + T] for s in starts])
    y = torch.stack([tokens[s + 1 : s + T + 1] for s in starts])
    return x, y


def lr_at(step, tcfg: TrainConfig) -> float:
    if step < tcfg.warmup:
        return tcfg.lr * (step + 1) / tcfg.warmup
    progress = (step - tcfg.warmup) / max(1, tcfg.steps - tcfg.warmup)
    cosine = 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))
    return tcfg.lr * (tcfg.min_lr_ratio + (1 - tcfg.min_lr_ratio) * cosine)


def train(model_cfg: ModelConfig, tokenizer: BPETokenizer, text_paths=(), sft_paths=(), tcfg=None,
          init_checkpoint=None, log=print):
    tcfg = tcfg or TrainConfig()
    rng = random.Random(tcfg.seed)
    torch.manual_seed(tcfg.seed)
    device = tcfg.device or default_device()

    if init_checkpoint:
        model, _, _ = load_checkpoint(init_checkpoint, device)
        model.train()
    else:
        model_cfg.vocab_size = tokenizer.vocab_size
        model = GPT(model_cfg).to(device)
    cfg = model.cfg
    log(f"device={device} params={model.num_params() / 1e6:.2f}M bitnet={cfg.bitnet} "
        f"layers={cfg.n_layer} d_model={cfg.n_embd} vocab={cfg.vocab_size}")

    text_tokens = load_text_tokens(text_paths, tokenizer) if text_paths else None
    if text_tokens is not None and len(text_tokens) < 2:
        text_tokens = None
    sft = load_sft_examples(sft_paths, tokenizer, cfg.block_size) if sft_paths else []
    rng.shuffle(sft)
    n_val = min(200, len(sft) // 20)
    sft_val, sft_train = sft[:n_val], sft[n_val:]
    if text_tokens is None and not sft_train:
        raise ValueError("no training data: provide text files and/or SFT jsonl files")
    log(f"text tokens={0 if text_tokens is None else len(text_tokens)} "
        f"sft train={len(sft_train)} val={len(sft_val)} "
        f"batch={tcfg.batch_size}x{tcfg.grad_accum} (effective {tcfg.batch_size * tcfg.grad_accum})")

    decay = [p for p in model.parameters() if p.ndim >= 2]
    no_decay = [p for p in model.parameters() if p.ndim < 2]
    optimizer = torch.optim.AdamW(
        [{"params": decay, "weight_decay": tcfg.weight_decay}, {"params": no_decay, "weight_decay": 0.0}],
        lr=tcfg.lr,
        betas=(0.9, 0.95),
    )
    use_amp = device == "cuda"

    def get_batch():
        use_sft = sft_train and (text_tokens is None or rng.random() < tcfg.sft_ratio)
        if use_sft:
            x, y = sft_batch(sft_train, tcfg.batch_size, tokenizer.pad_id, rng)
        else:
            x, y = text_batch(text_tokens, tcfg.batch_size, cfg.block_size, rng)
        return x.to(device), y.to(device)

    @torch.no_grad()
    def evaluate():
        if not sft_val:
            return None
        model.eval()
        losses = []
        for i in range(0, len(sft_val), tcfg.batch_size):
            chunk = sft_val[i : i + tcfg.batch_size]
            x, y = sft_batch(chunk, len(chunk), tokenizer.pad_id, random.Random(i))
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_amp):
                _, loss = model(x.to(device), y.to(device))
            losses.append(loss.item())
        model.train()
        return sum(losses) / len(losses)

    model.train()
    t0, ema = time.time(), None
    best_val = float("inf")
    for step in range(tcfg.steps):
        lr = lr_at(step, tcfg)
        for g in optimizer.param_groups:
            g["lr"] = lr
        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0
        for _ in range(tcfg.grad_accum):
            x, y = get_batch()
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_amp):
                _, loss = model(x, y)
            (loss / tcfg.grad_accum).backward()
            step_loss += loss.item() / tcfg.grad_accum
        torch.nn.utils.clip_grad_norm_(model.parameters(), tcfg.grad_clip)
        optimizer.step()

        ema = step_loss if ema is None else 0.9 * ema + 0.1 * step_loss
        if (step + 1) % tcfg.log_every == 0 or step == 0:
            elapsed = time.time() - t0
            mem = f" mem {torch.cuda.max_memory_allocated() / 1e9:.1f}GB" if device == "cuda" else ""
            log(f"step {step + 1:>6}/{tcfg.steps} loss {ema:.4f} lr {lr:.2e} {elapsed:.0f}s{mem}")
        if (step + 1) % tcfg.eval_every == 0 or step + 1 == tcfg.steps:
            val = evaluate()
            extra = {"step": step + 1, "train_loss": ema, "val_loss": val}
            save_checkpoint(tcfg.out, model, tokenizer, extra)
            if val is not None:
                log(f"  eval: val_loss {val:.4f} -> saved {tcfg.out}")
                if val < best_val:
                    best_val = val
                    save_checkpoint(Path(tcfg.out).with_name(Path(tcfg.out).stem + "_best.pt"),
                                    model, tokenizer, extra)
    return model
