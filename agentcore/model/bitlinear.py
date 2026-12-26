"""BitNet b1.58 layers ("The Era of 1-bit LLMs", Ma et al. 2024).

Training uses ``BitLinear``: full-precision latent weights are quantized on the fly to
ternary values {-1, 0, +1} with absmean scaling, and activations to 8 bits with
per-token absmax scaling. Gradients pass through both quantizers with the
straight-through estimator (STE).

Inference can use ``TernaryLinear``: the ternary weights are stored packed four per
byte (2 bits each; log2(3) = 1.58 bits of information) and the matmul runs on
integer-valued operands, rescaled once at the end.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


def rms_norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps)


def activation_quant(x: torch.Tensor) -> torch.Tensor:
    """Per-token absmax quantization to int8, returned de-quantized."""
    scale = 127.0 / x.abs().amax(dim=-1, keepdim=True).clamp(min=1e-5)
    return (x * scale).round().clamp(-128, 127) / scale


def ternarize(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """absmean quantization: returns (ternary weights in {-1,0,1}, scale)."""
    scale = w.abs().mean().clamp(min=1e-5)
    return (w / scale).round().clamp(-1, 1), scale


def weight_quant(w: torch.Tensor) -> torch.Tensor:
    t, scale = ternarize(w)
    return t * scale


class BitLinear(nn.Linear):
    """Drop-in nn.Linear replacement trained with 1.58-bit weights and 8-bit activations."""

    def __init__(self, in_features: int, out_features: int, bias: bool = False):
        super().__init__(in_features, out_features, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = rms_norm(x)
        x_q = x + (activation_quant(x) - x).detach()
        w = self.weight
        w_q = w + (weight_quant(w) - w).detach()
        return F.linear(x_q, w_q, self.bias)


def pack_ternary(t: torch.Tensor) -> torch.Tensor:
    """Pack a tensor of {-1,0,1} into uint8, 4 values per byte (codes 0->0, 1->1, -1->2)."""
    codes = (t.flatten().to(torch.int8) % 3).to(torch.uint8)
    pad = (-codes.numel()) % 4
    if pad:
        codes = torch.cat([codes, codes.new_zeros(pad)])
    codes = codes.view(-1, 4)
    return codes[:, 0] | (codes[:, 1] << 2) | (codes[:, 2] << 4) | (codes[:, 3] << 6)


def unpack_ternary(packed: torch.Tensor, numel: int) -> torch.Tensor:
    codes = torch.stack([(packed >> s) & 3 for s in (0, 2, 4, 6)], dim=1).flatten()[:numel]
    t = codes.to(torch.int8)
    t[t == 2] = -1
    return t


class TernaryLinear(nn.Module):
    """Inference-only layer holding packed 2-bit ternary weights."""

    def __init__(self, in_features: int, out_features: int, bias: bool = False):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        numel = in_features * out_features
        self.register_buffer("packed", torch.zeros((numel + 3) // 4, dtype=torch.uint8))
        self.register_buffer("scale", torch.ones(()))
        self.bias = nn.Parameter(torch.zeros(out_features)) if bias else None
        self._w = None

    @classmethod
    def from_bitlinear(cls, layer: BitLinear) -> "TernaryLinear":
        m = cls(layer.in_features, layer.out_features, bias=layer.bias is not None)
        t, scale = ternarize(layer.weight.detach().float())
        m.packed = pack_ternary(t).to(layer.weight.device)
        m.scale = scale.to(layer.weight.device)
        if layer.bias is not None:
            m.bias.data.copy_(layer.bias.detach())
        return m

    def _load_from_state_dict(self, *args, **kwargs):
        self._w = None
        super()._load_from_state_dict(*args, **kwargs)

    def ternary_weight(self) -> torch.Tensor:
        t = unpack_ternary(self.packed, self.in_features * self.out_features)
        return t.view(self.out_features, self.in_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self._w is None or self._w.device != x.device or self._w.dtype != x.dtype:
            self._w = self.ternary_weight().to(device=x.device, dtype=x.dtype)
        x = rms_norm(x)
        x_scale = 127.0 / x.abs().amax(dim=-1, keepdim=True).clamp(min=1e-5)
        x_int = (x * x_scale).round().clamp(-128, 127)
        y = F.linear(x_int, self._w) * (self.scale.to(x.dtype) / x_scale)
        if self.bias is not None:
            y = y + self.bias
        return y

    def extra_repr(self) -> str:
        return f"in_features={self.in_features}, out_features={self.out_features}, bits=1.58"


def convert_to_ternary(module: nn.Module) -> nn.Module:
    """Replace every BitLinear in ``module`` (in place) with a packed TernaryLinear."""
    for name, child in module.named_children():
        if isinstance(child, BitLinear):
            setattr(module, name, TernaryLinear.from_bitlinear(child))
        else:
            convert_to_ternary(child)
    return module
