import torch

from agentcore.model import BitLinear, BPETokenizer, GPT, KVCache, ModelConfig, TernaryLinear, convert_to_ternary
from agentcore.model.bitlinear import pack_ternary, ternarize, unpack_ternary, weight_quant
from agentcore.model.chat_format import encode_chat


def tiny_cfg(**kw):
    return ModelConfig(**{"vocab_size": 300, "block_size": 32, "n_layer": 2, "n_head": 2, "n_embd": 32, **kw})


def test_weights_are_ternary_with_absmean_scale():
    w = torch.randn(64, 48)
    t, scale = ternarize(w)
    assert set(t.unique().tolist()) <= {-1.0, 0.0, 1.0}
    assert torch.isclose(scale, w.abs().mean())
    assert torch.allclose(weight_quant(w), t * scale)


def test_pack_unpack_roundtrip_odd_length():
    t = torch.randint(-1, 2, (1001,), dtype=torch.int8)
    packed = pack_ternary(t)
    assert packed.dtype == torch.uint8 and packed.numel() == 251
    assert torch.equal(unpack_ternary(packed, 1001), t)


def test_bitlinear_gets_gradients_through_ste():
    layer = BitLinear(16, 8)
    layer(torch.randn(4, 16)).sum().backward()
    assert layer.weight.grad is not None and layer.weight.grad.abs().sum() > 0


def test_ternary_linear_matches_bitlinear():
    layer = BitLinear(32, 24)
    x = torch.randn(3, 5, 32)
    packed = TernaryLinear.from_bitlinear(layer)
    assert torch.allclose(layer(x), packed(x), atol=1e-4)


def test_converted_model_matches_and_survives_state_dict_reload():
    torch.manual_seed(0)
    model = GPT(tiny_cfg()).eval()
    idx = torch.randint(0, 300, (2, 10))
    ref, _ = model(idx)
    convert_to_ternary(model)
    assert not any(isinstance(m, BitLinear) for m in model.modules())
    out, _ = model(idx)
    assert torch.allclose(ref, out, atol=1e-3)

    fresh = convert_to_ternary(GPT(tiny_cfg()))
    fresh(idx)  # populate the unpacked-weight cache, which must be invalidated on load
    fresh.load_state_dict(model.state_dict())
    assert torch.allclose(fresh.eval()(idx)[0], out, atol=1e-5)


def test_kv_cache_matches_full_forward():
    torch.manual_seed(0)
    model = GPT(tiny_cfg()).eval()
    idx = torch.randint(0, 300, (1, 12))
    full, _ = model(idx)
    cache = KVCache(2)
    a, _ = model(idx[:, :7], kv_cache=cache)
    b, _ = model(idx[:, 7:9], kv_cache=cache)  # multi-token step with a non-empty cache
    c, _ = model(idx[:, 9:], kv_cache=cache)
    assert torch.allclose(torch.cat([a, b, c], dim=1), full, atol=1e-4)


def test_generation_past_block_size_and_stop_token():
    torch.manual_seed(0)
    model = GPT(tiny_cfg())
    out = model.generate([1, 2, 3], max_new_tokens=50, temperature=1.0)
    assert len(out) <= 50 and all(0 <= t < 300 for t in out)
    first = model.generate([1, 2, 3], max_new_tokens=1, temperature=0)[0]
    assert model.generate([1, 2, 3], max_new_tokens=5, temperature=0, stop_ids=[first]) == []


def test_model_overfits_a_batch():
    torch.manual_seed(0)
    model = GPT(tiny_cfg())
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    x = torch.randint(0, 300, (4, 16))
    first = None
    for _ in range(60):
        _, loss = model(x[:, :-1], x[:, 1:])
        first = first or loss.item()
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert loss.item() < first * 0.5


def test_train_with_grad_accum_and_ternary_export(tmp_path):
    import json

    from agentcore.model.train import TrainConfig, export_ternary, load_checkpoint, train

    sft = tmp_path / "sft.jsonl"
    msgs = [{"role": "user", "content": "rsi alpha"}, {"role": "assistant", "content": "Final Answer: 55"}]
    sft.write_text("\n".join(json.dumps({"messages": msgs}) for _ in range(40)), encoding="utf-8")
    tok = BPETokenizer.train("rsi alpha Final Answer: 55", vocab_size=280)
    out = tmp_path / "m.pt"
    tcfg = TrainConfig(steps=3, batch_size=2, grad_accum=2, warmup=1, eval_every=3, device="cpu", out=str(out))
    train(tiny_cfg(), tok, sft_paths=[sft], tcfg=tcfg, log=lambda *_: None)

    stats = export_ternary(out, tmp_path / "t.pt")
    saved = torch.load(tmp_path / "t.pt", weights_only=True)["model"]
    assert saved["tok_emb.weight"].data_ptr() == saved["lm_head.weight"].data_ptr()  # tied weights stored once
    assert stats["dst_bytes"] < stats["src_bytes"]
    model, _, _ = load_checkpoint(tmp_path / "t.pt", "cpu")
    assert not any(isinstance(m, BitLinear) for m in model.modules())


def test_digits_tokenize_the_same_in_any_context_and_legacy_still_loads():
    text = "Buy 240 shares; 15/100*240 = 36. Account 50000, entry 42.5"
    tok = BPETokenizer.train(text * 20, vocab_size=400)
    digit_ids = lambda s: [i for i in tok.encode(s) if tok.decode([i]).strip().isdigit()]
    assert all(len(tok.decode([i]).strip()) == 1 for i in digit_ids(text))
    assert digit_ids("of 240?") == digit_ids("*240") == digit_ids('"240"')
    assert tok.decode(tok.encode(text)) == text

    legacy = tok.to_dict()
    del legacy["pretokenizer"]
    assert BPETokenizer.from_dict(legacy).pretokenizer == "digits3"


def test_tokenizer_roundtrip_and_special_tokens():
    text = "The RSI of ALPHA is 61.2. Prices rose 3% — café ✓\n\n  spaced"
    tok = BPETokenizer.train(text * 20, vocab_size=400)
    assert tok.vocab_size > 263
    ids = tok.encode(text)
    assert tok.decode(ids) == text
    assert len(ids) < len(text.encode("utf-8"))
    assert tok.encode("<|eos|>") == [tok.eos_id]
    assert tok.eos_id not in tok.encode("<|eos|>", allow_special=False)
    again = BPETokenizer.from_dict(tok.to_dict())
    assert again.encode(text) == ids


def test_encode_chat_trains_only_on_assistant_turns():
    tok = BPETokenizer.train("hello world answer", vocab_size=280)
    msgs = [{"role": "system", "content": "sys"}, {"role": "user", "content": "hello"},
            {"role": "assistant", "content": "skip", "train": False},
            {"role": "assistant", "content": "answer"}]
    ids, labels = encode_chat(tok, msgs, add_generation_prompt=False)
    trained = [i for i, l in zip(ids, labels) if l != -100]
    assert tok.decode(trained) == "answer<|eos|>"
