from __future__ import annotations

import importlib.util
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cli as root_cli
from ternary_bonsai_turboquant.compression import RotationBackend


def _tiny_model_and_tokenizer(tmp_path):
    torch.manual_seed(0)
    config = LlamaConfig(
        vocab_size=128,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=128,
    )
    model = LlamaForCausalLM(config)
    model.eval()

    vocab = {"<unk>": 0}
    vocab.update({f"t{i}": i + 1 for i in range(127)})
    base = Tokenizer(models.WordLevel(unk_token="<unk>", vocab=vocab))
    base.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=base, unk_token="<unk>", eos_token="<unk>", pad_token="<unk>"
    )
    tokenizer.chat_template = (
        "{% for message in messages %}"
        "{{ message['role'] | capitalize + ': ' + message['content'] + '\\n' }}"
        "{% endfor %}"
        "{% if add_generation_prompt %}Assistant: {% endif %}"
    )
    tokenizer.save_pretrained(tmp_path)
    return model, tokenizer, config


def _args(**overrides):
    base = dict(
        no_turboquant_cache=False,
        bits=4,
        key_bits=None,
        value_bits=None,
        mode="mse",
        rotation_backend=RotationBackend.HADAMARD,
        rotation_shift=1,
        residual_length=4,
        sink_tokens=1,
        max_new_tokens=2,
        temperature=0.0,
        top_p=0.9,
        verbose=False,
        system_prompt=None,
        model="tiny",
        dtype="float32",
        load_in_4bit=False,
    )
    base.update(overrides)
    return SimpleNamespace(**base)


def _forward(model, cache, ids):
    with torch.no_grad():
        model(ids, past_key_values=cache, use_cache=True)
    return ids


def _run_turn(model, args, cache, cached_ids, prompt_ids, max_new_tokens):
    attn = torch.ones_like(prompt_ids)
    cache, cached_ids, gen_ids, gen_mask, delta, reused, prefix = root_cli.prepare_persistent_turn(
        model, args, cache, cached_ids, prompt_ids, attn
    )
    assert gen_ids.shape == prompt_ids.shape
    assert gen_mask.shape == prompt_ids.shape
    out = model.generate(
        gen_ids,
        attention_mask=gen_mask,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        pad_token_id=0,
        past_key_values=cache,
        use_cache=True,
    )
    if cache is not None:
        seq_len = cache.get_seq_length()
        assert seq_len <= out.shape[-1]
        cached_ids = out[:, :seq_len].detach().clone()
        assert cached_ids.shape[-1] == cache.get_seq_length()
        if cached_ids.shape[-1] != cache.get_seq_length():
            cache = None
            cached_ids = None
    else:
        cached_ids = None
    return cache, cached_ids, out, delta, reused, prefix


def test_persistent_multiturn_cache_invariants_and_reset(tmp_path, monkeypatch):
    torch.manual_seed(0)
    config = LlamaConfig(
        vocab_size=256,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=512,
        eos_token_id=None,
        pad_token_id=0,
    )
    model = LlamaForCausalLM(config).eval()
    args = _args(residual_length=4, sink_tokens=2, max_new_tokens=2, verbose=False)
    args.model = "tiny"
    args.dtype = "float32"
    args.load_in_4bit = False

    prompt1 = torch.arange(1, 21, dtype=torch.long).unsqueeze(0) % 200 + 1
    cache, cached_ids, out1, delta1, reused1, prefix1 = _run_turn(model, args, None, None, prompt1, 10)
    assert cache is not None
    assert reused1 is False
    assert prefix1 == 0
    assert delta1 == 20
    assert out1.shape[-1] == 30
    assert cache.get_seq_length() == 29
    assert cached_ids.shape[-1] == cache.get_seq_length()

    prompt2 = torch.cat(
        [prompt1[:, :10], (torch.arange(100, 125) % 200 + 1).unsqueeze(0)], dim=1
    )
    assert prompt2.shape[-1] == 35
    cache_before = cache
    cache, cached_ids, out2, delta2, reused2, prefix2 = _run_turn(model, args, cache, cached_ids, prompt2, 8)
    assert 0 < prefix2 < 29
    assert reused2 is True
    assert cache is cache_before
    assert out2.shape[-1] == 43
    assert cache.get_seq_length() == 42
    assert cached_ids.shape[-1] == cache.get_seq_length()

    prompt3 = torch.cat([prompt2, (torch.arange(200, 215) % 200 + 1).unsqueeze(0)], dim=1)
    assert prompt3.shape[-1] == 50
    cache, cached_ids, out3, delta3, reused3, prefix3 = _run_turn(model, args, cache, cached_ids, prompt3, 8)
    assert reused3 is True
    assert out3.shape[-1] == 58
    assert cache.get_seq_length() == 57
    assert cached_ids.shape[-1] == cache.get_seq_length()

    # /reset drops the persistent cache.
    calls = []
    real_prepare = root_cli.prepare_persistent_turn

    def spy(*call_args, **call_kwargs):
        calls.append(call_args[2])
        return real_prepare(*call_args, **call_kwargs)

    monkeypatch.setattr(root_cli, "prepare_persistent_turn", spy)
    user_inputs = iter(["hello", "again", "/reset", "fresh", "/quit"])
    monkeypatch.setattr("builtins.input", lambda *a, **k: next(user_inputs))

    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    tok_vocab = {"<unk>": 0}
    tok_vocab.update({f"t{i}": i + 1 for i in range(255)})
    base = Tokenizer(models.WordLevel(unk_token="<unk>", vocab=tok_vocab))
    base.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=base, unk_token="<unk>", eos_token="<unk>", pad_token="<unk>")
    tokenizer.chat_template = (
        "{% for message in messages %}"
        "{{ message['role'] | capitalize + ': ' + message['content'] + '\\n' }}"
        "{% endfor %}"
        "{% if add_generation_prompt %}Assistant: {% endif %}"
    )
    root_cli.chat_loop(model, tokenizer, args)
    assert calls[0] is None
    assert calls[1] is not None
    assert calls[2] is None


def test_persistent_greedy_equivalence_vs_fresh(tmp_path):
    torch.manual_seed(7)
    config = LlamaConfig(
        vocab_size=128,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=512,
        eos_token_id=None,
        pad_token_id=0,
    )
    model = LlamaForCausalLM(config).eval()
    args = _args(residual_length=4, sink_tokens=2, max_new_tokens=4, verbose=False)
    args.model = "tiny"
    args.dtype = "float32"
    args.load_in_4bit = False

    prompt1 = torch.arange(1, 13, dtype=torch.long).unsqueeze(0)
    prompt2 = torch.cat([prompt1, torch.tensor([[50, 51, 52]])], dim=1)
    prompt3 = torch.cat([prompt2, torch.tensor([[60, 61]])], dim=1)

    cache, cached_ids = None, None
    persistent_gens = []
    for p, n in [(prompt1, 4), (prompt2, 4), (prompt3, 4)]:
        cache, cached_ids, out, delta, reused, prefix = _run_turn(model, args, cache, cached_ids, p, n)
        gen_start = p.shape[-1]
        persistent_gens.append(out[0, gen_start:].clone())

    fresh_gens = []
    for p, n in [(prompt1, 4), (prompt2, 4), (prompt3, 4)]:
        c = root_cli.build_cache(model, args)
        out = model.generate(p, attention_mask=torch.ones_like(p), max_new_tokens=n, do_sample=False, pad_token_id=0, past_key_values=c, use_cache=True)
        fresh_gens.append(out[0, p.shape[-1]:].clone())

    for pg, fg in zip(persistent_gens, fresh_gens):
        assert torch.equal(pg, fg)


def _load_backend_module():
    os.environ["TBQ_LAZY_LOAD"] = "true"
    path = ROOT / "app" / "backend" / "main.py"
    spec = importlib.util.spec_from_file_location("tbq_backend_main_test", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


class _FakeTokenizer:
    chat_template = "template"

    def __init__(self):
        self.prompts: list[str] = []

    def apply_chat_template(self, history, tokenize=False, add_generation_prompt=True):
        prompt = " | ".join(f"{m['role']}:{m['content']}" for m in history)
        self.prompts.append(prompt)
        return prompt

    def encode(self, text, add_special_tokens=False):
        return list(range(len(text.split())))


class _FakeStats:
    total_bytes = 2 * 1024 * 1024
    fp16_reference_bytes = 8 * 1024 * 1024
    compression_ratio = 4.0


class _FakeCache:
    def memory_stats(self):
        return _FakeStats()


class _FakeRuntime:
    def __init__(self):
        self.loaded_model = SimpleNamespace(tokenizer=_FakeTokenizer())
        self.config = SimpleNamespace(
            model_name_or_path="fake-bonsai",
            bits=4,
            key_bits=None,
            value_bits=None,
            mode="mse",
            residual_length=16,
            sink_tokens=4,
        )
        self.device = "cpu"
        self.last_cache = _FakeCache()
        self.stream_calls: list[dict] = []

    def stream_text(self, prompt, **kwargs):
        self.stream_calls.append({"prompt": prompt, **kwargs})
        yield "Hello"
        yield " world"


def test_backend_health_models_and_chat_stream():
    fastapi_testclient = pytest.importorskip("fastapi.testclient")
    mod = _load_backend_module()
    fake = _FakeRuntime()

    with fastapi_testclient.TestClient(mod.app) as client:
        mod.runtime = fake

        health = client.get("/api/health")
        assert health.status_code == 200
        body = health.json()
        assert body["status"] == "ok"
        assert body["model"] == "fake-bonsai"
        assert body["cache"]["bits"] == 4
        assert body["cache"]["compressed_attention"] is False

        models = client.get("/api/models")
        assert models.status_code == 200
        payload = models.json()
        assert payload["models"] == ["fake-bonsai"]
        assert {p["id"] for p in payload["presets"]} == {
            "bonsai-4bit-mse",
            "bonsai-k4-v3",
            "bonsai-k4-v2",
            "bonsai-prod",
        }

        response = client.post(
            "/api/chat",
            json={
                "messages": [{"role": "user", "content": "Hi there"}],
                "max_new_tokens": 4,
                "temperature": 0.0,
            },
        )
        assert response.status_code == 200
        frames = [
            json.loads(line[len("data:") :].strip())
            for line in response.text.splitlines()
            if line.startswith("data:")
        ]
        tokens = "".join(f["token"] for f in frames if f.get("done") is False)
        assert tokens == "Hello world"
        final = frames[-1]
        assert final["done"] is True
        assert final["eval_count"] >= 1
        assert final["ttft_ms"] >= 0
        assert final["kv_cache_mb"] == pytest.approx(2.0)
        assert final["fp16_kv_mb"] == pytest.approx(8.0)
        assert final["compression_ratio"] == pytest.approx(4.0)
        assert fake.stream_calls and fake.stream_calls[0]["prompt"] == "user:Hi there"
        # Per-request override restored after the stream.
        assert fake.config.bits == 4


def test_backend_load_runtime_compressed_attention_env(monkeypatch):
    mod = _load_backend_module()
    captured = {}

    class _StubRuntime:
        def __init__(self, config):
            captured["config"] = config

        def load(self):
            return self

    monkeypatch.setattr(mod, "TurboQuantRuntime", _StubRuntime)
    monkeypatch.setenv("TBQ_COMPRESSED_ATTENTION", "true")
    mod._load_runtime()
    assert captured["config"].use_compressed_attention is True

    monkeypatch.setenv("TBQ_COMPRESSED_ATTENTION", "false")
    mod._load_runtime()
    assert captured["config"].use_compressed_attention is False
