from __future__ import annotations

import types

import torch

from ternary_bonsai_turboquant.runtime.generation import GenerationEngine
from ternary_bonsai_turboquant.runtime.scheduler import GenerationRequest, ScheduledGeneration


class _MockModel:
    def __init__(self, new_tokens: int = 5):
        self.new_tokens = new_tokens
        self.prefill_lengths: list[int] = []
        self.generate_input_length: int | None = None

    def __call__(self, input_ids=None, past_key_values=None, use_cache=True, return_dict=True, **kwargs):
        self.prefill_lengths.append(int(input_ids.shape[-1]))
        return types.SimpleNamespace(past_key_values=past_key_values)

    def generate(self, **kwargs):
        ids = kwargs.get("input_ids")
        if ids is None:
            return None
        self.generate_input_length = int(ids.shape[-1])
        generated = torch.full((ids.shape[0], self.new_tokens), 7, dtype=ids.dtype)
        return torch.cat([ids, generated], dim=-1)


class _MockTokenizer:
    def decode(self, ids, skip_special_tokens: bool = True):
        return ",".join(str(int(i)) for i in ids)


class _MockLoadedModel:
    def __init__(self, new_tokens: int = 5):
        self.model = _MockModel(new_tokens=new_tokens)
        self.tokenizer = _MockTokenizer()
        self.config = None
        self.device = torch.device("cpu")
        self.adapter = types.SimpleNamespace(build_cache_kwargs=lambda config, **kwargs: kwargs)


class _ListStreamer:
    def __init__(self, items):
        self._items = items

    def __iter__(self):
        return iter(self._items)


def _engine(new_tokens: int = 5) -> GenerationEngine:
    return GenerationEngine(_MockLoadedModel(new_tokens=new_tokens), cache_factory=lambda: None)


def _schedule_inputs(engine: GenerationEngine, length: int) -> None:
    ids = torch.arange(length, dtype=torch.long).reshape(1, length) % 100
    engine.scheduler.build_inputs = lambda prompt: {
        "input_ids": ids,
        "attention_mask": torch.ones_like(ids),
    }


def _request(max_new_tokens: int = 5) -> GenerationRequest:
    return GenerationRequest(
        prompt="hello",
        max_new_tokens=max_new_tokens,
        temperature=0.0,
        top_p=1.0,
        use_turboquant_cache=False,
    )


def test_generate_counts_only_new_tokens_for_short_prompt():
    engine = _engine(new_tokens=5)
    _schedule_inputs(engine, length=5)

    result = engine.generate(_request(max_new_tokens=5))

    assert result.input_token_count == 5
    assert result.output_token_count == 5
    assert result.text == "7,7,7,7,7"


def test_chunked_prefill_counts_only_new_tokens_for_long_prompt():
    engine = _engine(new_tokens=5)
    _schedule_inputs(engine, length=2049)

    result = engine.generate(_request(max_new_tokens=5))

    assert result.input_token_count == 2049
    assert result.output_token_count == 5
    assert result.text == "7,7,7,7,7"
    assert engine.loaded_model.model.prefill_lengths == [1024, 1024]
    assert engine.loaded_model.model.generate_input_length == 1


def test_stream_records_last_cache():
    engine = _engine()
    sentinel = object()
    scheduled = ScheduledGeneration(
        inputs={},
        generate_kwargs={},
        cache=sentinel,
        streamer=_ListStreamer(["a", "b"]),
    )
    engine.scheduler.schedule = lambda request, streaming=False: scheduled

    assert list(engine.stream(_request())) == ["a", "b"]
    assert engine.last_cache is sentinel
