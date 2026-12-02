from __future__ import annotations

from dataclasses import dataclass
import threading
import time
from typing import Any, Iterator

import torch

from ..cache import TurboQuantCache
from .scheduler import GenerationRequest, GenerationScheduler


@dataclass(slots=True)
class GenerationResult:
    """Result returned by the generation engine."""

    prompt: str
    text: str
    input_token_count: int
    output_token_count: int
    elapsed_seconds: float


class GenerationEngine:
    """Run non-streaming and streaming generation against a loaded model."""

    def __init__(self, loaded_model, cache_factory):
        self.loaded_model = loaded_model
        self.scheduler = GenerationScheduler(loaded_model, cache_factory)
        self.last_cache: TurboQuantCache | None = None

    def _chunked_prefill(self, inputs: dict[str, Any], generate_kwargs: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
        input_ids = inputs.get("input_ids")
        if input_ids is None or input_ids.shape[-1] <= 1024:
            return inputs, generate_kwargs
            
        chunk_size = 1024
        past_key_values = generate_kwargs.get("past_key_values", None)
        
        for i in range(0, input_ids.shape[-1] - 1, chunk_size):
            end_idx = min(i + chunk_size, input_ids.shape[-1] - 1)
            chunk_ids = input_ids[:, i:end_idx]
            
            chunk_kwargs = {}
            if "attention_mask" in inputs:
                chunk_kwargs["attention_mask"] = inputs["attention_mask"][:, :end_idx]
                
            forward_kwargs = {
                "input_ids": chunk_ids,
                "past_key_values": past_key_values,
                "use_cache": True,
                "return_dict": True,
                **chunk_kwargs,
            }
            try:
                import inspect

                forward = getattr(self.loaded_model.model, "forward", None)
                if forward is not None and "logits_to_keep" in inspect.signature(forward).parameters:
                    forward_kwargs["logits_to_keep"] = 1
            except (TypeError, ValueError, AttributeError):
                pass
            try:
                outputs = self.loaded_model.model(**forward_kwargs)
            except TypeError:
                forward_kwargs.pop("logits_to_keep", None)
                outputs = self.loaded_model.model(**forward_kwargs)
            past_key_values = outputs.past_key_values
            
        new_inputs = dict(inputs)
        new_inputs["input_ids"] = input_ids[:, -1:]
        
        new_kwargs = dict(generate_kwargs)
        new_kwargs["past_key_values"] = past_key_values
        return new_inputs, new_kwargs

    def generate(self, request: GenerationRequest) -> GenerationResult:
        scheduled = self.scheduler.schedule(request, streaming=False)
        self.last_cache = scheduled.cache
        start = time.perf_counter()
        with torch.no_grad():
            inputs, generate_kwargs = self._chunked_prefill(scheduled.inputs, scheduled.generate_kwargs)
            output_ids = self.loaded_model.model.generate(**inputs, **generate_kwargs)
        elapsed = time.perf_counter() - start
        prompt_length = scheduled.inputs["input_ids"].shape[-1]
        # Chunked prefill hands only the final prompt token to ``generate``, so the
        # number of generated tokens is relative to what ``generate`` actually saw.
        model_input_length = inputs["input_ids"].shape[-1]
        generated_length = output_ids.shape[-1] - model_input_length
        text = self.loaded_model.tokenizer.decode(
            output_ids[0, model_input_length:], skip_special_tokens=True
        )
        return GenerationResult(
            prompt=request.prompt,
            text=text,
            input_token_count=prompt_length,
            output_token_count=generated_length,
            elapsed_seconds=elapsed,
        )

    def stream(self, request: GenerationRequest) -> Iterator[str]:
        scheduled = self.scheduler.schedule(request, streaming=True)
        self.last_cache = scheduled.cache

        def _run() -> None:
            with torch.no_grad():
                inputs, generate_kwargs = self._chunked_prefill(scheduled.inputs, scheduled.generate_kwargs)
                self.loaded_model.model.generate(**inputs, **generate_kwargs)

        thread = threading.Thread(target=_run, daemon=True)
        thread.start()
        assert scheduled.streamer is not None
        yield from scheduled.streamer
        thread.join()
