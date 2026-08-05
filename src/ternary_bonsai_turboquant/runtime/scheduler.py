from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch
from transformers import TextIteratorStreamer

from ..cache import TurboQuantCache


@dataclass(slots=True)
class GenerationRequest:
    """A backend-agnostic generation request."""

    prompt: str
    max_new_tokens: int = 64
    temperature: float = 0.0
    top_p: float = 1.0
    use_turboquant_cache: bool = True
    extra_generate_kwargs: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class ScheduledGeneration:
    """Prepared tensors and kwargs ready for model.generate()."""

    inputs: dict[str, torch.Tensor]
    generate_kwargs: dict[str, Any]
    cache: TurboQuantCache | None
    streamer: TextIteratorStreamer | None


class GenerationScheduler:
    """Prepare cache, inputs, and streamer plumbing."""

    def __init__(self, loaded_model, cache_factory):
        self.loaded_model = loaded_model
        self.cache_factory = cache_factory

    def build_inputs(self, prompt: str) -> dict[str, torch.Tensor]:
        inputs = self.loaded_model.tokenizer(prompt, return_tensors="pt")
        device = self.loaded_model.device
        return {name: tensor.to(device) for name, tensor in inputs.items()}

    def build_cache(self, request: GenerationRequest) -> TurboQuantCache | None:
        if not request.use_turboquant_cache:
            return None
        return self.cache_factory()

    def build_streamer(self) -> TextIteratorStreamer:
        return TextIteratorStreamer(self.loaded_model.tokenizer, skip_prompt=True, skip_special_tokens=True)

    def schedule(self, request: GenerationRequest, *, streaming: bool = False) -> ScheduledGeneration:
        inputs = self.build_inputs(request.prompt)
        cache = self.build_cache(request)
        generate_kwargs: dict[str, Any] = {
            "max_new_tokens": request.max_new_tokens,
            "use_cache": True,
            **request.extra_generate_kwargs,
        }
        if request.temperature > 0:
            generate_kwargs.update(
                {
                    "do_sample": True,
                    "temperature": request.temperature,
                    "top_p": request.top_p,
                }
            )
        else:
            generate_kwargs["do_sample"] = False
        if cache is not None:
            generate_kwargs["past_key_values"] = cache
        streamer = self.build_streamer() if streaming else None
        if streamer is not None:
            generate_kwargs["streamer"] = streamer
        return ScheduledGeneration(inputs=inputs, generate_kwargs=generate_kwargs, cache=cache, streamer=streamer)
