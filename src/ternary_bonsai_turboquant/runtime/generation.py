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

    def generate(self, request: GenerationRequest) -> GenerationResult:
        scheduled = self.scheduler.schedule(request, streaming=False)
        self.last_cache = scheduled.cache
        start = time.perf_counter()
        with torch.no_grad():
            output_ids = self.loaded_model.model.generate(**scheduled.inputs, **scheduled.generate_kwargs)
        elapsed = time.perf_counter() - start
        prompt_length = scheduled.inputs["input_ids"].shape[-1]
        generated_length = output_ids.shape[-1] - prompt_length
        text = self.loaded_model.tokenizer.decode(output_ids[0], skip_special_tokens=True)
        return GenerationResult(
            prompt=request.prompt,
            text=text,
            input_token_count=prompt_length,
            output_token_count=generated_length,
            elapsed_seconds=elapsed,
        )

    def stream(self, request: GenerationRequest) -> Iterator[str]:
        scheduled = self.scheduler.schedule(request, streaming=True)

        def _run() -> None:
            with torch.no_grad():
                self.loaded_model.model.generate(**scheduled.inputs, **scheduled.generate_kwargs)

        thread = threading.Thread(target=_run, daemon=True)
        thread.start()
        assert scheduled.streamer is not None
        yield from scheduled.streamer
        thread.join()
