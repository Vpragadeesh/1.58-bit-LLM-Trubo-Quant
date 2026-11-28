from __future__ import annotations

from dataclasses import dataclass

from ..compression import RotationBackend
from ..models import LoadedModel, ModelLoadSpec, load_model_bundle


@dataclass(slots=True)
class TurboQuantRuntimeConfig(ModelLoadSpec):
    """Runtime-facing configuration preserved for compatibility."""

    bits: int = 4
    key_bits: int | None = None
    value_bits: int | None = None
    residual_length: int = 128
    sink_tokens: int = 4
    rotation_shift: int = 0
    sliding_window: int | None = None
    mode: str = "mse"
    rotation_backend: RotationBackend = RotationBackend.RANDOM_ORTHOGONAL


class TurboQuantLoader:
    """Load a tokenizer/model bundle for the runtime."""

    def __init__(self, config: TurboQuantRuntimeConfig):
        self.config = config

    def load(self) -> LoadedModel:
        return load_model_bundle(self.config)
