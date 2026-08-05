from __future__ import annotations

from .loader import DefaultModelAdapter


class BonsaiModelAdapter(DefaultModelAdapter):
    """Adapter for native Bonsai-style causal LMs."""

    family = "bonsai"


def is_bonsai_model_type(model_type: str) -> bool:
    return "bonsai" in model_type.lower() or "ternary" in model_type.lower()
