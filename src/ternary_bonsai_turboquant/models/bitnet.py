from __future__ import annotations

from .loader import DefaultModelAdapter


class BitNetModelAdapter(DefaultModelAdapter):
    """Adapter for BitNet-style causal LMs."""

    family = "bitnet"


def is_bitnet_model_type(model_type: str) -> bool:
    return "bitnet" in model_type.lower()
