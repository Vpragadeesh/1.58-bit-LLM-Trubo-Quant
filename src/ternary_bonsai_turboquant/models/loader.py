from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

import torch

from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from transformers.configuration_utils import PretrainedConfig
from transformers.tokenization_utils_base import PreTrainedTokenizerBase


def _resolve_device(device: str | torch.device) -> torch.device:
    if isinstance(device, torch.device):
        return device
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


@dataclass(slots=True)
class ModelLoadSpec:
    """Configuration for loading a causal LM backend."""

    model_name_or_path: str
    device: str | torch.device = "auto"
    torch_dtype: str | torch.dtype | None = "auto"
    device_map: Any | None = None
    trust_remote_code: bool = False
    local_files_only: bool = False
    use_flash_attention_2: bool = False
    compile_model: bool = False
    load_in_4bit: bool = False
    use_compressed_attention: bool = False


@dataclass(slots=True)
class LoadedModel:
    """Loaded model/tokenizer pair plus the resolved adapter."""

    model: torch.nn.Module
    tokenizer: PreTrainedTokenizerBase
    adapter: "BaseModelAdapter"
    config: PretrainedConfig

    @property
    def device(self) -> torch.device:
        try:
            return next(self.model.parameters()).device
        except StopIteration:
            return torch.device("cpu")


class BaseModelAdapter(Protocol):
    """Backend adapter protocol."""

    family: str

    def load_tokenizer(self, spec: ModelLoadSpec) -> PreTrainedTokenizerBase: ...

    def load_model(self, spec: ModelLoadSpec) -> torch.nn.Module: ...

    def build_cache_kwargs(self, config: PretrainedConfig, **kwargs) -> dict[str, Any]: ...


class DefaultModelAdapter:
    """Generic Transformers causal LM adapter."""

    family = "transformers"

    def load_tokenizer(self, spec: ModelLoadSpec) -> PreTrainedTokenizerBase:
        tokenizer = AutoTokenizer.from_pretrained(
            spec.model_name_or_path,
            trust_remote_code=spec.trust_remote_code,
            local_files_only=spec.local_files_only,
        )
        if tokenizer.pad_token is None and tokenizer.eos_token is not None:
            tokenizer.pad_token = tokenizer.eos_token
        return tokenizer

    def load_model(self, spec: ModelLoadSpec) -> torch.nn.Module:
        model_kwargs: dict[str, Any] = {
            "trust_remote_code": spec.trust_remote_code,
            "local_files_only": spec.local_files_only,
            "low_cpu_mem_usage": True,
        }
        if spec.device_map is not None:
            model_kwargs["device_map"] = spec.device_map
        if spec.torch_dtype is not None and spec.torch_dtype != "auto":
            model_kwargs["dtype"] = getattr(torch, spec.torch_dtype) if isinstance(spec.torch_dtype, str) else spec.torch_dtype
        if spec.use_compressed_attention:
            from ..compression.attention import register_turboquant_attention

            register_turboquant_attention()
            if spec.use_flash_attention_2:
                model_kwargs["attn_implementation"] = "flash_attention_2"
            else:
                model_kwargs["attn_implementation"] = "turboquant"
        elif spec.use_flash_attention_2:
            model_kwargs["attn_implementation"] = "flash_attention_2"
        else:
            model_kwargs["attn_implementation"] = "sdpa"

        if spec.load_in_4bit and torch.cuda.is_available():
            if spec.torch_dtype == "auto" or spec.torch_dtype is None:
                compute_dtype = torch.float16
            else:
                compute_dtype = getattr(torch, spec.torch_dtype) if isinstance(spec.torch_dtype, str) else spec.torch_dtype
            model_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=compute_dtype,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
            )
            model_kwargs["device_map"] = spec.device_map or {"": 0}

        model = AutoModelForCausalLM.from_pretrained(spec.model_name_or_path, **model_kwargs)
        model.eval()
        if spec.compile_model and hasattr(torch, "compile"):
            model = torch.compile(model)
        if spec.device_map is None and "device_map" not in model_kwargs:
            model = model.to(_resolve_device(spec.device))
        return model

    def build_cache_kwargs(self, config: PretrainedConfig, **kwargs) -> dict[str, Any]:
        return dict(kwargs)


def resolve_model_adapter(model_name_or_path: str, config: PretrainedConfig | None = None) -> DefaultModelAdapter:
    model_type = getattr(config, "model_type", "").lower()
    type_and_path = model_type + " " + model_name_or_path.lower()
    
    if "bonsai" in type_and_path or "ternary" in type_and_path:
        from .bonsai import BonsaiModelAdapter
        return BonsaiModelAdapter()
    if "bitnet" in type_and_path:
        from .bitnet import BitNetModelAdapter
        return BitNetModelAdapter()
    return DefaultModelAdapter()


def load_model_bundle(spec: ModelLoadSpec) -> LoadedModel:
    config = AutoConfig.from_pretrained(
        spec.model_name_or_path,
        trust_remote_code=spec.trust_remote_code,
        local_files_only=spec.local_files_only,
    )
    adapter = resolve_model_adapter(spec.model_name_or_path, config)
    tokenizer = adapter.load_tokenizer(spec)
    model = adapter.load_model(spec)
    return LoadedModel(model=model, tokenizer=tokenizer, adapter=adapter, config=config)
