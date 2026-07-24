from typing import List, Optional, Tuple

import torch

from .cache import TurboQuantCache
from .config import TurboQuantConfig


class TurboQuantDynamicCache:
    def __init__(self, config: TurboQuantConfig, device: str = "cpu"):
        self.config = config
        self._cache = TurboQuantCache(config)
        self._device = device
        self._seq_lengths = {}

    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        layer_idx: int,
        *args,
        **kwargs,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        key_states = key_states.contiguous()
        value_states = value_states.contiguous()
        self._cache.update(key_states, value_states, layer_idx)
        self._seq_lengths[layer_idx] = self._seq_lengths.get(layer_idx, 0) + key_states.shape[-2]
        return self._cache.get(layer_idx)

    def get_seq_length(self, layer_idx: Optional[int] = None) -> int:
        if layer_idx is not None:
            return self._seq_lengths.get(layer_idx, 0)
        return max(self._seq_lengths.values()) if self._seq_lengths else 0

    def get_max_length(self) -> Optional[int]:
        return None

    def get_mask_sizes(self, query_length: int, layer_idx: int) -> Tuple[int, int]:
        kv_length = self._seq_lengths.get(layer_idx, 0) + query_length
        return kv_length, 0

    def has_previous_state(self, layer_idx: Optional[int] = None) -> bool:
        return len(self._seq_lengths) > 0

    def get_max_cache_shape(self, layer_idx: int = 0) -> int:
        return self.get_seq_length(layer_idx)

    def crop(self, max_length: int):
        for layer_idx in list(self._seq_lengths.keys()):
            seq_len = self._seq_lengths[layer_idx]
            if seq_len > max_length:
                self._seq_lengths[layer_idx] = max_length

    def batch_repeat_interleave(self, repeats: int):
        pass

    def batch_select_indices(self, indices: torch.Tensor):
        pass

    def reorder_cache(self, beam_idx: torch.LongTensor):
        for layer_idx in list(self._seq_lengths.keys()):
            keys = self._cache.get_compressed_keys(layer_idx)
            vals = self._cache.get_compressed_values(layer_idx)
            if not keys or not vals:
                continue
            reordered_keys = [self._reorder_compressed(k, beam_idx) for k in keys]
            reordered_vals = [self._reorder_compressed(v, beam_idx) for v in vals]
            self._cache._keys[layer_idx] = reordered_keys
            self._cache._values[layer_idx] = reordered_vals

    def _reorder_compressed(self, compressed, beam_idx):
        ci, sc, sc_min, sc_max, qjl_codes, qjl_shape, orig_shape, orig_dtype = compressed
        new_ci = ci[beam_idx]
        new_sc = sc[beam_idx]
        new_qjl = qjl_codes[beam_idx]
        return (new_ci, new_sc, sc_min, sc_max, new_qjl, qjl_shape, orig_shape, orig_dtype)

    def reset(self):
        self._cache.reset()
        self._seq_lengths.clear()

    def to(self, device: torch.device):
        self._device = str(device)
        self._cache.to(device)
        return self
