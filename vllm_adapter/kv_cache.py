from turboquant import TurboQuantConfig


class TurboQuantKVCache:
    def __init__(self, config: TurboQuantConfig):
        self.config = config
        self._cache = None

    @staticmethod
    def get_supported_dtypes() -> list:
        from vllm_adapter.config import TURBOQUANT_PROFILES
        return list(TURBOQUANT_PROFILES.keys())

    def build(self, num_blocks: int, block_size: int, num_layers: int,
              num_heads: int, head_size: int, dtype, device):
        pass

    def set_block(self, layer_idx: int, block_idx: int, key: dict, value: dict):
        pass

    def get_block(self, layer_idx: int, block_idx: int):
        pass
