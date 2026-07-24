import torch

from .config import TurboQuantConfig
from .rotation import create_hadamard_rotation, apply_rotation, inverse_rotation
from .polar_quant import PolarQuantizer
from .qjl import QJLCorrector


class TurboQuantCache:
    def __init__(self, config: TurboQuantConfig):
        self.config = config
        # Use rotation_dim (next power of 2 >= head_dim) so the Hadamard
        # matrix is always square (n == dim), avoiding the broken inverse path.
        self.rot = create_hadamard_rotation(config.rotation_dim)
        self.polar = PolarQuantizer(
            group_size=config.group_size,
            polar_bits=config.polar_bits,
            codebook_size=config.codebook_size,
        )
        self.qjl = QJLCorrector(
            dim=config.head_dim,
            qjl_bits=config.qjl_bits,
            group_size=config.group_size,
        )
        self._keys = {}
        self._values = {}
        self._device = "cpu"

    def fit_codebook(self, data: torch.Tensor):
        self.polar.fit_codebook(data)

    def _match_device(self, x: torch.Tensor):
        dev = x.device
        if str(dev) != self._device:
            self._device = str(dev)
            for k, v in self.rot.items():
                if isinstance(v, torch.Tensor):
                    self.rot[k] = v.to(dev)
            self.polar.to(dev)
            self.qjl.to(dev)

    def _compress(self, x: torch.Tensor):
        self._match_device(x)
        orig_dtype = x.dtype
        rotated = apply_rotation(x, self.rot)
        if rotated.dtype != orig_dtype:
            rotated = rotated.to(orig_dtype)
        ci, sc, sc_min, sc_max, orig_shape = self.polar.encode(rotated)
        recon = self.polar.decode(ci, (sc, sc_min, sc_max))
        recon = recon.reshape(rotated.shape)
        residual = rotated - recon
        # Store qjl_shape so decode can reshape the correction correctly.
        qjl_codes, qjl_shape = self.qjl.encode(residual)
        return ci, sc, sc_min, sc_max, qjl_codes, qjl_shape, orig_shape, orig_dtype

    def _decompress(self, compressed):
        ci, sc, sc_min, sc_max, qjl_codes, qjl_shape, orig_shape, orig_dtype = compressed
        recon = self.polar.decode(ci, (sc, sc_min, sc_max))
        recon = recon.reshape(*orig_shape)
        # Pass orig_shape to decode so the correction matches recon exactly.
        correction = self.qjl.decode(qjl_codes, orig_shape=qjl_shape)
        correction = correction.reshape(recon.shape)
        rotated = recon + correction
        result = inverse_rotation(rotated, self.rot)
        if result.dtype != orig_dtype:
            result = result.to(orig_dtype)
        return result

    def update(self, key: torch.Tensor, value: torch.Tensor, layer_idx: int):
        key_c = self._compress(key)
        val_c = self._compress(value)
        if layer_idx not in self._keys:
            self._keys[layer_idx] = []
            self._values[layer_idx] = []
        self._keys[layer_idx].append(key_c)
        self._values[layer_idx].append(val_c)

    def get(self, layer_idx: int):
        keys = self._keys.get(layer_idx, [])
        vals = self._values.get(layer_idx, [])
        if not keys:
            return None, None
        k_parts = [self._decompress(k) for k in keys]
        v_parts = [self._decompress(v) for v in vals]
        k = torch.cat(k_parts, dim=-2)
        v = torch.cat(v_parts, dim=-2)
        return k, v

    def get_compressed_keys(self, layer_idx: int):
        return self._keys.get(layer_idx, [])

    def get_compressed_values(self, layer_idx: int):
        return self._values.get(layer_idx, [])

    def reset(self):
        self._keys.clear()
        self._values.clear()

    def to(self, device: torch.device):
        self._device = device
        self.polar.to(device)
        self.qjl.to(device)
        return self
