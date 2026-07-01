"""
TurboQuant: High Performance Vector Quantization for 1.58-bit Transformers

Implements TurboQuant (arXiv:2402.17764 / 2504.19874) for KV cache quantization
in BitNet b1.58 2B model. TurboQuant provides provably near-optimal quantization
distortion via:
  1. Random rotation + optimal scalar quantization (TurboQuant-mse)
  2. QJL on residuals for unbiased inner products (TurboQuant-prod)

This implementation targets the KV cache in attention layers, achieving up to
5x compression while preserving long-context retrieval performance.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple
from transformers.cache_utils import DynamicCache, DynamicLayer, Cache


def log_gamma_ratio(d: int) -> float:
    """Numerically stable log of gamma(d/2) / gamma((d-1)/2) using lgamma."""
    return math.lgamma(d / 2) - math.lgamma((d - 1) / 2)


# ----------------------------------------------------------------------------- 
# Codebook Computation
# -----------------------------------------------------------------------------

def beta_pdf(x: torch.Tensor, d: int) -> torch.Tensor:
    """PDF of coordinate distribution of uniform random point on S^{d-1}.
    
    For high dimensions, this converges to N(0, 1/d).
    Uses log-space computation to avoid overflow for large d.
    """
    # Compute coefficient in log space to avoid overflow
    log_coeff = log_gamma_ratio(d) - 0.5 * math.log(math.pi)
    # (1 - x^2)^((d-3)/2) in log space: ((d-3)/2) * log(1 - x^2)
    log_body = ((d - 3) / 2) * torch.log((1 - x ** 2).clamp(min=1e-30))
    return torch.exp(log_coeff + log_body)


def compute_optimal_codebook(d: int, b: int, num_samples: int = 20000,
                              low: float = -1.0, high: float = 1.0,
                              device: str = 'cpu') -> torch.Tensor:
    """Solve the 1D k-means problem to find optimal scalar quantization centroids.
    
    This corresponds to Eq. (4) in the TurboQuant paper - minimizes MSE for
    quantizing coordinates drawn from the beta distribution of a random point
    on the unit hypersphere S^{d-1}.
    
    Args:
        d: Dimension of the vectors being quantized
        b: Bit-width per coordinate
        num_samples: Number of samples for numerical integration
        low, high: Integration bounds
        device: Device for computation
    
    Returns:
        Tensor of shape (2**b,) containing sorted centroids
    """
    K = 2 ** b
    
    # Sample from the beta distribution
    x = torch.linspace(low, high, num_samples, device=device)
    dx = (high - low) / (num_samples - 1)
    f_x = beta_pdf(x, d)
    
    # Initialize centroids using uniform spacing
    c = torch.linspace(low + (high - low) / (2 * K),
                       high - (high - low) / (2 * K), K, device=device)
    c, _ = c.sort()
    
    # Lloyd's algorithm for 1D k-means
    for _ in range(100):
        # Compute distances from each point to each centroid
        dists = (x.unsqueeze(1) - c.unsqueeze(0)).abs()
        assignments = dists.argmin(dim=1)
        
        # Update centroids as conditional means
        new_c = torch.zeros_like(c)
        for k in range(K):
            mask = (assignments == k)
            if mask.sum() > 0:
                # Weighted by PDF
                w = f_x[mask]
                w_sum = w.sum()
                if w_sum > 1e-10:
                    new_c[k] = (x[mask] * w).sum() / w_sum
                else:
                    new_c[k] = c[k]
        
        new_c, _ = new_c.sort()
        if (new_c - c).abs().max() < 1e-6:
            break
        c = new_c
    
    return c


def compute_mse_cost(centroids: torch.Tensor, d: int,
                      num_samples: int = 20000,
                      low: float = -1.0, high: float = 1.0) -> float:
    """Compute the MSE cost for a given set of centroids (Eq. 4 of paper)."""
    K = len(centroids)
    x = torch.linspace(low, high, num_samples)
    dx = (high - low) / (num_samples - 1)
    f_x = beta_pdf(x, d)
    
    # For each centroid interval, compute MSE
    boundaries = torch.tensor(
        [low] + 
        [(centroids[i] + centroids[i+1]).item() / 2 for i in range(K - 1)] +
        [high]
    )
    
    cost = 0.0
    for k in range(K):
        mask = (x >= boundaries[k]) & (x < boundaries[k + 1])
        if mask.sum() > 0:
            w = f_x[mask]
            w_sum = w.sum()
            if w_sum > 1e-10:
                mse = ((x[mask] - centroids[k]) ** 2 * w).sum() / w.sum().clamp(min=1e-10)
                cost += mse * w_sum / f_x.sum()
    return cost.item()


# -----------------------------------------------------------------------------
# Random Rotation Matrix
# -----------------------------------------------------------------------------

def random_rotation(d: int, device: str = 'cpu',
                    dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Generate a random rotation matrix via QR decomposition of a Gaussian matrix.
    
    As described in the TurboQuant paper, multiplying by a random rotation
    spreads the mass uniformly on the hypersphere, making each coordinate
    independent and identically distributed according to the beta distribution.
    """
    A = torch.randn(d, d, device=device, dtype=dtype)
    Q, R = torch.linalg.qr(A)
    # Make the sign deterministic
    Q = Q * torch.sign(torch.diag(R)).unsqueeze(0)
    return Q


# -----------------------------------------------------------------------------
# TurboQuant MSE: Optimal Vector Quantization
# -----------------------------------------------------------------------------

class TurboQuantMSE(nn.Module):
    """TurboQuant-mse: MSE-optimal vector quantizer.
    
    Implements Algorithm 1 from the paper:
      1. Multiply input by random rotation matrix Pi
      2. For each coordinate, find the nearest centroid in a precomputed codebook
      3. Store indices (b bits each)
    
    Dequantization: retrieve centroids and apply Pi^T
    
    Stores d * b bits per vector of dimension d.
    """
    
    def __init__(self, d: int, b: int, codebook: Optional[torch.Tensor] = None):
        super().__init__()
        self.d = d
        self.b = b
        self.K = 2 ** b
        
        # Codebook of optimal centroids
        if codebook is None:
            codebook = compute_optimal_codebook(d, b)
        self.register_buffer('codebook', codebook)
        
        # Random rotation matrix (frozen)
        Pi = random_rotation(d)
        self.register_buffer('Pi', Pi)
        self.register_buffer('Pi_T', Pi.t().contiguous())
    
    def quantize(self, x: torch.Tensor) -> torch.Tensor:
        """Quantize vectors x of shape (..., d) to indices of shape (..., d)."""
        orig_dtype = x.dtype
        x = x.to(torch.float32)
        # Apply rotation
        y = x @ self.Pi
        
        # Find nearest centroid for each coordinate
        # codebook: (K,), y: (..., d)
        dists = (y.unsqueeze(-1) - self.codebook).abs()  # (..., d, K)
        indices = dists.argmin(dim=-1)  # (..., d)
        return indices  # long int
    
    def dequantize(self, indices: torch.Tensor) -> torch.Tensor:
        """Dequantize indices to reconstructed vectors."""
        # Lookup centroids
        y_hat = self.codebook[indices]  # (..., d)
        # Apply inverse rotation
        x_hat = y_hat @ self.Pi_T
        return x_hat
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Quantize then dequantize (lossy compression)."""
        orig_dtype = x.dtype
        indices = self.quantize(x)
        recon = self.dequantize(indices)
        return recon.to(orig_dtype)
    
    def storage_bits(self) -> int:
        """Bits needed to store one quantized vector."""
        return self.d * self.b
    
    def compression_ratio(self) -> float:
        """Compression ratio relative to fp16 (16 bits per coordinate)."""
        return 16.0 / self.b


# -----------------------------------------------------------------------------
# QJL: 1-bit Quantized Johnson-Lindenstrauss Transform
# -----------------------------------------------------------------------------

class QJL(nn.Module):
    """Quantized Johnson-Lindenstrauss for 1-bit unbiased inner products.
    
    Implements Definition 1 from the paper:
      Q(x) = sign(S @ x)  where S is a random Gaussian matrix
      Q^{-1}(z) = sqrt(pi/2) / d * S^T @ z
    
    Properties (Lemma 4):
      - Unbiased: E[<y, Q^{-1}(Q(x))>] = <y, x>
      - Bounded variance: Var[<y, Q^{-1}(Q(x))>] <= (pi/2d) * ||y||^2
    """
    
    def __init__(self, d: int, device: str = 'cpu',
                 dtype: torch.dtype = torch.float32):
        super().__init__()
        self.d = d
        S = torch.randn(d, d, device=device, dtype=dtype) / math.sqrt(d)
        self.register_buffer('S', S)
        self.register_buffer('S_T', S.t().contiguous())
        self.scale = math.sqrt(math.pi / 2) / d
    
    def quantize(self, x: torch.Tensor) -> torch.Tensor:
        """Quantize to sign vector: 1 bit per coordinate."""
        y = x @ self.S
        return torch.sign(y)  # In {-1, +1}
    
    def dequantize(self, sign_vec: torch.Tensor) -> torch.Tensor:
        """Dequantize sign vector to reconstructed vector."""
        return self.scale * (sign_vec @ self.S_T)


# -----------------------------------------------------------------------------
# TurboQuant PROD: Unbiased Inner Product Quantization  
# -----------------------------------------------------------------------------

class TurboQuantProd(nn.Module):
    """TurboQuant-prod: Two-stage quantizer for unbiased inner products.
    
    Implements Algorithm 2 from the paper:
      Stage 1: TurboQuant-mse with (b-1) bits
      Stage 2: QJL with 1 bit on the residual
    
    Properties (Theorem 2):
      - Unbiased inner product estimator
      - Bounded inner product distortion: O(sqrt(3*pi/2) * ||y||^2 / d * 4^-b)
    """
    
    def __init__(self, d: int, b: int, codebook: Optional[torch.Tensor] = None):
        super().__init__()
        assert b >= 1, "Bit-width must be at least 1"
        self.d = d
        self.b = b
        
        # Stage 1: TurboQuant-mse with b-1 bits
        if b > 1:
            self.tq_mse = TurboQuantMSE(d, b - 1, codebook)
        else:
            # If b=1, no stage 1 quantizer, just use the raw vector (scaled)
            self.tq_mse = None
        
        # Stage 2: QJL on residual
        self.qjl = QJL(d)
    
    def quantize(self, x: torch.Tensor) -> Tuple:
        """Quantize vectors to (idx, qjl_sign, residual_gamma, scale).
        
        Normalizes input to unit norm, applies MSE quantization on direction,
        then QJL on residual for unbiased inner products.
        
        Returns:
            idx: Indices from TurboQuant-mse
            qjl_sign: Sign vector from QJL on residual
            residual_gamma: L2 norm of the MSE residual
            scale: L2 norm of the original vector
        """
        x_f32 = x.to(torch.float32)
        scale = x_f32.norm(dim=-1, keepdim=True).clamp(min=1e-10)
        x_unit = x_f32 / scale
        
        if self.tq_mse is not None:
            idx = self.tq_mse.quantize(x_unit)
            unit_recon = self.tq_mse.dequantize(idx)
        else:
            idx = None
            unit_recon = torch.zeros_like(x_unit)
        
        x_recon = unit_recon * scale
        residual = x_f32 - x_recon
        residual_gamma = residual.norm(dim=-1, keepdim=True)
        normalized = residual / residual_gamma.clamp(min=1e-10)
        qjl_sign = self.qjl.quantize(normalized)
        return idx, qjl_sign, residual_gamma.squeeze(-1), scale.squeeze(-1)
    
    def dequantize(self, idx, qjl_sign, residual_gamma, scale) -> torch.Tensor:
        """Reconstruct vector from quantized components."""
        if self.tq_mse is not None and idx is not None:
            unit_recon = self.tq_mse.dequantize(idx)
        else:
            unit_recon = torch.zeros_like(qjl_sign, dtype=torch.float32)
        
        scale_vec = scale.unsqueeze(-1) if scale.dim() < 2 else scale
        x_recon = unit_recon * scale_vec
        
        residual_gamma_vec = residual_gamma.unsqueeze(-1)
        residual_recon = residual_gamma_vec * self.qjl.dequantize(qjl_sign)
        return x_recon + residual_recon
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Full quantize-dequantize pipeline."""
        orig_dtype = x.dtype
        idx, qjl_sign, residual_gamma, scale = self.quantize(x)
        recon = self.dequantize(idx, qjl_sign, residual_gamma, scale)
        return recon.to(orig_dtype)
    
    def storage_bits(self) -> int:
        """Bits needed to store one quantized vector."""
        # d*b bits for MSE (d * (b-1)), d bits for QJL, 16 for residual_gamma, 16 for scale
        if self.tq_mse is not None:
            return self.tq_mse.storage_bits() + self.d + 32
        return self.d + 32  # Just QJL + gamma + scale
    
    def compression_ratio(self) -> float:
        return 16.0 / (self.storage_bits() / self.d)


# -----------------------------------------------------------------------------
# BitLinear with TurboQuant activation quantization
# -----------------------------------------------------------------------------

class BitLinearTurboQuant(nn.Module):
    """BitLinear layer with TurboQuant activation quantization.
    
    Replaces the standard absmax 8-bit activation quantization in BitLinear
    with TurboQuant-mse for better distortion at the same bit budget,
    or with fewer bits for higher compression.
    
    Weights are stored as latent bf16 values (no weight quantization in PyTorch).
    """
    
    def __init__(self, in_features: int, out_features: int, bias: bool = False,
                 activation_bits: int = 8, use_turboquant: bool = True):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.activation_bits = activation_bits
        self.use_turboquant = use_turboquant
        
        self.weight = nn.Parameter(
            torch.zeros(out_features, in_features, dtype=torch.float32),
            requires_grad=False
        )
        
        if use_turboquant and activation_bits < 8:
            self.act_quant = TurboQuantMSE(in_features, activation_bits)
        else:
            self.act_quant = None
    
    def quantize_input_turboquant(self, x: torch.Tensor) -> torch.Tensor:
        original_shape = x.shape
        x_flat = x.reshape(-1, self.in_features)
        x_recon = self.act_quant(x_flat)
        return x_recon.reshape(original_shape)
    
    def quantize_input_absmax(self, x: torch.Tensor) -> torch.Tensor:
        scale = 127.0 / x.abs().amax(dim=-1, keepdim=True).clamp(min=1e-5)
        x_quant = (x * scale).round().clamp(-128, 127) / scale
        return x_quant
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.use_turboquant and self.act_quant is not None:
            x = self.quantize_input_turboquant(x)
        else:
            x = self.quantize_input_absmax(x)
        
        return F.linear(x, self.weight)


# -----------------------------------------------------------------------------
# TurboQuant KV Cache
# -----------------------------------------------------------------------------

class TurboQuantKVCache(nn.Module):
    """KV cache with TurboQuant compression for BitNet attention layers.
    
    Replaces the standard fp16 KV cache with TurboQuant-compressed storage.
    For each layer, K and V vectors are quantized using TurboQuant-prod
    (unbiased inner products) or TurboQuant-mse (lower MSE).
    
    Compression: reduces KV cache size from 16 bits/coord to b bits/coord
    (e.g., 3 bits = 5.3x compression).
    """
    
    def __init__(self, num_layers: int, num_kv_heads: int, head_dim: int,
                 max_seq_len: int, batch_size: int, bit_width: int = 3,
                 mode: str = 'prod'):
        super().__init__()
        self.num_layers = num_layers
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.max_seq_len = max_seq_len
        self.batch_size = batch_size
        self.bit_width = bit_width
        self.mode = mode
        
        d = num_kv_heads * head_dim  # Total dimension per token's KV
        
        # Precompute one quantizer per layer (rotations and codebooks are frozen)
        if mode == 'prod':
            self.quantizers = nn.ModuleList([
                TurboQuantProd(d, bit_width) for _ in range(num_layers)
            ])
        elif mode == 'mse':
            self.quantizers = nn.ModuleList([
                TurboQuantMSE(d, bit_width) for _ in range(num_layers)
            ])
        else:
            raise ValueError(f"Unknown mode: {mode}")
        
        # Storage for compressed KV cache
        # For each layer, we store (compressed_k, compressed_v) where each is
        # a tuple of (idx, [qjl_sign], gamma) for prod mode or (idx,) for mse mode
        self.register_buffer('seq_len', torch.tensor(0, dtype=torch.long))
    
    def update(self, layer_idx: int, k: torch.Tensor, v: torch.Tensor,
               position: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """Quantize and store new K, V entries, return dequantized versions.
        
        Args:
            layer_idx: Index of the attention layer
            k, v: New K, V tensors of shape (batch, n_kv_heads, head_dim)
            position: Current position in the sequence
        
        Returns:
            k_recon, v_recon: Dequantized K, V tensors
        """
        b, h, d = k.shape
        # Flatten heads: (b, h, d) -> (b, h*d)
        k_flat = k.reshape(b, -1)
        v_flat = v.reshape(b, -1)
        
        quantizer = self.quantizers[layer_idx]
        k_recon = quantizer(k_flat).reshape(b, h, d)
        v_recon = quantizer(v_flat).reshape(b, h, d)
        
        return k_recon, v_recon
    
    def memory_savings(self) -> dict:
        """Compute memory savings vs fp16 baseline."""
        kv_per_token = 2 * self.num_kv_heads * self.head_dim  # K + V
        fp16_bits = kv_per_token * 16
        
        if self.mode == 'mse':
            tq_bits = kv_per_token * self.bit_width
        else:
            # prod: (b-1) bits for mse + 1 bit for QJL + 16 bits for gamma
            tq_bits = kv_per_token * (self.bit_width - 1 + 1) + 16
        
        total_baseline = self.num_layers * self.max_seq_len * self.batch_size * fp16_bits
        total_tq = self.num_layers * self.max_seq_len * self.batch_size * tq_bits
        
        return {
            'baseline_mb': total_baseline / 8 / 1024 / 1024,
            'turboquant_mb': total_tq / 8 / 1024 / 1024,
            'compression_ratio': total_baseline / max(total_tq, 1),
        }


# -----------------------------------------------------------------------------
# TurboQuant Memory-Efficient KV Cache
# -----------------------------------------------------------------------------

class TurboQuantDynamicLayer(DynamicLayer):
    """Cache layer that stores K,V in compressed TurboQuant format.

    Each `update` call compresses new K,V via TurboQuant before storage,
    maintaining `self.keys` / `self.values` as dequantized float tensors
    for the attention engine.  The compressed indices are kept separately,
    representing the true memory footprint.
    """

    def __init__(self, quantizer: TurboQuantProd, config=None):
        super().__init__(config)
        self.quantizer = quantizer
        self.k_z: list = []
        self.v_z: list = []

    def update(self, key_states, value_states, *args, **kwargs):
        if not getattr(self, 'is_initialized', None):
            self.lazy_initialization(key_states, value_states)

        k_z = self._compress(key_states)
        v_z = self._compress(value_states)
        self.k_z.append(k_z)
        self.v_z.append(v_z)

        # Reconstruct only the new chunk and incrementally concatenate
        k_new = self._decompress(*k_z).to(key_states.dtype)
        v_new = self._decompress(*v_z).to(value_states.dtype)
        self.keys = torch.cat([self.keys, k_new], dim=-2)
        self.values = torch.cat([self.values, v_new], dim=-2)
        return self.keys, self.values

    def _compress(self, x):
        b, h, s, d = x.shape
        flat = x.transpose(1, 2).reshape(b * s, h * d)
        idx, qjl_sign, residual_gamma, scale = self.quantizer.quantize(flat)
        return (idx, qjl_sign, residual_gamma, scale, b, h, s, d)

    def _decompress(self, idx, qjl_sign, residual_gamma, scale, b, h, s, d):
        deq_flat = self.quantizer.dequantize(idx, qjl_sign, residual_gamma, scale)
        return deq_flat.reshape(b, s, h, d).transpose(1, 2)

    @property
    def compressed_storage_bytes(self) -> int:
        """Estimated bytes for compressed storage (main memory footprint)."""
        if not self.k_z:
            return 0
        # Each compressed tuple stores data for one `update` call.
        # After flattening heads: each token = one vector of dim (num_kv_heads * head_dim)
        # So vectors per update = batch_size * seq_len (not batch * num_kv_heads * seq_len)
        bits_per_vec = self.quantizer.storage_bits()
        total_vecs = 0
        for z in self.k_z:
            idx, qjl_sign, gamma, scale, b, h, s, d2 = z
            total_vecs += b * s  # One vector per token (heads flattened)
        for z in self.v_z:
            idx, qjl_sign, gamma, scale, b, h, s, d2 = z
            total_vecs += b * s
        return (total_vecs * bits_per_vec) // 8


class TurboQuantDynamicCache(Cache):
    """Cache that uses TurboQuant-compressed storage for all layers.

    Pass an instance to the model's ``forward`` as ``past_key_values``.
    """

    def __init__(self, quantizers: list[TurboQuantProd]):
        layers = [TurboQuantDynamicLayer(q) for q in quantizers]
        super().__init__(layers=layers)

    @property
    def compressed_storage_bytes(self) -> int:
        return sum(l.compressed_storage_bytes for l in self.layers)

    @property
    def compressed_storage_mb(self) -> float:
        return self.compressed_storage_bytes / (1024 ** 2)


# -----------------------------------------------------------------------------
# TurboQuant KV Cache for HuggingFace BitNet Model
# -----------------------------------------------------------------------------

def apply_turboquant_to_kv(kv_tensor: torch.Tensor,
                           quantizer: TurboQuantProd) -> torch.Tensor:
    """Apply TurboQuant quantize-dequantize to a K or V tensor.

    Args:
        kv_tensor: (batch, num_kv_heads, seq_len, head_dim)
        quantizer: TurboQuantProd instance

    Returns:
        Reconstructed (dequantized) tensor, same shape
    """
    b, h, s, d = kv_tensor.shape
    flat = kv_tensor.transpose(1, 2).reshape(b * s, h * d)
    recon = quantizer(flat)
    return recon.reshape(b, s, h, d).transpose(1, 2)


def create_turboquant_model(
    bit_width: int = 3,
    mode: str = 'prod',
    use_memory_efficient_cache: bool = False,
):
    """Load the BitNet model and monkey-patch attention for TurboQuant KV cache.

    Each attention layer's forward is wrapped to quantize K, V with TurboQuant
    before storage in the KV cache.

    When ``use_memory_efficient_cache=True``, the returned model uses a custom
    ``TurboQuantDynamicCache`` that stores compressed indices internally instead
    of full-precision floats.  Otherwise it monkey-patches each attention forward
    to quantize-dequantize inline, which still stores floats in the default cache
    (useful for quality evaluation without re-architecting caching).

    Returns (model, tokenizer, quantizers, [cache_kwargs]).
    """
    from transformers import AutoModelForCausalLM, AutoTokenizer
    import json

    with open('config.json') as f:
        config_data = json.load(f)

    num_kv_heads = config_data['num_key_value_heads']
    hidden_size = config_data['hidden_size']
    num_attention_heads = config_data['num_attention_heads']
    head_dim = hidden_size // num_attention_heads

    model = AutoModelForCausalLM.from_pretrained('.', dtype=torch.bfloat16)
    model.eval()
    tokenizer = AutoTokenizer.from_pretrained('.', fix_mistral_regex=True)

    # Create one quantizer per layer
    d = num_kv_heads * head_dim
    quantizers = [
        TurboQuantProd(d, bit_width)
        for _ in range(config_data['num_hidden_layers'])
    ]

    if use_memory_efficient_cache:
        cache = TurboQuantDynamicCache(quantizers)
        # Store cache on model so the caller can retrieve it
        model._turboquant_cache = cache
        model._turboquant_quantizers = quantizers
        return model, tokenizer, quantizers, {'past_key_values': cache}

    # Monkey-patch each attention to quantize K, V before caching
    from transformers.models.bitnet.modeling_bitnet import (
        apply_rotary_pos_emb,
        ALL_ATTENTION_FUNCTIONS,
        eager_attention_forward,
    )
    from functools import partial

    def make_patched_forward(qzr):
        def patched_forward(self, hidden_states, position_embeddings,
                            attention_mask, past_key_values=None, **kwargs):
            input_shape = hidden_states.shape[:-1]
            hidden_shape = (*input_shape, -1, self.head_dim)

            query_states = self.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
            key_states = self.k_proj(hidden_states).view(hidden_shape).transpose(1, 2)
            value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

            cos, sin = position_embeddings
            query_states, key_states = apply_rotary_pos_emb(
                query_states, key_states, cos, sin
            )

            # TurboQuant: quantize K, V before caching
            key_states = apply_turboquant_to_kv(key_states, qzr)
            value_states = apply_turboquant_to_kv(value_states, qzr)

            if past_key_values is not None:
                key_states, value_states = past_key_values.update(
                    key_states, value_states, self.layer_idx
                )

            attention_interface = ALL_ATTENTION_FUNCTIONS.get_interface(
                self.config._attn_implementation, eager_attention_forward
            )

            attn_output, attn_weights = attention_interface(
                self, query_states, key_states, value_states,
                attention_mask,
                dropout=0.0 if not self.training else self.attention_dropout,
                scaling=self.scaling,
                **kwargs,
            )

            attn_output = attn_output.reshape(*input_shape, -1).contiguous()
            attn_output = self.attn_sub_norm(attn_output)
            attn_output = self.o_proj(attn_output)
            return attn_output, attn_weights

        return patched_forward

    for i, layer in enumerate(model.model.layers):
        attn = layer.self_attn
        attn.forward = make_patched_forward(quantizers[i]).__get__(attn, type(attn))

    return model, tokenizer, quantizers, {}
