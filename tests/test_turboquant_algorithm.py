from __future__ import annotations

import pytest
import torch

from ternary_bonsai_turboquant.compression import (
    RotationBackend,
    TurboQuantMode,
    build_beta_codebook,
    build_rotation_state,
    dequantize_tensor,
    quantize_tensor,
)
from ternary_bonsai_turboquant.compression.packing import pack_values, unpack_values
from ternary_bonsai_turboquant.benchmarks import benchmark_rotation


def test_randomized_hadamard_rotation_round_trip_is_exact():
    state = build_rotation_state(8, backend=RotationBackend.RANDOM_ORTHOGONAL, seed=123)
    tensor = torch.randn(3, 5, 8)
    restored = state.inverse(state.apply(tensor))
    assert restored.shape == tensor.shape
    assert torch.allclose(restored, tensor, atol=1e-5, rtol=1e-5)


def test_hadamard_rotation_is_invertible_on_batched_inputs():
    state = build_rotation_state(8, backend=RotationBackend.HADAMARD, seed=123)
    tensor = torch.randn(2, 4, 8, dtype=torch.float16)
    restored = state.inverse(state.apply(tensor))
    assert restored.shape == tensor.shape
    assert restored.dtype == tensor.dtype
    assert torch.allclose(restored.to(torch.float32), tensor.to(torch.float32), atol=1e-3, rtol=1e-3)


def test_random_orthogonal_fallback_is_deterministic_for_non_power_of_two():
    state_a = build_rotation_state(7, backend=RotationBackend.RANDOM_ORTHOGONAL, seed=99)
    state_b = build_rotation_state(7, backend=RotationBackend.RANDOM_ORTHOGONAL, seed=99)
    tensor = torch.randn(4, 7)
    assert torch.allclose(state_a.apply(tensor), state_b.apply(tensor))
    assert torch.allclose(state_a.inverse(state_a.apply(tensor)), tensor, atol=1e-5, rtol=1e-5)


def test_beta_codebook_is_symmetric():
    codebook = build_beta_codebook(64, 4, iterations=12)
    centroids = codebook.centroids
    assert torch.allclose(centroids, -torch.flip(centroids, dims=[0]), atol=1e-3, rtol=1e-3)
    assert torch.all(centroids[1:] >= centroids[:-1])


def test_three_bit_packing_round_trip():
    values = torch.tensor([0, 1, 2, 3, 4, 5, 6, 7, 1, 0, 6], dtype=torch.uint8)
    packed = pack_values(values, bits=3)
    restored = unpack_values(packed, bits=3, count=values.numel())
    assert torch.equal(restored, values)


def test_rotation_benchmark_reports_positive_throughput():
    state = build_rotation_state(8, backend=RotationBackend.RANDOM_ORTHOGONAL, seed=123)
    tensor = torch.randn(2, 4, 8)
    result = benchmark_rotation(state, tensor, repeats=4, warmup=1)
    assert result.batch_shape == tensor.shape
    assert result.vectors_per_second > 0
    assert result.max_round_trip_error < 1e-4


def test_turboquant_mse_supports_2_3_4_8_bit_widths():
    torch.manual_seed(3)
    for dim in (128, 96):
        for bits in (2, 3, 4, 8):
            x = torch.randn(4, dim, dtype=torch.float32)
            packed = quantize_tensor(x, bits=bits, mode=TurboQuantMode.MSE, seed=0)
            restored = dequantize_tensor(packed)
            assert restored.shape == x.shape
            assert restored.dtype == x.dtype
            assert torch.isfinite(restored).all()
            mse = (x - restored).float().square().mean().item()
            if bits >= 4:
                assert mse < 0.02
            elif bits == 3:
                assert mse < 0.06
            else:
                assert mse < 0.20


def test_per_vector_norm_scaling_is_preserved():
    torch.manual_seed(4)
    x = torch.randn(6, 128, dtype=torch.float32)
    packed = quantize_tensor(x, bits=4, mode=TurboQuantMode.MSE, seed=1)
    restored = dequantize_tensor(packed)
    norms = x.norm(dim=-1)
    restored_norms = restored.norm(dim=-1)
    rel = (restored_norms - norms).abs() / norms.clamp_min(1e-6)
    assert torch.all(rel < 2e-2)


def test_turboquant_prod_round_trip_is_finite():
    torch.manual_seed(7)
    tensor = torch.randn(2, 3, 4, 8, dtype=torch.float16)
    packed = quantize_tensor(tensor, bits=4, mode=TurboQuantMode.PROD, rotation_shift=11)
    restored = dequantize_tensor(packed)
    assert restored.shape == tensor.shape
    assert restored.dtype == tensor.dtype
    assert torch.isfinite(restored).all()


def test_turboquant_prod_inner_product_is_unbiased():
    torch.manual_seed(5)
    dim = 64
    x = torch.randn(64, dim)
    x = x / x.norm(dim=-1, keepdim=True)
    estimates = []
    for seed in range(20):
        packed = quantize_tensor(x, bits=2, mode=TurboQuantMode.PROD, seed=seed)
        restored = dequantize_tensor(packed)
        estimates.append((x * restored).sum(dim=-1).mean().item())
    mean = sum(estimates) / len(estimates)
    assert 0.97 < mean < 1.03


def test_turboquant_mse_inner_product_is_biased_at_low_bits():
    torch.manual_seed(5)
    dim = 64
    x = torch.randn(64, dim)
    x = x / x.norm(dim=-1, keepdim=True)
    estimates = []
    for seed in range(20):
        packed = quantize_tensor(x, bits=2, mode=TurboQuantMode.MSE, seed=seed)
        restored = dequantize_tensor(packed)
        estimates.append((x * restored).sum(dim=-1).mean().item())
    mean = sum(estimates) / len(estimates)
    assert mean < 0.95


def test_codec_benchmark_reports_quality_and_throughput():
    from ternary_bonsai_turboquant.benchmarks import benchmark_codec

    torch.manual_seed(0)
    sample = torch.randn(8, 128)
    result = benchmark_codec(sample, bits=4, mode=TurboQuantMode.MSE, repeats=4, warmup=1)
    assert result.mode == TurboQuantMode.MSE
    assert result.cosine_similarity > 0.9
    assert result.vectors_per_second > 0
    assert result.reconstruction_mse >= 0.0
    assert result.inner_product_error >= 0.0


def test_compressed_attention_matches_dequantized_attention():
    from ternary_bonsai_turboquant.compression import compressed_attn_scores

    torch.manual_seed(1)
    batch, heads, qlen, klen, dim = 2, 4, 3, 4, 128
    query = torch.randn(batch, heads, qlen, dim)
    key = torch.randn(batch, heads, klen, dim)

    packed_key = quantize_tensor(key.reshape(batch * heads, klen, dim), bits=4, mode=TurboQuantMode.MSE, seed=0)
    dequantized = dequantize_tensor(packed_key).reshape(batch, heads, klen, dim)
    reference = query @ dequantized.transpose(-1, -2)

    compressed = compressed_attn_scores(query.reshape(batch * heads, qlen, dim), packed_key).reshape(
        batch, heads, qlen, klen
    )
    assert compressed.shape == reference.shape
    # Orthogonal rotation preserves inner products exactly; only fp32 rounding differs.
    assert (compressed - reference).abs().max().item() < 1e-4


def test_synthetic_niah_retrieves_needle():
    from ternary_bonsai_turboquant.benchmarks import niah_summary, run_synthetic_niah

    results = run_synthetic_niah(dimension=128, haystack_keys=128, seed=3, bits=4, top_k=8)
    summary = niah_summary(results)
    assert summary["scans"] == 10
    # With 8-bit centroids and top-8 retrieval, the needle must be recovered.
    assert summary["hit_rate"] > 0.5


def test_comparison_report_writes_json_and_csv(tmp_path):
    from ternary_bonsai_turboquant.benchmarks import BackendSpec, run_comparison_report

    calls = {"n": 0}

    class _Dummy:
        def memory_stats(self):
            stats = type("_S", (), {"compression_ratio": 4.0, "total_bytes": 4, "fp16_reference_bytes": 16})()
            return stats

    def run_once():
        calls["n"] += 1
        return type("_R", (), {"output_token_count": 16})()

    class _DummyCache:
        def memory_stats(self):
            return type(
                "_S", (), {"compression_ratio": 4.0, "total_bytes": 4, "fp16_reference_bytes": 16}
            )()

    specs = [
        BackendSpec(label="fp16", mode="none", bits=0),
        BackendSpec(label="mse4", mode="mse", bits=4),
    ]

    runs = run_comparison_report(
        specs, run_once=run_once, current_cache=_DummyCache, prompt="x", input_token_count=2,
        output_dir=tmp_path,
    )
    assert len(runs) == 2
    assert all(run.tokens_per_second > 0 for run in runs)
    assert (tmp_path / "comparison.csv").exists()
    assert (tmp_path / "comparison.json").exists()
    import json
    rows = json.loads((tmp_path / "comparison.json").read_text())
    assert rows[1]["compression_ratio"] == 4.0


def test_paper_claims_reproduce_distortion_and_unbiasedness():
    from ternary_bonsai_turboquant.benchmarks import BOUND_CONSTANT, validate_paper_claims

    result = validate_paper_claims(dimension=128, vector_count=512, bits=(4, 3, 2), seed=0)
    by_bits = {row.bits: row for row in result.rows}
    # Every measured full-vector distortion must respect the theorem bound.
    assert all(row.within_bound for row in result.rows)
    # Paper's table reports ~0.009 / 0.034 / 0.117 at 4 / 3 / 2 bits; reproduce it.
    assert abs(by_bits[4].measured_mse - 0.009) < 0.002
    assert abs(by_bits[3].measured_mse - 0.034) < 0.003
    assert abs(by_bits[2].measured_mse - 0.117) < 0.004
    # Distortion falls ~4x per added bit (linear in 2^-b).
    ratio = by_bits[3].measured_mse / by_bits[4].measured_mse
    assert 3.0 < ratio < 5.0
    # PROD inner product is unbiased; MSE is biased at low bits.
    assert result.prod_unbiased
    assert result.mse_biased_at_low_bits
    assert BOUND_CONSTANT > 2.1


def test_fwht_last_dim_does_not_mutate_input():
    from ternary_bonsai_turboquant.kernels import fwht_last_dim

    x = torch.randn(2, 8)
    original = x.clone()
    fwht_last_dim(x)
    assert torch.equal(x, original)


def test_inverse_randomized_hadamard_does_not_mutate_input():
    from ternary_bonsai_turboquant.kernels import inverse_randomized_hadamard

    signs = torch.ones(8)
    x = torch.randn(2, 8)
    original = x.clone()
    inverse_randomized_hadamard(x, signs=signs, permutation=None)
    assert torch.equal(x, original)


def test_compressed_attn_scores_supports_fp16_inputs():
    from ternary_bonsai_turboquant.compression import compressed_attn_scores

    torch.manual_seed(2)
    batch, heads, qlen, klen, dim = 2, 4, 3, 4, 128
    query = torch.randn(batch, heads, qlen, dim, dtype=torch.float16)
    key = torch.randn(batch, heads, klen, dim, dtype=torch.float16)

    packed_key = quantize_tensor(
        key.reshape(batch * heads, klen, dim), bits=4, mode=TurboQuantMode.MSE, seed=0
    )
    scores = compressed_attn_scores(query.reshape(batch * heads, qlen, dim), packed_key)
    assert scores.shape == (batch * heads, qlen, klen)
    assert torch.isfinite(scores).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_validate_paper_claims_runs_on_cuda():
    from ternary_bonsai_turboquant.benchmarks import validate_paper_claims

    result = validate_paper_claims(dimension=32, vector_count=64, bits=(4,), seed=0, device="cuda")
    assert len(result.rows) == 1
