from __future__ import annotations

from dataclasses import dataclass, field
import math

import torch

from ..compression import TurboQuantMode, dequantize_tensor, quantize_tensor


# TurboQuant (arXiv:2504.19874) Theorem 3.2: for unit vectors, the full-vector
# expected squared distortion satisfies
#     E[ || x - x~ ||_2^2 ] <= C * 2^(-b)   with   C = sqrt(3*pi/2) ~= 2.1708.
BOUND_CONSTANT = math.sqrt(3.0 * math.pi / 2.0)


@dataclass(slots=True)
class PaperRow:
    """Full-vector distortion measured at one bit width vs the theorem bound."""

    bits: int
    measured_mse: float
    bound_constant: float
    bound_at_bits: float
    within_bound: bool

    @property
    def distortion_scale(self) -> float:
        return self.measured_mse / self.bound_at_bits


@dataclass(slots=True)
class PaperValidationResult:
    dimension: int
    vector_count: int
    seed: int
    rows: list[PaperRow] = field(default_factory=list)
    prod_estimate_mean: float = 0.0
    prod_estimate_std: float = 0.0
    prod_unbiased: bool = False
    mse_biased_at_low_bits: bool = False

    def as_dict(self) -> dict[str, object]:
        return {
            "dimension": self.dimension,
            "vector_count": self.vector_count,
            "seed": self.seed,
            "bound_constant": BOUND_CONSTANT,
            "rows": [
                {
                    "bits": row.bits,
                    "measured_mse": row.measured_mse,
                    "bound_at_bits": row.bound_at_bits,
                    "within_bound": row.within_bound,
                    "distortion_scale": row.distortion_scale,
                }
                for row in self.rows
            ],
            "prod_unbiased": self.prod_unbiased,
            "prod_estimate_mean": self.prod_estimate_mean,
            "prod_estimate_std": self.prod_estimate_std,
            "mse_biased_at_low_bits": self.mse_biased_at_low_bits,
        }


def validate_paper_claims(
    *,
    dimension: int = 128,
    vector_count: int = 1024,
    bits: tuple[int, ...] = (4, 3, 2),
    seed: int = 0,
    device: str | torch.device = "cpu",
) -> PaperValidationResult:
    """Reproduce TurboQuant's central distortion and unbiasedness claims.

    Unit vectors are quantized with TurboQuantMSE at each bit width; the mean
    full-vector squared error is compared against the theorem bound
    ``C * 2^(-b)``. PROD-mode unbiasedness is checked by averaging the self
    inner product over random QJL draws, and MSE bias is verified at 2 bits.
    """
    device = torch.device(device)
    generator = torch.Generator().manual_seed(seed)
    x = torch.randn(vector_count, dimension, generator=generator, device=device)
    x = x / x.norm(dim=-1, keepdim=True).clamp_min(1e-6)

    result = PaperValidationResult(
        dimension=dimension,
        vector_count=vector_count,
        seed=seed,
    )

    for b in bits:
        packed = quantize_tensor(x, bits=b, mode=TurboQuantMode.MSE, seed=seed)
        restored = dequantize_tensor(packed)
        dist_sq = (x - restored).norm(dim=-1).square().mean().item()
        bound_at_bits = 2.0 ** (-b)
        within_bound = dist_sq <= bound_at_bits * BOUND_CONSTANT
        result.rows.append(
            PaperRow(
                bits=b,
                measured_mse=dist_sq,
                bound_constant=BOUND_CONSTANT,
                bound_at_bits=bound_at_bits,
                within_bound=within_bound,
            )
        )

    x_unit = x[:256]
    estimates: list[float] = []
    for s in range(16):
        packed = quantize_tensor(x_unit, bits=2, mode=TurboQuantMode.PROD, seed=s)
        restored = dequantize_tensor(packed)
        estimates.append((x_unit * restored).sum(dim=-1).mean().item())
    result.prod_estimate_mean = sum(estimates) / len(estimates)
    var = sum((e - result.prod_estimate_mean) ** 2 for e in estimates) / len(estimates)
    result.prod_estimate_std = math.sqrt(var)
    result.prod_unbiased = 0.97 < result.prod_estimate_mean < 1.03

    mse_estimates: list[float] = []
    for s in range(20):
        packed = quantize_tensor(x_unit, bits=2, mode=TurboQuantMode.MSE, seed=s)
        restored = dequantize_tensor(packed)
        mse_estimates.append((x_unit * restored).sum(dim=-1).mean().item())
    result.mse_biased_at_low_bits = (sum(mse_estimates) / len(mse_estimates)) < 0.95

    return result


def paper_validation_table(result: PaperValidationResult) -> list[dict[str, object]]:
    """Render the validation as a machine-readable table for reports/docs."""
    return [
        {
            "bits": row.bits,
            "measured_mse": round(row.measured_mse, 6),
            "bound_C": round(row.bound_constant, 4),
            "bound_at_bits": round(row.bound_at_bits, 6),
            "within_bound": row.within_bound,
            "measured_bound_scale": round(row.distortion_scale, 4),
        }
        for row in result.rows
    ]


def paper_markdown_table(result: PaperValidationResult) -> str:
    """Render the validation as a GitHub-flavored Markdown table."""
    lines = [
        "| Bits | Measured MSE | Bound C·2^(−b) | Within bound | Measured/bound |",
        "|----:|-----------:|--------------:|:----:|--------------:|",
    ]
    for row in result.rows:
        lines.append(
            f"| {row.bits} | {row.measured_mse:.6f} | "
            f"{row.bound_at_bits * BOUND_CONSTANT:.6f} | "
            f"{'yes' if row.within_bound else 'no'} | "
            f"{row.distortion_scale:.3f} |"
        )
    lines.append(
        f"| PROD self-IP mean (b=2) | {result.prod_estimate_mean:.3f} ± "
        f"{result.prod_estimate_std:.3f} | unbiased: "
        f"{'yes' if result.prod_unbiased else 'no'} | |"
    )
    return "\n".join(lines)