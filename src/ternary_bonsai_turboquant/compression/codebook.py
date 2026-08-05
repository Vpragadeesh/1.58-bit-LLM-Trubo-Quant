from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import math

import torch


@dataclass(slots=True)
class BetaCodebook:
    """Lloyd-Max codebook for the coordinate distribution on the unit sphere."""

    dimension: int
    bits: int
    centroids: torch.Tensor
    boundaries: torch.Tensor
    grid_size: int
    iterations: int

    def to(self, device: torch.device | str, dtype: torch.dtype | None = None) -> "BetaCodebook":
        return BetaCodebook(
            dimension=self.dimension,
            bits=self.bits,
            centroids=self.centroids.to(device=device, dtype=dtype),
            boundaries=self.boundaries.to(device=device, dtype=dtype),
            grid_size=self.grid_size,
            iterations=self.iterations,
        )


def _sphere_coordinate_pdf(x: torch.Tensor, dimension: int) -> torch.Tensor:
    if dimension == 1:
        # Degenerate one-dimensional sphere S^0 = {-1, +1}
        return torch.where((x == -1) | (x == 1), torch.ones_like(x), torch.zeros_like(x))

    alpha = 0.5 * (dimension - 1)
    log_norm = (
        torch.special.gammaln(torch.tensor(dimension / 2.0, dtype=x.dtype, device=x.device))
        - 0.5 * math.log(math.pi)
        - torch.special.gammaln(torch.tensor((dimension - 1) / 2.0, dtype=x.dtype, device=x.device))
    )
    base = torch.clamp(1.0 - x.square(), min=1e-30)
    return torch.exp(log_norm) * base.pow(alpha - 1.0)


def _cumulative_trapezoid(y: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    dx = x[1:] - x[:-1]
    area = 0.5 * (y[1:] + y[:-1]) * dx
    return torch.cat([torch.zeros(1, dtype=y.dtype, device=y.device), torch.cumsum(area, dim=0)])


def _interp1d(x: torch.Tensor, y: torch.Tensor, points: torch.Tensor) -> torch.Tensor:
    points = points.clamp(x[0].item(), x[-1].item())
    indices = torch.searchsorted(x, points, right=True).clamp(1, x.numel() - 1)
    x0 = x[indices - 1]
    x1 = x[indices]
    y0 = y[indices - 1]
    y1 = y[indices]
    weight = (points - x0) / (x1 - x0).clamp_min(1e-12)
    return y0 + weight * (y1 - y0)


def _interval_integral(cumulative: torch.Tensor, grid: torch.Tensor, left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    return _interp1d(grid, cumulative, right) - _interp1d(grid, cumulative, left)


def _initial_centroids(bits: int, dimension: int, *, device: torch.device) -> torch.Tensor:
    levels = 1 << bits
    quantiles = torch.linspace(
        0.5 / levels,
        1.0 - 0.5 / levels,
        levels,
        dtype=torch.float64,
        device=device,
    )
    scale = math.sqrt(1.0 / max(dimension, 1))
    centroids = scale * math.sqrt(2.0) * torch.erfinv(2.0 * quantiles - 1.0)
    return centroids.clamp(-1.0, 1.0)


def build_beta_codebook(
    dimension: int,
    bits: int,
    *,
    grid_size: int = 8193,
    iterations: int = 64,
    tolerance: float = 1e-7,
    device: torch.device | str = "cpu",
) -> BetaCodebook:
    """Generate the TurboQuant Lloyd-Max codebook using the sphere Beta density."""

    if bits < 1:
        raise ValueError("bits must be at least 1")
    if dimension < 1:
        raise ValueError("dimension must be positive")

    device = torch.device(device)
    levels = 1 << bits

    if dimension == 1:
        centroids = torch.linspace(-1.0, 1.0, levels, dtype=torch.float64, device=device)
        boundaries = torch.linspace(-1.0, 1.0, levels + 1, dtype=torch.float64, device=device)
        return BetaCodebook(
            dimension=dimension,
            bits=bits,
            centroids=centroids,
            boundaries=boundaries,
            grid_size=grid_size,
            iterations=0,
        )

    grid = torch.linspace(-1.0, 1.0, grid_size, dtype=torch.float64, device=device)
    pdf = _sphere_coordinate_pdf(grid, dimension)
    pdf = pdf / torch.trapz(pdf, grid).clamp_min(1e-30)
    cdf = _cumulative_trapezoid(pdf, grid)
    moment_cdf = _cumulative_trapezoid(pdf * grid, grid)

    centroids = _initial_centroids(bits, dimension, device=device)
    centroids, _ = torch.sort(centroids)

    for iteration in range(iterations):
        boundaries = torch.empty(levels + 1, dtype=torch.float64, device=device)
        boundaries[0] = -1.0
        boundaries[-1] = 1.0
        boundaries[1:-1] = 0.5 * (centroids[:-1] + centroids[1:])

        probabilities = _interval_integral(cdf, grid, boundaries[:-1], boundaries[1:])
        moments = _interval_integral(moment_cdf, grid, boundaries[:-1], boundaries[1:])
        updated = torch.where(probabilities > 0, moments / probabilities, centroids)
        updated = 0.5 * (updated - torch.flip(updated, dims=[0]))
        updated, _ = torch.sort(updated)

        if torch.max(torch.abs(updated - centroids)).item() < tolerance:
            centroids = updated
            break
        centroids = updated

    boundaries = torch.empty(levels + 1, dtype=torch.float64, device=device)
    boundaries[0] = -1.0
    boundaries[-1] = 1.0
    boundaries[1:-1] = 0.5 * (centroids[:-1] + centroids[1:])

    return BetaCodebook(
        dimension=dimension,
        bits=bits,
        centroids=centroids.to(torch.float32),
        boundaries=boundaries.to(torch.float32),
        grid_size=grid_size,
        iterations=iteration + 1,
    )


@lru_cache(maxsize=256)
def _cached_codebook(dimension: int, bits: int, grid_size: int, iterations: int) -> BetaCodebook:
    return build_beta_codebook(dimension, bits, grid_size=grid_size, iterations=iterations)


def get_beta_codebook(
    dimension: int,
    bits: int,
    *,
    grid_size: int = 8193,
    iterations: int = 64,
) -> BetaCodebook:
    """Return a cached Beta codebook for the requested configuration."""

    return _cached_codebook(dimension, bits, grid_size, iterations)
