from __future__ import annotations

from dataclasses import dataclass
import csv
import json
from pathlib import Path
from typing import Callable

from ..cache import TurboQuantCache
from ..runtime.benchmark import (
    BenchmarkResult,
    MemorySnapshot,
    benchmark_ttft,
)


@dataclass(slots=True)
class BackendSpec:
    """One cache configuration to benchmark (label for reports, codec + bits)."""

    label: str
    mode: str
    bits: int


@dataclass(slots=True)
class ComparisonRun:
    """Aggregated result for a single backend including cache footprint."""

    label: str
    mode: str
    bits: int
    latency_seconds: float
    tokens_per_second: float
    ttft_seconds: float
    compression_ratio: float
    packed_bytes: int
    fp16_reference_bytes: int
    memory_before: MemorySnapshot
    memory_after: MemorySnapshot

    @classmethod
    def from_result(
        cls,
        spec: BackendSpec,
        result: BenchmarkResult,
        ratio: float,
        packed_bytes: int,
        fp16_reference_bytes: int,
    ) -> "ComparisonRun":
        return cls(
            label=spec.label,
            mode=spec.mode,
            bits=spec.bits,
            latency_seconds=result.elapsed_seconds,
            tokens_per_second=result.tokens_per_second,
            ttft_seconds=result.ttft_seconds or 0.0,
            compression_ratio=ratio,
            packed_bytes=packed_bytes,
            fp16_reference_bytes=fp16_reference_bytes,
            memory_before=result.memory_before,
            memory_after=result.memory_after,
        )


def to_row(run: ComparisonRun) -> dict[str, object]:
    """Flatten a ComparisonRun into a JSON/CSV-ready dictionary."""
    return {
        "label": run.label,
        "mode": run.mode,
        "bits": run.bits,
        "latency_seconds": run.latency_seconds,
        "tokens_per_second": run.tokens_per_second,
        "ttft_seconds": run.ttft_seconds,
        "compression_ratio": run.compression_ratio,
        "packed_bytes": run.packed_bytes,
        "fp16_reference_bytes": run.fp16_reference_bytes,
        "cuda_allocated_mb": run.memory_after.cuda_allocated_mb,
        "cuda_reserved_mb": run.memory_after.cuda_reserved_mb,
        "cuda_peak_allocated_mb": run.memory_after.cuda_peak_allocated_mb,
    }


def compare_backends(
    specs: list[BackendSpec],
    *,
    run_once: Callable[[], object],
    current_cache: Callable[[], TurboQuantCache | None],
    prompt: str,
    input_token_count: int,
) -> list[ComparisonRun]:
    """Run the same generation under several cache backends and report each.

    ``run_once`` is invoked once per spec and returns the generation result.
    ``current_cache`` must return the live cache the generation just populated
    (or ``None``) so compression ratio and byte footprint can be measured.
    """

    runs: list[ComparisonRun] = []
    output_token_count: int | None = None

    for spec in specs:
        result = benchmark_ttft(
            run_once,
            prompt=prompt,
            input_token_count=input_token_count,
            output_token_count=output_token_count,
        )
        if output_token_count is None:
            output_token_count = result.output_token_count
        active = current_cache()
        if active is None:
            ratio, packed, reference = 0.0, 0, 0
        else:
            stats = active.memory_stats()
            ratio = stats.compression_ratio
            packed = stats.total_bytes
            reference = stats.fp16_reference_bytes
        runs.append(ComparisonRun.from_result(spec, result, ratio, packed, reference))

    return runs


def _write_results(runs: list[ComparisonRun], output_dir: Path) -> tuple[str, str]:
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = [to_row(run) for run in runs]
    fieldnames = list(rows[0].keys()) if rows else []

    csv_path = output_dir / "comparison.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)

    json_path = output_dir / "comparison.json"
    with json_path.open("w", encoding="utf-8") as handle:
        json.dump(rows, handle, indent=2)

    return str(csv_path), str(json_path)


def _plot_results(runs: list[ComparisonRun], output_dir: Path) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return

    labels = [run.label for run in runs]

    _, (ax_tps, ax_ratio) = plt.subplots(1, 2, figsize=(12, 5))
    ax_tps.bar(labels, [run.tokens_per_second for run in runs], color="#4C72B0")
    ax_tps.set_title("Tokens / second (higher is better)")
    ax_tps.set_ylabel("tokens/s")

    ax_ratio.bar(labels, [run.compression_ratio for run in runs], color="#55A868")
    ax_ratio.set_title("KV-cache compression ratio (higher = smaller)")
    ax_ratio.set_ylabel("fp16_bytes / packed_bytes")
    ax_ratio.axhline(1.0, color="grey", linestyle="--", label="FP16 baseline")
    ax_ratio.legend()

    plt.tight_layout()
    plt.savefig(output_dir / "comparison.png", dpi=150)
    plt.close()


def run_comparison_report(
    specs: list[BackendSpec],
    *,
    run_once: Callable[[], object],
    current_cache: Callable[[], TurboQuantCache | None],
    prompt: str,
    input_token_count: int,
    output_dir: str | Path | None = None,
) -> list[ComparisonRun]:
    """Run ``compare_backends`` and (optionally) write CSV/JSON/plots.

    When ``output_dir`` is given, ``comparison.csv``, ``comparison.json`` and
    ``comparison.png`` are written to it. Returns the per-backend results.
    """
    runs = compare_backends(
        specs,
        run_once=run_once,
        current_cache=current_cache,
        prompt=prompt,
        input_token_count=input_token_count,
    )
    if output_dir is not None:
        _write_results(runs, Path(output_dir))
        _plot_results(runs, Path(output_dir))
    return runs