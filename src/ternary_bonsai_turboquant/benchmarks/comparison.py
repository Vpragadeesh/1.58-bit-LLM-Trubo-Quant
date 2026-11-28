from __future__ import annotations

import csv
import functools
import inspect
import json

import torch
from dataclasses import dataclass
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
    key_bits: int | None = None
    value_bits: int | None = None
    residual_length: int = 128
    sink_tokens: int = 4
    use_turboquant_cache: bool = True


@dataclass(slots=True)
class ComparisonRun:
    """Aggregated result for a single backend including cache footprint."""

    label: str
    mode: str
    bits: int
    key_bits: int | None = None
    value_bits: int | None = None
    latency_seconds: float = 0.0
    tokens_per_second: float = 0.0
    ttft_seconds: float = 0.0
    compression_ratio: float = 0.0
    packed_bytes: int = 0
    fp16_reference_bytes: int = 0
    memory_before: MemorySnapshot | None = None
    memory_after: MemorySnapshot | None = None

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
            key_bits=spec.key_bits,
            value_bits=spec.value_bits,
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
        "key_bits": run.key_bits,
        "value_bits": run.value_bits,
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
    run_once: Callable,
    current_cache: Callable[[], TurboQuantCache | None],
    prompt: str,
    input_token_count: int,
) -> list[ComparisonRun]:
    """Run the same generation under several cache backends and report each.

    ``run_once`` may be a 0-arg callable or a 1-arg callable accepting a
    ``BackendSpec``. In the latter case it is bound with ``functools.partial``
    before being passed to ``benchmark_ttft``.
    """

    try:
        signature = inspect.signature(run_once)
        params = list(signature.parameters.values())
        accepts_positional = any(
            p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
            for p in params
        )
    except (TypeError, ValueError):
        accepts_positional = False

    runs: list[ComparisonRun] = []

    for spec in specs:
        if accepts_positional:
            call = functools.partial(run_once, spec)
        else:
            call = run_once
        result = benchmark_ttft(
            call,
            prompt=prompt,
            input_token_count=input_token_count,
        )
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


def compare_runtime_specs(runtime, specs, *, prompt, max_new_tokens=64, temperature=0.0, top_p=1.0, output_dir=None):
    """Run a list of BackendSpecs against a live TurboQuantRuntime."""
    from ..runtime.instrumentation import StagedTimingProfiler
    from ..runtime.memory import measure_memory_breakdown

    saved = {
        "bits": getattr(runtime.config, "bits", None),
        "mode": getattr(runtime.config, "mode", None),
        "key_bits": getattr(runtime.config, "key_bits", None),
        "value_bits": getattr(runtime.config, "value_bits", None),
        "residual_length": getattr(runtime.config, "residual_length", None),
        "sink_tokens": getattr(runtime.config, "sink_tokens", None),
    }

    try:
        def run_once(spec):
            # Apply this spec's config to the shared runtime.
            runtime.config.bits = spec.bits
            if spec.mode not in (None, "none"):
                runtime.config.mode = spec.mode
            runtime.config.key_bits = spec.key_bits
            runtime.config.value_bits = spec.value_bits
            runtime.config.residual_length = spec.residual_length
            runtime.config.sink_tokens = spec.sink_tokens

            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
            profiler = StagedTimingProfiler(runtime.loaded_model.model)
            gen_result, staged = profiler.measure(
                lambda: runtime.generate_text(
                    prompt,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                    top_p=top_p,
                    use_turboquant_cache=spec.use_turboquant_cache,
                )
            )
            breakdown = measure_memory_breakdown(
                runtime.loaded_model.model,
                runtime.loaded_model.config,
                runtime.last_cache,
                gen_result.input_token_count + gen_result.output_token_count,
                reset_peak=False,
            )
            return type(
                "_Result",
                (),
                {
                    "output_token_count": gen_result.output_token_count,
                    "staged_timing": staged.as_dict(),
                    "memory_breakdown": breakdown,
                },
            )()

        current_cache = lambda: runtime.last_cache
        runs = run_comparison_report(
            specs,
            run_once=run_once,
            current_cache=current_cache,
            prompt=prompt,
            input_token_count=runtime.loaded_model.tokenizer(prompt, return_tensors="pt")["input_ids"].shape[-1],
            output_dir=output_dir,
        )
        return runs
    finally:
        for key, value in saved.items():
            if value is not None:
                setattr(runtime.config, key, value)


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