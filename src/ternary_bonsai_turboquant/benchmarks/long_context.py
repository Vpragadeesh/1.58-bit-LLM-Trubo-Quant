from __future__ import annotations

import csv
import dataclasses
import gc
import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from ..runtime.instrumentation import StagedTimingProfiler
from ..runtime.memory import measure_memory_breakdown
from .comparison import BackendSpec

_SENTENCES = [
    "The quick brown fox jumps over the lazy dog.",
    "Transformers process tokens with self-attention and feed-forward layers.",
    "KV cache compression reduces memory traffic during decoding.",
    "Rotating activations improves codebook utilization for quantization.",
    "Long context evaluation stresses prefill throughput and memory capacity.",
    "Synthetic prompts let us benchmark deterministically without network access.",
    "Attention sinks preserve a handful of initial tokens in full precision.",
    "Residual windows keep the most recent tokens uncompressed for accuracy.",
]


def long_context_lengths() -> list[int]:
    """Return the canonical long-context evaluation lengths."""

    return [8_000, 16_000, 32_000, 64_000, 128_000]


@dataclass(slots=True)
class LongContextPoint:
    context_tokens: int
    label: str
    mode: str
    bits: int
    key_bits: int | None = None
    value_bits: int | None = None
    use_turboquant_cache: bool = True
    prefill_seconds: float | None = None
    decode_seconds: float | None = None
    ttft_seconds: float | None = None
    decode_tokens_per_second: float | None = None
    kv_cache_mb: float | None = None
    fp16_kv_mb: float | None = None
    compression_ratio: float | None = None
    cuda_peak_allocated_mb: float | None = None
    oom: bool = False
    error: str | None = None


def build_synthetic_prompt(tokenizer, target_tokens: int, *, seed: int = 0) -> str:
    """Deterministically build a prompt of roughly ``target_tokens`` tokens."""
    rng = random.Random(seed)
    # Build a long stream of varied technical sentences.
    chunks: list[str] = []
    stream_tokens: list[int] = []
    while len(stream_tokens) < target_tokens + 16:
        sentence = rng.choice(_SENTENCES)
        chunks.append(sentence)
        stream_tokens = tokenizer.encode(" ".join(chunks), add_special_tokens=False)
    stream_tokens = stream_tokens[:target_tokens]
    return tokenizer.decode(stream_tokens)


def default_sweep_specs(residual_length: int = 16, sink_tokens: int = 4) -> list[BackendSpec]:
    return [
        BackendSpec(label="FP16 (No TQ)", mode="none", bits=16, use_turboquant_cache=False, residual_length=residual_length, sink_tokens=sink_tokens),
        BackendSpec(label="MSE 4-bit", mode="mse", bits=4, residual_length=residual_length, sink_tokens=sink_tokens),
        BackendSpec(label="MSE K=4/V=3", mode="mse", bits=4, key_bits=4, value_bits=3, residual_length=residual_length, sink_tokens=sink_tokens),
        BackendSpec(label="MSE K=4/V=2", mode="mse", bits=4, key_bits=4, value_bits=2, residual_length=residual_length, sink_tokens=sink_tokens),
    ]


def _fmt(value, spec=".3f"):
    if value is None:
        return "n/a"
    try:
        return format(value, spec)
    except Exception:
        return str(value)


def _write_outputs(points: list[LongContextPoint], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = [dataclasses.asdict(p) for p in points]
    fieldnames = list(rows[0].keys()) if rows else []

    csv_path = output_dir / "long_context.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)

    json_path = output_dir / "long_context.json"
    with json_path.open("w", encoding="utf-8") as handle:
        json.dump(rows, handle, indent=2, default=str)

    md_path = output_dir / "long_context.md"
    lines = [
        "| Context | Config | TTFT (s) | Decode tok/s | KV MB | FP16 Ref MB | Ratio | Peak VRAM MB | Status |",
        "|---|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for p in points:
        status = "OOM" if p.oom else ("error" if p.error else "ok")
        ttft = "n/a" if p.ttft_seconds is None else f"{p.ttft_seconds:.3f}"
        dec = "n/a" if p.decode_tokens_per_second is None else f"{p.decode_tokens_per_second:.2f}"
        kv = "n/a" if p.kv_cache_mb is None else f"{p.kv_cache_mb:.2f}"
        fp = "n/a" if p.fp16_kv_mb is None else f"{p.fp16_kv_mb:.2f}"
        ratio = "n/a" if p.compression_ratio is None else f"{p.compression_ratio:.2f}x"
        peak = "n/a" if p.cuda_peak_allocated_mb is None else f"{p.cuda_peak_allocated_mb:.2f}"
        lines.append(
            f"| {p.context_tokens} | {p.label} | {ttft} | {dec} | {kv} | {fp} | {ratio} | {peak} | {status} |"
        )
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_long_context_sweep(
    runtime,
    *,
    lengths=(512, 1024, 2048, 4096),
    specs=None,
    max_new_tokens=32,
    output_dir=None,
    on_point=None,
) -> list[LongContextPoint]:
    if specs is None:
        specs = default_sweep_specs()

    saved = {
        "bits": getattr(runtime.config, "bits", None),
        "mode": getattr(runtime.config, "mode", None),
        "key_bits": getattr(runtime.config, "key_bits", None),
        "value_bits": getattr(runtime.config, "value_bits", None),
        "residual_length": getattr(runtime.config, "residual_length", None),
        "sink_tokens": getattr(runtime.config, "sink_tokens", None),
    }

    points: list[LongContextPoint] = []
    # Warmup: absorb cold CUDA init latency before the first measured point.
    try:
        runtime.generate_text("warmup", max_new_tokens=1, temperature=0.0, top_p=1.0, use_turboquant_cache=False)
    except Exception:
        pass
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    try:
        for length in lengths:
            tokenizer = runtime.loaded_model.tokenizer
            prompt = build_synthetic_prompt(tokenizer, length)
            input_tokens = len(tokenizer.encode(prompt, add_special_tokens=False))

            for spec in specs:
                gc.collect()
                if torch.cuda.is_available():
                    try:
                        torch.cuda.empty_cache()
                    except Exception:
                        pass
                    try:
                        torch.cuda.reset_peak_memory_stats()
                    except Exception:
                        pass

                point = LongContextPoint(
                    context_tokens=input_tokens,
                    label=spec.label,
                    mode=spec.mode,
                    bits=spec.bits,
                    key_bits=spec.key_bits,
                    value_bits=spec.value_bits,
                    use_turboquant_cache=spec.use_turboquant_cache,
                )
                try:
                    runtime.config.bits = spec.bits
                    if spec.mode not in (None, "none"):
                        runtime.config.mode = spec.mode
                    runtime.config.key_bits = spec.key_bits
                    runtime.config.value_bits = spec.value_bits
                    runtime.config.residual_length = spec.residual_length
                    runtime.config.sink_tokens = spec.sink_tokens

                    profiler = StagedTimingProfiler(runtime.loaded_model.model)
                    gen_result, staged = profiler.measure(
                        lambda: runtime.generate_text(
                            prompt,
                            max_new_tokens=max_new_tokens,
                            temperature=0.0,
                            top_p=1.0,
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
                    point.prefill_seconds = staged.prefill_seconds
                    point.decode_seconds = staged.decode_seconds
                    point.ttft_seconds = staged.ttft_seconds
                    point.decode_tokens_per_second = staged.decode_tokens_per_second
                    point.kv_cache_mb = breakdown.get("kv_cache_mb")
                    fp16_bytes = breakdown.get("fp16_kv_bytes")
                    point.fp16_kv_mb = (fp16_bytes / (1024.0 ** 2)) if fp16_bytes else None
                    point.compression_ratio = breakdown.get("compression_ratio")
                    point.cuda_peak_allocated_mb = breakdown.get("cuda_peak_allocated_mb")
                    point.oom = False
                    point.error = None
                except Exception as exc:  # noqa: BLE001
                    point.error = str(exc)
                    if isinstance(exc, torch.OutOfMemoryError) or (
                        isinstance(exc, RuntimeError) and "out of memory" in str(exc).lower()
                    ):
                        point.oom = True
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                points.append(point)
                if on_point is not None:
                    try:
                        on_point(point)
                    except Exception:
                        pass
                if output_dir is not None:
                    try:
                        _write_outputs(points, Path(output_dir))
                    except Exception:
                        pass
    finally:
        for key, value in saved.items():
            if value is not None:
                setattr(runtime.config, key, value)

    if output_dir is not None:
        _write_outputs(points, Path(output_dir))

    return points