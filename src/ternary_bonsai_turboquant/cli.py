from __future__ import annotations

import argparse
import dataclasses
import json
import os
from dataclasses import asdict
from pathlib import Path

os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")

import torch

from .benchmark import benchmark_ttft, write_benchmark_csv
from .benchmarks.long_context import default_sweep_specs, run_long_context_sweep
from .compression import RotationBackend, TurboQuantMode
from .runtime import TurboQuantRuntime, TurboQuantRuntimeConfig
from .runtime.instrumentation import StagedTimingProfiler
from .runtime.memory import MemoryMonitor, measure_memory_breakdown


def _resolve_prompt(args: argparse.Namespace) -> str:
    """Return the effective prompt text from ``--prompt`` or ``--prompt-file``.

    ``--prompt-file`` is read as UTF-8 with exactly one trailing newline
    stripped; all other whitespace is preserved.
    """
    if args.prompt is not None:
        return args.prompt
    path = Path(args.prompt_file)
    if not path.is_file():
        raise FileNotFoundError(f"Prompt file not found: {path}")
    return path.read_text(encoding="utf-8").removesuffix("\n")


def _build_runtime(args: argparse.Namespace) -> TurboQuantRuntime:
    config = TurboQuantRuntimeConfig(
        model_name_or_path=args.model,
        device=args.device,
        torch_dtype=args.dtype,
        device_map=args.device_map,
        trust_remote_code=args.trust_remote_code,
        local_files_only=args.local_files_only,
        use_flash_attention_2=args.flash_attention_2,
        compile_model=args.compile_model,
        load_in_4bit=args.load_in_4bit,
        use_compressed_attention=args.compressed_attention,
        bits=args.bits,
        key_bits=args.key_bits,
        value_bits=args.value_bits,
        residual_length=args.residual_length,
        sink_tokens=args.sink_tokens,
        rotation_shift=args.rotation_shift,
        rotation_backend=RotationBackend(args.rotation_backend),
        mode=args.mode,
    )
    runtime = TurboQuantRuntime(config)
    runtime.load()
    return runtime


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="tbq", description="Ternary Bonsai + TurboQuant runtime")
    subparsers = parser.add_subparsers(dest="command", required=True)

    def add_common_arguments(command_parser: argparse.ArgumentParser, *, require_prompt: bool = True) -> None:
        command_parser.add_argument("--model", required=True, help="Model name or path")
        if require_prompt:
            prompt_group = command_parser.add_mutually_exclusive_group(required=True)
            prompt_group.add_argument("--prompt", help="Prompt text")
            prompt_group.add_argument("--prompt-file", help="Path to a UTF-8 file containing the prompt text")
        command_parser.add_argument("--max-new-tokens", type=int, default=64)
        command_parser.add_argument("--temperature", type=float, default=0.0)
        command_parser.add_argument("--top-p", type=float, default=1.0)
        command_parser.add_argument("--device", default="auto")
        command_parser.add_argument("--dtype", default="auto")
        command_parser.add_argument("--device-map", default=None)
        command_parser.add_argument("--bits", type=int, default=4)
        command_parser.add_argument("--key-bits", type=int, default=None,
                                    help="Key codec bit width (overrides --bits for Keys)")
        command_parser.add_argument("--value-bits", type=int, default=None,
                                    help="Value codec bit width (overrides --bits for Values)")
        command_parser.add_argument(
            "--mode",
            default=TurboQuantMode.MSE,
            choices=[TurboQuantMode.MSE, TurboQuantMode.PROD],
            help="TurboQuant codec mode (default: mse)",
        )
        command_parser.add_argument("--residual-length", type=int, default=128)
        command_parser.add_argument("--sink-tokens", type=int, default=4,
                                    help="Number of leading attention-sink tokens kept in FP16")
        command_parser.add_argument("--rotation-shift", type=int, default=1)
        command_parser.add_argument(
            "--rotation-backend",
            default=RotationBackend.RANDOM_ORTHOGONAL.value,
            choices=[backend.value for backend in RotationBackend],
        )
        command_parser.add_argument("--flash-attention-2", action="store_true")
        command_parser.add_argument("--compile-model", action="store_true")
        command_parser.add_argument("--load-in-4bit", action="store_true",
                                    help="Load model weights in 4-bit NF4 via bitsandbytes (CUDA only)")
        command_parser.add_argument("--compressed-attention", action="store_true",
                                    help="Enable zero-materialization TurboQuant attention backend")
        command_parser.add_argument("--trust-remote-code", action="store_true")
        command_parser.add_argument("--local-files-only", action="store_true")

    generate_parser = subparsers.add_parser("generate", help="Generate text")
    add_common_arguments(generate_parser)
    generate_parser.add_argument("--no-turboquant-cache", action="store_true")
    generate_parser.add_argument("--stream", action="store_true")

    benchmark_parser = subparsers.add_parser("benchmark", help="Benchmark generation")
    add_common_arguments(benchmark_parser)
    benchmark_parser.add_argument("--csv", default=None, help="Optional CSV output path")
    benchmark_parser.add_argument("--no-turboquant-cache", action="store_true")

    sweep_parser = subparsers.add_parser("sweep", help="Long-context VRAM/TTFT scaling sweep")
    add_common_arguments(sweep_parser, require_prompt=False)
    sweep_parser.add_argument("--lengths", type=int, nargs="+", default=[512, 1024, 2048, 4096])
    sweep_parser.add_argument("--output-dir", default=None)
    sweep_parser.add_argument("--configs", default="all", help="Comma-separated subset: all, fp16, mse4, k4v3, k4v2, prod4")
    sweep_parser.add_argument("--json", action="store_true", dest="json_output")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.device_map == "none":
        args.device_map = None

    prompt = _resolve_prompt(args) if args.command != "sweep" else ""
    runtime = _build_runtime(args)

    if args.command == "generate":
        if args.stream:
            chunks = []
            for chunk in runtime.stream_text(
                prompt,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                top_p=args.top_p,
                use_turboquant_cache=not args.no_turboquant_cache,
            ):
                chunks.append(chunk)
                print(chunk, end="", flush=True)
            print()
            return 0

        result = runtime.generate_text(
            prompt,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
            use_turboquant_cache=not args.no_turboquant_cache,
        )
        print(result.text)
        return 0

    if args.command == "benchmark":
        tokenizer = runtime.loaded_model.tokenizer
        use_cache = not args.no_turboquant_cache
        model = runtime.loaded_model.model

        def run_once():
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
            profiler = StagedTimingProfiler(model)
            monitor = MemoryMonitor()
            monitor.start()
            gen_result, staged = profiler.measure(
                lambda: runtime.generate_text(
                    prompt,
                    max_new_tokens=args.max_new_tokens,
                    temperature=args.temperature,
                    top_p=args.top_p,
                    use_turboquant_cache=use_cache,
                )
            )
            monitor.stop()
            breakdown = measure_memory_breakdown(
                model,
                runtime.loaded_model.config,
                runtime.last_cache,
                gen_result.input_token_count + gen_result.output_token_count,
                reset_peak=False,
            )
            # Return a lightweight object with the fields benchmark_generation reads.
            return type(
                "_Result",
                (),
                {
                    "input_token_count": gen_result.input_token_count,
                    "output_token_count": gen_result.output_token_count,
                    "staged_timing": staged.as_dict(),
                    "memory_breakdown": breakdown,
                },
            )()

        benchmark = benchmark_ttft(
            run_once,
            prompt=prompt,
            input_token_count=tokenizer(prompt, return_tensors="pt")["input_ids"].shape[-1],
        )
        if args.csv:
            write_benchmark_csv([benchmark], args.csv)
        print(json.dumps(asdict(benchmark), indent=2, default=str))
        return 0

    if args.command == "sweep":
        specs = default_sweep_specs(args.residual_length, args.sink_tokens)
        if args.configs and args.configs.lower() != "all":
            requested = [x.strip().lower() for x in args.configs.split(",") if x.strip()]
            name_map = {
                "fp16": "FP16 (No TQ)",
                "mse4": "MSE 4-bit",
                "k4v3": "MSE K=4/V=3",
                "k4v2": "MSE K=4/V=2",
            }
            filtered = []
            for name in requested:
                if name == "prod4":
                    from .benchmarks.comparison import BackendSpec

                    filtered.append(
                        BackendSpec(
                            label="PROD 4-bit",
                            mode="prod",
                            bits=4,
                            key_bits=4,
                            value_bits=3,
                            residual_length=args.residual_length,
                            sink_tokens=args.sink_tokens,
                        )
                    )
                    continue
                label = name_map.get(name)
                for spec in specs:
                    if label is not None and spec.label == label:
                        filtered.append(spec)
            if filtered:
                specs = filtered

        print("| Context | Config | TTFT (s) | Decode tok/s | KV MB | FP16 Ref MB | Ratio | Peak VRAM MB | Status |", flush=True)
        print("|---|---|---:|---:|---:|---:|---:|---:|---|", flush=True)

        def _on_point(p):
            status = "OOM" if p.oom else ("error" if p.error else "ok")
            ttft = "n/a" if p.ttft_seconds is None else f"{p.ttft_seconds:.3f}"
            dec = "n/a" if p.decode_tokens_per_second is None else f"{p.decode_tokens_per_second:.2f}"
            kv = "n/a" if p.kv_cache_mb is None else f"{p.kv_cache_mb:.2f}"
            fp = "n/a" if p.fp16_kv_mb is None else f"{p.fp16_kv_mb:.2f}"
            ratio = "n/a" if p.compression_ratio is None else f"{p.compression_ratio:.2f}x"
            peak = "n/a" if p.cuda_peak_allocated_mb is None else f"{p.cuda_peak_allocated_mb:.2f}"
            print(f"| {p.context_tokens} | {p.label} | {ttft} | {dec} | {kv} | {fp} | {ratio} | {peak} | {status} |", flush=True)

        points = run_long_context_sweep(
            runtime,
            lengths=args.lengths,
            specs=specs,
            max_new_tokens=args.max_new_tokens,
            output_dir=args.output_dir,
            on_point=_on_point,
        )
        if args.json_output:
            print(json.dumps([dataclasses.asdict(p) for p in points], indent=2, default=str))
        return 0

    return 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
