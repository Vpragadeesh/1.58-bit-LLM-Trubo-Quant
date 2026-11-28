from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable

import torch
import torch.nn.functional as F

from ..runtime import TurboQuantRuntime


@dataclass(frozen=True, slots=True)
class EvalSpec:
    """One evaluation suite with its canonical lm-evaluation-harness tasks."""

    name: str
    tasks: tuple[str, ...]


@dataclass(slots=True)
class EvalResult:
    name: str
    metric: str
    value: float
    samples: int


@dataclass(slots=True)
class PerplexityResult:
    perplexity: float
    mean_nll: float
    total_tokens: int
    use_turboquant_cache: bool
    compression_ratio: float | None = None


# Canonical suites mapped to lm-evaluation-harness task names.
LONGBENCH = EvalSpec("longbench", ("longbench",))
MMLU = EvalSpec("mmlu", ("hendrycksTest-*",))
HUMANEVAL = EvalSpec("humaneval", ("humaneval",))

SUITES = {"longbench": LONGBENCH, "mmlu": MMLU, "humaneval": HUMANEVAL}


def evaluate_perplexity(
    runtime: TurboQuantRuntime,
    texts: list[str],
    *,
    max_length: int = 512,
    use_turboquant_cache: bool = True,
) -> PerplexityResult:
    """Offline causal-LM perplexity (no lm_eval required)."""
    if runtime.loaded_model is None:
        raise RuntimeError("Load the runtime before evaluating perplexity.")

    model = runtime.loaded_model.model
    tokenizer = runtime.loaded_model.tokenizer
    model.eval()

    total_nll = 0.0
    total_tokens = 0
    compression_ratio: float | None = None

    with torch.no_grad():
        for text in texts:
            ids = tokenizer(text, return_tensors="pt", truncation=True, max_length=max_length)["input_ids"]
            ids = ids.to(model.device)
            if ids.shape[-1] < 2:
                continue

            if use_turboquant_cache:
                cache = runtime.build_cache()
                # Prefill prefix chunks, then score shifted next-token logits.
                # We process the full sequence in one forward with the cache so the
                # compressed KV path is exercised.
                outputs = model(ids, past_key_values=cache, use_cache=True)
                logits = outputs.logits
                if cache is not None:
                    try:
                        compression_ratio = cache.memory_stats().compression_ratio
                    except Exception:
                        compression_ratio = None
            else:
                outputs = model(ids, use_cache=False)
                logits = outputs.logits

            # Shifted NLL: predict token i+1 from prefix 0..i.
            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = ids[:, 1:].contiguous()
            loss = F.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
                reduction="sum",
            )
            total_nll += float(loss.item())
            total_tokens += int(shift_labels.numel())

    if total_tokens == 0:
        mean_nll = 0.0
    else:
        mean_nll = total_nll / total_tokens
    perplexity = math.exp(mean_nll) if total_tokens > 0 else float("inf")
    return PerplexityResult(
        perplexity=perplexity,
        mean_nll=mean_nll,
        total_tokens=total_tokens,
        use_turboquant_cache=use_turboquant_cache,
        compression_ratio=compression_ratio,
    )


def run_eval_suite(
    suite: EvalSpec,
    *,
    runtime: TurboQuantRuntime,
    limit: int | None = None,
    batch_size: int | None = None,
    use_turboquant_cache: bool = True,
) -> list[EvalResult]:
    """Run an external evaluation suite through the ``lm-eval`` harness."""
    try:
        import lm_eval
        from lm_eval.models.huggingface import HFLM
    except ImportError as exc:
        raise ImportError(
            "External eval suites (LongBench/MMLU/HumanEval) need the optional "
            "`lm-evaluation-harness` package: `pip install lm_eval`. The core "
            "offline benchmark suite does not require it."
        ) from exc

    if runtime.loaded_model is None:
        raise RuntimeError("Load the runtime before running an evaluation suite.")

    model = runtime.loaded_model.model
    tokenizer = runtime.loaded_model.tokenizer

    class _WrappedModel:
        def __init__(self):
            self._orig_generate = model.generate
            self._orig_forward = model.forward

        def __enter__(self):
            def generate(*args, **kwargs):
                if kwargs.get("use_cache", True) and kwargs.get("past_key_values", None) is None:
                    kwargs = dict(kwargs)
                    kwargs["past_key_values"] = runtime.build_cache()
                return self._orig_generate(*args, **kwargs)

            def forward(*args, **kwargs):
                if kwargs.get("use_cache", False) and kwargs.get("past_key_values", None) is None and use_turboquant_cache:
                    kwargs = dict(kwargs)
                    kwargs["past_key_values"] = runtime.build_cache()
                return self._orig_forward(*args, **kwargs)

            model.generate = generate
            model.forward = forward
            return self

        def __exit__(self, *exc):
            model.generate = self._orig_generate
            model.forward = self._orig_forward
            return False

    lm_obj = HFLM(pretrained=model, tokenizer=tokenizer, batch_size=batch_size or 1)
    results: list[EvalResult] = []
    with _WrappedModel():
        harness = lm_eval.simple_evaluate(
            model=lm_obj,
            tasks=list(suite.tasks),
            limit=limit,
            batch_size=batch_size,
            confirm_run_unsafe_code=False,
        )
    for task_group in harness.get("results", {}).values():
        for metric, value in task_group.items():
            if metric.startswith("alias"):
                continue
            if isinstance(value, (int, float)):
                results.append(EvalResult(name=suite.name, metric=metric, value=float(value), samples=0))
    return results


def eval_summary(results: list[EvalResult]) -> dict[str, float]:
    summary: dict[str, float] = {}
    for result in results:
        summary[f"{result.name}.{result.metric}"] = result.value
    return summary