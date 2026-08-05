from __future__ import annotations

from dataclasses import dataclass
from typing import Callable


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


# Canonical suites mapped to lm-evaluation-harness task names.
LONGBENCH = EvalSpec("longbench", ("longbench",))
MMLU = EvalSpec("mmlu", ("hendrycksTest-*",))
HUMANEVAL = EvalSpec("humaneval", ("humaneval",))

SUITES = {"longbench": LONGBENCH, "mmlu": MMLU, "humaneval": HUMANEVAL}


def run_eval_suite(
    suite: EvalSpec,
    *,
    runtime: TurboQuantRuntime,
    limit: int | None = None,
    batch_size: int | None = None,
) -> list[EvalResult]:
    """Run an external evaluation suite through the ``lm-eval`` harness.

    Requires the optional dependency ``lm_eval`` (``pip install lm_eval``); the
    transform done here is to point the harness at the loaded runtime's
    underlying HF model and collect the headline metric so it can be compared
    across cache backends. Raise ``ImportError`` with setup guidance if the
    harness is unavailable.
    """
    try:
        import lm_eval
    except ImportError as exc:
        raise ImportError(
            "External eval suites (LongBench/MMLU/HumanEval) need the optional "
            "`lm-evaluation-harness` package: `pip install lm_eval`. The core "
            "offline benchmark suite does not require it."
        ) from exc

    if runtime.loaded_model is None:
        raise RuntimeError("Load the runtime before running an evaluation suite.")

    harness = lm_eval.simple_evaluate(
        model="hf",
        model_args=f"pretrained={runtime.config.model_name_or_path}",
        tasks=list(suite.tasks),
        limit=limit,
        batch_size=batch_size,
        device=str(runtime.device),
        confirm_run_unsafe_code=False,
    )
    results: list[EvalResult] = []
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