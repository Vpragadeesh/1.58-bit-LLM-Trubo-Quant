from __future__ import annotations


def compare_texts(reference: str, candidate: str) -> float:
    """Simple normalized similarity score used by smoke tests and benchmarks."""

    if not reference and not candidate:
        return 1.0
    reference_tokens = reference.split()
    candidate_tokens = candidate.split()
    if not reference_tokens or not candidate_tokens:
        return 0.0
    overlap = len(set(reference_tokens) & set(candidate_tokens))
    return overlap / max(len(set(reference_tokens)), 1)
