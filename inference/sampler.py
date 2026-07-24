import torch
import torch.nn.functional as F


def sample(
    logits: torch.Tensor,
    temperature: float = 1.0,
    top_k: int = 50,
    top_p: float = 0.9,
    repetition_penalty: float = 1.0,
    generated_ids: list = None,
):
    logits = logits.clone()
    # Penalise tokens that have already been generated to prevent looping.
    if repetition_penalty != 1.0 and generated_ids:
        for token_id in set(generated_ids):
            if logits[token_id] < 0:
                logits[token_id] *= repetition_penalty
            else:
                logits[token_id] /= repetition_penalty
    logits = logits / max(temperature, 1e-8)
    if top_k > 0:
        values, _ = torch.topk(logits, min(top_k, logits.shape[-1]))
        threshold = values[..., -1, None]
        logits = torch.where(logits < threshold, float("-inf"), logits)
    if top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(logits, descending=True)
        probs = F.softmax(sorted_logits, dim=-1)
        cumsum = torch.cumsum(probs, dim=-1)
        mask = cumsum - probs > top_p
        sorted_logits[mask] = float("-inf")
        logits = sorted_logits.scatter(-1, sorted_indices, sorted_logits)
    probs = F.softmax(logits, dim=-1)
    return torch.multinomial(probs, num_samples=1)
