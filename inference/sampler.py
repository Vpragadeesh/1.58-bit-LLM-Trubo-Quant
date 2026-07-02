import torch
import torch.nn.functional as F


def sample_next_token(
    logits: torch.Tensor,
    temperature: float = 1.0,
    top_k: int = 0,
    top_p: float = 1.0,
) -> int:
    """Sample next token from logits with temperature, top-k, top-p filtering.

    Args:
        logits: [vocab_size] raw logits from model.
        temperature: sampling temperature (0=deterministic, >1=more random).
        top_k: keep only top k logits (0=disabled).
        top_p: nucleus sampling threshold (1.0=disabled).

    Returns:
        Token index.
    """
    if temperature == 0.0:
        return logits.argmax(dim=-1).item()

    logits = logits / temperature

    # Top-k filtering
    if top_k > 0:
        top_k_vals, _ = torch.topk(logits, top_k)
        threshold = top_k_vals[-1]
        logits = logits.masked_fill(logits < threshold, float("-inf"))

    # Top-p (nucleus) filtering
    if top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(logits, descending=True)
        cumulative_probs = F.softmax(sorted_logits, dim=-1).cumsum(dim=-1)
        # Remove tokens with cumulative prob above threshold
        sorted_indices_to_remove = cumulative_probs > top_p
        # Keep at least one token
        sorted_indices_to_remove[0] = False
        # Scatter back to original positions
        indices_to_remove = sorted_indices_to_remove.scatter(
            0, sorted_indices, sorted_indices_to_remove
        )
        logits = logits.masked_fill(indices_to_remove, float("-inf"))

    probs = F.softmax(logits, dim=-1)
    token = torch.multinomial(probs, num_samples=1)
    return token.item()
