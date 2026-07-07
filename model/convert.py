import torch
import torch.nn as nn


def convert_ternary_weights(model: nn.Module) -> int:
    """Convert packed uint8 weights to bf16 ternary values.

    BitNet b1.58 stores weights as uint8: {0, 1, 255} = {0, +1, -1}.
    Must use view(torch.int8) for correct signed reinterpretation.

    CRITICAL: weight.to(bf16) - 1 is WRONG — uint8(255) -> bf16(255) - 1 = 254.
    Must use view(int8) for signed reinterpretation.

    Args:
        model: HuggingFace model with packed uint8 weights.

    Returns:
        Number of parameters converted.
    """
    converted = 0
    for name, param in model.named_parameters():
        if param.dtype == torch.uint8:
            # {0, 1, 255} → view as int8 → {-1, 0, +1} → bf16
            param.data = param.data.view(torch.int8).to(torch.bfloat16)
            converted += param.numel()

    for name, buf in model.named_buffers():
        if buf.dtype == torch.uint8:
            buf.data = buf.data.view(torch.int8).to(torch.bfloat16)
            converted += buf.numel()

    return converted


def verify_ternary_weights(model: nn.Module, max_params: int = 1_000_000) -> dict:
    """Verify that model weights are correct ternary values.

    Samples parameters to avoid OOM on large models.

    Returns:
        dict with stats: total_params, unique_values, is_ternary.
    """
    unique_values = set()
    total_params = 0
    sampled = 0

    for name, param in model.named_parameters():
        if param.is_floating_point():
            # Skip non-ternary layers
            if "embed_tokens" in name or "norm" in name or "lm_head" in name:
                continue
            
            total_params += param.numel()
            if sampled < max_params:
                flat = param.data.flatten()
                # Sample if this param would exceed budget
                if sampled + flat.numel() > max_params:
                    idx = torch.randperm(flat.numel())[:max_params - sampled]
                    flat = flat[idx]
                unique_values.update(flat.unique().tolist())
                sampled += flat.numel()

    if not unique_values:
        return {"total_params": 0, "unique_values": [], "is_ternary": False}

    unique_list = sorted(unique_values)
    expected = {-1.0, 0.0, 1.0}
    is_ternary = all(
        any(abs(v - e) < 0.01 for e in expected) for v in unique_list
    )

    return {
        "total_params": total_params,
        "unique_values": unique_list[:20],  # Limit output
        "is_ternary": is_ternary,
    }
