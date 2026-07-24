import torch


def convert_ternary_weights(model: torch.nn.Module):
    count = 0
    for name, param in model.named_parameters():
        if param.dtype == torch.uint8:
            ternary = param.to(torch.int8)
            ternary = torch.where(ternary == 0, -1,
                         torch.where(ternary == 1, 0, 1))
            param.data = ternary.to(torch.bfloat16)
            count += 1
    return count


def verify_ternary(tensor: torch.Tensor):
    unique = tensor.unique().tolist()
    return all(v in (-1, 0, 1) for v in unique)
