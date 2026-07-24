import torch


def _hadamard_matrix(n, dtype=torch.float32, device="cpu"):
    i = torch.arange(n, device=device, dtype=torch.long).unsqueeze(1)
    j = torch.arange(n, device=device, dtype=torch.long).unsqueeze(0)
    val = i & j
    popcount = torch.zeros_like(val)
    while val.any():
        popcount += val & 1
        val >>= 1
    parity = popcount & 1
    return torch.where(parity == 0, 1.0, -1.0).to(dtype=dtype)


def _next_power_of_two(n):
    return 1 << (n - 1).bit_length()


def create_hadamard_rotation(dim, seed=None):
    if seed is not None:
        torch.manual_seed(seed)
    n = _next_power_of_two(dim)
    had = _hadamard_matrix(n) / (n ** 0.5)
    sign_flips = (torch.randint(0, 2, (dim,), dtype=torch.float32) * 2 - 1)
    return {"hadamard": had, "sign_flips": sign_flips, "dim": dim, "n": n}


def create_random_orthogonal_rotation(dim, seed=None):
    if seed is not None:
        torch.manual_seed(seed)
    g = torch.randn(dim, dim)
    q, r = torch.linalg.qr(g)
    return {"matrix": q, "dim": dim}


def _ensure_dtype(t: torch.Tensor, ref: torch.Tensor):
    return t.to(device=ref.device, dtype=ref.dtype)


def apply_rotation(x, rot):
    orig_shape = x.shape
    flat = x.reshape(-1, orig_shape[-1])
    if "hadamard" in rot:
        n, dim = rot["n"], rot["dim"]
        flat = flat * _ensure_dtype(rot["sign_flips"], flat)
        if n == dim:
            flat = flat @ _ensure_dtype(rot["hadamard"], flat)
        else:
            pad = flat.new_zeros(flat.shape[0], n - dim)
            flat = torch.cat([flat, pad], dim=-1) @ _ensure_dtype(rot["hadamard"], flat)
            flat = flat[:, :dim]
    elif "matrix" in rot:
        flat = flat @ _ensure_dtype(rot["matrix"], flat)
    return flat.reshape(orig_shape)


def inverse_rotation(x, rot):
    orig_shape = x.shape
    flat = x.reshape(-1, orig_shape[-1])
    if "hadamard" in rot:
        n, dim = rot["n"], rot["dim"]
        if n == dim:
            flat = flat @ _ensure_dtype(rot["hadamard"].T, flat)
        else:
            pad = flat.new_zeros(flat.shape[0], n - dim)
            flat = torch.cat([flat, pad], dim=-1) @ _ensure_dtype(rot["hadamard"].T, flat)
            flat = flat[:, :dim]
        flat = flat * _ensure_dtype(rot["sign_flips"], flat)
    elif "matrix" in rot:
        flat = flat @ _ensure_dtype(rot["matrix"].T, flat)
    return flat.reshape(orig_shape)
