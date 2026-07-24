import torch


class CodebookLearner:
    def __init__(self, codebook_size: int, n_iters: int = 20, seed: int = 42):
        self.codebook_size = codebook_size
        self.n_iters = n_iters
        self.seed = seed
        self.centroids = None

    def fit(self, data: torch.Tensor, max_samples: int = 50_000):
        torch.manual_seed(self.seed)
        n = data.shape[0]
        # Subsample: 1024 centroids don't need 1.5M training points, and the
        # full cdist matrix [N × codebook_size] × float32 can exceed 6 GB.
        if n > max_samples:
            idx = torch.randperm(n)[:max_samples]
            data = data[idx]
            n = max_samples
        idx = torch.randperm(n)[:self.codebook_size]
        centroids = data[idx].clone().to(dtype=data.dtype)
        for _ in range(self.n_iters):
            # Chunk cdist to avoid materialising the full [N, codebook_size] matrix.
            chunk = 8192
            labels = torch.empty(n, dtype=torch.long, device=data.device)
            for start in range(0, n, chunk):
                end = min(start + chunk, n)
                dists = torch.cdist(data[start:end].float(), centroids.float(), p=2)
                labels[start:end] = dists.argmin(dim=-1)
            for k in range(self.codebook_size):
                mask = labels == k
                if mask.any():
                    centroids[k] = data[mask].mean(dim=0).to(dtype=data.dtype)
        self.centroids = centroids
        return self

    def encode(self, data: torch.Tensor) -> torch.Tensor:
        centroids = self.centroids.to(device=data.device, dtype=data.dtype)
        dists = torch.cdist(data, centroids, p=2)
        return dists.argmin(dim=-1)

    def decode(self, indices: torch.Tensor) -> torch.Tensor:
        return self.centroids.to(device=indices.device)[indices]

    def to(self, device: torch.device):
        if self.centroids is not None:
            self.centroids = self.centroids.to(device)
        return self

    def state_dict(self):
        return {"centroids": self.centroids, "codebook_size": self.codebook_size}

    def load_state_dict(self, state):
        self.centroids = state["centroids"]
        self.codebook_size = state["codebook_size"]
