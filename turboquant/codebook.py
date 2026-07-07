import json
import torch


class CodebookLearner:
    """Learns optimal quantization codebooks via k-means clustering."""

    def __init__(self):
        self.codebook = None

    def learn_codebook(
        self,
        data: torch.Tensor,
        num_entries: int,
        num_iters: int = 100,
    ) -> torch.Tensor:
        """Run k-means on flattened data to find optimal codebook entries.

        Args:
            data: calibration data, any shape — will be flattened along all dims
                  except the last (feature dim).
            num_entries: number of codebook entries (k).
            num_iters: k-means iterations.

        Returns:
            codebook: [num_entries, feature_dim] tensor of learned centroids.
        """
        if data.dim() == 1:
            data = data.unsqueeze(0)

        flat = data.reshape(-1, data.shape[-1]).float()
        n = flat.shape[0]
        feature_dim = flat.shape[1]
        device = flat.device

        if n < num_entries:
            # Not enough data to cluster — tile to fill
            repeats = (num_entries // n) + 1
            flat = flat.repeat(repeats, 1)[:num_entries]
            n = num_entries

        # Initialize centroids via random sampling
        indices = torch.randperm(n, device=device)[:num_entries]
        centroids = flat[indices].clone()

        for _ in range(num_iters):
            # Assign each point to nearest centroid
            dists = torch.cdist(flat.unsqueeze(0), centroids.unsqueeze(0)).squeeze(0)
            assignments = dists.argmin(dim=1)  # [n]

            # Vectorized centroid update via scatter_add
            new_centroids = torch.zeros_like(centroids)
            counts = torch.zeros(num_entries, dtype=flat.dtype, device=centroids.device)
            idx_exp = assignments.unsqueeze(1).expand(-1, feature_dim)
            new_centroids.scatter_add_(0, idx_exp, flat)
            counts.scatter_add_(0, assignments, torch.ones(n, dtype=flat.dtype, device=flat.device))

            # Avoid empty clusters
            empty = counts == 0
            counts[empty] = 1
            new_centroids = new_centroids / counts.unsqueeze(1)

            # Re-initialize empty clusters with random points
            if empty.any():
                rand_idx = torch.randperm(n, device=flat.device)[:empty.sum()]
                new_centroids[empty] = flat[rand_idx]

            centroids = new_centroids

        self.codebook = centroids
        return centroids

    def quantize(self, data: torch.Tensor) -> torch.Tensor:
        """Find nearest codebook entry for each vector.

        Args:
            data: [..., feature_dim] tensor to quantize.

        Returns:
            indices: [...] tensor of codebook indices.
        """
        if self.codebook is None:
            raise RuntimeError("Codebook not learned. Call learn_codebook() first.")

        flat = data.reshape(-1, data.shape[-1]).float()
        codebook = self.codebook.to(flat.device)
        dists = torch.cdist(flat.unsqueeze(0), codebook.unsqueeze(0)).squeeze(0)
        indices = dists.argmin(dim=1)
        return indices.reshape(data.shape[:-1])

    def dequantize(self, indices: torch.Tensor) -> torch.Tensor:
        """Look up codebook entries by index.

        Args:
            indices: [...] tensor of codebook indices.

        Returns:
            dequantized: [..., feature_dim] tensor.
        """
        if self.codebook is None:
            raise RuntimeError("Codebook not learned. Call learn_codebook() first.")

        codebook = self.codebook.to(indices.device)
        return codebook[indices]

    def save_codebook(self, path: str):
        """Persist codebook to JSON file."""
        if self.codebook is None:
            raise RuntimeError("No codebook to save.")
        data = {
            "shape": list(self.codebook.shape),
            "values": self.codebook.cpu().tolist(),
        }
        with open(path, "w") as f:
            json.dump(data, f)

    def load_codebook(self, path: str):
        """Load codebook from JSON file."""
        with open(path, "r") as f:
            data = json.load(f)
        self.codebook = torch.tensor(data["values"])
