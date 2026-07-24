import torch
import pytest

from turboquant.codebook import CodebookLearner


class TestCodebookLearner:
    def test_fit_encode_decode(self):
        learner = CodebookLearner(codebook_size=16)
        data = torch.randn(200, 4)
        learner.fit(data)
        indices = learner.encode(data)
        decoded = learner.decode(indices)
        assert indices.shape == (200,)
        assert decoded.shape == (200, 4)

    def test_codebook_size(self):
        learner = CodebookLearner(codebook_size=32)
        data = torch.randn(500, 8)
        learner.fit(data)
        assert learner.centroids.shape == (32, 8)

    def test_state_dict(self):
        learner = CodebookLearner(codebook_size=8)
        data = torch.randn(100, 4)
        learner.fit(data)
        sd = learner.state_dict()
        learner2 = CodebookLearner(codebook_size=8)
        learner2.load_state_dict(sd)
        assert torch.allclose(learner.centroids, learner2.centroids)
