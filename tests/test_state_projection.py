import unittest

import torch

from adaptive_tutor.models import StateProjection


class StateProjectionTests(unittest.TestCase):
    def test_projects_batch_of_gat_embeddings_to_1536_dimensions(self):
        batch_size = 4
        model = StateProjection()
        learner_embedding = torch.randn(batch_size, 128)

        projected = model(learner_embedding)

        self.assertEqual(tuple(projected.shape), (batch_size, 1536))


if __name__ == "__main__":
    unittest.main()
