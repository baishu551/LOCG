import unittest

import torch

from utils.loss_emd_proxy import SWDLoss


class SWDLossTest(unittest.TestCase):
    def test_identical_clouds_have_zero_loss(self):
        points = torch.tensor(
            [[[0.0, 0.0, 0.0], [1.0, -1.0, 0.5], [-0.5, 0.25, 1.0]]]
        )

        loss = SWDLoss(num_projections=8, p=2)(points, points)

        self.assertEqual(loss.item(), 0.0)


if __name__ == "__main__":
    unittest.main()
