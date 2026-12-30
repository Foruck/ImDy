import unittest
from types import SimpleNamespace

import torch

from models.metrics import metricLayer


class GroundReactionMetricTest(unittest.TestCase):
    def test_left_foot_error_is_normalized_per_sample(self):
        metric = metricLayer(SimpleNamespace(req=['L2_grf']))
        grf = torch.zeros(3, 2, 2, 3)
        grf[:, :, 1, 0] = 10.
        batch = {
            'grf': grf,
            'weight': torch.tensor([10., 20., 40.]),
            'torque': torch.zeros(3, 1, 23),
        }
        output = {'grf': grf.clone(), 'torque': batch['torque'].clone()}
        output['grf'][:, :, 1, 0] += torch.tensor([1., 2., 4.])[:, None]

        result = metric(batch, output)
        self.assertAlmostEqual(result['lambda_lf'].item(), .1)
        self.assertAlmostEqual(result['lambda_rf'].item(), 0.)
        self.assertAlmostEqual(result['lambda'].item(), .05)
        self.assertAlmostEqual(result['L2_grf'].item(), 7 / 6, places=6)
        self.assertAlmostEqual(result['RelL2_grf'].item(), 7 / 60)
