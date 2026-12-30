import unittest

import torch

from dataset import get_preprocess_fn


class MixedMarkersTest(unittest.TestCase):
    def test_overground_mixed_batch(self):
        preprocess = get_preprocess_fn({'MODE': 'mix', 'treadmill': False}, 'cpu')
        frames = 10
        batch = {
            'mkr': [torch.ones(frames, 4, 3), torch.full((frames, 3, 3), 2.)],
            'torque': [torch.zeros(frames, 69), torch.zeros(frames, 17)],
            'fd': [torch.zeros(frames, 72), torch.zeros(frames, 23)],
            'grf': [torch.zeros(frames, 24, 3), torch.zeros(frames, 2, 3)],
            'weight': [65., 75.],
        }
        result = preprocess(batch)
        for suffix, value in [('imdy', 1.), ('adb', 2.)]:
            markers = result['mkr_' + suffix]
            self.assertEqual(markers.shape, (4, 3, 6, 3))
            self.assertTrue((markers == value).all())
            self.assertTrue((result['mvel_' + suffix] == 0).all())
