import unittest

import torch

from dataset import get_collate_fn, get_preprocess_fn


def sample(frames, weight, imdy):
    return {
        'mkr': torch.ones(frames, 24, 3),
        'root': torch.zeros(frames, 1, 3),
        'torque': torch.zeros(frames, 23, 3) if imdy else torch.zeros(frames, 17),
        'grf': torch.zeros(frames, 24 if imdy else 2, 3),
        'weight': weight,
    }


class MarkerCollationTest(unittest.TestCase):
    def test_on_disk_samples_without_fd(self):
        for mode in ('mkr', 'adb'):
            with self.subTest(mode=mode):
                config = {
                    'MODE': mode, 'mkr_sample': 'full',
                    'out_dkeys': ['mkr', 'torque', 'grf', 'weight'],
                }
                samples = [sample(12, 60., mode == 'mkr'), sample(14, 75., mode == 'mkr')]
                batch = get_collate_fn(config)(samples)
                result = get_preprocess_fn(config, 'cpu')(batch)
                self.assertEqual(result['weight'].tolist(), [60.] * 6 + [75.] * 8)
                for key in ('mkr', 'torque', 'grf'):
                    self.assertEqual(len(result[key]), 14)

    def test_mixed_weights_follow_the_source_sequence(self):
        config = {'MODE': 'mix', 'treadmill': True}
        imdy = sample(12, 60., True)
        imdy['torque'] = imdy['torque'].flatten(1)
        imdy['fd'] = torch.ones(12, 72)
        adb = sample(14, 75., False)
        adb['fd'] = torch.ones(14, 23)
        batch = get_collate_fn(config)([imdy, adb])
        result = get_preprocess_fn(config, 'cpu')(batch)
        self.assertEqual(result['weight_imdy'].tolist(), [60.] * 6)
        self.assertEqual(result['weight_adb'].tolist(), [75.] * 8)
        self.assertEqual(result['fd_imdy'].shape, (6, 72))
        self.assertEqual(result['fd_adb'].shape, (8, 23))
