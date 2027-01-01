import os
import tempfile
import unittest

import torch
from omegaconf import OmegaConf

from engine import calc_norm


class MarkerNormTest(unittest.TestCase):
    def test_variable_marker_counts_and_cache_reload(self):
        batches = []
        for count, width in [(2, 31), (3, 39)]:
            markers = torch.zeros(count, width, 6, 3)
            forces = torch.arange(count * 12, dtype=torch.float32).view(count, 2, 2, 3)
            batches.append(dict(
                mkr=markers, mvel=markers.clone(), mkr_pre=markers[:, :, :3],
                mkr_post=markers[:, :, 3:4], weight=torch.ones(count),
                torque=forces[:, :1, 0], grf=forces, grf_pre=forces[:, :1],
            ))
        config = OmegaConf.create(dict(dpath='train', out_dkeys=list(batches[0])))
        with tempfile.TemporaryDirectory() as directory:
            previous = os.getcwd()
            try:
                os.chdir(directory)
                os.mkdir('data')
                fresh = calc_norm(batches, lambda b: b, 'cpu', config)
                cached = calc_norm([], None, 'cpu', config)
            finally:
                os.chdir(previous)

        for stats in (fresh, cached):
            self.assertEqual(set(stats), {'torque', 'grf', 'grf_pre'})
            for key in stats:
                values = torch.cat([batch[key] for batch in batches])
                torch.testing.assert_close(stats[key], torch.std_mean(values, dim=0))
