import unittest
from pathlib import Path

import torch
from omegaconf import OmegaConf

from models import get_model
from models.IDFD_mkr_FD import mkrIDFD_FD


class ForwardDynamicsTargetsTest(unittest.TestCase):
    def test_predicted_inputs_do_not_overwrite_labels(self):
        cfg = OmegaConf.load(str(Path(__file__).resolve().parents[1] / 'config' / 'adb_mkr.yml'))
        cfg.MODEL.PAST_KF = cfg.PAST_KF
        cfg.MODEL.FUTURE_KF = cfg.FUTURE_KF
        cfg.MODEL.transformer.num_layers = 1
        for model in (get_model(cfg), mkrIDFD_FD(cfg.MODEL)):
            with self.subTest(model=type(model).__name__):
                features = {}

                def capture(key):
                    def hook(module, args):
                        features[key] = args[0]
                    return hook

                for key in ('torque', 'grf_pre'):
                    model.FD_inProj[key].register_forward_pre_hook(capture(key))
                markers = torch.randn(3, 5, 6, 3)
                forces = torch.randn(3, 2, 2, 3)
                batch = dict(mkr=markers, mvel=torch.randn_like(markers),
                             mkr_pre=markers[:, :, :3], torque=torch.randn(3, 1, 17),
                             grf_pre=forces[:, :1], grf=forces, gt_ratio=0.)
                before = {key: batch[key].clone() for key in ('torque', 'grf_pre', 'grf')}
                out = model.train()(batch)
                self.assertTrue(torch.equal(features['torque'], out['torque']))
                self.assertTrue(torch.equal(features['grf_pre'], out['grf'][:, :1].flatten(2)))
                for key, target in before.items():
                    self.assertTrue(torch.equal(batch[key], target), key)

    def test_flattened_mlp_inputs_keep_labels(self):
        cfg = OmegaConf.create(dict(MODEL=dict(
            NAME='IDFD', PAST_KF=2, FUTURE_KF=2, adb_tor=True,
            MLP=dict(units=[16], acti='relu', norm='layer', inkeys_id=['pos'],
                     inkeys_fd=['torque', 'grf_pre'], outkeys_fd=['pos_post']))))
        batch = dict(pos=torch.randn(3, 6, 1, 3), torque=torch.randn(3, 1, 17),
                     grf_pre=torch.randn(3, 1, 2, 3), gt_ratio=0.)
        before = {key: batch[key].clone() for key in ('torque', 'grf_pre')}
        get_model(cfg).train()(batch)
        for key, target in before.items():
            self.assertTrue(torch.equal(batch[key], target), key)
