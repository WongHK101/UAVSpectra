"""Run from evaluation/: python -m unittest tools.measured_geometry_v1.test_lmix"""
import tempfile
import unittest
from pathlib import Path

import numpy as np

from .lmix import conditional, dense, gaussian_terms, mixture_median, subpixel
from .lmix_packet import CheckpointLayers, dense_depth, save_sidecar


class TestLMix(unittest.TestCase):
    def setUp(self):
        self.terms = gaussian_terms([[0, 0, 2], [0, 0, 12]], [[1, 0, 0, 0]]*2,
                                    [[1, 1, 1]]*2, [2, 12], np.eye(4), [80, 80, 0, 0])

    def test_slope_and_variance(self):
        # A 45 degree tilt about y gives Sxz=-1.5, Sxx=Szz=2.5.
        t = gaussian_terms([[0, 0, 4]], [[np.cos(np.pi/8), 0, np.sin(np.pi/8), 0]],
                           [[2, 1, 1]], [4], np.eye(4), [4, 4, 0, 0])
        m, s, bad = conditional(t, [0], [1, 0])
        self.assertAlmostEqual(m[0], 4-1.5/2.8)
        self.assertAlmostEqual(s[0]**2, 2.5-1.5**2/2.8)
        self.assertFalse(bad[0])
        m, s, bad = conditional(t, [0], [10, 0])
        self.assertTrue(bad[0])
        self.assertEqual(m[0], 4)
        self.assertAlmostEqual(s[0]**2, 2.5)

    def test_continuous_median(self):
        self.assertAlmostEqual(mixture_median([2, 4], [1, 1], [.1, .1]), 3)
        self.assertLess(mixture_median([2, 12], [1, 1], [.8, .2]), 2.4)
        with self.assertRaises(ValueError):
            mixture_median([2], [1], [0])

    def test_merge_before_readout(self):
        layers = [(np.array([i]), np.array([.75])) for i in [0, 1, 0, 1]]
        d, f = subpixel(self.terms, [.25, .5], layers)
        self.assertAlmostEqual(d, mixture_median([2, 12], [1, 1], [.75, .25]))
        self.assertLess(d, 2.5)
        self.assertEqual(f, 0)

    def test_stride_and_empty_pixels(self):
        result = dense(self.terms, [0, 1, 1, 3, 4], [0, 0, 1, 1],
                       [.8, .6, .2, .7], 5, 6, stride=4)
        np.testing.assert_allclose(result['alpha'], [[.8, 0], [.8, .7]])
        np.testing.assert_allclose(result['m1'], [[1.6, 0], [3.6, 8.4]])
        self.assertEqual(result['lmix_camera_z'][0, 1], 0)
        self.assertAlmostEqual(result['lmix_camera_z'][1, 0],
                               mixture_median([2, 12], [1, 1], [.6, .2]), places=5)

    def test_checkpoint_normalization(self):
        camera = dict(native_camera_array=dict(fx=40, fy=40, cx=0, cy=0, width=2, height=2),
                      model_w2c_opencv=np.eye(4), normalization={'scale': 2})
        layers = dict(mu=[[0, 0, 4]], q=[[1, 0, 0, 0]], s=[[1, 1, 1]], z=[4],
                      pixel=np.arange(4), ids=np.zeros(4, dtype=int), weight=np.full(4, .75))
        packet = dict(accumulated_alpha=np.full((2, 2), .75), weighted_camera_z_sum=np.full((2, 2), 1.5))
        self.assertEqual(CheckpointLayers(layers, camera, packet).sample(.2, .3), (2., 0.))

    def test_packet_identity_and_support(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            d = dense(self.terms, [0, 2], [0, 1], [.6, .2], 1, 1)
            record = dict(sha256='a'*64, camera_identity_sha256='b'*64)
            packets = dict(numeric_valid=np.ones((1, 1)), accumulated_opacity=d['alpha'],
                           weighted_camera_z_sum=d['m1'])
            with self.assertRaisesRegex(ValueError, 'Missing L-mix'):
                dense_depth(root, record, 'umgs', 'proxy', packets)
            record['lmix'] = dict(proxy=save_sidecar(root, 'lmix/view.npz', 'a'*64, 'b'*64, 'umgs', **d))
            z, fraction = dense_depth(root, record, 'umgs', 'proxy', packets)
            self.assertEqual(fraction, 0)
            np.testing.assert_array_equal(z, d['lmix_camera_z'])
            with self.assertRaises(ValueError):
                dense_depth(root, record, 'jo', 'proxy', packets)
            record['camera_identity_sha256'] = 'c'*64
            with self.assertRaises(ValueError):
                dense_depth(root, record, 'umgs', 'proxy', packets)
