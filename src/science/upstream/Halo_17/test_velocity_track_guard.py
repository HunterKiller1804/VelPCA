"""Synthetic sanity tests, not estimates of real-halo accuracy.

Run in the prepared Halo_02 folder: python test_velocity_track_guard.py
The labelled scenes are used ONLY for tests, never by the detector.
"""
import os
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import velocity_track_guard as guard


def scene():
    rng = np.random.default_rng(8321)
    xs, vs, labels = [], [], []
    def add(x, v, label):
        xs.append(x)
        vs.append(v)
        labels.extend([label] * len(x))
    t = np.linspace(-40, 40, 800)
    x = np.c_[120+t, -80+.2*t, 30+.15*t] + rng.normal(0, .6, (len(t), 3))
    v = np.c_[80+1.6*t, -90+.7*t, 40-.3*t] + rng.normal(0, 2, (len(t), 3))
    add(x, v, "long_gradient_stream")
    t = np.linspace(-1.4, 1.4, 800)
    x = np.c_[-160+40*np.cos(t), 60+40*np.sin(t), 30+2*t] + rng.normal(0, .7, (len(t), 3))
    v = np.c_[-120*np.sin(t), 120*np.cos(t), np.full(len(t), 6.)] + rng.normal(0, 2, (len(t), 3))
    add(x, v, "curved_stream")
    t = np.linspace(-45, 45, 900)
    x = np.c_[np.full(len(t), -80.), t-90, np.full(len(t), 130.)] + rng.normal(0, [3., .5, 3.], (len(t), 3))
    v = np.c_[20+.1*t, 110+.8*t, -20+.1*t] + rng.normal(0, 3, (len(t), 3))
    add(x, v, "broad_stream")
    x = [-160., -140., -60.] + rng.normal(0, 1.1, (1200, 3))
    v = [30., -10., 150.] + rng.normal(0, 4, (len(x), 3))
    add(x, v, "round_cold_cloud_six_anchors")
    x = rng.uniform([80., -130., 0.], [170., -30., 90.], (1200, 3))
    v = rng.normal([80., -90., 40.], [90., 90., 90.], (len(x), 3))
    add(x, v, "hot_background")
    x, v, labels = np.vstack(xs), np.vstack(vs), np.array(labels)
    original = np.zeros(len(x), bool)
    original[:30] = True
    original[np.flatnonzero(labels == "round_cold_cloud_six_anchors")[:6]] = True
    return x, v, labels, original


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.x, cls.v, cls.labels, cls.original = scene()
        cls.config = {**guard.DEFAULTS, "workers": 2}
        cls.ids = np.flatnonzero(~cls.original)
        cls.retained, cls.metrics = guard.screen_additions(
            cls.x, cls.v, cls.ids, cls.original, cls.config, log=lambda _: None)
        cls.selected = cls.original.copy()
        cls.selected[cls.retained] = True
        print("SYNTHETIC SCENE ONLY:", json.dumps({str(label): round(float(cls.selected[cls.labels == label].mean()), 4)
                                                       for label in np.unique(cls.labels)}, indent=2), flush=True)

    def test_01_preserve_original_and_unique_partition(self):
        self.assertTrue(self.selected[self.original].all())
        self.assertEqual(len(self.retained), len(np.unique(self.retained)))
        self.assertFalse(self.original[self.retained].any())
        self.assertEqual(int(self.selected.sum()), int(self.original.sum()) + len(self.retained))

    def test_02_stream_shapes(self):
        # Wide sanity bounds chosen before inspecting the real halo.
        for name in ("long_gradient_stream", "curved_stream", "broad_stream"):
            self.assertGreater(float(self.selected[self.labels == name].mean()), .75, name)

    def test_03_no_anchor_waiver_for_round_cloud(self):
        new_cloud = (self.labels == "round_cold_cloud_six_anchors") & ~self.original
        self.assertLess(float(self.selected[new_cloud].mean()), .05)
        self.assertTrue(self.selected[(self.labels == "round_cold_cloud_six_anchors") & self.original].all())

    def test_04_hot_background_not_wholesale_accepted(self):
        self.assertLess(float(self.selected[self.labels == "hot_background"].mean()), .10)

    def test_05_compression_preserves_spatial_moments(self):
        cells = guard.compress_cells(self.x, self.v, self.config)
        weights = cells["count"]
        mean = np.average(cells["x"], axis=0, weights=weights)
        residual = cells["x"] - mean
        covariance = np.einsum("n,ni,nj->ij", weights, residual, residual) / weights.sum()
        covariance += np.einsum("n,nij->ij", weights, cells["covariance"]) / weights.sum()
        np.testing.assert_allclose(mean, self.x.mean(axis=0), atol=1e-10)
        np.testing.assert_allclose(covariance, np.cov(self.x, rowvar=False, bias=True), atol=1e-8)

    def test_06_empty_and_invalid_ids(self):
        ids, metrics = guard.screen_additions(self.x, self.v, [], self.original, self.config, log=lambda _: None)
        self.assertEqual(len(ids), 0)
        with self.assertRaises(ValueError):
            guard.screen_additions(self.x, self.v, [35, 35], self.original, self.config)
        with self.assertRaises(ValueError):
            guard.screen_additions(self.x, self.v, [0], self.original, self.config)

    def test_07_checkpoint_resume_and_input_signature(self):
        from pipeline_io import Checkpoint
        with tempfile.TemporaryDirectory(prefix="track_guard_test_") as directory:
            cp = Checkpoint(Path(directory), {"test": "v21"})
            x, v, original = self.x[:700], self.v[:700], self.original[:700]
            ids = np.flatnonzero(~original)[:220]
            fresh, ma = guard.screen_additions(x, v, ids, original, self.config, checkpoint=cp, log=lambda _: None)
            with patch.object(cp, "save", side_effect=AssertionError("A complete batch must not be recomputed.")):
                resumed, mb = guard.screen_additions(x, v, ids, original, self.config, checkpoint=cp, log=lambda _: None)
            np.testing.assert_array_equal(fresh, resumed)
            np.testing.assert_array_equal(ma, mb)
            with self.assertRaises(ValueError):
                Checkpoint(Path(directory), {"test": "changed"})

    def test_08_translation_stability(self):
        ids = self.ids[::12]
        first, _ = guard.screen_additions(self.x, self.v, ids, self.original, self.config, log=lambda _: None)
        shifted, _ = guard.screen_additions(self.x + [231., -145., 80.], self.v, ids, self.original, self.config, log=lambda _: None)
        np.testing.assert_array_equal(first, shifted)

    def test_09_uniform_coherent_background(self):
        rng = np.random.default_rng(741)
        x = rng.uniform(-75, 75, (10000, 3))
        v = np.broadcast_to([90., 30., -40.], x.shape) + rng.normal(0, 2, x.shape)
        original = np.zeros(len(x), bool)
        # Test the interior: boundary truncation is explicitly a separate limitation.
        ids = np.flatnonzero(np.max(np.abs(x), axis=1) < 44)[::5]
        retained, _ = guard.screen_additions(x, v, ids, original, self.config, log=lambda _: None)
        fraction = len(retained) / len(ids)
        print(f"Uniform coherent interior: accepted {fraction:.4f}", flush=True)
        self.assertLess(fraction, .05)

    def test_10_rotation_stability_is_approximate_not_exact(self):
        angle = .37
        rotation = np.array([[np.cos(angle), -np.sin(angle), 0],
                             [np.sin(angle), np.cos(angle), 0], [0, 0, 1.]])
        ids = self.ids[::12]
        first, _ = guard.screen_additions(self.x, self.v, ids, self.original, self.config, log=lambda _: None)
        rotated, _ = guard.screen_additions(self.x @ rotation.T, self.v @ rotation.T, ids,
                                            self.original, self.config, log=lambda _: None)
        agreement = 1 - len(set(first) ^ set(rotated)) / len(ids)
        print(f"Rotated toy membership agreement: {agreement:.4f}", flush=True)
        self.assertGreater(agreement, .95)

    def test_11_large_round_cloud_not_rejected_only_by_size(self):
        rng = np.random.default_rng(11)
        x = rng.normal(0, 5, (3000, 3))
        v = [90., 30., -40.] + rng.normal(0, 3, x.shape)
        original = np.zeros(len(x), bool)
        original[:6] = True
        ids = np.flatnonzero(~original)[::8]
        retained, _ = guard.screen_additions(x, v, ids, original, self.config, log=lambda _: None)
        fraction = len(retained) / len(ids)
        print(f"Large round cloud: newly accepted {fraction:.4f}", flush=True)
        self.assertLess(fraction, .10)


if __name__ == "__main__":
    unittest.main(verbosity=2)
