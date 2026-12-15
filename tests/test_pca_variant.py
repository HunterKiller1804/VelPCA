"""Behavioural checks for the requested scientific variant, without a halo run."""
from pathlib import Path
import ast
import contextlib
import importlib.util
import io
import json
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('variant_halo02_pca', ROOT/'src/science/upstream/Halo_02/halo_pca.py')
pca = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = pca
spec.loader.exec_module(pca)


class RevisedPcaTests(unittest.TestCase):
    def test_each_remaining_vote_can_accept_independently(self):
        fractions = np.array([[.60, .30, .10], [.55, .30, .15], [.40, .35, .25]])
        labels = pca.infer_labels_variance(fractions, np.array([.29, .30, .20]),
                                          np.array([4., 1.8, 2.]))
        self.assertEqual(labels.tolist(), ['stream_1D', 'stream_1D', 'cluster_3D'])

    def test_large_absolute_f1_does_not_supply_a_third_vote_or_margin(self):
        fractions = np.array([[.90, .09, .01]])
        self.assertEqual(pca.infer_labels_variance(fractions, 1., 20.)[0], 'cluster_3D')
        self.assertAlmostEqual(float(pca.stream_margin_variance(fractions, 1., 20.)[0]), -.19, places=6)

    def test_planar_non_stream_has_no_sheet_classification(self):
        fractions = np.array([[.50, .49, .01]])
        self.assertEqual(pca.infer_labels_variance(fractions, .2, 1.6)[0], 'cluster_3D')
        self.assertFalse(hasattr(pca, 'sheet_margin_variance'))

    def test_inner_middle_outer_stream_rules_and_boundaries_retained(self):
        small = np.array(['stream_1D']*7)
        big = np.array(['cluster_3D', 'stream_1D', 'cluster_3D', 'cluster_3D',
                        'stream_1D', 'cluster_3D', 'stream_1D'])
        radius = np.array([99., 100., 101., 150., 184., 185., 200.])
        margin = np.array([1., 0., .16, .14, 0., 0., 0.])
        selected, support = pca.combine_multiscale_adaptive(
            small, big, radius, margin, np.zeros(7), 100., 185., .15)
        self.assertEqual(selected.tolist(), [False, True, True, False, True, True, True])
        self.assertEqual(support.tolist(), [1, 2, 1, 1, 2, 1, 2])

    def run_controlled_spatial_stage(self, dense):
        # Real CSV/CLI/neighbour-search/output wiring; controlled eigenvalues
        # isolate the changed classifier from unrelated covariance estimation.
        fractions = np.tile(np.array([[.78, .20, .02], [.779, .20, .021],
                                      [1/3, 1/3, 1/3], [.91, .07, .02]]), (40, 1))
        x = np.random.default_rng(2).uniform(-10, 10, (len(fractions), 3)) + [220, 0, 0]
        vectors = np.tile([1., 0., 0.], (len(x), 1))
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            source, output = folder/'xyz.csv', folder/'pca.csv'
            pd.DataFrame(x, columns=['x', 'y', 'z']).to_csv(source, index=False)
            argv = ['halo_pca.py', str(source), '--out', str(output), '--multiscale',
                    '--adaptive-combine', '--k-small', '3', '--k-big', '5',
                    '--gap12-outer', '-1', '--ratio12-outer', '0']
            if dense:
                argv += ['--dense-stream-hardening', '--dense-stream-quantile', '0',
                         '--dense-stream-f1-min', '0.78']
            def eigenvalues(**kwargs):
                return fractions.copy(), vectors.copy(), vectors.copy()
            # Assign all points to the dense region to isolate the f1 boundary.
            # The retained density quantile stores float32 thresholds, so q=0
            # alone need not include the exact minimum before rounding.
            with patch.object(sys, 'argv', argv), \
                 patch.object(pca, 'do_local_pca', side_effect=eigenvalues), \
                 patch.object(pca, 'per_radial_bin_quantile', return_value=np.zeros(len(x), dtype=np.float32)):
                with contextlib.redirect_stdout(io.StringIO()):
                    pca.main()
            return pd.read_csv(output)

    def test_every_point_reaches_vote_including_round_dense_points(self):
        result = self.run_controlled_spatial_stage(dense=False)
        self.assertEqual(result.label.tolist(), ['stream_1D']*160)
        self.assertTrue((result.stream_support == 2).all())
        self.assertFalse({'sheet_support', 'dim_tol_used', 'gap23_req_used', 'ratio23_req_used'} & set(result))

    def test_dense_f1_boundary_through_cli_and_written_catalogue(self):
        result = self.run_controlled_spatial_stage(dense=True)
        self.assertEqual(result.label.tolist(), ['stream_1D', 'cluster_3D', 'cluster_3D', 'stream_1D']*40)
        self.assertEqual(int(result.dense_stream_candidate.sum()), 160)
        self.assertEqual(int(result.dense_stream_demoted.sum()), 80)

    def test_all_included_halos_use_same_revised_pca_and_valid_commands(self):
        baseline = ast.dump(ast.parse((ROOT/'src/science/upstream/Halo_02/halo_pca.py').read_text()), include_attributes=False)
        retired = {'--cluster-quantile', '--dimtol-inner', '--dimtol-outer', '--gap23-inner',
                   '--gap23-outer', '--ratio23-inner', '--ratio23-outer', '--mid-single-sheet-margin',
                   '--dense-stream-gap12-min', '--dense-stream-ratio12-min', '--dense-stream-f3-max'}
        for halo in ['02', '05', '07', '08', '09', '10', '12', '14', '15', '17', '20']:
            with self.subTest(halo=halo):
                source = ROOT/f'src/science/upstream/Halo_{halo}/halo_pca.py'
                self.assertEqual(ast.dump(ast.parse(source.read_text()), include_attributes=False), baseline)
                config = json.loads((ROOT/f'config/upstream/Halo_{halo}/original_steps.json').read_text())
                args = config['steps'][0]['arguments']
                self.assertFalse(retired & set(args))
                self.assertEqual(args[args.index('--dense-stream-f1-min')+1], '0.78')
                with patch.object(sys, 'argv', ['halo_pca.py', *args]):
                    parsed = pca.parse_args()
                self.assertEqual((parsed.k_small, parsed.k_big), (24, 96))
                isolation = config['steps'][1]['arguments']
                self.assertEqual(isolation[isolation.index('--k')+1], '12')


if __name__ == '__main__':
    unittest.main()
