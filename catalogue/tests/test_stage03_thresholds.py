"""Stage 03 analysis checks using small arrays only."""
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
from astropy.table import Table

from scripts.m31_pipeline import stage_03_completeness as stage


class ThresholdTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = Path(__file__).resolve().parents[1]
        cls.config = stage.load_completeness_config(
            root / "config/stage_03_completeness.json", project_root=root)

    def test_shared_parent_rule(self):
        rule = self.config.base.catalog_selection
        self.assertEqual((rule.min_primary_beam, rule.peak_snr_min), (.15, 4.75))
        self.assertIn(rule.peak_snr_min, self.config.snr_thresholds)
        sn = np.array([4.75, 4.75001, 10., np.nan, 100., 5.])
        pb = np.array([.15, .15, .149, 1., np.nan, .25])
        np.testing.assert_array_equal(stage.passes_cuts(rule, sn, pb),
                                      [False, True, False, False, False, True])

    def test_scaled_mad(self):
        flat = np.array([[1., 2., np.nan], [3., 4., 5.]])
        for sign in (-1, 1):
            _, rms = stage.scaled_noise(sign * flat, np.full_like(flat, .5), [0, 2, -1], [0, 0, 0])
            self.assertAlmostEqual(rms[0], 2 * 1.4826)
            self.assertTrue(np.isnan(rms[1:]).all())

    def test_pb_boundary(self):
        beam = np.array([[.149, .15, .16, np.nan]])
        mask = stage.injection_mask(self.config, np.ones_like(beam), beam, 1.)
        np.testing.assert_array_equal(mask, [[False, True, True, False]])

    @patch.object(stage, "edge_fractions", side_effect=lambda config, rows: np.ones(len(rows)))
    def test_strict_cut_and_bright_tail(self, mock_edge):
        rows = Table(dict(RA=np.arange(4), DEC=np.zeros(4), Peak_flux=[4.75, 6., 90., 8.],
                          PB_rec=[.2, .15, .3, .14], scaled_rms=np.ones(4)))
        selected = stage.automatic_selection(self.config, rows)["selected"]
        np.testing.assert_array_equal(selected, [False, True, True, False])
        _, scan = stage.reliability_table(self.config, rows, rows[:2], [])
        ref = scan[(scan["region"] == "all") & (scan["cut"] == 4.75)][0]
        self.assertEqual((ref["n_real"], ref["n_inverted"], ref["reliability"]), (2, 1, .5))
        self.assertTrue(np.isnan(scan["reliability"][scan["region"] == "near_bright"]).all())

    def test_same_trials_across_cuts(self):
        rows = Table(dict(recovered=[True, True, True, False], in_catalog=[False]*4,
                          snr_rec=[4.5, 5., 8., 9.], pb_rec=[.15, .3, .14, .3],
                          S_inj_Jy=[5e-5]*4, snr_inj=[5.]*4,
                          fwhm_intrinsic_arcsec=[0.]*4, near_bright_source=[False]*4))
        flux, _, _ = stage.threshold_completeness(self.config, rows)
        part = flux[(flux["region"] == "all") & (flux["n_injected"] > 0)]
        self.assertEqual(dict(zip(part["cut"], part["n_in_catalog"])),
                         {c: int(c < 4.5) + int(c < 5) for c in self.config.snr_thresholds})
        self.assertFalse(rows["in_catalog"].any())
