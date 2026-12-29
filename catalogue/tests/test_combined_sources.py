"""Per-source splitting and joint flux bookkeeping, without a pipeline run."""

from types import SimpleNamespace
import unittest

import numpy as np
from astropy.table import Table
from astropy.wcs import WCS

from scripts.m31_pipeline import crowded as cr
from scripts.m31_pipeline import stage_02_photometry as phot


class CombinedTest(unittest.TestCase):
    def test_conflicting_model(self):
        with self.assertRaises(ValueError):
            phot._override(dict(ra_deg=1, dec_deg=2, reviewed_for=["v3"], single_component=True, combine_components=True), 0)

    def test_keep_both_gaussians_on_one_row(self):
        override = phot._override(dict(ra_deg=1, dec_deg=2, reviewed_for=["v3"], combine_components=True), 0)
        config = SimpleNamespace(overrides=[override], override_match_radius_arcsec=1,
                                 base=SimpleNamespace(decision_state=lambda _: "reviewed"),
                                 split_multi_component=True)
        cat = Table(dict(Source_id=[42], RA=[1.], DEC=[2.], Name=["test"]))
        gaul = Table(dict(Source_id=[42, 42], RA=[1., 1.001], DEC=[2., 2.],
                          Peak_flux=[2., 3.], Maj=[.001]*2, Min=[.001]*2, PA=[0.]*2))
        beam = cr.covariance(3, 2, 0)
        wcs = WCS(naxis=2)
        wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
        native = SimpleNamespace(beam_cov=beam, wcs=wcs)
        out, gaul, _, single, classes, _ = phot.split_multi_component(cat, gaul, cat, native, config)
        self.assertEqual(list(out["Source_id"]), [42])
        self.assertFalse(single[0])
        self.assertEqual(classes[0], "compact")
        self.assertEqual(list(gaul["Source_id"]), [42, 42])

        # Two beam-sized components with anticorrelated flux errors.
        cut = cr.make_cutout(np.zeros((9, 9)), np.eye(2), beam, (4, 4), 2)
        params = np.array([2., 0, 0, 3, 2, 0, 3, 1, 0, 3, 2, 0, 0, 0, 0])
        guesses = [cr.ComponentGuess(0, *row) for row in params[:12].reshape(2, 6)]
        job = SimpleNamespace(group=0, components=guesses, cut=cut, given_sources=(), rms=1)
        samples = np.tile(params, (10, 1))
        samples[:, 0] += np.arange(10)*.1
        samples[:, 6] -= np.arange(10)*.1
        fit = cr.GroupFitResult(0, params, np.zeros(3), samples, 1, 1, 50, True, "")
        sources, components = phot.summarise_method_a(out, np.array([0]), [job], {0: fit}, native)
        self.assertEqual(len(components), 2)
        self.assertEqual(len(sources), 1)
        self.assertAlmostEqual(sources[0]["best"]["flux"], 5.)
        self.assertAlmostEqual(sources[0]["errors"]["flux"], 0.)
