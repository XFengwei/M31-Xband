"""The analytic source model (m3._src_grid) must hold the whole source model that CASA predicts: a model component outside the cut would be
added a second time by the M3.4 replacement (S4's western component, found 2026-11-30)."""
import os, sys, shutil, tempfile, unittest
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); REL = os.path.dirname(HERE); sys.path.insert(0, os.path.join(REL, 'pipeline'))
os.environ.setdefault('REL_PIPE', os.path.join(REL, 'pipeline'))
import v3lib
_cwd = os.getcwd(); os.makedirs(v3lib.LOGS, exist_ok=True); os.chdir(v3lib.LOGS)      # CASA writes casa-<time>.log into the current folder at import
import m3
from casatools import image, coordsys
os.chdir(_cwd)


class T(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.mkdtemp(); self.keep = (dict(m3.MODELS), dict(m3.POS), dict(m3.SRC_R))
        ia = image(); cs = coordsys().newcoordsys(direction=True, spectral=True, stokes='I')
        cs.setreferencevalue([np.radians(10.45), np.radians(41.31)], 'direction'); cs.setreferencepixel([100, 100], 'direction')
        cs.setincrement([-np.radians(0.5 / 3600), np.radians(0.5 / 3600)], 'direction')
        M = np.zeros((201, 201, 1, 1)); M[100, 100] = 1.0; M[124, 100] = 0.5          # main component and one 24 px (12") to the west
        for t in (0, 1):
            ia.fromarray(os.path.join(self.d, f'm.tt{t}'), M if t == 0 else 0 * M, csys=cs.torecord(), overwrite=True); ia.close()
        m3.MODELS['T'] = os.path.join(self.d, 'm.tt{}'); m3.POS['T'] = (10.45, 41.31)

    def tearDown(self):
        m3.MODELS.clear(); m3.MODELS.update(self.keep[0]); m3.POS.clear(); m3.POS.update(self.keep[1]); m3.SRC_R.clear(); m3.SRC_R.update(self.keep[2])
        shutil.rmtree(self.d, ignore_errors=True)

    def test_cut_holds_the_whole_model_of_a_20_arcsec_source(self):
        m3.SRC_R['T'] = 20.0; S0 = m3._src_grid('T')[0]
        self.assertAlmostEqual(float(S0.sum()), 1.5); self.assertEqual(S0.shape, (81, 81)); self.assertEqual(len(m3._src_grid('T')[2]), 81)

    def test_default_cut_is_unchanged_for_a_10_arcsec_source(self):
        ia = image(); ia.open(os.path.join(self.d, 'm.tt0')); M = ia.getchunk(); M[124, 100] = 0; ia.putchunk(M); ia.close()
        m3.SRC_R.pop('T', None); S0 = m3._src_grid('T')[0]; self.assertEqual(S0.shape, (41, 41)); self.assertAlmostEqual(float(S0.sum()), 1.0)

    def test_model_outside_the_cut_is_refused(self):
        m3.SRC_R.pop('T', None)
        with self.assertRaises(AssertionError):
            m3._src_grid('T')
