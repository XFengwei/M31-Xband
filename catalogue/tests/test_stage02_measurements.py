"""Algebra and table checks only. No image fitting or injections."""
from pathlib import Path
from types import SimpleNamespace
import unittest
import numpy as np
from astropy.table import Table
from astropy.coordinates import SkyCoord
from scripts.m31_pipeline import stage_02_photometry as ph
from scripts.m31_pipeline.spectral import fit_power_law, spectral_index_columns

ROOT = Path(__file__).resolve().parents[1]
NU = np.array([8.487,9.511,10.487,11.511])


class Measurements(unittest.TestCase):
    def test_signed_and_missing(self):
        s = (NU/10)**-.7
        e = np.full(4,.1)
        self.assertAlmostEqual(fit_power_law(NU,s,e).alpha,-.7,places=5)
        s[3] = np.nan
        self.assertAlmostEqual(fit_power_law(NU,s,e).alpha,-.7,places=5)
        s[3] = -.1
        self.assertLess(fit_power_law(NU,s,e).alpha,-1.)
        self.assertTrue(np.isnan(fit_power_law(NU[:2],s[:2],e[:2]).alpha))
        self.assertTrue(np.isnan(fit_power_law(NU,-np.ones(4),e).alpha))

    def test_frequency(self):
        h = dict(NAXIS=4, CTYPE4='FREQ', CRVAL4=8487, CUNIT4='MHz', RESTFRQ=9e9)
        self.assertAlmostEqual(ph.reference_ghz(h),8.487)

    def test_systematic(self):
        s = np.ones((2,4))
        out = spectral_index_columns(NU,s,.01*s,s>0,np.array([.03,.15]))
        np.testing.assert_allclose(out['E_alpha_all_8p5_11p5']**2-out['E_alpha_stat']**2,[.03**2,.15**2])

    def test_primary_and_masks(self):
        config = ph.load_photometry_config(ROOT/'config/stage_02_photometry.json',project_root=ROOT)
        self.assertFalse(config.injection_test['enabled'])
        self.assertTrue(config.split_multi_component)
        cat = Table(dict(Name=['test'], Source_id=[139],parent_id=[139],cluster_name=['test'],
                         RA=[10.30808],DEC=[41.01408],DC_Maj=[0.],Peak_flux=[.001],snr_peak=[8.]))
        raw = Table(dict(Source_id=[139,140],RA=[10.30838,10.31],DEC=[41.01408]*2))
        bright = np.array([False])
        self.assertEqual(len(ph.neighbour_list(cat,raw,bright,config,3.,1e-5)),2)
        keys = 'e n flux peak fwhm_major fwhm_minor fwhm_pa dc_major dc_minor dc_theta dc_pa'
        q = dict.fromkeys(keys.split(),1.)
        src = dict.fromkeys('group_size n_components frac_unresolved chi2_red residual_rms peak_residual_sigma'.split(),1)
        src.update(coord=SkyCoord(10,41,unit='deg'),best=q,errors=q,success=True,size_at_limit=False,
                   model_choice='single',decomposition_flagged=False,diffuse=None)
        ap = SimpleNamespace(flux=20.,error=.1,correction=1,radius=1,fwhm_growth=1,fwhm_peak_ratio=1)
        m = dict(ap=ap,tmpl_flux=2.,tmpl_err=.1,ap_blend_fraction=0.,covered=True,
                 diffuse_tmpl_flux=np.nan,diffuse_tmpl_err=np.nan)
        labels=ph.band_labels(config)
        bands={b:{0:m.copy()} for b in labels}
        bands['spw4'][0]['covered']=False
        bd={b:dict(total=np.array([5.]),e_total=np.array([.1]),sep=[0.],n_within=[1]) for b in labels}
        t=ph.assemble(config,cat,np.array([0]),bright,{0:src},{0:m},bands,bd,dict(zip(labels,[10,*NU])))
        self.assertEqual(t['fullband_adopt_flux'][0],1.)
        self.assertEqual(t['spw1_adopt_flux'][0],2.)
        self.assertTrue(t['spw1_disagree'][0])
        self.assertTrue(np.isnan(t['spw4_adopt_flux'][0]))
        self.assertEqual(t['adopt_n_valid_subbands'][0],3)
        self.assertAlmostEqual(t['flux_frac'][0],np.hypot(.05,.05))
        self.assertAlmostEqual(t['peak_frac'][0],np.hypot(.05,.10))
        self.assertAlmostEqual(t['adopt_alpha_all_8p5_11p5'][0],0.,places=5)
        self.assertFalse(any('AME_candidate' in k for k in t.colnames))
