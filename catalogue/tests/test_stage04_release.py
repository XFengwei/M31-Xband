"""Synthetic release checks. No fitting, injections or stage execution."""
import unittest

import pandas as pd

from scripts.m31_pipeline.stage_04_catalogue import validate_components, validate_resolution


class ReleaseTests(unittest.TestCase):
    def setUp(self):
        self.expected = dict(beam_ids=[3], boundary_ids=[2], resolved=1, unresolved=2)
        self.sources = pd.DataFrame(dict(
            resolution=['resolved','unresolved','unresolved'],
            mc_resolved_fraction=[.955,.95,0.], fit_frac_unresolved=[.045,.05,1.],
            beam_constrained=[False,False,True], n_components=[2,1,1],
            has_diffuse=[False,False,True], fullband_adopt_flux=[3.,4.,5.]), index=[1,2,3])
        self.components = pd.DataFrame(dict(group=[1,1,2,3,3], component=[0,1,0,0,1],
            entry=[1,1,2,3,3],role=['main','main','main','compact','diffuse'],flux=[1.,2.,4.,5.,9.]))

    def test_valid(self):
        validate_resolution(self.sources,self.expected)
        validate_components(self.components,self.sources)

    def test_exact_boundary(self):
        self.sources.loc[2,'resolution']='resolved'
        with self.assertRaises(ValueError):
            validate_resolution(self.sources,self.expected)

    def test_beam_constraint(self):
        self.sources.loc[3,['mc_resolved_fraction','fit_frac_unresolved']]=[.1,.9]
        with self.assertRaises(ValueError):
            validate_resolution(self.sources,self.expected)

    def test_double_count(self):
        self.sources.loc[3,'fullband_adopt_flux']=14.
        with self.assertRaises(AssertionError):
            validate_components(self.components,self.sources)

    def test_missing_component(self):
        with self.assertRaises(AssertionError):
            validate_components(self.components.iloc[1:],self.sources)

    def test_duplicate(self):
        with self.assertRaises(ValueError):
            validate_components(pd.concat([self.components]*2),self.sources)
