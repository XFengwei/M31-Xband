"""Stage 04 assembles a versioned release from reviewed v3 measurements only."""
from dataclasses import dataclass
from pathlib import Path
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import shutil
import tempfile

import numpy as np
import pandas as pd
from astropy.table import Table
from . import stage_02_photometry as phot, stage_03_completeness as comp
from . import stage_04_diagnostics as diagnostics
from .common import signature_of, write_json, write_provenance

STAGE = "stage_04_catalogue"
STEM = "m31_xband_catalogue_v3"


def check(condition, message):
    if not condition:
        raise ValueError(message)


def same(a, b):
    np.testing.assert_allclose(np.asarray(a, float), np.asarray(b, float),
                               rtol=1e-11, atol=1e-10, equal_nan=True)


@dataclass(frozen=True)
class CatalogueStageConfig:
    photometry: phot.PhotometryStageConfig
    completeness: comp.CompletenessConfig
    results_dir: Path
    settings: dict

    @property
    def root(self):
        return self.photometry.base.project_root


def load_catalogue_config(path, *, project_root, results_dir=None):
    v = json.loads(Path(path).read_text())
    p = phot.load_photometry_config(project_root/v['photometry_config'], project_root=project_root)
    c = comp.load_completeness_config(project_root/v['completeness_config'], project_root=project_root)
    check(p.base.image_version == c.base.image_version == v['version'] == 'v3', 'Expected v3 inputs')
    check(p.results_dir == project_root/'results/stage_02_photometry' and
          p.base.results_dir == project_root/'results/stage_01_detection', 'Unexpected v3 input paths')
    dest = Path(results_dir or project_root/v['results_dir']).resolve()
    return CatalogueStageConfig(p, c, dest, v)


def read_fits(path):
    t = Table.read(path).to_pandas()
    for k in t.select_dtypes('object'):
        t[k] = t[k].map(lambda x: x.decode().strip() if isinstance(x, bytes) else x)
    return t


def inputs(cfg):
    p = cfg.photometry
    tag = f'{p.base.selection_tag}_cb{p.beam_tag}'
    cat = p.results_dir/'catalogs'
    root = cfg.root/'results'
    return dict(photometry=cat/f'm31_xband_photometry_{tag}.csv',
                native=cat/f'm31_xband_photometry_{tag}.fits',
                components=cat/f'm31_xband_components_{tag}.fits',
                selection=p.base.results_dir/'catalogs/selection_review.csv',
                flags=p.results_dir/'figures/photometry_review.csv',
                methods=root/'methods/catalogue.csv',
                apertures=root/'extended_uncertainty/estimates.csv',
                ap_fit=root/'extended_spectra/summary.csv',
                ap_flux=root/'extended_spectra/fluxes.csv',
                ap_gallery=root/'extended_spectra/index.html',
                survey=cfg.completeness.results_dir/'completeness_summary.json')


def validate_resolution(p, expected):
    f = p.mc_resolved_fraction
    check(f.between(0, 1).all(), 'Missing or invalid Monte Carlo fraction')
    same(f, 1-p.fit_frac_unresolved)
    check(set(p.index[p.beam_constrained]) == set(expected['beam_ids']), 'Beam overrides changed')
    check((f[p.beam_constrained] == 0).all(), 'Beam constraint inconsistent')
    check(set(p.index[f == .95]) == set(expected['boundary_ids']), '95% boundary changed')
    check((p.resolution == np.where(f > .95, 'resolved', 'unresolved')).all(), 'Resolution mismatch')
    for k in ('resolved', 'unresolved'):
        check((p.resolution == k).sum() == expected[k], k)


def validate_components(c, p):
    check(not c.duplicated(['group','component']).any(), 'Duplicate Gaussian')
    check(set(c.entry) == set(p.index), 'Missing component or unknown entry')
    check(c.role.isin(['main','compact','diffuse']).all(), 'Unknown component role')
    compact = c[c.role != 'diffuse'].groupby('entry')
    same(compact.size().reindex(p.index), p.n_components)
    same(compact.flux.sum().reindex(p.index), p.fullband_adopt_flux)
    check(set(c.loc[c.role == 'diffuse','entry']) == set(p.index[p.has_diffuse]), 'Diffuse mismatch')


def add_ap_spectra(r, folder):
    fit = pd.read_csv(folder/'summary.csv').set_index('ID',verify_integrity=True)
    flux = pd.read_csv(folder/'fluxes.csv').set_index(['ID','GHz'],verify_integrity=True)
    ids = r.index[r.method=='AP']
    check(set(ids)==set(fit.index) and len(flux)==4*len(ids), 'AP spectra incomplete')
    same(r.loc[ids,'flux'],fit.loc[ids,'native'])
    same(r.loc[ids,'R'],fit.loc[ids,'R'])
    for i in ids:
        f = fit.loc[i]
        bands = flux.loc[i].sort_index()
        same(bands.index.to_numpy(),[8.487,9.511,10.487,11.511])
        check(np.isfinite(bands.to_numpy()).all() and (bands.stat_uJy>0).all(), 'Invalid AP bands')
        same(bands.total_uJy,np.hypot(bands.stat_uJy,.05*bands.flux_uJy))
        check(np.isfinite(f.alpha) and np.isfinite(f.error) and f.error>.03, 'Invalid AP fit')
        for k,v in dict(alpha=f.alpha,alpha_err=f.error,alpha_sys=.03,
                        adopt_E_alpha_stat=np.sqrt(f.error**2-.03**2),
                        adopt_n_valid_subbands=4,adopt_alpha_uncertain=bool(f.error>=1),
                        adopt_chi2red_alpha_all_8p5_11p5=f.chi2red).items():
            r.at[i,k]=v
        if f.error>=1:
            r.at[i,'flags']=' | '.join(filter(None,[r['flags'].fillna('').at[i],'Uncertain slope']))
        for j,b in enumerate(bands.itertuples(),1):
            band=f'spw{j}'
            r.at[i,'nu_'+band]=b.Index
            r.at[i,band+'_flux']=b.flux_uJy
            r.at[i,band+'_err_stat']=b.stat_uJy
            r.at[i,band+'_err']=b.total_uJy


def assemble(cfg):
    files = inputs(cfg)
    expected = cfg.settings['expected']
    survey = json.loads(files['survey'].read_text())
    check(survey['catalog_snr_cut'] == 4.75 and survey['min_primary_beam'] == .15
          and survey['n_injected'] == 22500, 'Selection differs from Stage 03')
    p = pd.read_csv(files['photometry'], float_precision='round_trip').set_index('Source_id', verify_integrity=True)
    native = read_fits(files['native']).set_index('Source_id')
    for key in p:
        if pd.api.types.is_numeric_dtype(p[key]):
            same(native[key], p[key])
    validate_resolution(p, expected)
    d = pd.read_csv(files['selection']).set_index('Source_id', verify_integrity=True)
    m = pd.read_csv(files['methods'], float_precision='round_trip').set_index('entry', verify_integrity=True)
    a = pd.read_csv(files['apertures'], float_precision='round_trip').set_index('ID', verify_integrity=True)
    q = pd.read_csv(files['flags']).set_index('id', verify_integrity=True).loc[p.index]
    c = read_fits(files['components'])
    check(len(d)==expected['detections'] and len(c)==expected['components'] and
          len(m)==expected['entries'], 'Release count mismatch')
    check(p.Name.is_unique and set(m.index)==set(p.index)|set(a.index)
          and not set(p.index)&set(a.index), 'Entry identity mismatch')
    d['selected'] = (d.pb_response >= .15) & (d.snr_scaled > 4.75)
    check(set(d.index[d.selected]) == set(m.parent) and d.selected.sum()==expected['selected'],
          'Parent selection mismatch')
    check(set(d.index[d.reason=='extended only'])==set(a.index) and
          set(d.index[d.reason=='compact'])==set(p.parent_id), 'Parent routing mismatch')
    check(set(m.index[m.method=='AP']) == set(a.index), 'AP entries')
    same(m.loc[a.index,'parent'], a.index)
    same(m.loc[p.index,'parent'], p.parent_id)
    same(m.parent_snr, d.loc[m.parent,'snr_scaled'])
    same(m.PB, d.loc[m.parent,'pb_response'])
    for k in ('G1','GM','AP'):
        check((m.method==k).sum()==expected[k], k)
    g = m.loc[p.index]
    check((g.method==np.where(p.n_components>1,'GM','G1')).all(), 'Grouping changed')
    check((g.n_gauss==p.n_components).all(), 'Component counts differ')
    same(g.R, p.apn_radius)
    same(g.ap_stat, p.apn_flux_err*1e6)
    check((g.beam_constrained==p.beam_constrained).all(), 'Beam flags disagree')
    for axis in ('major','minor','pa'):
        same(g['fwhm_'+axis],p['fit_fwhm_'+axis])
        same(g['dc_'+axis],p['fit_dc_'+axis].where(p.resolution=='resolved'))
    check((g['shape']==p.resolution).all() and p.fit_success.all(), 'Invalid fit or class')
    check(g['flags'].fillna('').equals(q['flags'].fillna('')), 'Review flags differ')
    check('Low S/N' in q.loc[138,'flags'], 'ID 138 warning lost')
    for k, field in [('flux','fullband_adopt_flux'),('error','fullband_adopt_err'),
                     ('g_stat','fullband_adopt_err_stat'),('AP','apn_flux')]:
        same(g[k], p[field]*1e6)
    for k,field in [('alpha','adopt_alpha_all_8p5_11p5'),('alpha_err','adopt_E_alpha_all_8p5_11p5'),
                    ('RA','RA'),('DEC','DEC'),('mc_resolved_fraction','mc_resolved_fraction')]:
        same(g[k], p[field])
    for k,field in [('flux','inner_S'),('error','blank_plus_cal'),('ap_stat','inner_sigma'),
                    ('D50','inner_D50'),('D90','inner_D90'),('R','R')]:
        same(m.loc[a.index,k], a[field])
    for k in ['RA','DEC']:
        same(m.loc[a.index,k], d.loc[a.index,k])
    same(m.ratio, m.G/m.AP)
    check(set(m.index[m.review])==set(expected['discrepancy_ids']) and
          (m.review==((m.ratio-1).abs()>.20)).all(), 'Flux review mismatch')
    check(np.isfinite(m[['RA','DEC','flux','error']]).all().all() and (m.error>0).all(), 'Invalid photometry')
    c['entry'] = c.Name.map(pd.Series(p.index,index=p.Name))
    validate_components(c,p)
    same(c.entry, p.index[c.Source_index])
    c['parent'] = c.entry.map(p.parent_id)
    c['included'] = c.role!='diffuse'
    c.loc[c.entry.isin(p.index[p.resolution=='unresolved']),['dc_major','dc_minor','dc_pa']]=np.nan
    c.loc[c.dc_minor==0,'dc_minor']=np.nan
    c[['flux','flux_err','peak']] *= 1e6
    c = c.drop(columns='Source_index')
    d['entries'] = m.parent.value_counts().reindex(d.index,fill_value=0)
    d = d.drop(columns=['planned_entries','fit_plan'])
    a['RA'],a['DEC'] = d.RA,d.DEC
    a['flags'] = m['flags']
    a['background_sensitive'] = a.index==25
    a['mask_sensitive'] = a.index==171
    r = m[['parent','RA','DEC','method','parent_snr','PB','flux','error','alpha','alpha_err','review','flags']].copy()
    r['Name'] = p.Name.reindex(r.index).fillna(d.Name)
    check(r.Name.is_unique and r.Name.notna().all(), 'Missing or duplicate release names')
    check(r.loc[a.index,'alpha'].isna().all(), 'Unexpected AP spectral index')
    r['stat_error'] = m.g_stat.where(m.method!='AP',m.ap_stat)
    r['aperture_flux'] = m.AP
    r['aperture_stat'] = m.ap_stat
    r['R'] = m.R
    for k in ('D50','D90','mask_sensitive','background_sensitive'):
        r[k] = a['inner_'+k] if k.startswith('D') else a[k].astype('boolean')
    for k in ('resolution','fit_model','mc_resolved_fraction','beam_constrained','E_RA','E_DEC',
              'group_id','group_size','n_components','cluster_id','n_in_cluster','snr_peak',
              'has_diffuse','near_bright_source','fit_size_at_limit','fit_decomposition_flagged',
              'weak_selfcal','peel_zone','s4','adopt_alpha_uncertain','adopt_n_valid_subbands',
              'adopt_E_alpha_stat','alpha_sys','adopt_chi2red_alpha_all_8p5_11p5'):
        r[k] = p[k].astype('boolean') if p[k].dtype==bool else p[k]
    r['low_snr'] = q['flags'].fillna('').str.contains('Weak flux|Low S/N|Faint child').astype('boolean')
    r['in_cluster'] = (p.n_in_cluster>1).astype('boolean')
    for k in ('fit_peak','fit_peak_err_stat','fit_peak_err'):
        r[k] = p[k]*1e6
    for k in ('fwhm_major','fwhm_minor','fwhm_pa','fwhm_major_err','fwhm_minor_err',
              'dc_major','dc_minor','dc_pa','dc_major_err','dc_minor_err'):
        values = p['fit_'+k]
        if k.startswith('dc_'):
            values = values.where(p.resolution=='resolved')
            if k.startswith('dc_minor'):
                values = values.where(p.fit_dc_minor>0)
        r[k] = values
    for band in ('fullband','spw1','spw2','spw3','spw4'):
        r['nu_'+band] = p['nu_'+band]
        r[band+'_disagree'] = p[band+'_disagree'].astype('boolean')
        if band!='fullband':
            for suffix in ('flux','err_stat','err'):
                r[band+'_'+suffix] = p[band+'_adopt_'+suffix]*1e6
    add_ap_spectra(r, files['ap_fit'].parent)
    return {'catalogue':r.reset_index(), 'components':c, 'apertures':a.rename_axis('entry').reset_index(),
            'detections':d.rename_axis('parent').reset_index()}


def unit(key):
    if key in ('RA','DEC','fwhm_pa','dc_pa'):
        return 'deg'
    if key in ('E_RA','E_DEC','R','D50','D90','max_offset_arcsec') or key.startswith(('fwhm_', 'dc_')) or '_D5' in key or '_D9' in key:
        return 'arcsec'
    if key.startswith('nu_'):
        return 'GHz'
    if key.startswith('fit_peak') or key=='peak':
        return 'uJy / beam'
    if (key in ('flux','error','stat_error','flux_err','aperture_flux','aperture_stat',
                'inner_S','outer_S','inner_blank_median','outer_blank_median','inner_sigma',
                'outer_sigma','inner_std','outer_std','calibration_5pct','blank_plus_cal','sky_shift')
            or key.startswith('spw') and key.endswith(('_flux','_err','_err_stat'))):
        return 'uJy'
    return None


NOTES = {
    'entry':'Unique source ID in the main table. Links the supplementary measurements.',
    'parent':'Original PyBDSF detection ID. Selection applies here.',
    'Name':'Retained catalogue identifier. Use RA and DEC for positions.',
    'method':'G1 single Gaussian, GM summed compact components, AP direct aperture.',
    'flux':'Integrated flux density. In the component table this is one Gaussian.',
    'error':'Total uncertainty including calibration.',
    'stat_error':'Statistical uncertainty from refits or blank apertures.',
    'parent_snr':'PB-scaled fitted peak S/N of the original detection.',
    'snr_peak':'Entry peak S/N used for diagnostics. No selection on children.',
    'resolution':'Resolved only for a positive intrinsic major axis in >95% of refits. Blank for AP.',
    'mc_resolved_fraction':'Fraction of 200 refits with positive intrinsic major axis.',
    'beam_constrained':'Compact shape imposed. The resolution fraction is zero by construction.',
    'review':'Absolute difference between fitted and aperture flux exceeds 20% of aperture flux.',
    'included':'Include in the compact flux sum. False for separately fitted diffuse emission.',
    'flags':'Review notes preserved from the approved catalogue.',
    'low_snr':'Weak flux, explicit low S/N review or faint child.',
    'alpha':'Signed sub-band flux fit, S proportional to frequency raised to alpha.',
    'alpha_err':'Total spectral index uncertainty.',
    'alpha_sys':'Relative calibration term in the spectral index uncertainty.',
    'PB':'Normalized primary beam response at detection.',
    'R':'Aperture radius. G1/GM use corrected checks, AP uses signed unmasked pixels.',
    'D50':'Observed diameter enclosing 50 percent of the direct aperture flux.',
    'D90':'Observed diameter enclosing 90 percent of the direct aperture flux.',
    'n':'Number of blank apertures.',
    'sky_shift':'Outer minus inner background choice in integrated flux units.',
    'blank_plus_cal':'Blank scatter and calibration in quadrature.',
    'role':'Gaussian role. Only main and compact contribute to the entry flux.',
    'reason':'Original selection outcome. Extended only denotes direct aperture photometry.',
    'group_id':'Stage 02 joint fit group, shared by neighbours fitted together.',
    'group_size':'Number of entries fitted jointly.',
    'cluster_id':'Stage 02 identifier for entries originating in the same detection.',
    'n_in_cluster':'Number of entries in this detection cluster.',
    'n_components':'Number of compact Gaussians contributing to the adopted flux.',
    'fit_model':'Native F2 Gaussian model chosen during decomposition.',
    'has_diffuse':'A separate diffuse model was excluded from the compact flux.',
    'in_cluster':'Multiple catalogue entries in the detection cluster.',
    'fit_decomposition_flagged':'Stage 02 marked the decomposition for inspection.',
    'fit_size_at_limit':'A fitted compact width reached its allowed upper bound.',
    'near_bright_source':'Proximity to a bright source may affect reliability.',
    'weak_selfcal':'Additional uncertainty for weak self-calibration.',
    'peel_zone':'Within the configured radius of a peeled source.',
    's4':'Additional calibration terms for S4.',
    'adopt_alpha_uncertain':'Spectral index unavailable or total error at least one.',
    'adopt_n_valid_subbands':'Number of valid sub-band measurements.',
    'adopt_E_alpha_stat':'Statistical uncertainty on the spectral index.',
    'adopt_chi2red_alpha_all_8p5_11p5':'Reduced chi-square of the sub-band power law.',
    'mask_sensitive':'Neighbour mask removes part of the aperture. No interpolation.',
    'background_sensitive':'Sensitive to aperture extent and choice of background.',
    'aperture_flux':'Direct sum for AP or corrected aperture check for G1 and GM.',
    'aperture_stat':'Statistical uncertainty of aperture_flux.',
    'fit_peak':'Maximum fitted compact peak in F2.',
    'fit_peak_err':'Peak uncertainty including calibration.',
    'fit_peak_err_stat':'Statistical peak uncertainty.',
    'flux_err':'Statistical component uncertainty. Component errors are correlated.',
    'peak':'Component peak in F2.',
    'selected':'Parent passed both the PB and the strict peak S/N cut.',
    'pb_response':'Primary beam response at the detection.',
    'snr_scaled':'Fitted F2 peak divided by PB-scaled local rms.',
    'n_gaussians':'Original PyBDSF count before review.',
    'E_RA':'Monte Carlo uncertainty in eastward offset.',
    'E_DEC':'Monte Carlo uncertainty in northward offset.',
    'max_offset_arcsec':'Search radius for blank apertures.',
    'calibration_5pct':'Five percent absolute calibration contribution.',
    'group':'Stage 02 joint fit group.', 'component':'Zero-based component within the fit group.',
    'entries':'Number of released entries for this detection.',
    'RA':'J2000 right ascension. AP uses the aperture centre.',
    'DEC':'J2000 declination. AP uses the aperture centre.',
}


def describe(key):
    if key in NOTES:
        return NOTES[key]
    if key.startswith('nu_'):
        return 'Frequency of ' + key[3:] + '.'
    if key.endswith('_disagree'):
        return 'Statistical method disagreement in ' + key.split('_')[0] + '.'
    if key.startswith('spw'):
        band, kind = key.split('_', 1)
        what = {'flux':'Signed template or aperture flux', 'err_stat':'Statistical error', 'err':'Total error'}
        return what[kind] + ' in ' + band + '.'
    if key.startswith(('dc_', 'fwhm_')):
        prefix, axis = key.split('_', 1)
        what = 'Deconvolved' if prefix=='dc' else 'Observed'
        if axis=='pa':
            return what + ' position angle east of north.'
        return what + ' ' + axis.split('_')[0] + ' FWHM' + (' uncertainty.' if axis.endswith('_err') else '.')
    if key.startswith(('inner_', 'outer_')):
        sky, field = key.split('_', 1)
        labels = {'S':'Signed aperture sum', 'sigma':'Half the 84th minus 16th percentile range of blank sums',
                  'blank_median':'Median blank sum', 'std':'Standard deviation among blank sums',
                  'positive':'Number of positive flux realisations'}
        if field.startswith('D'):
            labels[field] = field.replace('_p16',' 16th percentile').replace('_p84',' 84th percentile')
        return labels[field] + ' using the ' + sky + ' background annulus.'
    raise ValueError('Undocumented release field: ' + key)


def export(tables, folder):
    folder.mkdir(parents=True,exist_ok=True)
    lines = ['# M31 X-band v3 release', '',
             'Fluxes are in µJy, peaks in µJy/beam, coordinates and angles in degrees, sizes in arcsec.',
             'Blank values are unavailable. Flags use 1 for true and 0 for false. No flag rejects a source.',
             'The Gaussian fit gives observed FWHM. GM uses second moments. Deconvolved fit axes (dc) '
             'are omitted for unresolved entries and nonpositive minor axes are blank. PA is east of north.',
             'SPW1–4 follow increasing frequency. Signed template or aperture fluxes are retained. Errors include '
             'calibration unless labelled statistical. The disagree flags mark a difference exceeding '
             'three combined statistical errors between photometry methods.',
             'AP spectra use signed sums at 3.4 arcsec and the covariance of paired blank apertures. '
             'Band errors include 5% calibration. Slope errors include 0.03 for relative calibration. '
             'Uncertain slope marks an error of at least one. Background and filtering effects are separate. '
             'AP rows use the inner sky annulus (1.25–1.65 R). Outer (1.65–2.05 R) tests background sensitivity. '
             'D50 and D90 are observed diameters enclosing 50% and 90% of the aperture flux. '
             'p16 and p84 are percentile endpoints at fixed radius.']
    for name,frame in tables.items():
        stem = folder/(STEM + ('' if name=='catalogue' else '_'+name))
        lines += ['',f'## {name} ({len(frame)} rows)', '', '| Column | Unit | Meaning |','|---|---|---|']
        frame=frame.copy()
        for k in frame:
            if pd.api.types.is_bool_dtype(frame[k]):
                frame[k]=frame[k].astype('Int16')
            elif k in ('group_id','group_size','n_components','cluster_id','n_in_cluster','adopt_n_valid_subbands'):
                frame[k]=frame[k].astype('Int32')
        t=Table.from_pandas(frame)
        for k in frame:
            if unit(k):
                t[k].unit=unit(k)
            desc=describe(k)
            t[k].description=desc
            lines.append(f"| `{k}` | {unit(k) or '—'} | {desc} |")
        t.write(stem.with_suffix('.fits'))
        frame.to_csv(stem.with_suffix('.csv'),index=False)
        for copy in (read_fits(stem.with_suffix('.fits')), pd.read_csv(stem.with_suffix('.csv'),float_precision='round_trip')):
            check(list(copy)==list(frame) and len(copy)==len(frame), 'Table shape mismatch')
            for k in frame:
                if pd.api.types.is_numeric_dtype(frame[k]):
                    np.testing.assert_equal(copy[k].to_numpy(float,na_value=np.nan),
                                            frame[k].to_numpy(float,na_value=np.nan),err_msg=k)
                else:
                    check(frame[k].fillna('').equals(copy[k].fillna('')),f'{name}.{k} failed round trip')
    (folder/f'{STEM}_columns.md').write_text('\n'.join(lines)+'\n')


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def stage_payload(cfg):
    root=cfg.root
    paths=list(inputs(cfg).values()) + [root/'scripts'/k for k in (
        'build_catalogue_site.py','catalogue_panels.py','catalogue_plotting.py','catalogue_cutouts.py',
        'catalogue_site.html','m31_pipeline/stage_04_catalogue.py','m31_pipeline/stage_04_diagnostics.py')]
    paths.extend(root/'results'/k for k in (
        'stage_01_detection/catalogs/pybdsf_fullband_srl.csv','stage_02_photometry/metadata/group_fits.json',
        'stage_02_photometry/metadata/provenance.json','stage_02_photometry/figures/qa_groups_cb3p4as.pdf',
        'stage_03_completeness/metadata/completeness_signature.json','extended_uncertainty/profiles.csv',
        'extended_uncertainty/growth_1p5R.pdf'))
    paths.extend(sorted((root/'results/methods').glob('*.png')))
    paths.append(cfg.photometry.base.data_dir/cfg.photometry.base.full_measurement_filename)
    return dict(settings=cfg.settings,inputs={(str(p.relative_to(root)) if p.is_relative_to(root) else p.name):digest(p) for p in paths})


def stage_status(config):
    d=config.results_dir
    prov=d/'metadata/provenance.json'
    if not prov.exists():
        return 'not run'
    try:
        if phot.stage_status(config.photometry)!='current' or comp.stage_status(config.completeness)!='current':
            return 'stale (upstream)'
        record=json.loads(prov.read_text())
        if record['signature']==signature_of(stage_payload(config)) and all(
                digest(d/k)==v for k,v in record['checksums'].items()):
            return 'current'
    except (OSError, ValueError, KeyError):
        pass
    return 'stale (inputs or outputs changed)'


def run_catalogue(config, *, project_root, force=False):
    start=datetime.now(timezone.utc).isoformat()
    d=config.results_dir
    d.mkdir(parents=True, exist_ok=True)
    with (d/'run.log').open('a') as log:
        fcntl.flock(log,fcntl.LOCK_EX|fcntl.LOCK_NB)
        def report(msg):
            line=f'{datetime.now(timezone.utc).isoformat()} {msg}'
            print(line,flush=True)
            print(line,file=log,flush=True)
        try:
            check(phot.stage_status(config.photometry)=='current','Stage 02 stale')
            check(comp.stage_status(config.completeness)=='current','Stage 03 stale')
            if not force and stage_status(config)=='current':
                report('Verified current release')
                return 0
            payload=stage_payload(config)
            report('Inputs fingerprinted. Validating reviewed measurements')
            tables=assemble(config)
            counts={k:len(v) for k,v in tables.items()}
            counts.update(tables['catalogue'].resolution.value_counts().to_dict())
            counts.update(tables['catalogue'].method.value_counts().to_dict())
            counts['selected']=int(tables['detections'].selected.sum())
            counts['major_only']=int(((tables['catalogue'].resolution=='resolved') & tables['catalogue'].dc_minor.isna()).sum())
            counts['beam_constrained']=int(tables['catalogue'].beam_constrained.sum())
            with tempfile.TemporaryDirectory(prefix='m31-stage04-') as work:
                release=Path(work)/'release'
                export(tables,release/'catalogs')
                report('Passed all FITS and CSV round trips. Building offline diagnostic site')
                diagnostics.package(config.root,release,tables,report)
                check(payload==stage_payload(config),'Inputs changed during release')
                write_json(release/'summary.json',counts)
                summary=['# M31 X-band v3 release','']+[f'- {k}: {v}' for k,v in counts.items()]
                summary+=['','Selection and completeness refer to detections before decomposition.',
                          'See Stage 03 isolated_statistics.md for the survey completeness analysis.',
                          'Extract website.zip and open index.html to browse the validated release offline.']
                (release/'summary.md').write_text('\n'.join(summary)+'\n')
                write_json(release/'metadata/effective_config.json',config.settings)
                files=[p for p in release.rglob('*') if p.is_file()]
                checksums={str(p.relative_to(release)):digest(p) for p in files}
                prov=release/'metadata/provenance.json'
                write_provenance(prov,stage=STAGE,payload=payload,signature=signature_of(payload),
                                 outputs=[d/k for k in checksums],relative_to=project_root,started_utc=start)
                record=json.loads(prov.read_text())
                write_json(prov,dict(record,checksums=checksums))
                report('Validation passed. Installing release, provenance last')
                for p in files+[prov]:
                    dest=d/p.relative_to(release)
                    dest.parent.mkdir(exist_ok=True,parents=True)
                    shutil.copyfile(p,dest)
            check(stage_status(config)=='current','Installed checksums failed')
            report(f'Complete {counts}')
            return 0
        except Exception as exc:
            report(f'STOP {type(exc).__name__}: {exc}')
            raise
