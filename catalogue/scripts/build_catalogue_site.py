"""Build the public snapshot from saved results into a dedicated output directory."""
from pathlib import Path
import sys, json, shutil
import pandas as pd
import numpy as np
from astropy.table import Table

out=Path(sys.argv[1]).resolve()
(out/'groups').mkdir(exist_ok=True, parents=True)
results=Path(__file__).resolve().parents[1]/'results'
stage=results/'stage_02_photometry'
fig=stage/'figures'
c=stage/'catalogs'
p=pd.read_csv(c/'m31_xband_photometry_snr4p75_cb3p4as.csv')
q=pd.read_csv(fig/'photometry_review.csv')
d=pd.read_csv(results/'stage_01_detection/catalogs/selection_review.csv')
d=d['Source_id Name RA DEC pb_response snr_scaled reason n_gaussians'.split()].copy()
d['entries']=d.Source_id.map(p.parent_id.value_counts()).fillna(0).astype(int)
assert len(d)==285 and d.Source_id.is_unique and d.entries.sum()==199 and (d.entries>0).equals(d.reason=='compact')
assert len(p)==199 and p.Name.is_unique and p.parent_id.nunique()==177
q=q.set_index('name').loc[p.Name]
assert np.array_equal(q.parent,p.parent_id) and np.array_equal(q.group,p.group_id) and np.array_equal(q.page,p.group_id+1)
assert np.allclose(q.F2_uJy,p.fullband_adopt_flux*1e6,atol=1e-4)
parts=Table.read(c/'m31_xband_components_snr4p75_cb3p4as.fits').to_pandas()
for col in ['Name','role']:
    parts[col]=parts[col].apply(lambda v:v.decode() if isinstance(v,bytes) else v)
assert set(parts.Name)==set(p.Name)
sums=parts[parts.role!='diffuse'].groupby('Name').flux.sum()
assert np.allclose(sums.loc[p.Name],p.fullband_adopt_flux,rtol=1e-5,atol=1e-10)
bands=['fullband','spw1','spw2','spw3','spw4']
cols='Name Source_id parent_id group_id RA DEC fit_model fit_peak fit_fwhm_major fit_fwhm_minor fit_fwhm_pa near_bright_source weak_selfcal fit_size_at_limit fit_decomposition_flagged'.split()
cols += [b+'_adopt_'+k for b in bands for k in ['flux','err_stat','err']]
cols += ['adopt_alpha_all_8p5_11p5','adopt_E_alpha_all_8p5_11p5','adopt_alpha_uncertain']
checks=p[['Source_id','apn_flux','apn_flux_err','apn_radius','apn_correction']].copy()
checks.to_csv(out/'apertures.csv',index=False)
from catalogue_panels import compact_checks, group_views
compact_checks(p,fig/'qa_groups_cb3p4as.pdf',out)
group_views(stage,p,parts,out)
p=p[cols].copy()
p['flags']=q['flags'].fillna('').values
methods=pd.read_csv(results/'methods/catalogue.csv')
from m31_pipeline.stage_04_catalogue import add_ap_spectra
import base64, re
methods=methods.set_index('entry')
apdir=results/'extended_spectra'
add_ap_spectra(methods,apdir)
methods=methods.reset_index()
images=re.findall(r'<section id="id(\d+)">.*?base64,([^"]+)',(apdir/'index.html').read_text())
assert sorted(int(k) for k,_ in images)==sorted(methods.loc[methods.method=='AP','entry'])
(out/'spectra').mkdir(exist_ok=True)
for k,image in images:
    (out/'spectra'/f'{k}.png').write_bytes(base64.b64decode(image,validate=True))
# A major-axis resolution does not imply a measured minor axis.
methods.loc[methods.dc_minor==0,'dc_minor']=np.nan
parts.loc[parts.dc_minor==0,'dc_minor']=np.nan
by_entry=methods.set_index('entry')
for col in ['shape','beam_constrained','mc_resolved_fraction','dc_major','dc_minor','dc_pa']:
    p['resolution' if col=='shape' else col]=p.Source_id.map(by_entry[col])
assert p.resolution.isin(['resolved','unresolved']).all()
parts.loc[parts.Name.isin(p.loc[p.resolution=='unresolved','Name']),['dc_major','dc_minor','dc_pa']]=np.nan
assert len(methods)==206 and set(methods.parent)==set(d.loc[d.entries.gt(0)|(d.reason=='extended only'),'Source_id'])
shutil.copytree(results/'methods',out/'methods',dirs_exist_ok=True)
methods.to_csv(out/'methods/catalogue.csv',index=False)
extended_input=d.copy()
d['entries']=d.Source_id.map(methods.parent.value_counts()).fillna(0).astype(int)
for name,t in [('detections',d),('photometry',p),('components',parts.drop(columns='Source_index'))]:
    t.to_csv(out/(name+'.csv'),index=False)
def rows(t):
    return json.loads(t.to_json(orient='records',double_precision=15))
from catalogue_cutouts import cutouts
extended=cutouts(results,extended_input,out)
from catalogue_panels import growth_views
est=growth_views(results,out)
data=json.dumps([rows(d),rows(p),rows(parts),rows(extended),rows(est),rows(checks),rows(methods)],allow_nan=False).replace('<','\\u003c')
for word in ['file://','/Users/','/private/','/tmp/','@','https://','../']:
    assert word not in data
from catalogue_panels import render
render(stage,parts,out,set(p.loc[p.parent_id.isin([42,177,96]),'group_id']))
assert len(list((out/'groups').glob('*.jpg')))==168
(out/'.nojekyll').touch()
html=Path(__file__).with_name('catalogue_site.html').read_text()
(out/'index.html').write_text(html.replace('/*CATALOGUE*/',data))
