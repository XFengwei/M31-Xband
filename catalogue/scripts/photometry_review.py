"""Read saved Stage 02 products only. Embed group QA pages once and entry-centred stamps."""
from pathlib import Path
import base64, csv, json, re, subprocess
from io import BytesIO
import numpy as np
from astropy.io import fits
from astropy.table import Table
from astropy.wcs import WCS
from PIL import Image, ImageDraw
from matplotlib import colormaps

root=Path(__file__).resolve().parents[1]/'results/stage_02_photometry'
fig=root/'figures'
table=Table.read(root/'catalogs/m31_xband_photometry_snr4p75_cb3p4as.fits')
for col in table.itercols():
    if col.dtype.kind=="f" and hasattr(col,"mask"): table[col.name]=col.filled(np.nan)
assert len(table)==len(set(table['Name']))==199 and len(set(table['parent_id']))==177
labels=['fullband','spw1','spw2','spw3','spw4']
def read(path):
    return fits.getdata(path).squeeze()
maps=[(read(root/f'maps/{b}_pbcor_cb3p4as.fits'),read(root/f'maps/pybdsf_{b}_rms_cb.fits')) for b in labels]
w=WCS(fits.getheader(root/'maps/fullband_pbcor_cb3p4as.fits')).celestial
pdf=fig/'qa_groups_cb3p4as.pdf'
pages={}
def encode(data):
    return base64.b64encode(data).decode()
def stamp(r):
    x,y=w.world_to_pixel_values(r['RA'],r['DEC'])
    j,k=np.rint([x,y]).astype(int)
    panels=[]
    for a,b in maps:
        cut=np.s_[k-24:k+25,j-24:j+25]
        scale=np.nanmedian(b[cut])
        panels.append(a[cut]/scale if scale>0 else np.full((49,49),np.nan))
    limit=max(8,np.nanmax(np.array(panels)[:,19:30,19:30]))
    strip=Image.new('RGB',(1000,196),'white')
    for n,z in enumerate(panels):
        rgba=colormaps['magma']((np.arcsinh(z/3)+1)/(np.arcsinh(limit/3)+1),bytes=True)
        rgba[~np.isfinite(z),:3]=175
        panel=Image.fromarray(rgba[::-1,:,:3]).resize((196,196))
        draw=ImageDraw.Draw(panel)
        cx,cy=98+4*(x-j),98-4*(y-k)
        for sign in (-1,1):
            draw.line((cx+sign*18,cy,cx+sign*30,cy),fill='#47ffef',width=2)
            draw.line((cx,cy+sign*18,cx,cy+sign*30),fill='#47ffef',width=2)
        strip.paste(panel,(201*n,0))
    buf=BytesIO()
    strip.save(buf,'JPEG',quality=92)
    return encode(buf.getvalue())

def num(x):
    return float(x) if np.isfinite(x) else None

rounds = {parent: i for i, parents in enumerate(((14,208,110,133), (5,47,57,58,66,124,134), (54,141,181)),1) for parent in parents}
rows=[]
for r in table:
    flags=[]
    if not r['fit_success'] or not r['fullband_adopt_ok']: flags.append('Invalid fit')
    if r['fit_size_at_limit']: flags.append('Size bound')
    if r['fit_decomposition_flagged']: flags.append('Decomposition')
    if r['fit_peak_residual_sigma']>3: flags.append('Peak residual')
    if r['fit_chi2_red']>2: flags.append('Group residual')
    if r['fullband_adopt_flux']<=3*r['fullband_adopt_err_stat']: flags.append('Weak flux')
    if r['fullband_disagree']: flags.append('F2 disagreement')
    if r['Source_id']==138 and r['fit_model']=='beam':
        flags.append('Low S/N (review)')
    priority=bool(flags)
    if any(r[b+'_disagree'] for b in labels[1:]): flags.append('Band disagreement')
    if r['adopt_n_valid_subbands']<4: flags.append('Incomplete')
    if not np.isfinite(r['adopt_alpha_all_8p5_11p5']): flags.append('No slope')
    elif r['adopt_alpha_uncertain']: flags.append('Uncertain slope')
    if r['adopt_chi2red_alpha_all_8p5_11p5']>3: flags.append('Spectral scatter')
    if r['n_in_cluster']>1 and r['snr_peak']<=4.75: flags.append('Faint child')
    context=[name for key,name in [('peel_zone','Peel zone'),('weak_selfcal','Weak self-cal'),('s4','S4'),('has_diffuse','Diffuse model')] if r[key]]
    if r['parent_id'] in rounds: context.append(f"Round {rounds[r['parent_id']]}")
    if r['fit_model']=='fixed beam': context.append('Fixed position and beam')
    if r['n_components']>1: context.append('Combined flux')
    if r['Source_id']==323: context.append('Includes former 324')
    if r['Source_id']==291: context.append('Includes former 292')
    if r['n_in_cluster']>1: context.append('Split')
    row=dict(parent=int(r['parent_id']),id=int(r['Source_id']),name=str(r['Name']),group=int(r['group_id']),
             fit=str(r['fit_model']),chi=num(r['fit_chi2_red']),alpha=num(r['adopt_alpha_all_8p5_11p5']),
             error=num(r['adopt_E_alpha_all_8p5_11p5']),priority=priority,flags=flags,context=context,
             flux=[[num(1e6*r[b+'_'+key]) for key in ('adopt_flux','adopt_err','ap_flux','bdsf_flux')] for b in labels],
             disagree=[bool(r[b+'_disagree']) for b in labels],stamp=stamp(r))
    rows.append(row)
rows.sort(key=lambda r:(not r['priority'],-len(r['flags']),r['parent'],r['id']))
groups=sorted(set(r['group'] for r in rows))
print(len(groups),'groups',flush=True)
for page,g in enumerate(groups,1):
    title=subprocess.check_output(['pdftotext','-f',str(page),'-l',str(page),str(pdf),'-']).decode()
    assert re.search(r'group\s+'+str(g)+r'\b',title),title[:100]
    data=subprocess.check_output(['pdftoppm','-f',str(page),'-l',str(page),'-singlefile','-scale-to','1300','-jpeg',str(pdf)])
    Image.open(BytesIO(data)).verify()
    pages[g]=encode(data)
    for r in rows:
        if r['group']==g:r['page']=page
with (fig/'photometry_review.csv').open('w',newline='') as out:
    writer=csv.writer(out)
    keys=['parent','id','name','page','group','fit','chi','alpha','error','priority','flags','context']
    writer.writerow(keys+['F2_uJy','err_uJy','disagreement_bands'])
    for r in rows:
        writer.writerow([' | '.join(r[k]) if isinstance(r[k],list) else r[k] for k in keys]+r['flux'][0][:2]+[' '.join(b for b,v in zip(labels,r['disagree']) if v)])
template=Path(__file__).with_suffix('.html').read_text()
(fig/'photometry_review.html').write_text(template.replace('ROWS_JSON',json.dumps(rows,allow_nan=False)).replace('PAGES_JSON',json.dumps(pages)))
