"""Compare native photometry without altering any stage products."""
from pathlib import Path
import numpy as np
import pandas as pd
from astropy.io import fits
from astropy.wcs import WCS
from astropy.stats import sigma_clipped_stats
import matplotlib
from catalogue_plotting import F2,BLUE,ACCENT,image_cmap
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
root=Path(__file__).resolve().parents[1]
cat=pd.read_csv(root/'results/stage_01_detection/catalogs/selection_review.csv').set_index('Source_id')
im,h=fits.getdata(F2,header=True)
w=WCS(h).celestial
assert np.allclose(w.pixel_scale_matrix*3600,np.diag([-.5,.5]))
beam=np.pi/(4*np.log(2))*h['BMAJ']*h['BMIN']*3600**2
cat['x'],cat['y']=w.world_to_pixel_values(cat.RA,cat.DEC)
from scipy.optimize import least_squares
from matplotlib import patches,colors
from m31_pipeline import crowded as cr
est=pd.read_csv(root/'results/extended_growth_review/measurements.csv').set_index('ID')
src=pd.read_csv(root/'results/stage_01_detection/catalogs/pybdsf_fullband_srl.csv').set_index('Source_id')
p=pd.read_csv(root/'results/stage_02_photometry/catalogs/m31_xband_photometry_snr4p75_cb3p4as.csv')
radii=est.loc[cat.index[cat.reason=='extended only'],'R_arcsec'].to_dict()
B=cr.covariance(h['BMAJ']*3600,h['BMIN']*3600,h['BPA'])
out=root/"results/methods"
out.mkdir(exist_ok=True)
rows=[]
for k,R in radii.items():
    r=cat.loc[k]
    half=int(5*R+12)
    x,y=round(r.x),round(r.y)
    z=im.squeeze()[y-half:y+half+1,x-half:x+half+1].astype(float)*1e6
    if not np.isfinite(z).all():
        print('exclude incomplete field',k);continue
    yy,xx=np.indices(z.shape)
    X=(xx-half+x-r.x)*.5; Y=(yy-half+y-r.y)*.5
    dist=np.hypot(X,Y)
    neighbours=[]
    for q,t in cat.iterrows():
        dx,dy=(t.x-r.x)*.5,(t.y-r.y)*.5
        rad={172:4,20:9,171:9,167:19,34:10}.get(q,6)
        if q!=k and np.hypot(dx,dy)<2.3*R+rad: neighbours.append((dx,dy,rad,q))
    keep=np.ones(z.shape,bool)
    for dx,dy,rad,q in neighbours: keep &= np.hypot(X-dx,Y-dy)>rad
    # Fractional pixel areas from an 8 by 8 subgrid. Keep signed surface brightness.
    dr=.125
    edges=np.arange(0,1.25*R+dr/2,dr)
    use=dist<edges[-1]+.5
    area=np.zeros(len(edges)); counts=area.copy()
    for u in (np.arange(8)+.5)/16-.25:
        for v in (np.arange(8)+.5)/16-.25:
            ix=np.ceil(np.hypot(X[use]+u,Y[use]+v)/dr).astype(int)
            for a,values in [(area,keep),(counts,z*keep)]:
                a+=np.bincount(ix,weights=values[use],minlength=len(edges))[:len(edges)]
    area,counts=[np.cumsum(a)*.25/64 for a in (area,counts)]
    j=np.searchsorted(edges,R)
    assert area[j]<=np.pi*R**2*1.003
    def measure(F,radius):
        total=np.interp(radius,edges,F)
        assert total>0
        def diameter(frac):
            n=np.flatnonzero(F>=frac*total)[0]
            return 2*np.interp(frac*total,F[n-1:n+1],edges[n-1:n+1])
        return total,diameter(.5),diameter(.9)
    fitsky=[sigma_clipped_stats(z[keep&(dist>=lo*R)&(dist<hi*R)],sigma=3)[1] for lo,hi in [(1.25,1.65),(1.65,2.05)]]
    F,G=[(counts-s*area)/beam for s in fitsky]
    S,d50,d90=measure(F,R)
    if k in est.index:
        assert np.allclose([S,d50,d90],est.loc[k,['S_uJy','D50_arcsec','D90_arcsec']],atol=1e-4)
    noise=src.loc[k,'Peak_flux']*1e6/r.snr_scaled
    data=z-fitsky[0]
    inside=keep&(dist<=R)
    def gauss(v,sel):
        amp,x0,y0,a,b,pa=v
        return cr.gaussian(-X[sel],Y[sel],amp,x0,y0,B+cr.covariance(a,b,pa))
    s=src.loc[k]
    init=[data[inside].max(),0,0,*np.clip([s.DC_Maj*3600,s.DC_Min*3600],.6,R),s.PA]
    lim=R/3
    fit=least_squares(lambda v:(gauss(v,inside)-data[inside])/noise,init,bounds=([0,-lim,-lim,0,0,-np.inf],[np.inf,lim,lim,2*R,2*R,np.inf]))
    assert fit.success
    model=gauss(fit.x,slice(None))
    res=(data-model)/noise
    amp,_,_,a,b,pa=fit.x
    total=amp*np.sqrt(np.linalg.det(B+cr.covariance(a,b,pa))/np.linalg.det(B))
    mf=sum(np.sum(model*keep*(np.hypot(X+u,Y+v)<=R)) for u in (np.arange(8)+.5)/16-.25 for v in (np.arange(8)+.5)/16-.25)*.25/64/beam
    print(k,round(S),round(total),round(mf),np.std(res[inside]),abs(res[inside]).max(),fit.active_mask)
    rows.append(dict(entry=k,parent=k,RA=r.RA,DEC=r.DEC,R=R,G=total,AP=S,G_inside=mf,peak_resid=abs(res[inside]).max()))
    fig,axes=plt.subplots(1,3,figsize=(10,3.55),layout='constrained')
    extent=[X.min()-.25,X.max()+.25,Y.min()-.25,Y.max()+.25]
    for l,(ax,z0,title) in enumerate(zip(axes,[data/noise,model/noise,res],['F2 minus background','Trial Gaussian','Residual'])):
        diff=colors.LinearSegmentedColormap.from_list('diff',[ACCENT,'white',BLUE])
        artist=ax.imshow(np.where(keep,z0,np.nan),origin='lower',extent=extent,interpolation='nearest',
            norm=colors.Normalize(-5,5) if l==2 else colors.AsinhNorm(linear_width=2,vmin=-3,vmax=26),
            cmap=diff if l==2 else image_cmap())
        ax.add_patch(Circle((0,0),R,fill=False,ls='--',lw=.9,ec='black'))
        for dx,dy,rad,_ in neighbours:
            ax.add_patch(Circle((dx,dy),rad,hatch='///',fc='white',ec='grey'))
        ax.set(title=title,xlim=(-1.25*R,1.25*R),ylim=(-1.25*R,1.25*R),xticks=[],yticks=[])
        if l==0:ax.add_patch(patches.Ellipse((-R,-R),h['BMAJ']*3600,h['BMIN']*3600,angle=h['BPA']+90,fc='white',ec='black'))
        if l:
            cb=fig.colorbar(artist,ax=list(axes[:2]) if l==1 else ax,orientation='horizontal',fraction=.05,pad=.04,format='%g',extend='both',ticks=[-3,0,3,6,12,26] if l==1 else [-5,0,5])
            cb.ax.minorticks_off()
            cb.set_label('Brightness (σ)' if l==1 else 'Residual (σ)')
    fig.savefig(out/f'{k}.png',dpi=145)
    plt.close(fig)
e=pd.DataFrame(rows).set_index('entry')
unc=pd.read_csv(root/'results/extended_uncertainty/estimates.csv').set_index('ID')
assert np.allclose(e.AP,unc.loc[e.index,'inner_S'])
e['ap_stat']=unc.inner_sigma
e['ap_total']=unc.blank_plus_cal
e['D50']=unc.inner_D50
e['D90']=unc.inner_D90
e['n_gauss']=0
e['shape']='unclassified'
g=p.set_index('Source_id')
c=pd.DataFrame(dict(parent=g.parent_id,RA=g.RA,DEC=g.DEC,R=g.apn_radius,G=g.fit_flux*1e6,AP=g.apn_flux*1e6,
    ap_stat=g.apn_flux_err*1e6,g_stat=g.fullband_adopt_err_stat*1e6,g_total=g.fullband_adopt_err*1e6,
    n_gauss=g.n_components,shape=np.where(g.fit_frac_unresolved<.05,'resolved major axis','resolution uncertain'),
    group_size=g.group_size,blend=g.apn_blend_fraction,limit=g.fit_size_at_limit,fit_ok=g.fit_success,
    correction=g.apn_correction,alpha=g.adopt_alpha_all_8p5_11p5,alpha_err=g.adopt_E_alpha_all_8p5_11p5))
import json
reviewed=json.loads((root/'results/stage_02_photometry/metadata/effective_config.json').read_text())['reviewed_v3']
constrained=g.fit_model.isin(['beam','fixed beam']) | g.parent_id.isin(reviewed['beam_core'])
assert (g.loc[constrained,'fit_frac_unresolved']==1).all()
c.loc[constrained,'shape']='unresolved (beam constrained)'
assert np.allclose(c.G,g.fullband_adopt_flux*1e6)
d=pd.concat([c,e]).sort_index()
d.index.name='entry'
assert d.index.is_unique and len(d)==206 and d.parent.nunique()==184
d['parent_snr']=d.parent.map(cat.snr_scaled)
d['PB']=d.parent.map(cat.pb_response)
usable=d.fit_ok.eq(True)&(d.g_total>0)&(d.G>0)&(d.n_gauss>0)
d['method']=np.where(usable,np.where(d.n_gauss>1,'GM','G1'),'AP')
d['flux']=np.where(usable,d.G,d.AP)
d['error']=np.where(usable,d.g_total,d.ap_total)
d['ratio']=d.G/d.AP
d['review']=(d.ratio-1).abs()>.20
assert np.isfinite(d[['flux','error','ratio']]).all().all() and (d.error>0).all()
print(d.groupby('method').ratio.describe())
for name,part in [('all G',d[usable]),('AP',d[~usable]),('joint',d[d.group_size>1]),('alone',d[d.group_size==1]),('low',d[usable&(d.parent_snr<7)]),('high',d[usable&(d.parent_snr>=7)])]:
    print(name,len(part),np.percentile(part.ratio,[16,50,84]),[sum(abs(part.ratio-1)>v) for v in (.1,.2,.3)])
print('Review entries',d[d.review].index.tolist())
assert set(d.index[~usable])==set(e.index) and usable.sum()==199
review=pd.read_csv(root/'results/stage_02_photometry/figures/photometry_review.csv').set_index('name')
d['flags']=g.Name.map(review['flags'])
d.loc[25,'flags']='background and aperture sensitive'
d.loc[171,'flags']='neighbour mask'
d.to_csv(out/'catalogue.csv')
fig,(ax,bx)=plt.subplots(1,2,figsize=(10,3.8),layout='constrained',gridspec_kw={'width_ratios':[2,1]})
for a in (ax,bx):
    a.axhspan(.8,1.2,color=BLUE,alpha=.07)
    a.axhline(1,color='.35',lw=1,ls='--')
    a.set_xscale('log')
    a.set_xlabel('Parent peak S/N')
    a.set_ylabel('Gaussian / aperture flux density')
for code,color,mark in [('G1',BLUE,'o'),('GM',ACCENT,'D')]:
    t=d[d.method==code]
    ax.scatter(t.parent_snr,t.ratio,s=21,c=color,marker=mark,label=code,alpha=.75)
ax.legend(frameon=False)
ax.set_title('199 entries with reviewed fits')
t=d.loc[e.index]
bx.scatter(t.parent_snr,t.ratio,c=BLUE,s=24,label='Total model')
bx.scatter(t.parent_snr,t.G_inside/t.AP,c=ACCENT,s=23,marker='s',label='Unmasked aperture')
bx.set_ylim(.75,1.28)
bx.legend(frameon=False,fontsize=9,loc='lower right')
bx.set_title('7 direct apertures · trial fits')
fig.savefig(out/'comparison.png',dpi=160)
