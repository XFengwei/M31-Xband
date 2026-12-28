"""Blank growth curves at fixed apertures. Read-only inputs; separate review tables."""
from pathlib import Path
import numpy as np
import pandas as pd
from astropy.io import fits
from astropy.wcs import WCS
from astropy.stats import sigma_clipped_stats
from scipy.sparse import csr_matrix
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

root=Path(__file__).resolve().parents[1]
review=root/'results/extended_growth_review'
out=root/'results/extended_uncertainty'
out.mkdir(exist_ok=True)
from catalogue_plotting import F2, PB
f,h=fits.getdata(F2,header=True)
f=f.squeeze()
pb=fits.getdata(PB).squeeze()
w=WCS(h).celestial
assert pb.shape==f.shape and np.allclose(w.pixel_scale_matrix*3600,np.diag([-.5,.5]))
beam=np.pi*h['BMAJ']*h['BMIN']*3600**2/(4*np.log(2))
cat=pd.read_csv(root/'results/stage_01_detection/catalogs/selection_review.csv').set_index('Source_id')
cat['x'],cat['y']=w.world_to_pixel_values(cat.RA,cat.DEC)
m=pd.read_csv(review/'measurements.csv').set_index('ID')
curves=pd.read_csv(review/'curves.csv')
bad=np.zeros(f.shape,bool)
for q,c in cat.iterrows():
    radius=max(8,m.loc[q,'R_arcsec']*1.25 if q in m.index else 8)
    a,b=round(c.x),round(c.y)
    n=int(2*radius)+2
    ys,xs=slice(max(0,b-n),b+n+1),slice(max(0,a-n),a+n+1)
    Y,X=np.ogrid[ys,xs]
    bad[ys,xs]|=np.hypot(X-c.x,Y-c.y)<=2*radius
records=[]; summary=[]; plotted=[]
fig,axs=plt.subplots(4,2,figsize=(10,12),layout='constrained')
for ax,(k,r) in zip(axs.flat,m.iterrows()):
    rng=np.random.default_rng(20261228+k)
    R=r.R_arcsec
    c=cat.loc[k]
    x,y=round(c.x),round(c.y)
    n=int(np.ceil(4.1*R))+3
    Y,X=np.mgrid[-n:n+1,-n:n+1]
    X=(X+x-c.x)*.5; Y=(Y+y-c.y)*.5
    d=np.hypot(X,Y)
    keep=np.ones(d.shape,bool)
    for q,t in cat.iterrows():
        dx,dy=(t.x-c.x)*.5,(t.y-c.y)*.5
        rad={172:4,20:9,171:9,167:19,34:10}.get(q,6)
        if q!=k and np.hypot(dx,dy)<2.3*R+rad: keep &= np.hypot(X-dx,Y-dy)>rad
    use=keep&(d<R+.5)
    bins=np.arange(0,R+.0625,.125)
    sub=(np.arange(8)+.5)/16-.25
    idx=np.array([np.ceil(np.hypot(X[use]+u,Y[use]+v)*8).astype(int) for u in sub for v in sub])
    mat=csr_matrix((np.full(idx.size,.25/64/beam),(idx.ravel(),np.tile(np.arange(use.sum()),64))),shape=(idx.max()+1,use.sum()))[:len(bins)]
    ann=[keep&(d>=lo*R)&(d<hi*R) for lo,hi in [(1.25,1.65),(1.65,2.05)]]
    def cut(a,b):return np.s_[b-n:b+n+1,a-n:a+n+1]
    def measure(a,b,blank):
        sl=cut(a,b)
        z=f[sl].astype(float)*1e6
        avail=~bad[sl] if blank else np.ones_like(keep)
        if not np.isfinite(z).all() or not avail[use].all():return
        if any((u&avail).sum()<.8*u.sum() for u in ann):return
        bg=[sigma_clipped_stats(z[u&avail],sigma=3)[1] for u in ann]
        return np.array([np.cumsum(mat@(z[use]-v)) for v in bg])
    target=measure(x,y,False)
    saved=curves.query('ID==@k and radius_arcsec<=@R')
    assert np.allclose(target,saved[['inner_bg_uJy','outer_bg_uJy']].values.T,atol=1e-4)
    positions=[]; trials=[]
    limit=max(300,22*R)
    for _ in range(12000):
        a,b=np.rint([x,y]+rng.uniform(-2*limit,2*limit,2)).astype(int)
        if np.hypot(a-x,b-y)>2*limit or min(a,b,f.shape[1]-a-1,f.shape[0]-b-1)<n:continue
        if abs(pb[b,a]-pb[y,x])>.10 or bad[b,a]:continue
        if any((a-i)**2+(b-j)**2<(4*R+2)**2 for i,j in positions):continue
        z=measure(a,b,True)
        if z is None:continue
        positions.append((a,b));trials.append(z)
        if len(trials)==200:break
    T=np.array(trials)
    print(k,len(T),flush=True)
    assert len(T)>=15
    row=dict(ID=k,R=R,n=len(T),max_offset_arcsec=limit)
    for l,tag in enumerate(['inner','outer']):
        B=T[:,l,:]
        med=np.median(B,axis=0)
        profiles=target[l]+B-med
        values=B[:,-1]
        sig=(np.percentile(values,84)-np.percentile(values,16))/2
        row.update({tag+'_S':target[l,-1],tag+'_blank_median':med[-1],tag+'_sigma':sig,tag+'_std':np.std(values,ddof=1),
                    tag+'_positive':sum(profiles[:,-1]>0)})
        for frac,label in [(.5,'D50'),(.9,'D90')]:
            def diameter(F):
                if F[-1]<=0:return np.nan
                j=np.flatnonzero(F>=frac*F[-1])[0]
                return 2*np.interp(frac*F[-1],F[j-1:j+1],bins[j-1:j+1])
            ref=diameter(target[l])
            assert np.isclose(ref,r[('outer_bg_' if l else '')+label+'_arcsec'])
            diam=[diameter(v) for v in profiles]
            lo,hi=np.nanpercentile(diam,[16,84])
            row.update({tag+'_'+label:ref,tag+'_'+label+'_p16':lo,tag+'_'+label+'_p84':hi})
        if not l:
            low,high=np.percentile(profiles,[16,84],axis=0)
            ax.fill_between(bins,low,high,color='#bcd8f1')
    # Extend only the diagnostic profiles. The blank apertures and measured sizes stop at R.
    radii=np.arange(0,1.5*R+.0625,.125)
    ext=keep&(d<1.5*R+.5)
    z=f[cut(x,y)].astype(float)*1e6
    counts=np.zeros((2,len(radii)))
    for u in sub:
        for v in sub:
            j=np.ceil(np.hypot(X[ext]+u,Y[ext]+v)*8).astype(int)
            for l,values in enumerate([z[ext],np.ones(ext.sum())]):
                counts[l]+=np.bincount(j,weights=values,minlength=len(radii))[:len(radii)]
    flux,area=np.cumsum(counts,axis=1)*.25/64/beam
    full=np.array([flux-sigma_clipped_stats(z[u],sigma=3)[1]*area for u in ann])
    assert np.allclose(full[:,:len(bins)],target,atol=1e-5)
    assert np.allclose(full[:,:len(curves[curves.ID==k])],curves[curves.ID==k][['inner_bg_uJy','outer_bg_uJy']].values.T,atol=1e-4)
    plotted.extend(zip([k]*len(radii),radii,*full,np.pad(low,(0,len(radii)-len(low)),constant_values=np.nan),np.pad(high,(0,len(radii)-len(high)),constant_values=np.nan)))
    ax.axvspan(1.25*R,1.5*R,color='#f4eee6',zorder=-1)
    for l,color in enumerate(['#1c5cab','#c0571d']):
        ax.plot(radii,full[l],color=color,ls=['-','--'][l])
    ax.axvline(R,ls='--',color='0.22',lw=1)
    ax.scatter([R],[target[0,-1]],color='#1c5cab',s=24,zorder=5)
    row['calibration_5pct']=.05*r.S_uJy
    row['blank_plus_cal']=np.hypot(row['inner_sigma'],row['calibration_5pct'])
    row['sky_shift']=target[1,-1]-target[0,-1]
    summary.append(row)
    for (a,b),pair in zip(positions,T):
        records.append([k,a,b,pb[b,a],*pair[:,-1]])
    ax.set_title(f'ID {k}   ·   R = {R}″   ·   {len(T)} blanks',loc='left')
    ax.set(xlabel='Radius (arcsec)',ylabel='Flux density (µJy)',xlim=(0,1.5*R))
    ax.grid(alpha=.15)
ax=axs.flat[-1];ax.axis('off')
ax.legend([*axs.flat[0].lines,axs.flat[0].collections[0]],['Background at 1.25–1.65 R','Background at 1.65–2.05 R','Adopted radius R','16th–84th percentiles to R'],loc='upper left',frameon=False)
ax.text(.03,.33,'Blue point: adopted aperture flux.\nBeige: the aperture overlaps the nearer\nbackground annulus beyond 1.25 R.\nShading excludes calibration uncertainty.',transform=ax.transAxes,va='top')
pd.DataFrame(plotted,columns=['ID','radius_arcsec','inner_uJy','outer_uJy','p16','p84']).to_csv(out/'profiles.csv',index=False)
fig.savefig(out/'growth_1p5R.pdf')
fig.savefig(out/'growth_1p5R.png',dpi=135)
assert np.allclose(pd.DataFrame(summary),pd.read_csv(out/'estimates.csv')) if (out/'estimates.csv').exists() else True
if not (out/'estimates.csv').exists(): pd.DataFrame(summary).to_csv(out/'estimates.csv',index=False)
if not (out/'blanks.csv').exists(): pd.DataFrame(records,columns=['ID','x_pixel0','y_pixel0','PB','inner_uJy','outer_uJy']).to_csv(out/'blanks.csv',index=False)
