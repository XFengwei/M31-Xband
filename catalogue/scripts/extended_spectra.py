"""Fit four-band aperture spectra using paired blank apertures for Stage 04."""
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
from catalogue_plotting import F2,BLUE,NAVY,ACCENT,image_cmap
from m31_pipeline.spectral import fit_power_law
from scipy.optimize import minimize_scalar
from matplotlib.patches import Circle
import io,base64,json
out=root/'results/extended_spectra'
out.mkdir(exist_ok=True)
f,h=fits.getdata(F2,header=True)
f=f.squeeze()
w=WCS(h).celestial
assert np.allclose(w.pixel_scale_matrix*3600,np.diag([-.5,.5]))
beam=np.pi*h['BMAJ']*h['BMIN']*3600**2/(4*np.log(2))
cat=pd.read_csv(root/'results/stage_01_detection/catalogs/selection_review.csv').set_index('Source_id')
cat['x'],cat['y']=w.world_to_pixel_values(cat.RA,cat.DEC)
m=pd.read_csv(review/'measurements.csv').set_index('ID')
bad=np.zeros(f.shape,bool)
for q,c in cat.iterrows():
    radius=max(8,m.loc[q,'R_arcsec']*1.25 if q in m.index else 8)
    a,b=round(c.x),round(c.y)
    n=int(2*radius)+2
    ys,xs=slice(max(0,b-n),b+n+1),slice(max(0,a-n),a+n+1)
    Y,X=np.ogrid[ys,xs]
    bad[ys,xs]|=np.hypot(X-c.x,Y-c.y)<=2*radius
records=[]; summary=[]; plotted=[]
maps=root/'results/stage_02_photometry/maps'
data=[f]
for tag in ['fullband','spw1','spw2','spw3','spw4']:
    a,hb=fits.getdata(maps/(tag+'_pbcor_cb3p4as.fits'),header=True)
    assert np.allclose([hb['BMAJ']*3600,hb['BMIN']*3600],3.4)
    assert np.allclose(WCS(hb).celestial.world_to_pixel_values(cat.RA,cat.DEC),[cat.x,cat.y],atol=.001,rtol=0)
    data.append(a.squeeze())
area=np.array([beam]+[np.pi*3.4**2/(4*np.log(2))]*5)
nu=np.array([8.487,9.511,10.487,11.511])
blanks=pd.read_csv(root/'results/extended_uncertainty/blanks.csv')
native=pd.read_csv(root/'results/extended_uncertainty/estimates.csv').set_index('ID')
def fit(y,C):
    x=np.log(nu/10)
    W=np.linalg.inv(C)
    def model(a):
        t=np.exp(x*a)
        return t*max(0,(t@W@y)/(t@W@t))
    def cost(a):
        e=y-model(a)
        return e@W@e
    grid=np.arange(-50,51)
    g=grid[np.argmin(list(map(cost,grid)))]
    assert abs(g)<50
    opt=minimize_scalar(cost,bounds=(g-1,g+1),method='bounded')
    a=opt.x
    b=model(a)
    J=np.array([b,b*x])
    red=opt.fun/2
    err=np.sqrt(np.linalg.inv(J@W@J.T)[1,1]*max(1,red)+.03**2)
    return a,err,red,b[0]/np.exp(x[0]*a)
pages=[]
cov={}
for k,r in m.iterrows():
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
    use=keep&(d<1.5*R+.5)
    bins=np.arange(0,1.5*R+.0625,.125)
    sub=(np.arange(8)+.5)/16-.25
    idx=np.array([np.ceil(np.hypot(X[use]+u,Y[use]+v)*8).astype(int) for u in sub for v in sub])
    mat=csr_matrix((np.full(idx.size,.25/64),(idx.ravel(),np.tile(np.arange(use.sum()),64))),shape=(idx.max()+1,use.sum()))[:len(bins)]
    ann=[keep&(d>=lo*R)&(d<hi*R) for lo,hi in [(1.25,1.65),(1.65,2.05)]]
    def measure(a,b,blank=False):
        sl=np.s_[b-n:b+n+1,a-n:a+n+1]
        avail=~bad[sl] if blank else np.ones_like(keep)
        z=np.stack([im[sl] for im in data]).astype(float)*1e6
        if not np.isfinite(z[:,keep&(d<=2.05*R)]).all():return None
        bg=np.array([sigma_clipped_stats(z[:,u&avail],sigma=3,axis=1)[1] for u in ann])
        S=np.cumsum(mat@z[:,use].T,axis=0).T
        return (S[None,:,:]-bg[:,:,None]*np.cumsum(mat@np.ones(use.sum())))/area[:,None],z,bg
    target,z,bg=measure(x,y)
    j=int(R*8)
    assert abs(target[0,0,j]-native.loc[k,'inner_S'])<.001
    trials=[]
    for t in blanks.query('ID==@k').itertuples():
        v=measure(t.x_pixel0,t.y_pixel0,True)
        if v is None:continue
        assert abs(v[0][0,0,j]-t.inner_uJy)<.01
        trials.append(v[0][:,:,j])
    T=np.array(trials)
    assert len(T)>60
    def covariance(samples):
        sig=np.diff(np.percentile(samples,[16,84],axis=0),axis=0)[0]/2
        return np.corrcoef(samples.T)*np.outer(sig,sig)
    C=covariance(T[:,0,2:])
    cov[int(k)]=C.tolist()
    s=target[0,2:,j]
    e=np.sqrt(C.diagonal())
    a,err,red,norm=fit(s,C)
    diag=fit_power_law(nu,s,e,scale_by_reduced_chi2=True)
    assert abs(diag.alpha-fit(s,np.diag(e**2))[0])<.001
    alt=fit(target[1,2:,j],covariance(T[:,1,2:]))[0]
    small,large=[fit(target[0,2:,round(j*q)],C)[0] for q in [.8,1.2]]
    rec=dict(ID=k,R=R,N=len(T),native=target[0,0,j],common=target[0,1,j],alpha=a,error=err,chi2red=red,S10=norm,diagonal=diag.alpha,outer=alt,R80=small,R120=large)
    summary.append(rec)
    print(k,len(T),np.round(s),np.round(e),np.round([a,err,red,diag.alpha,alt,small,large],2),flush=True)
    for l in range(4):
        records.append(dict(ID=k,GHz=nu[l],flux_uJy=s[l],stat_uJy=e[l],total_uJy=np.hypot(e[l],.05*s[l]),outer_uJy=target[1,l+2,j]))
    fig=plt.figure(figsize=(12,5.9),layout='constrained')
    gs=fig.add_gridspec(2,5,height_ratios=[1,1.15])
    vmax=np.percentile(z[1:,d<R],99.8)
    for l,title in enumerate(['F2']+[f'{v:.3f} GHz' for v in nu]):
        ax=fig.add_subplot(gs[0,l])
        im=ax.imshow(z[l+1],extent=(X.min()-.25,X.max()+.25,Y.min()-.25,Y.max()+.25),origin='lower',cmap=image_cmap(),vmin=-vmax*.25,vmax=vmax)
        for fac,col,ls in [(1,ACCENT,'-'),(1.25,BLUE,':'),(1.65,BLUE,'--'),(2.05,ACCENT,':')]:
            ax.add_patch(Circle((0,0),R*fac,fill=False,ec=col,ls=ls,lw=1))
        if not keep.all():ax.contourf(X,Y,~keep,levels=[.5,1.5],colors='none',hatches=['///'])
        ax.add_patch(Circle((-1.7*R,-1.7*R),1.7,fc='white',ec=NAVY))
        ax.set_title(title)
        ax.set(xticks=[],yticks=[])
    fig.colorbar(im,ax=fig.axes[:5],label='µJy / beam',shrink=.85)
    g=fig.add_subplot(gs[1,:2])
    for l,col in enumerate([NAVY,BLUE,'#168571',ACCENT]):
        g.plot(bins/R,target[0,l+2],color=col,label=f'SB{l+1}')
    g.axvline(1,color='grey',ls=':')
    g.legend(ncol=2,frameon=False)
    g.set(xlabel='Radius / R',ylabel='Enclosed flux (µJy)',title='Growth · fixed inner sky')
    ax=fig.add_subplot(gs[1,2:4])
    freq=np.linspace(8.3,11.7)
    ax.errorbar(nu,s,e,fmt='o',color=BLUE,capsize=3,label='Inner sky')
    ax.scatter(nu,target[1,2:,j],facecolors='none',edgecolors=ACCENT,label='Outer sky')
    ax.plot(freq,norm*(freq/10)**a,color=NAVY)
    ax.set(xlabel='Frequency (GHz)',ylabel='Flux density (µJy)',title=f'α = {a:+.2f} ± {err:.2f}   ·   reduced χ² = {red:.3f}')
    ax.legend(frameon=False,ncol=2,loc="upper center",bbox_to_anchor=(.5,-.22))
    ax=fig.add_subplot(gs[1,4]);ax.axis('off')
    ax.text(.03,.97,f'AP {k}   ·   R = {R:g}″\n{len(T)} blank positions\n\nSlope checks\nDiagonal    {diag.alpha:+.2f}\nOuter sky   {alt:+.2f}\n0.8 R          {small:+.2f}\n1.2 R          {large:+.2f}\n\nF2 flux (µJy)\nNative       {target[0,0,j]:.0f}\n3.4″ beam  {target[0,1,j]:.0f}',va='top',color=NAVY,fontsize=11)
    buf=io.BytesIO()
    fig.savefig(buf,format='png',dpi=135)
    plt.close(fig)
    pages.append(f'<section id="id{k}"><h2>AP {k} · α = {a:+.2f} ± {err:.2f}</h2><img alt="AP {k} maps and spectrum" src="data:image/png;base64,{base64.b64encode(buf.getvalue()).decode()}"></section>')
pd.DataFrame(summary).to_csv(out/'summary.csv',index=False)
pd.DataFrame(records).to_csv(out/'fluxes.csv',index=False)
(out/'covariance.json').write_text(json.dumps(cov,indent=2))
(out/'index.html').write_text("""<!doctype html><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1"><title>M31 · Aperture spectra</title>
<style>body{background:#edf3fa;color:#08264d;font:16px/1.5 system-ui;max-width:1250px;margin:auto;padding:2%}nav{position:sticky;top:0;background:#08264d;padding:12px}a{color:#a9dcff;margin:0 1%}section{background:white;padding:1%;margin:20px 0;scroll-margin-top:70px}img{width:100%}h2{margin:0 1%}p a{color:#17569a}</style>
<h1>M31 · Extended source spectra</h1>Local diagnostic · North up, east left. Each row shares a brightness scale. The white disc is the 3.4″ beam. Orange solid circle marks R. Hatching excludes neighbours. Blue dotted and dashed circles bound the adopted sky (1.25–1.65 R). Orange dots end the alternate annulus (1.65–2.05 R).
<p>Signed flux fit with covariance from paired blank apertures. Bars show statistical errors. Slope errors include excess scatter and 0.03 relative calibration. Radius checks hold the sky and weights fixed. Spatial filtering is uncorrected. F2 is excluded from each fit.</p>
<p><a href="fluxes.csv">Band fluxes (µJy)</a><a href="summary.csv">Fit checks</a><a href="covariance.json">SB1–4 covariance (µJy²)</a></p><nav>Jump to """+''.join(f'<a href="#id{k}">{k}</a>' for k in m.index)+'</nav>'+''.join(pages))
