"""Review only. Measure signed F2 aperture growth at the seven saved detection centres."""
from pathlib import Path
import base64,io
import numpy as np
import pandas as pd
from astropy.io import fits
from astropy.wcs import WCS
from astropy.stats import sigma_clipped_stats
from scipy.ndimage import gaussian_filter
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Circle
from matplotlib.colors import AsinhNorm
root=Path(__file__).resolve().parents[1]
from catalogue_plotting import F2, image_cmap,BLUE,NAVY,ACCENT
out=root/'results/extended_growth_review'
out.mkdir(exist_ok=True)
cat=pd.read_csv(root/'results/stage_01_detection/catalogs/selection_review.csv').set_index('Source_id')
im,h=fits.getdata(F2,header=True)
w=WCS(h).celestial
assert np.allclose(w.pixel_scale_matrix*3600,np.diag([-.5,.5]))
beam=np.pi/(4*np.log(2))*h['BMAJ']*h['BMIN']*3600**2
cat['x'],cat['y']=w.world_to_pixel_values(cat.RA,cat.DEC)
radii={21:12,25:40,34:10,61:7,91:9,167:19,171:7}
assert set(cat[cat.reason=='extended only'].index)==set(radii)
notes={21:'Check whether the aperture includes the full rim without the faint northern emission.',
25:'Diffuse complex. No clear outer boundary. Compare the background choices and the outer slope.',
34:'Inspect the faint western extension and the gradual rise outside the bright core.',
61:'Faint source. The outer flux depends on the background and the nearby patches.',
91:'Check the southern arc. The adopted aperture includes emission disconnected at 3σ.',
167:'Inspect the rim and the fainter outskirts. The background is sampled beyond the rim.',
171:'The hatched mask excludes ID 172. Flux within the overlap is not replaced.'}
rows=[]; curves=[]; pages=[]
with PdfPages(out/'review.pdf') as pdf:
 for k,R in radii.items():
    r=cat.loc[k]
    half=int(5*R+12)
    x,y=round(r.x),round(r.y)
    z=im.squeeze()[y-half:y+half+1,x-half:x+half+1].astype(float)*1e6
    assert np.isfinite(z).all()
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
    fig=plt.figure(figsize=(11.4,7.45))
    fig.text(.055,.94,f'ID {k}   /   Extended emission',fontsize=19,color=NAVY,weight='bold')
    fig.text(.055,.896,notes[k],fontsize=11)
    fig.text(.95,.946,'M31    /    F2    /    REVIEW',ha='right',color=BLUE,fontsize=10)
    a,b,c=[fig.add_axes([left,.448,.273,.415]) for left in [.058,.367,.676]]
    ann=[(1.25,1.65),(1.65,2.05)]
    bgs=[]; results=[]
    for l,h2 in ann:
        pixels=z[keep&(dist>=l*R)&(dist<h2*R)]
        _,bg,noise=sigma_clipped_stats(pixels,sigma=3)
        bgs.append(bg)
        results.append((counts-bg*area)/beam)
    F,G=results
    S,D50,D90=measure(F,R)
    alt=measure(G,R)
    small=measure(F,.85*R); big=measure(F,1.15*R)
    mask=100*max(0,1-area[j]/(np.pi*R**2)) if not keep[dist<=R].all() else 0
    row=dict(ID=k,RA_J2000_deg=r.RA,Dec_J2000_deg=r.DEC,R_arcsec=R,masked_percent=mask,bg_inner_uJy_beam=bgs[0],bg_outer_uJy_beam=bgs[1])
    for tag,res in zip(['','outer_bg_','smaller_','larger_'],[(S,D50,D90),alt,small,big]):
        for key,val in zip(['S_uJy','D50_arcsec','D90_arcsec'],res):row[tag+key]=val
    rows.append(row)
    curves.extend(zip([k]*len(edges),edges,F,G,area))
    extent=(X.min()-.25,X.max()+.25,Y.min()-.25,Y.max()+.25)
    kernel=10 if k==25 else 4
    smooth=gaussian_filter(z,kernel/.5/2.355)
    for ax,data,title,lim in [(a,z,'Native F2',1.4*R),(b,smooth,f'Smoothed with {kernel}″ kernel',1.4*R),(c,z,'Background and masks',2.22*R)]:
        high=max(2*noise,np.percentile(data[dist<R],99.7))
        ax.imshow(data,extent=extent,origin='lower',cmap=image_cmap(),norm=AsinhNorm(linear_width=noise,vmin=-noise, vmax=high))
        ax.set(xlim=(-lim,lim),ylim=(-lim,lim))
        ax.set_title(title,fontsize=11,color=NAVY)
        ax.tick_params(labelsize=8)
        ax.add_patch(Circle((0,0),R,fill=False,ec=ACCENT,lw=1.3))
        ax.plot(0,0,'+',ms=7,color='#e68531')
        if ax==b:
            for diameter,ls in [(D50,':'),(D90,'--')]:
                ax.add_patch(Circle((0,0),diameter/2,fill=False,ec='#00b7b7',ls=ls,lw=1.6))
        if ax==c:
            for m in [1.25,1.65,2.05]:
                ax.add_patch(Circle((0,0),m*R,fill=False,ec=BLUE,lw=1,ls='--' if m==2.05 else '-'))
        for dx,dy,rad,q in neighbours:
            ax.add_patch(Circle((dx,dy),rad,fc='none',ec='#8c375d',lw=.8,hatch='///'))
            if abs(dx)<lim and abs(dy)<lim:ax.text(dx,dy,str(q),ha='center',fontsize=8,clip_on=True,bbox=dict(facecolor='white',alpha=.8,edgecolor='none'))
    fig.text(.055,.397,'Offsets in arcsec, east left and north up.   Orange: aperture    ·    Teal: 50% (dotted) and 90% (dashed)    ·    Blue: sky annuli',fontsize=9)
    ax=fig.add_axes([.086,.097,.50,.25])
    ax.plot(edges,F,color=BLUE,lw=1.8,label='Inner sky')
    ax.plot(edges,G,color=ACCENT,lw=1.4,ls='--',label='Outer sky')
    ax.axvline(R,c=ACCENT,lw=1)
    for q,dia in [(.5,D50),(.9,D90)]:
        ax.plot([0,dia/2,dia/2],[S*q,S*q,0],color='0.5',ls=':',lw=1)
        ax.plot(dia/2,S*q,'o',color=BLUE,ms=4)
    ax.set(xlim=(0,edges[-1]),xlabel='Aperture radius (arcsec)',ylabel='Enclosed flux density (µJy)')
    ax.legend(loc='upper left',frameon=False,ncol=2,fontsize=8)
    ax.spines[['top','right']].set_visible(False)
    fig.text(.63,.328,f'R = {R}″    ·    Masked area {mask:.1f}%',fontsize=12,color=NAVY)
    fig.text(.63,.288,'Test                      µJy       D50″      D90″',family='monospace',fontsize=9)
    for i,(name,vals) in enumerate(zip(['Adopted aperture','Outer sky','Radius −15%','Radius +15%'],[(S,D50,D90),alt,small,big])):
        fig.text(.63,.25-i*.035,f'{name:<20}{vals[0]:8.0f}{vals[1]:10.1f}{vals[2]:10.1f}',family='monospace',fontsize=9,color=BLUE if not i else NAVY)
    fig.text(.63,.073,'Observed diameters within the trial aperture.\nSensitivity tests are not confidence intervals.',fontsize=9)
    pdf.savefig(fig)
    stream=io.BytesIO();fig.savefig(stream,format='png',dpi=130,bbox_inches=None)
    pages.append(f'<section id="id{k}"><img alt="ID {k} growth curve and apertures" src="data:image/png;base64,'+base64.b64encode(stream.getvalue()).decode()+'"></section>')
    plt.close(fig)
pd.DataFrame(rows).to_csv(out/'measurements.csv',index=False,float_format='%.9g')
pd.DataFrame(curves,columns=['ID','radius_arcsec','inner_bg_uJy','outer_bg_uJy','used_arcsec2']).to_csv(out/'curves.csv',index=False)
(out/'index.html').write_text("""<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>M31 extended sources</title>
<style>body{margin:auto;background:#edf3fa;color:#08264d;font:16px/1.45 system-ui;max-width:1180px}nav{position:sticky;top:0;background:#08264d;padding:14px;color:white}nav a{color:white;padding:7px}section{scroll-margin-top:65px;margin:18px 0}img{width:100%;display:block}p{padding:0 16px}</style><nav>EXTENDED SOURCES &nbsp; """+
''.join(f'<a href="#id{k}">{k}</a>' for k in radii)+"""</nav><p>Provisional F2 measurements at the PyBDSF detection centres. Images use individual stretches. The smoothed views are for inspection only. Fluxes sum signed native pixels after subtraction of a 3σ-clipped median in 1.25–1.65 R or 1.65–2.05 R. Hatched neighbours are excluded without interpolation. Radius tests use the same inner background. Diameters use the first crossings of 50% and 90% of the enclosed flux. No beam deconvolution. <a href="measurements.csv">Measurements</a> · <a href="curves.csv">Curves</a> · <a href="review.pdf">PDF</a></p>"""+''.join(pages))
