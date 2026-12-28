"""Render saved Stage 02 fits on the paper's Figure 11 scales."""
from pathlib import Path
import json
import pandas as pd
import numpy as np
from astropy.io import fits
from astropy.wcs import WCS
import matplotlib
matplotlib.use('Agg')
from matplotlib.ticker import MaxNLocator, NullLocator
from matplotlib import pyplot as plt, colors
from m31_pipeline import crowded as cr

from catalogue_plotting import F2, image_cmap, BLUE, ACCENT

def render(stage, parts, out, example_groups):
    groups=json.loads((stage/'metadata/group_fits.json').read_text())
    image,h=fits.getdata(F2,header=True)
    w=WCS(h).celestial
    matrix=w.pixel_scale_matrix*3600
    assert np.allclose(matrix,np.diag([-.5,.5]))
    beam=cr.covariance(h['BMAJ']*3600,h['BMIN']*3600,h['BPA'])
    norm=colors.AsinhNorm(linear_width=3,vmin=-3,vmax=50)
    radio=image_cmap('photometry')
    diff=colors.LinearSegmentedColormap.from_list('residual',[ACCENT,'white',BLUE],N=257)
    folder=out/'panels'
    folder.mkdir(exist_ok=True)
    assert set(parts.group)==set(range(168))
    for i,rows in parts.groupby('group'):
        g=groups[str(i)]
        rows=rows.sort_values('component')
        pars=np.array(g['best_parameters'])
        comps=pars[:-3].reshape(-1,6)
        assert np.allclose(rows.peak,comps[:,0],atol=1e-12)
        xy=np.array(w.world_to_pixel_values(rows.RA,rows.DEC))
        origins=xy-np.linalg.solve(matrix,comps[:,1:3].T)
        assert np.max(np.ptp(origins,axis=1))<1e-4
        size=max(10,np.ceil(g['fit_radius_arcsec']))
        if i in example_groups:
            size=10
        cut=cr.make_cutout(image.squeeze(),matrix,beam,origins.mean(axis=1),size+1)
        model=cr.group_model(pars,len(rows),cut.E,cut.N)
        z=np.array([cut.data,model,cut.data-model])/g['rms']
        extent=[-cut.E.max()-.25,-cut.E.min()+.25,cut.N.min()-.25,cut.N.max()+.25]
        fig,axes=plt.subplots(1,3,figsize=(10,4.3))
        fig.subplots_adjust(left=.015,right=.985,bottom=.23,top=.955,wspace=.025)
        for j,ax in enumerate(axes):
            im=ax.imshow(z[j],extent=extent,interpolation='nearest',cmap=radio if j<2 else diff,
                         norm=norm if j<2 else colors.Normalize(-4,4))
            ax.set(xlim=(-size,size),ylim=(-size,size),xticks=[],yticks=[])
            ax.set_title(['F2','Gaussian model','Residual'][j],fontsize=13)
            if j==0:
                scales(ax,size,h)
            else:
                ticks=[-3,0,3,6,10,20,50] if j==1 else [-4,-2,0,2,4]
                cb=fig.colorbar(im,cax=fig.add_axes([.033 if j==1 else .69,.16,.61 if j==1 else .275,.024]),orientation='horizontal',ticks=ticks)
                cb.ax.minorticks_off()
                cb.ax.set_xticklabels([str(v) for v in ticks],fontsize=10)
                cb.set_label(('F2 and model' if j==1 else 'Residual')+' (σ)',fontsize=11)
        fig.text(.5,.002,f'Field {2*size:g}″ × {2*size:g}″     ·     σ = {g["rms"]*1e6:.2f} μJy/beam',ha='center',fontsize=10)
        fig.savefig(folder/f'g-{i+1:03}.png',dpi=130)
        plt.close(fig)

def scales(ax,half,h):
    from matplotlib.patches import Ellipse
    from matplotlib.patheffects import withStroke
    major,minor=h['BMAJ']*3600,h['BMIN']*3600
    ax.add_patch(Ellipse((-.76*half,-.77*half),major,minor,angle=90+h['BPA'],fc='white',ec='black',lw=.8,zorder=6))
    pc_per_arcsec=785000*np.pi/648000
    pc=max(v for v in [5,10,20,30,50,100,200,300,500] if v/pc_per_arcsec<.78*half)
    end=.9*half
    start=end-pc/pc_per_arcsec
    stroke=[withStroke(linewidth=3,foreground='white')]
    ax.plot([start,end],[-.82*half]*2,c='black',lw=1.6,path_effects=stroke,zorder=6)
    ax.text((start+end)/2,-.76*half,f'{pc} pc',ha='center',fontsize=9,path_effects=stroke,zorder=6)
    ax.text(-.94*half,.87*half,f'{major:.2f}″ × {minor:.2f}″',fontsize=8,path_effects=stroke,zorder=6)

def growth_views(results,out):
    from matplotlib.patches import Circle
    from shutil import copyfile
    src=results/'extended_uncertainty'
    est=pd.read_csv(src/'estimates.csv')
    curves=pd.read_csv(src/'profiles.csv')
    cat=pd.read_csv(results/'stage_01_detection/catalogs/selection_review.csv').set_index('Source_id')
    folder=out/'growth'
    folder.mkdir(exist_ok=True)
    for name in ['estimates.csv','profiles.csv','growth_1p5R.pdf']:
        copyfile(src/name,folder/name)
    image,h=fits.getdata(F2,header=True)
    w=WCS(h).celestial
    cat['x'],cat['y']=w.world_to_pixel_values(cat.RA,cat.DEC)
    for r in est.itertuples():
        R=r.R
        t=cat.loc[r.ID]
        g=curves[curves.ID==r.ID]
        x=g.radius_arcsec
        assert x.max()==1.5*R and np.isclose(np.interp(R,x,g.inner_uJy),r.inner_S)
        fig,(plain,a,b)=plt.subplots(1,3,figsize=(13,4.75),gridspec_kw={'width_ratios':[1,1,1.2]})
        fig.subplots_adjust(left=.012,right=.98,bottom=.245,top=.89,wspace=.22)
        lim=2.4*R
        n=int(np.ceil(lim*2))+2
        u,v=round(t.x),round(t.y)
        z=image.squeeze()[v-n:v+n+1,u-n:u+n+1]*1e6
        extent=(np.array([-n-.5,n+.5,-n-.5,n+.5])+[u-t.x,u-t.x,v-t.y,v-t.y])*.5
        for ax,title in [(plain,f'(a)  F2  ·  ID {r.ID}'),(a,'(b)  Aperture and masks')]:
            im=ax.imshow(z,extent=extent,origin='lower',cmap=image_cmap(),norm=colors.AsinhNorm(linear_width=10,vmin=-15,vmax=max(25,np.nanpercentile(z,99.8))))
            ax.set(xlim=(-lim,lim),ylim=(-lim,lim),xticks=[],yticks=[])
            ax.set_title(title,color='#08264d',fontsize=13)
        scales(plain,lim,h)
        cb=fig.colorbar(im,cax=fig.add_axes([.06,.122,.466,.025]),orientation='horizontal',extend='both')
        ticks=[v for v in [-15,-5,0,5,15,30,60,120,240,480,960,1920] if v<=im.norm.vmax]
        cb.set_ticks(ticks,labels=list(map(str,ticks)))
        cb.ax.minorticks_off()
        cb.set_label('F2 brightness (µJy/beam)')
        cb.ax.tick_params(labelsize=9)
        for rad,co,ls in [(R,'black','-'),(1.25*R,BLUE,':'),(1.65*R,BLUE,'--'),(2.05*R,ACCENT,'--')]:
            a.add_patch(Circle((0,0),rad,fc='none',ec=co,ls=ls,lw=1.2))
        for q,o in cat.iterrows():
            dx,dy=(o.x-t.x)*.5,(o.y-t.y)*.5
            rad={172:4,20:9,171:9,167:19,34:10}.get(q,6)
            if q!=r.ID and np.hypot(dx,dy)<2.3*R+rad:
                a.add_patch(Circle((dx,dy),rad,fc='none',ec='#97365a',hatch='///',lw=.7))
        b.set_title('(c)  Growth curve',color='#08264d',fontsize=13)
        b.axvspan(1.25*R,1.5*R,color='#f4eee6')
        b.fill_between(x,g.p16,g.p84,color='#bcd8f1')
        b.plot(x,g.inner_uJy,color=BLUE,label='Background at 1.25–1.65 R')
        b.plot(x,g.outer_uJy,color=ACCENT,ls='--',label='Background at 1.65–2.05 R')
        b.axvline(R,color='black',ls='--',lw=1,label=f'Adopted R = {R:g}″')
        b.scatter([R],[r.inner_S],color=BLUE,zorder=5)
        b.set(xlim=(0,1.5*R),xlabel='Radius (arcsec)',ylabel='Enclosed flux density (µJy)')
        for D,mark,lab in [(r.inner_D50,'o','D₅₀'),(r.inner_D90,'s','D₉₀')]:
            b.scatter(D/2,np.interp(D/2,x,g.inner_uJy),marker=mark,facecolor='white',edgecolor=BLUE,zorder=6,label=f'{lab} = {D:.1f}″')
        b.legend(loc='upper center',bbox_to_anchor=(.5,-.18),ncol=2,frameon=False,fontsize=8,columnspacing=1)
        b.grid(alpha=.2)
        fig.savefig(folder/f'{r.ID}.png',dpi=140)
        plt.close(fig)
    return est

def qa_pages(pdf):
    """Recover the 40 native samples from the archived Matplotlib vector
    paths. The CSV stores the half-light diameter but not these samples."""
    import re, zlib
    raw=pdf.read_bytes()
    for stream in re.finditer(rb'\nstream\n',raw):
        page=zlib.decompress(raw[stream.end():])
        if not page.startswith(b'/DeviceRGB CS'):
            continue
        yield page

def saved_growth(pdf):
    import re
    for page in qa_pages(pdf):
        curves=re.findall(rb'((?:[\d.-]+ [\d.-]+ [ml]\n){40})\nS',page)
        half=re.search(rb'0.6 w 0.5 G /DeviceRGB cs\s+[\d.]+ ([\d.]+) m',page)
        assert curves and half
        yhalf=float(half[1])
        for path in curves:
            y=np.array([float(r.split()[1]) for r in path.splitlines()])
            yield 1 + .5*(y-y[-1])/(y[-1]-yhalf)

def compact_checks(p,pdf,out):
    folder=out/'checks'
    folder.mkdir(exist_ok=True)
    bands=['spw'+str(i) for i in range(1,5)]
    for b in bands:
        assert np.allclose(p[b+'_adopt_flux'],p[b+'_tmpl_flux'],equal_nan=True)
    profiles=list(saved_growth(pdf))
    assert len(profiles)==len(p)==199 and p.Source_id.is_unique
    for (_,row),y in zip(p.sort_values('group_id',kind='stable').iterrows(),profiles):
        r=np.linspace(.5,row.apn_radius,len(y))
        r50=row.apn_fwhm_growth/2
        assert abs(np.interp(.5,y,r)-r50)<1e-5, row.Source_id
        fig,(a,b)=plt.subplots(1,2,figsize=(10,4.2))
        fig.subplots_adjust(left=.102,right=.98,bottom=.16,top=.725,wspace=.32)
        for ax in (a,b):
            ax.grid(alpha=.19,lw=.6)
            ax.set_axisbelow(True)
            ax.tick_params(labelsize=10,top=False,right=False)
            ax.spines[['top','right']].set_visible(False)
        a.plot(r,y,color=BLUE,lw=2)
        a.plot([0,r50,r50],[.5,.5,0],ls=':',color=ACCENT,lw=1.4)
        a.axvline(r[-1],ls='--',lw=1,color='#445870')
        a.scatter([r50,r[-1]],[.5,1],color=[ACCENT,BLUE],s=30,zorder=4)
        a.set(xlim=(0,r[-1]*1.08),ylim=(min(0,y.min()-.04),max(1.1,y.max()+.06)),
              xlabel='Radius (arcsec)',ylabel='Enclosed flux fraction')
        a.set_title(f'F2 aperture growth     ·     R = {r[-1]:.2f}″',pad=17,fontsize=13,color='#08264d')
        nu=np.array([row['nu_'+k] for k in bands])
        alpha=row.adopt_alpha_all_8p5_11p5
        err=row.adopt_E_alpha_all_8p5_11p5
        use=np.array([row[k+'_adopt_ok'] for k in bands])
        flux,stat=[np.array([row[k+'_adopt_'+v] for k in bands])[use]*1e6 for v in ('flux','err_stat')]
        # Profile amplitude at the published slope, with Stage 02 statistical weights.
        t=(nu[use]/10)**alpha
        norm=np.sum(t*flux/stat**2)/np.sum((t/stat)**2)
        assert np.isclose(np.sum(((flux-norm*t)/stat)**2)/(len(t)-2),
                          row.adopt_chi2red_alpha_all_8p5_11p5,atol=1e-6)
        b.set_xscale('log')
        b.set_yscale('log')
        grid=nu[use][[0,-1]]
        line=norm*(grid/10)**alpha
        assert np.all(line>0)
        b.plot(grid,line,color=BLUE,lw=1.6,zorder=1)
        fig.text(.79,.92,f'α = {alpha:.2f} ± {err:.2f}',ha='center',color='#08264d',fontsize=14)
        series=[]
        signed=[]
        limits=list(line)
        for key,label,c,marker,offset in [('adopt','Adopted',BLUE,'o',0),('ap','Aperture',ACCENT,'s',-.10),('bdsf','PyBDSF','#526679','^',.10)]:
            s,e=[np.array([row[f'{k}_{key}_{v}'] for k in bands])*1e6 for v in ('flux','err')]
            for i in np.flatnonzero(s<=0):
                signed.append(f'{label} SB{i+1}   {s[i]:.1f} ± {e[i]:.1f}')
            ok=np.isfinite(s)&(s>0)
            if ok.any():
                x,z,u=nu[ok]+offset,s[ok],e[ok]
                assert np.isfinite(u).all()
                limits.extend(z+u)
                limits.extend(np.where(z>u,z-u,z*.6))
                series.append((x,z,u,label,c,marker))
        low,high=min(limits),max(limits)
        margin=max(1.04,(high/low)**.085)
        low,high=low/margin,high*margin
        for x,z,u,label,c,marker in series:
            b.errorbar(x,z,yerr=[np.minimum(u,z-low),u],fmt=marker,ms=5.5,mfc=c if label=='Adopted' else 'white',
                       color=c,capsize=0,lw=1.2,label=label)
            cross=z<=u
            b.plot(x[cross],np.full(cross.sum(),low),'v',ms=5,color=c,clip_on=False)
        if signed:
            fig.set_size_inches(10,4.65)
            fig.subplots_adjust(bottom=.24,top=.735)
            fig.text(.5,.038,'Nonpositive fluxes (µJy)     ' + '     ·     '.join(signed),
                     ha='center',fontsize=9,color='#344d64')
        b.set(xlim=(8.1,11.9),ylim=(low,high),xticks=nu,xticklabels=[f'{v:.2f}' for v in nu],
              xlabel='Frequency (GHz)',ylabel='Flux density (µJy)')
        ticks=np.array([k*10.**j for j in range(-6,7) for k in (1,1.5,2,3,4,5,6,8)])
        ticks=ticks[(ticks>low)&(ticks<high)]
        if len(ticks)<3:
            ticks=MaxNLocator(nbins=5).tick_values(low,high)
            ticks=ticks[(ticks>low)&(ticks<high)]
        if len(ticks)>6:
            ticks=ticks[np.round(np.linspace(0,len(ticks)-1,6)).astype(int)]
        b.set_yticks(ticks,labels=[f'{v:.4g}' for v in ticks])
        for axis in (b.xaxis,b.yaxis):
            axis.set_minor_locator(NullLocator())
        b.legend(loc='lower center',bbox_to_anchor=(.5,1.025),ncol=3,frameon=False,fontsize=10,
                 handlelength=1,columnspacing=1.2,handletextpad=.5)
        fig.savefig(folder/f'{row.Source_id}.png',dpi=150)
        plt.close(fig)

def group_views(stage,p,parts,out):
    """Register the archived recentered apertures and fit mask on native F2."""
    import re
    from matplotlib.path import Path as MPath
    from matplotlib.patches import PathPatch, Circle, Ellipse
    from matplotlib.patheffects import withStroke
    groups=json.loads((stage/'metadata/group_fits.json').read_text())
    image,h=fits.getdata(F2,header=True)
    w=WCS(h).celestial
    assert np.allclose(w.pixel_scale_matrix*3600,np.diag([-.5,.5]))
    pages=qa_pages(stage/'figures/qa_groups_cb3p4as.pdf')
    for (i,rows),page in zip(p.groupby('group_id'),pages,strict=True):
        g=groups[str(i)]
        assert list(rows.Name)==g['members']
        comp=parts[parts.group==i].sort_values('component')
        xy=np.array(w.world_to_pixel_values(comp.RA,comp.DEC)).T
        offsets=np.array(g['best_parameters'][:-3]).reshape(-1,6)[:,1:3]
        cx,cy=np.rint((xy-offsets/[-.5,.5]).mean(axis=0)).astype(int)
        # QA axes span the first and last pixel centres. Calibrate their
        # scale from the saved aperture radii and check all three circles.
        blocks=page.split(b'0.1215686275')[0].split(b're W n')
        circles=[]
        for block in blocks:
            if b'1 0.4980392157 0.0549019608 RG' in b' '.join(block[:120].split()):
                pts=np.array([[float(v) for v in line.split()[-3:-1]] for line in block.splitlines() if line.endswith((b' m',b' c'))][:9])
                circles.append([*pts[[0,4]].mean(axis=0),(pts[4,1]-pts[0,1])/2])
        circles=np.array(circles).reshape(len(rows),3,3)
        idx=max(k for k,b in enumerate(blocks) if b'0.6 g 1 j 0 G' in b' '.join(b[:100].split()))
        x,y,width,height=map(float,blocks[idx-1].split()[-4:])
        scale=circles[0,0,2]/rows.apn_radius.iloc[0]
        assert np.allclose(circles[:,:,2]/scale,rows.apn_radius.to_numpy()[:,None]*[1,1.4,2.2],atol=1e-5)
        half=round(width/scale)
        assert abs(width/scale-half)<1e-4 and abs(width-height)<1e-5
        mid=np.array([x,y])+width/2
        cut=image.squeeze()[cy-half:cy+half+1,cx-half:cx+half+1]/g['rms']
        extent=(half+.5)*.5
        verts=[]; codes=[]
        for line in blocks[idx].splitlines():
            if line.endswith((b' m',b' l')):
                a,b,op=line.split()
                verts.append([float(a),float(b)])
                codes.append(MPath.MOVETO if op==b'm' else MPath.LINETO)
            elif line==b'h':
                verts.append([0,0]); codes.append(MPath.CLOSEPOLY)
        mask=MPath((np.array(verts)-mid)/scale,codes)
        fig,(a,b)=plt.subplots(1,2,figsize=(9,4.65))
        fig.subplots_adjust(left=.01,right=.99,bottom=.012,top=.93,wspace=.025)
        for ax,title in [(a,'Fit mask and Gaussian FWHM'),(b,'F2 apertures and background annuli')]:
            ax.imshow(cut,extent=[-extent,extent]*2,origin='lower',interpolation='nearest',
                      cmap=image_cmap('F2'),norm=colors.AsinhNorm(linear_width=3,vmin=-3,vmax=50))
            ax.set(xticks=[],yticks=[],xlim=(-extent,extent),ylim=(-extent,extent))
            ax.set_title(title,fontsize=13,color='#08264d')
        a.add_patch(PathPatch(mask,fc='#7e8996',alpha=.52,ec='#526679',lw=.65))
        scales(a,extent,h)
        halo=[withStroke(linewidth=2.2,foreground='white')]
        for pos,c in zip((xy-[cx,cy])*.5,comp.itertuples()):
            a.add_patch(Ellipse(pos,c.fwhm_minor,c.fwhm_major,angle=c.fwhm_pa,fill=False,
                                ls='--' if c.role=='diffuse' else '-',ec=ACCENT,lw=1.2,path_effects=halo))
        assert np.max(np.abs((circles[:,0,:2]-mid)/scale))<extent
        for pos,row in zip((circles[:,0,:2]-mid)/scale,rows.itertuples()):
            for mult in (2.2,1.4,1):
                b.add_patch(Circle(pos,row.apn_radius*mult,fill=False,ec=ACCENT if mult==1 else BLUE,
                                   lw=1.35 if mult==1 else .9,ls='-' if mult==1 else ':',path_effects=halo))
            b.text(*pos,str(row.Source_id),ha='center',va='center',color='#08264d',fontsize=9,path_effects=halo)
        fig.savefig(out/'groups'/f'g-{i+1:03}.jpg',dpi=165,pil_kwargs={'quality':94})
        plt.close(fig)
