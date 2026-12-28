"""F2 context and provisional 3-sigma footprints for detections without compact fits."""
import numpy as np
import pandas as pd
from scipy.ndimage import label
from astropy.io import fits
from astropy.wcs import WCS
from catalogue_panels import scales, image_cmap, ACCENT, plt, colors

def cutouts(results,d,out):
    from catalogue_plotting import F2
    image,h=fits.getdata(F2,header=True)
    f=image.squeeze()
    w=WCS(h).celestial
    assert np.allclose(w.pixel_scale_matrix*3600,np.diag([-.5,.5]))
    beam=np.pi*h['BMAJ']*h['BMIN']*3600**2/(4*np.log(2))
    s=pd.read_csv(results/'stage_01_detection/catalogs/pybdsf_fullband_srl.csv')
    subset=d[d.entries==0].merge(s[['Source_id','Peak_flux','RA_max','DEC_max','Isl_Total_flux']],on='Source_id',validate='one_to_one')
    folder=out/'cutouts'
    folder.mkdir(exist_ok=True)
    rows=[]
    cmap=image_cmap('F2')
    cmap.set_bad('#cad7df')
    for r in subset.itertuples():
        k=r.Source_id
        ext=r.reason=='extended only'
        x,y=np.rint(w.world_to_pixel_values(r.RA_max,r.DEC_max)).astype(int)
        cx,cy=w.world_to_pixel_values(r.RA,r.DEC)
        limit=max(24, np.ceil(max(abs(x-cx),abs(y-cy))*.5)+12)
        if ext:
            limit={25:65,167:45}.get(k,26)
        radius=int(2*limit)
        xx=np.arange(-radius,radius+1)
        z=np.full((len(xx),len(xx)),np.nan)
        ix=(xx+x>=0)&(xx+x<f.shape[1])
        iy=(xx+y>=0)&(xx+y<f.shape[0])
        z[np.ix_(iy,ix)]=f[np.ix_(xx[iy]+y,xx[ix]+x)]
        sigma=r.Peak_flux/r.snr_scaled
        assert sigma>0 and np.isfinite(z).any()
        if ext:
            labels,_=label(z>=3*sigma,np.ones((3,3)))
            seed=labels[radius,radius]
            assert seed>0
            m=labels==seed
            b,a=np.where(m)
            assert min(a.min(),b.min())>0 and max(a.max(),b.max())<2*radius
            ra,dec=w.pixel_to_world_values(x+np.average(a-radius,weights=z[m]),y+np.average(b-radius,weights=z[m]))
            area=m.sum()*.25
            rows.append(dict(Source_id=k,RA_deg=float(ra),Dec_deg=float(dec),area_arcsec2=area,
                             equivalent_diameter_arcsec=2*np.sqrt(area/np.pi),flux_3sigma_Jy=z[m].sum()*.25/beam,
                             PyBDSF_island_Jy=r.Isl_Total_flux,rms_Jy_beam=sigma))
        fig,axes=plt.subplots(1,2,figsize=(8,4.55))
        fig.subplots_adjust(left=.025,right=.975,top=.91,bottom=.18,wspace=.04)
        for j,ax in enumerate(axes):
            l=limit if j else (min(limit,24) if ext else 10)
            im=ax.imshow(z/sigma,origin='lower',extent=[-limit-.25,limit+.25]*2,cmap=cmap,
                         norm=colors.AsinhNorm(linear_width=3,vmin=-3,vmax=50),interpolation='nearest')
            if j and ext:
                ax.contour(xx*.5,xx*.5,m.astype(float),levels=[.5],colors=[ACCENT],linewidths=.95)
            else:
                for sign in [-1,1]:
                    ax.plot([0,0],np.array([.3,.48])*sign*l,color=ACCENT,lw=1.4)
                    ax.plot(np.array([.3,.48])*sign*l,[0,0],color=ACCENT,lw=1.4)
            ax.set(xlim=(-l,l),ylim=(-l,l),xticks=[],yticks=[])
            scales(ax,l,h)
            ax.set_title(('F2' if not j else ('Measured footprint' if ext else 'Surroundings'))+f'  ·  {2*l:g}″ across',fontsize=11)
        cb=fig.colorbar(im,cax=fig.add_axes([.1,.12,.8,.024]),orientation='horizontal')
        ticks=[-3,0,3,6,10,20,50]
        cb.set_ticks(ticks,labels=list(map(str,ticks)))
        cb.ax.minorticks_off()
        cb.set_label(f'F2 brightness (σ)   ·   σ = {sigma*1e6:.2f} μJy/beam',fontsize=10)
        fig.savefig(folder/f'{k}.png',dpi=140)
        plt.close(fig)
    assert len(subset)==108 and len(rows)==7
    extended=pd.DataFrame(rows)
    extended.to_csv(out/'extended.csv',index=False)
    return extended
