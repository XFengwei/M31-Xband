"""Build the Stage 04 offline gallery using the existing read-only site generator."""
import json
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile

import numpy as np
import pandas as pd
from PIL import Image


def verify(site, tables):
    html=(site/'index.html').read_text()
    data=html.split('const [D,P,C,E,G,A,M]=',1)[1]
    det,phot,parts,_,ap,checks,methods=map(pd.DataFrame,json.JSONDecoder().raw_decode(data)[0])
    r=tables['catalogue'].set_index('entry')
    p=phot.set_index('Source_id',verify_integrity=True)
    m=methods.set_index('entry',verify_integrity=True)
    if set(p.index)!=set(r.index[r.method!='AP']) or set(r.index)!=set(m.index):
        raise ValueError('Site entry mismatch')
    if set(det.Source_id)!=set(tables['detections'].parent) or set(checks.Source_id)!=set(p.index):
        raise ValueError('Site detection or check mismatch')
    def same(x,y):
        np.testing.assert_allclose(np.asarray(x,float),np.asarray(y,float),rtol=1e-10,atol=2e-8,equal_nan=True)
    same(m.loc[r.index,'parent'],r.parent)
    for k in ('flux','error','alpha','alpha_err','D50','D90','R','parent_snr','PB'):
        same(m.loc[r.index,k],r[k])
    for k in ('resolution','beam_constrained','Name'):
        if not (p[k]==r.loc[p.index,k]).all():
            raise ValueError(f'Site mismatch: {k}')
    for axis in ('major','minor','pa'):
        same(p['dc_'+axis],r.loc[p.index,'dc_'+axis])
        same(parts['dc_'+axis],tables['components']['dc_'+axis])
    same(p.mc_resolved_fraction,r.loc[p.index,'mc_resolved_fraction'])
    same(p.parent_id,r.loc[p.index,'parent'])
    for band in ('fullband','spw1','spw2','spw3','spw4'):
        for suffix,main in [('flux','flux'),('err','error'),('err_stat','stat_error')]:
            col=main if band=='fullband' else band+'_'+suffix
            same(p[f'{band}_adopt_{suffix}']*1e6,r.loc[p.index,col])
    same(ap.set_index('ID').loc[tables['apertures'].entry,'inner_S'],tables['apertures'].inner_S)
    same(parts.flux_err*1e6,tables['components'].flux_err)
    same(p.adopt_alpha_all_8p5_11p5,r.loc[p.index,'alpha'])
    same(p.adopt_E_alpha_all_8p5_11p5,r.loc[p.index,'alpha_err'])
    same(parts.flux*1e6,tables['components'].flux)
    paths=[site/'checks'/f'{i}.png' for i in p.index]
    for group in p.group_id.unique():
        paths.extend([site/'panels'/f'g-{group+1:03}.png',site/'groups'/f'g-{group+1:03}.jpg'])
    paths.extend(site/'cutouts'/f'{i}.png' for i in set(det.Source_id)-set(p.parent_id))
    for i in tables['apertures'].entry:
        paths.extend([site/'growth'/f'{i}.png',site/'methods'/f'{i}.png'])
    paths.append(site/'methods/comparison.png')
    for path in paths:
        with Image.open(path) as image:
            image.verify()
    return len(paths)


def package(root,release,tables,report):
    site=release.parent/'site'
    proc=subprocess.run([sys.executable,'-B',str(root/'scripts/build_catalogue_site.py'),str(site)],
                        cwd=root,capture_output=True,text=True,timeout=1800)
    if proc.returncode:
        raise RuntimeError(proc.stderr[-1800:])
    count=verify(site,tables)
    report(f'Checked website data and {count} diagnostic images')
    shutil.copytree(release/'catalogs',site/'release')
    links=' · '.join(f'<a href="release/{path.name}">{path.stem.removeprefix("m31_xband_catalogue_v3_")} ({path.suffix[1:]})</a>'
                    for path in sorted((site/'release').iterdir()))
    page=site/'index.html'
    page.write_text(page.read_text().replace('</header>',f'</header><details open><summary>Validated v3 release · flux densities in µJy</summary><p>{links}</p></details>',1))
    archive=shutil.make_archive(str(release/'website'),'zip',site)
    with zipfile.ZipFile(archive) as z:
        if z.testzip() or any(z.read('release/'+p.name)!=p.read_bytes() for p in (release/'catalogs').iterdir()):
            raise ValueError('Offline release mismatch')
