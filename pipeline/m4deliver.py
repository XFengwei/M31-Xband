"""M4 delivery (project exam findings F4-F6; user 2026-11-18: "Set the object to M31, set frequency as well, and alpha map with a mask can be
added as well. Besides, my name Fengwei Xu (MPIA, Germany) should be added to get copyright").
  build   imaging_v3/delivery/{fullband,subbands}/: the final FITS with corrected headers. The pixel data are NOT changed (checked value by value
          against the existing products); the header gets OBJECT = M31, AUTHOR, COPYRGHT, PROJID, IMGVER and a HISTORY line.
          Full band: the 7 existing products + alpha.error (exported from the CASA image) + alpha.masked (alpha where image.tt0 >= 10 sigma, PB >= 0.2).
          Sub-bands: re-exported from the CASA images WITH the frequency axis (the first export dropped it), same pixel values; the two
          sub-band alpha maps get the same 4-axis header.
          Then products/m4/... point to the delivery files (hard links), so there is one version of each product.
  check   re-read every delivery file: header keys, frequency, beam; -> qa/M4/M4_delivery.json
The run label M4_RUN=M4g (gated rerun, term t-m4g) writes imaging_v3/delivery_M4g/ with names M31_Xband_v3_M4g.* and IMGVER "v3 M4g F1g"; the M4 delivery
is not touched.
2026-11-26 (new F1 with S5 peeled, F2, sub-bands with the extended clean): f2/ added (products/f2, header only, then products/f2 linked to it);
the HISTORY date is the build date.
Usage: $PY -I m4deliver.py build|check"""
import os, sys, glob, json, hashlib, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import v3lib, m2, m4, m4sb

RUN = m4.RUN; PRE = f'M31_Xband_v3_{RUN}'; VER = 'v3 M4 F1' if RUN == 'M4' else f'v3 {RUN} F1g'   # run label (term t-m4g): M4g has its own delivery folder
DEL = os.path.join(v3lib.ROOT, 'delivery' if RUN == 'M4' else f'delivery_{RUN}'); FB = os.path.join(DEL, 'fullband'); SB = os.path.join(DEL, 'subbands')
F2D = os.path.join(DEL, 'f2'); PROD_F2 = os.path.join(v3lib.ROOT, 'products', 'f2'); F2K = ['image', 'image.pbcor', 'residual', 'model', 'mask', 'pb']
KEYS = {'OBJECT': ('M31', 'Andromeda galaxy, 67-pointing X-band mosaic'), 'AUTHOR': ('Fengwei Xu (MPIA, Germany)', 'data reduction and imaging'),
        'COPYRGHT': ('(c) 2026 Fengwei Xu (MPIA, Germany)', ''), 'PROJID': ('VLA/25A-196', 'NRAO VLA project code'), 'IMGVER': (VER, 'imaging version')}
HIST = time.strftime('%Y-%m-%d', time.gmtime()) + ' header: OBJECT, AUTHOR, COPYRGHT, PROJID, IMGVER set; pixel data unchanged (pipeline/m4deliver.py)'
FULL = ['image.tt0', 'image.tt0.pbcor', 'residual.tt0', 'model.tt0', 'pb.tt0', 'mask', 'alpha']
SUBK = ['image.tt0', 'image.tt0.pbcor', 'residual.tt0', 'model.tt0', 'pb.tt0']


def _md5(a):
    return hashlib.md5(np.ascontiguousarray(np.nan_to_num(np.squeeze(a).astype('>f4'), nan=-9.9e30)).tobytes()).hexdigest()


def _stamp(h, ver=None):
    for k, (v, c) in KEYS.items():
        h[k] = (ver if (k == 'IMGVER' and ver) else v, c)
    h['HISTORY'] = HIST
    return h


def _link(src, dst):
    """dst (the old product path) becomes a hard link to src (the delivery file)"""
    tmp = dst + '.lnk'
    if os.path.exists(tmp):
        os.remove(tmp)
    os.link(src, tmp); os.replace(tmp, dst)


def build():
    from astropy.io import fits
    from casatasks import exportfits
    os.makedirs(FB, exist_ok=True); os.makedirs(SB, exist_ok=True); rec = {}
    sig = m2.jload('M4_final_qa.json')['rms_area_uJy'] * 1e-6
    # ---- full band: existing products, header only ----
    for k in FULL:
        old = os.path.join(m4.PROD4, f'{PRE}.{k}.fits'); new = os.path.join(FB, os.path.basename(old))
        with fits.open(old) as hd:
            d = hd[0].data; h = _stamp(hd[0].header.copy()); m_old = _md5(d); fits.writeto(new, d, h, overwrite=True)
        m_new = _md5(fits.getdata(new)); assert m_new == m_old, f'pixel data changed: {k}'
        rec[os.path.basename(new)] = {'data_md5': m_new, 'from': f'products/{RUN.lower()} (header only)'}
    # ---- alpha.error (CASA image) and the masked alpha ----
    e = os.path.join(FB, PRE + '.alpha.error.fits'); exportfits(imagename=os.path.join(m4.IMG4, 'all_F.alpha.error'), fitsimage=e, overwrite=True)
    with fits.open(e, mode='update') as hd:
        _stamp(hd[0].header)
    rec[os.path.basename(e)] = {'data_md5': _md5(fits.getdata(e)), 'from': 'all_F.alpha.error (exportfits)'}
    A = fits.getdata(os.path.join(FB, PRE + '.alpha.fits')); h = fits.getheader(os.path.join(FB, PRE + '.alpha.fits'))
    I = fits.getdata(os.path.join(FB, PRE + '.image.tt0.fits')); P = fits.getdata(os.path.join(FB, PRE + '.pb.tt0.fits'))
    ok = np.isfinite(A) & (np.nan_to_num(I) >= 10 * sig) & (np.nan_to_num(P) >= 0.2); Am = np.where(ok, A, np.nan).astype(np.float32)
    h['HISTORY'] = f'alpha.masked: alpha kept where image.tt0 >= 10 sigma (sigma = {sig * 1e6:.2f} uJy/beam, flat-noise image) and PB >= 0.2'
    fits.writeto(os.path.join(FB, PRE + '.alpha.masked.fits'), Am, h, overwrite=True)
    rec[PRE + '.alpha.masked.fits'] = {'data_md5': _md5(Am), 'from': 'alpha, image.tt0, pb.tt0', 'pixels_kept': int(ok.sum()), 'rule': 'image.tt0 >= 10 sigma, PB >= 0.2'}
    # ---- sub-bands: re-export with the frequency axis; same pixels ----
    for n in (1, 2, 3, 4):
        for k in SUBK:
            name = f'{PRE}_SB{n}.{k}.fits'; old = os.path.join(m4sb.PRODSB, name); new = os.path.join(SB, name)
            m_old = _md5(fits.getdata(old)); exportfits(imagename=os.path.join(m4.IMG4, f'all_SB{n}.{k}'), fitsimage=new, overwrite=True)
            with fits.open(new, mode='update') as hd:
                _stamp(hd[0].header, f'v3 {RUN} SB{n}'); f_ = hd[0].header['CRVAL3']
            m_new = _md5(fits.getdata(new)); assert m_new == m_old, f'pixel data changed: {name}'
            assert abs(f_ / 1e9 - m2.jload('M4_subbands.json')[f'SB{n}']['centre_GHz']) < 0.01, (name, f_)
            rec[name] = {'data_md5': m_new, 'from': f'all_SB{n}.{k} (exportfits with axes)', 'freq_GHz': f_ / 1e9}
    h4 = fits.getheader(os.path.join(SB, PRE + '_SB1.image.tt0.fits'))
    for nm in (PRE + '_SB_alpha.fits', PRE + '_SB_alpha_err.fits'):
        old = os.path.join(m4sb.PRODSB, nm); d = fits.getdata(old); ho = fits.getheader(old); h = h4.copy(); h['BUNIT'] = ''; h['CRVAL3'] = 1.0e10
        h['CDELT3'] = 4.0e9; h['RESTFRQ'] = 1.0e10; h['IMGVER'] = (f'v3 {RUN} SB alpha', 'imaging version')
        for c in ho.get('HISTORY', []):
            if 'spectral index' in c:
                h['HISTORY'] = c
        h['HISTORY'] = 'in-band spectral index from SB1-SB4; S(nu) ~ (nu / 10 GHz)^alpha; frequency axis = the 10 GHz pivot'
        fits.writeto(os.path.join(SB, nm), d.reshape((1, 1) + np.squeeze(d).shape).astype(np.float32), h, overwrite=True)
        assert _md5(fits.getdata(os.path.join(SB, nm))) == _md5(d); rec[nm] = {'data_md5': _md5(d), 'from': f'products/{RUN.lower()}/subbands (header only)'}
    # ---- F2 (extended-emission clean on F1): header only ----
    if RUN == 'M4':
        os.makedirs(F2D, exist_ok=True)
        for k in F2K:
            old = os.path.join(PROD_F2, f'M31_Xband_v3_F2.{k}.fits'); new = os.path.join(F2D, os.path.basename(old))
            with fits.open(old) as hd:
                d = hd[0].data; h = _stamp(hd[0].header.copy(), 'v3 F2'); m_old = _md5(d); fits.writeto(new, d, h, overwrite=True)
            m_new = _md5(fits.getdata(new)); assert m_new == m_old, f'pixel data changed: F2 {k}'
            rec[os.path.basename(new)] = {'data_md5': m_new, 'from': 'products/f2 (header only)'}
        for f in sorted(glob.glob(os.path.join(F2D, '*.fits'))):
            _link(f, os.path.join(PROD_F2, os.path.basename(f)))
    # ---- one version of each product: the old paths become hard links to the delivery files ----
    for f in sorted(glob.glob(os.path.join(FB, '*.fits'))):
        _link(f, os.path.join(m4.PROD4, os.path.basename(f)))
    for f in sorted(glob.glob(os.path.join(SB, '*.fits'))):
        _link(f, os.path.join(m4sb.PRODSB, os.path.basename(f)))
    m2.jsave('M4_delivery.json', {'keys': {k: v[0] for k, v in KEYS.items()}, 'history': HIST, 'files': rec})
    print(f'M4 deliver build done: {len(rec)} files in {DEL}', flush=True)


def check():
    from astropy.io import fits
    d = m2.jload('M4_delivery.json'); bad = []
    for sub in (FB, SB) + ((F2D,) if os.path.isdir(F2D) else ()):
        for f in sorted(glob.glob(os.path.join(sub, '*.fits'))):
            h = fits.getheader(f); nm = os.path.basename(f); r = d['files'][nm]
            okk = all(h.get(k) == (v[0] if k != 'IMGVER' else h.get(k)) for k, v in KEYS.items()) and h.get('CTYPE3', '').strip() == 'FREQ' and h['NAXIS'] == 4
            same = _md5(fits.getdata(f)) == r['data_md5']; lk = os.path.join({FB: m4.PROD4, SB: m4sb.PRODSB}.get(sub, PROD_F2), nm)
            linked = os.path.exists(lk) and os.path.samefile(lk, f)
            r.update({'object': h.get('OBJECT'), 'author': h.get('AUTHOR'), 'freq_GHz': h['CRVAL3'] / 1e9, 'beam_arcsec': [round(h[k] * 3600, 3) for k in ('BMAJ', 'BMIN')] + [round(h['BPA'], 1)] if 'BMAJ' in h else None,
                      'bunit': h.get('BUNIT'), 'size_MB': round(os.path.getsize(f) / 1e6, 1), 'ok': bool(okk and same and linked)})
            if not r['ok']:
                bad.append(nm)
            print(f"  {nm}: OBJECT {h.get('OBJECT')}, {h['CRVAL3'] / 1e9:.3f} GHz, beam {r['beam_arcsec']}, {'ok' if r['ok'] else 'PROBLEM'}", flush=True)
    m2.jsave('M4_delivery.json', d); assert not bad, bad
    print(f"M4 deliver check done: {len(d['files'])} files, all with OBJECT M31, AUTHOR, frequency axis, data unchanged, linked from products/m4", flush=True)


if __name__ == '__main__':
    {'build': build, 'check': check}[sys.argv[1]]()
