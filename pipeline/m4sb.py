"""M4 sub-band images for the in-band spectral index (user 2026-11-18: "individual four spectral window imaging with common uv-range").
Same data, gridder and weighting as F1 (M4 MMS CORRECTED, 67 pointings, natural, mosaic, flat-noise), split into the v2 sub-bands of 8 spws:
  SB1 spw 0-7 (~8.5 GHz), SB2 8-15 (~9.5), SB3 16-23 (~10.5), SB4 24-31 (~11.5).
Common uv range in wavelengths, 0.83-86.5 klambda: lower = shortest projected baseline in the MMS (20.56 m) at the top of the band (12.019 GHz),
upper = the 3250 m cut at the bottom of the band (7.979 GHz); every sub-band then samples the same uv annulus.
Clean: cold start per sub-band (no F1 model), mtmfs nterms 2 with reffreq = sub-band centre, scales 0/4/13, nsigma 3, fixed user mask = F1's
final mask (all_F.mask: M4 mask + pass-2 auto-multithresh additions). No taper; all four are restored with the largest-area sub-band PSF
(user rule 2026-11-15 for the common beam: largest beam, no taper).
Stages:  clean <n>  [mpicasa]  ->  <work>/M4/img/all_SB<n>.*, qa/M4/M4_img/all_SB<n>.json
         restore    restore-only tclean of the four with the common beam, qa/M4/M4_img/all_SB_restore.json
         qa         FITS to products/m4/subbands/, rms and S20 / A scores per sub-band -> qa/M4/M4_subbands.json
         alpha      in-band spectral index map and source table (see alpha())
Read-only on the MMS and on every F1 product (the mask is copied to all_SBmask.im first).

2026-11-25 (user, after F2): two-step clean per sub-band, as the full band (F1 + F2):
  clean <n>  compact clean as above (unchanged)
  ext <n>    extended clean continued in the same image set: F2's extended mask W_U2 (copied to all_SBextmask.im), mtmfs nterms 2,
             scales 40/80 px, gain 0.1, in rounds of ROUND iterations (each round = one tclean call = minor + major cycle).
             Depth "2 sigma" (user): after each round the tt0 residual is smoothed to 20" (Gaussian FWHM, valid area PB >= 0.2);
             sigma = MAD-rms of it outside F1 mask | W_U2; stop when, inside W_U2, the fraction of pixels above +2 sigma is no larger
             than the fraction below -2 sigma (no excess positive structure at 2 sigma), or CASA stops early (its multiscale guard),
             or after MAXROUND rounds. Afterwards all_SB<n>.mask = F1 mask | W_U2 (used by qa).
Data: VIS = F2's allW.mms, column DATA (= CORRECTED of the M4 MMS incl. the S5 peel; split 2026-11-25), so the M4 MMS need not be in RAM."""
import os, sys, json, glob, time, shutil
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) if '__file__' in dir() else os.environ['REL_PIPE'])
import numpy as np
import m2, m3, m4, cfg

SUB = {str(k): v for k, v in sorted(cfg.C['subbands']['spw'].items())}
UVR = cfg.C['subbands']['uvrange']
SCALES = list(cfg.C['subbands']['scales'])     # compact clean; the extended clean (ext) follows in F2's extended mask
EXT = cfg.C['subbands']['extended']
MASK = os.path.join(m4.IMG4, 'all_SBmask.im')
PRODSB = os.path.join(m4.PROD4, 'subbands')
VIS = os.path.join(m4.v3lib.SHM, 'F2', 'full', 'allW.mms')
EXTMASK = os.path.join(m4.IMG4, 'all_SBextmask.im'); EXTSRC = os.path.join(m4.v3lib.SHM, 'F2', 'full', 'W_U2')
ROUND, MAXROUND = int(EXT['round_niter']), int(EXT['max_rounds'])


def centre(n):
    from casatools import msmetadata
    md = msmetadata(); md.open(VIS); lo, hi = map(int, SUB[n].split('~'))
    f = np.concatenate([md.chanfreqs(s) for s in range(lo, hi + 1)]); md.close(); return float(f.mean())


def _call(n, **kw):
    m4._area_all()
    c, _ = m3._img_call('all', f'SB{n}', write_mask=False, datacolumn='corrected', spw=SUB[n], uvrange=UVR, reffreq=f'{centre(n) / 1e9:.4f}GHz',
                        **dict(dict(usemask='user', mask=MASK), **kw))       # kw may override the mask (ext)
    c['vis'] = VIS; c['datacolumn'] = 'data'
    return c


def clean(n):
    from casatasks import tclean
    if not os.path.isdir(MASK):
        raise RuntimeError(f'{MASK} missing: run stage mkmask first')
    c = _call(n, scales=SCALES)
    for x in glob.glob(c['imagename'] + '.*'):                            # this sub-band's own image products only
        shutil.rmtree(x, ignore_errors=True)
    m2.show('tclean', c); t0 = time.time(); r = tclean(**c)
    m2.jsave(f'M4_img/all_SB{n}.json', {'call': c, 'wall_min': (time.time() - t0) / 60,
                                         'stop': (r or {}).get('stopDescription') if isinstance(r, dict) else None})
    print(f'M4 subband SB{n} done in {(time.time() - t0) / 60:.1f} min', flush=True)


def _sm20(n, umask):
    """tt0 residual of SB<n> smoothed to 20" -> (G, ok, sigma, pos fraction > 2 sigma in W_U2, neg fraction < -2 sigma in W_U2, mean in W_U2)"""
    from scipy import ndimage
    b = os.path.join(m4.IMG4, f'all_SB{n}'); R, _ = m2._img(b + '.residual.tt0'); P, _ = m2._img(b + '.pb.tt0'); K, _ = m2._img(MASK)
    R = np.nan_to_num(R).astype(np.float64); ok = np.nan_to_num(P) >= 0.2; sg = 20 / 0.5 / 2.3548
    w = ndimage.gaussian_filter(ok.astype(float), sg); G = ndimage.gaussian_filter(np.where(ok, R, 0), sg) / np.maximum(w, 1e-3); ok &= w >= 0.8
    out = ok & ~umask & (np.nan_to_num(K) < 0.5); v = G[out]; sig = float(1.4826 * np.median(np.abs(v - np.median(v))))
    inn = ok & umask
    return sig, float((G[inn] > 2 * sig).mean()), float((G[inn] < -2 * sig).mean()), float(G[inn].mean())


def ext(n):
    """extended clean of SB<n> continued from its compact clean (see module docstring)"""
    from casatasks import tclean
    from casatools import image
    U = np.load(EXTSRC + '.npy').T                                       # f2 arrays are (x, y); m2._img gives (y, x)
    if not os.path.isdir(EXTMASK):
        shutil.copytree(EXTSRC + '.mask', EXTMASK + '.tmp'); os.rename(EXTMASK + '.tmp', EXTMASK)
    K, _ = m2._img(MASK); assert K.shape == U.shape, f'mask grids differ: {K.shape} {U.shape}'
    mk = os.path.join(m4.IMG4, f'all_SB{n}.mask'); ia = image()
    ia.open(mk); sh = ia.shape(); ia.putchunk(U.T.astype(np.float32).reshape(sh)); ia.close()      # an existing .mask may take precedence: make it W_U2 too
    hist = []; t0 = time.time(); s0 = _sm20(n, U); hist.append({'round': 0, 'iter': 0, 'sigma20_uJy': s0[0] * 1e6, 'pos_frac': s0[1], 'neg_frac': s0[2], 'mean_in_mask_uJy': s0[3] * 1e6})
    print(f'M4 subband ext SB{n} start: sigma20 {s0[0] * 1e6:.2f} uJy, >2sig {s0[1]:.3f}, <-2sig {s0[2]:.3f}, mean in mask {s0[3] * 1e6:.2f} uJy', flush=True)
    why = f'{MAXROUND} rounds'
    for k in range(1, MAXROUND + 1):
        if hist[-1]['pos_frac'] <= hist[-1]['neg_frac']:
            why = '2-sigma rule met'; break
        c = _call(n, calcres=False, calcpsf=False, scales=list(EXT['scales']), niter=ROUND, cycleniter=ROUND, nsigma=0.0, threshold='0.0uJy', gain=float(EXT['gain']), mask='')   # CASA reuses all_SB<n>.mask, which holds W_U2 now (an explicit mask is refused when it exists)
        r = tclean(**c); it = int(r.get('iterdone', -1)) if isinstance(r, dict) else -1
        s1 = _sm20(n, U); hist.append({'round': k, 'iter': it, 'stop': r.get('stopDescription') if isinstance(r, dict) else None, 'sigma20_uJy': s1[0] * 1e6,
                                       'pos_frac': s1[1], 'neg_frac': s1[2], 'mean_in_mask_uJy': s1[3] * 1e6})
        print(f'  SB{n} round {k}: {it} iterations, sigma20 {s1[0] * 1e6:.2f}, >2sig {s1[1]:.3f}, <-2sig {s1[2]:.3f}, mean in mask {s1[3] * 1e6:.2f} uJy', flush=True)
        if 0 <= it < ROUND:
            why = 'CASA stopped early (multiscale guard)'; break
    else:
        if hist[-1]['pos_frac'] <= hist[-1]['neg_frac']:
            why = '2-sigma rule met'
    ia.open(mk); ia.putchunk(((np.nan_to_num(K) > 0.5) | U).T.astype(np.float32).reshape(sh)); ia.close()
    m2.jsave(f'M4_img/all_SB{n}_ext.json', {'mask': EXTSRC, 'scales': list(EXT['scales']), 'gain': float(EXT['gain']), 'round': ROUND, 'maxround': MAXROUND, 'stopped': why, 'rounds': hist,
                                           'wall_min': (time.time() - t0) / 60})
    print(f'M4 subband ext SB{n} done in {(time.time() - t0) / 60:.1f} min: {why}, {sum(max(h["iter"], 0) for h in hist)} iterations', flush=True)


def _beam(f):
    from casatools import image
    ia = image(); ia.open(f); b = ia.restoringbeam(); ia.close()
    return b['major']['value'], b['minor']['value'], b['positionangle']['value']


def restore():
    """restore-only tclean of the four sub-bands with the largest-area PSF of the four (model, residual, PSF untouched)"""
    from casatasks import tclean
    psf = {n: _beam(os.path.join(m4.IMG4, f'all_SB{n}.psf.tt0')) for n in SUB}
    n0 = max(psf, key=lambda n: psf[n][0] * psf[n][1]); bm = psf[n0]; out = {'psf_fit_arcsec_deg': psf, 'common_beam': bm, 'from': f'SB{n0}', 'runs': {}}
    for n in SUB:
        t0 = time.time()
        c = _call(n, niter=0, calcres=False, calcpsf=False, parallel=False, restoration=True,
                  restoringbeam=[f'{bm[0]:.4f}arcsec', f'{bm[1]:.4f}arcsec', f'{bm[2]:.2f}deg'])
        c['mask'] = ''
        tclean(**c); b1 = _beam(os.path.join(m4.IMG4, f'all_SB{n}.image.tt0'))
        assert abs(b1[0] - bm[0]) < 0.005 and abs(b1[1] - bm[1]) < 0.005, f'SB{n} restore failed: {b1}'
        out['runs'][n] = {'wall_min': (time.time() - t0) / 60}
        print(f'  SB{n} restored with {bm[0]:.2f}" x {bm[1]:.2f}" PA {bm[2]:.1f}', flush=True)
    m2.jsave('M4_img/all_SB_restore.json', out)
    print(f'M4 subband restore done: common beam {bm[0]:.2f}" x {bm[1]:.2f}" (PSF of SB{n0}); PSFs ' +
          ', '.join(f'SB{n} {v[0]:.2f}x{v[1]:.2f}' for n, v in psf.items()), flush=True)


def qa():
    from casatasks import exportfits
    import img_scores
    os.makedirs(PRODSB, exist_ok=True); m4._area_all(); out = {'uvrange': UVR, 'spw': SUB}
    mad = lambda v: float(1.4826 * np.median(np.abs(v - np.median(v))))
    for n in SUB:
        b = os.path.join(m4.IMG4, f'all_SB{n}')
        for k in ('image.tt0', 'image.tt0.pbcor', 'residual.tt0', 'model.tt0', 'pb.tt0'):
            exportfits(imagename=f'{b}.{k}', fitsimage=os.path.join(PRODSB, f'M31_Xband_v3_{m4.RUN}_SB{n}.{k}.fits'), overwrite=True, dropdeg=True)
        I, cs = m2._img(b + '.image.tt0'); R, _ = m2._img(b + '.residual.tt0'); K, _ = m2._img(b + '.mask'); P, _ = m2._img(b + '.pb.tt0')
        V = np.isfinite(R) & (R != 0) & (np.nan_to_num(P) >= 0.1); yy, xx = np.indices(R.shape); d = {'centre_GHz': centre(n) / 1e9}
        d['rms_area_uJy'] = 1e6 * mad(R[V & (K < 0.5)]); d['beam_arcsec'] = _beam(b + '.image.tt0')
        for s_ in ('S20', 'A'):
            px = m2._pix(cs, *m3.POS[s_]); r = np.hypot(xx - px[0], yy - px[1]) * 0.5
            d[s_] = img_scores.image_scores(I, R, K, V, r, px)
        out[f'SB{n}'] = d
        print(f"  SB{n} {d['centre_GHz']:.3f} GHz: area rms {d['rms_area_uJy']:.2f} uJy; S20 peak {d['S20']['peak_mJy']:.2f} mJy ring {d['S20']['ring_ratio']:.2f} "
              f"max {d['S20']['max_abs_res_sigma']:.1f}; A peak {d['A']['peak_mJy']:.2f} ring {d['A']['ring_ratio']:.2f} max {d['A']['max_abs_res_sigma']:.1f}", flush=True)
    m2.jsave('M4_subbands.json', out); print('M4 subband qa done', flush=True)


def alpha(snr_min='5', src_min='10'):
    """In-band spectral index from the four sub-bands at the common beam (t-alpha-sb). Read-only on the sub-band and F1 images.
    Per pixel: S_n = PB-corrected tt0 of SB n, sigma_n = (area rms of SB n) / PB_n; fit ln S = ln S0 + alpha ln(nu / 10 GHz), weights (S_n / sigma_n)^2,
    where every S_n >= snr_min sigma_n and PB_n >= 0.2.  -> products/m4/subbands/M31_Xband_v3_M4_SB_alpha{,_err}.fits
    Per source: local maxima of F1 image.tt0 / F1 area rms >= src_min, PB >= 0.2, >= 10" apart; sub-band peak values at that pixel, alpha +- error,
    and F1's mtmfs alpha at the pixel for comparison. -> qa/M4/M4_subband_alpha.json, figure products/m4/subbands/M4_SB_alpha.png"""
    from scipy import ndimage as nd
    from astropy.io import fits
    snr_min, src_min = float(snr_min), float(src_min); sb = json.load(open(os.path.join(m4.QA4, 'M4_subbands.json')))
    nu = np.array([sb[f'SB{n}']['centre_GHz'] for n in SUB]); x = np.log(nu / 10.0)
    S = []; E = []; cs = None
    for n in SUB:
        b = os.path.join(m4.IMG4, f'all_SB{n}'); I, cs = m2._img(b + '.image.tt0.pbcor'); P, _ = m2._img(b + '.pb.tt0'); P = np.nan_to_num(P)
        sig = sb[f'SB{n}']['rms_area_uJy'] * 1e-6
        S.append(np.where(P >= 0.2, np.nan_to_num(I), np.nan)); E.append(np.where(P >= 0.2, sig / np.maximum(P, 1e-3), np.nan))
    S = np.array(S); E = np.array(E)
    ok = np.all(np.isfinite(S) & (S >= snr_min * E), axis=0)
    w = np.where(ok, (S / E) ** 2, 0); y = np.where(ok, np.log(np.where(S > 0, S, 1)), 0); xb = x[:, None, None]
    sw = w.sum(0); sx = (w * xb).sum(0); sy = (w * y).sum(0); sxx = (w * xb ** 2).sum(0); sxy = (w * xb * y).sum(0); den = sw * sxx - sx ** 2
    with np.errstate(invalid='ignore', divide='ignore'):
        al = np.where(ok, (sw * sxy - sx * sy) / den, np.nan); ae = np.where(ok, np.sqrt(sw / den), np.nan)
    hdr = fits.getheader(os.path.join(PRODSB, f'M31_Xband_v3_{m4.RUN}_SB1.image.tt0.fits'))
    for k in list(hdr):
        if k.startswith(('BMAJ', 'BMIN', 'BPA')): pass
    h = hdr.copy(); h['BUNIT'] = ''; h['HISTORY'] = f'In-band spectral index from SB1-SB4 (pipeline/m4sb.py alpha), every sub-band >= {snr_min} sigma, PB >= 0.2'
    fits.writeto(os.path.join(PRODSB, f'M31_Xband_v3_{m4.RUN}_SB_alpha.fits'), al.astype(np.float32), h, overwrite=True)
    fits.writeto(os.path.join(PRODSB, f'M31_Xband_v3_{m4.RUN}_SB_alpha_err.fits'), ae.astype(np.float32), h, overwrite=True)
    # sources from F1
    fb = os.path.join(m4.IMG4, 'all_F'); FI, fcs = m2._img(fb + '.image.tt0'); FP, _ = m2._img(fb + '.pb.tt0'); FP = np.nan_to_num(FP)
    FA, _ = m2._img(fb + '.alpha'); FAE = m2._img(fb + '.alpha.error')[0] if os.path.isdir(fb + '.alpha.error') else None
    frms = json.load(open(os.path.join(m4.QA4, 'M4_final_qa.json')))['rms_area_uJy'] * 1e-6
    snr = np.nan_to_num(FI) / frms; mx = nd.maximum_filter(snr, size=21) == snr
    pk = np.argwhere(mx & (snr >= src_min) & (FP >= 0.2)); pk = pk[np.argsort(-snr[pk[:, 0], pk[:, 1]])]
    keep = []
    for yx in pk:
        if all(np.hypot(*(yx - k)) * 0.5 >= 10 for k in keep):
            keep.append(yx)
    rows = []
    for yy, xx in keep:
        s = S[:, yy, xx]; e = E[:, yy, xx]
        if not np.all(np.isfinite(s)) or np.any(s <= 0):
            continue
        ww = (s / e) ** 2; A_ = np.vstack([np.ones(4), x]).T * np.sqrt(ww)[:, None]; bvec = np.log(s) * np.sqrt(ww)
        cov = np.linalg.inv(A_.T @ A_); p = cov @ A_.T @ bvec
        ra, de = fcs.toworld([float(xx), float(yy), 0, 0])['numeric'][:2]
        near = min(((k, np.hypot((np.degrees(ra) - v[0]) * np.cos(np.radians(v[1])), np.degrees(de) - v[1]) * 3600) for k, v in m2.SRC.items()), key=lambda t: t[1])
        rows.append({'ra_deg': round(float(np.degrees(ra)), 6), 'dec_deg': round(float(np.degrees(de)), 6), 'name': near[0] if near[1] < 5 else '',
                     'F1_snr': round(float(snr[yy, xx]), 1), 'pb': round(float(FP[yy, xx]), 3), 'S_mJy': [round(float(v) * 1e3, 4) for v in s],
                     'err_mJy': [round(float(v) * 1e3, 4) for v in e], 'alpha_sb': round(float(p[1]), 3), 'alpha_sb_err': round(float(np.sqrt(cov[1, 1])), 3),
                     'S10_mJy': round(float(np.exp(p[0])) * 1e3, 4), 'alpha_F1': None if not np.isfinite(FA[yy, xx]) else round(float(FA[yy, xx]), 3),
                     'alpha_F1_err': None if FAE is None or not np.isfinite(FAE[yy, xx]) else round(float(FAE[yy, xx]), 3)})
    out = {'nu_GHz': nu.tolist(), 'pixel_rule': f'every sub-band >= {snr_min} sigma_n / PB_n, PB >= 0.2', 'n_pixels': int(ok.sum()),
           'source_rule': f'F1 local maxima >= {src_min} x F1 area rms, PB >= 0.2, >= 10 arcsec apart', 'sources': rows}
    good = [r for r in rows if r['alpha_sb_err'] < 0.3]
    if good:
        a_ = np.array([r['alpha_sb'] for r in good]); out['summary'] = {'n': len(good), 'median_alpha': round(float(np.median(a_)), 3),
                                                                      'iqr': [round(float(np.percentile(a_, 25)), 3), round(float(np.percentile(a_, 75)), 3)]}
    m2.jsave('M4_subband_alpha.json', out)
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 3, figsize=(18, 5.5))
    for r in rows:
        if r['name'] in ('S20', 'A', 'B', 'S5'):
            axs[0].errorbar(nu, r['S_mJy'], yerr=r['err_mJy'], fmt='o-', label=f"{r['name']}: alpha {r['alpha_sb']:+.2f} +- {r['alpha_sb_err']:.2f}")
    axs[0].set_xscale('log'); axs[0].set_yscale('log'); axs[0].set_xlabel('GHz'); axs[0].set_ylabel('peak (mJy/beam, PB-corrected, common beam)'); axs[0].legend(fontsize=8)
    axs[0].set_title('Sub-band spectra of the named sources')
    if good:
        axs[1].hist([r['alpha_sb'] for r in good], bins=30, range=(-2.5, 1.5)); axs[1].set_xlabel('alpha (sub-bands)')
        axs[1].set_title(f"Sources >= {src_min:.0f} sigma in F1, alpha error < 0.3: n = {len(good)}, median {out['summary']['median_alpha']:+.2f}")
        f1 = [(r['alpha_sb'], r['alpha_F1'], r['alpha_sb_err']) for r in good if r['alpha_F1'] is not None]
        if f1:
            f1 = np.array(f1); axs[2].errorbar(f1[:, 1], f1[:, 0], yerr=f1[:, 2], fmt='.', alpha=0.6); axs[2].plot([-2.5, 1.5], [-2.5, 1.5], 'k:')
            axs[2].set_xlabel('alpha F1 (mtmfs tt1/tt0 at the peak)'); axs[2].set_ylabel('alpha sub-bands'); axs[2].set_title('Sub-band alpha against F1 alpha')
    fig.tight_layout(); fig.savefig(os.path.join(PRODSB, 'M4_SB_alpha.png'), dpi=90)
    print(f"M4 subband alpha done: {int(ok.sum())} pixels, {len(rows)} sources, " + (f"median alpha {out['summary']['median_alpha']:+.2f} (n {len(good)})" if good else 'no source with error < 0.3')
          + '; ' + ', '.join(f"{r['name']} {r['alpha_sb']:+.2f}+-{r['alpha_sb_err']:.2f} (F1 {r['alpha_F1']})" for r in rows if r['name']), flush=True)


def mkmask():
    """the compact clean's mask all_SBmask.im = F1's final mask (all_F.mask); the extended clean uses F2's extended mask (W_U2)"""
    src = os.path.join(m4.IMG4, 'all_F.mask'); shutil.rmtree(MASK, ignore_errors=True); shutil.copytree(src, MASK)
    shutil.rmtree(EXTMASK, ignore_errors=True)                           # ext copies the current W_U2 again
    K, _ = m2._img(MASK); U = np.load(EXTSRC + '.npy'); assert K.shape == U.T.shape, f'mask grids differ: {K.shape} {U.T.shape}'
    m2.jsave('M4_img/all_SBmask.json', {'compact': 'all_F.mask', 'extended': 'W_U2', 'pixels_F1': int((np.nan_to_num(K) > 0.5).sum()), 'pixels_W_U2': int(U.sum())})
    print(f'M4 subband mkmask done: F1 mask {int((np.nan_to_num(K) > 0.5).sum())} px, W_U2 {int(U.sum())} px', flush=True)


STAGES = {'mkmask': mkmask, 'clean': clean, 'ext': ext, 'restore': restore, 'qa': qa, 'alpha': alpha}

if __name__ == '__main__':
    a = sys.argv[sys.argv.index(next(x for x in sys.argv if x.endswith('m4sb.py'))) + 1:]
    STAGES[a[0]](*a[1:])
