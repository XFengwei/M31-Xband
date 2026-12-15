"""M2: bright-source census, classes and check of the limits (design part 2 §3; plan agreed with the user 2026-11-12).
  wide <pointing> <blk>  wide dirty image of one pointing (26.7', 1", no PB correction, <= 3250 m), blk = b95 (spw 8~15) | b115 (spw 24~31)
  widesum                peaks outside each pointing's imaged area, clustered across pointings; measured responses of the census sources
  mask                   mosaic pre-mask on the v2 final grid: part 1 masks within 4' of S20 and A; elsewhere v2 islands >= 0.1 mJy/beam
                         minus artefacts (mostly residual / radially elongated near S20, A, B / negative twin); review figure
  census                 sources >= 1 mJy (v2, PB-corrected) + B + external sources; apparent flux density per pointing; classes; samples
  r0 <pointing>          R0 image of one sample pointing (pipeline calibration, M2 mask, part 1 R0 settings; MPI)
  r0score <pointing>     scores + FITS export (image, model, residual, mask, pb) to products/m2/
  summary                tables and figure of the sample results
  extfig                 external candidates marked on the wide dirty images; FITS + DS9 regions to products/m2/wide/
Usage: $PY -I m2.py <stage> [args] (r0: under mpicasa)."""
import glob, json, os, shutil, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import v3lib, img_scores

W = os.path.join(v3lib.SHM, 'M2'); MMS = os.path.join(v3lib.SHM, 'M1', 'm31_m1.mms')
QA = os.path.join(v3lib.ROOT, 'qa'); PROD = os.path.join(v3lib.ROOT, 'products', 'm2')
V2 = None                               # release: the v2 products are not read (m4.py replaces m2._v2)
ASSETS = [os.path.join(v3lib.ROOT, 'products', 'figs')]
SRC = {'S20': (10.42208, 41.05917), 'A': (10.715122, 41.442795), 'B': (10.577984, 41.490812), 'S5': (10.18500, 40.81256)}
PART1_MASK = {'S20': os.path.join(v3lib.ROOT, 'ram_move_20261112', 'V1', 'I2_mask_v4.im'), 'A': os.path.join(v3lib.SHM, 'E2E', 'a', 'E_P3.mask')}
BLK = {'b95': '8~15', 'b115': '24~31'}
LIM_IN, LIM_OUT = 2e-3, 0.2e-3
SIDELOBE_FRAC = 0.2                     # see widesum          # Jy, apparent at 10 GHz (design part 2 §2)


def show(name, c):
    print(name + '(' + ', '.join(f'{k}={v!r}' for k, v in c.items()) + ')', flush=True)


def jload(n):
    return json.load(open(os.path.join(QA, n)))


def jsave(n, d):
    p = os.path.join(QA, n); os.makedirs(os.path.dirname(p), exist_ok=True)
    json.dump(d, open(p + '.tmp', 'w'), indent=1, default=float); os.replace(p + '.tmp', p)


def sep_arcmin(a, b):
    ra1, d1, ra2, d2 = map(np.radians, (a[0], a[1], b[0], b[1]))
    c = np.sin(d1) * np.sin(d2) + np.cos(d1) * np.cos(d2) * np.cos(ra1 - ra2)
    return float(np.degrees(np.arccos(np.clip(c, -1, 1))) * 60)


def pa_deg(a, b):
    """position angle of b seen from a (deg, east of north)"""
    ra1, d1, ra2, d2 = map(np.radians, (a[0], a[1], b[0], b[1]))
    return float(np.degrees(np.arctan2(np.sin(ra2 - ra1) * np.cos(d2), np.cos(d1) * np.sin(d2) - np.sin(d1) * np.cos(d2) * np.cos(ra2 - ra1))) % 360)


def fieldmap():
    return {v: int(k) for k, v in jload('M1_fields.json')['field_id_to_pointing'].items()}


def pointings():
    return {int(k): (v['ra'], v['dec']) for k, v in jload('pointings.json').items()}


# ---------------- M2.0 wide dirty images ----------------
def wide(pointing, blk):
    from casatasks import tclean
    d = os.path.join(W, 'wide'); os.makedirs(d, exist_ok=True); n = os.path.join(d, f'p{int(pointing):02d}_{blk}')
    for x in glob.glob(n + '.*'):
        shutil.rmtree(x, ignore_errors=True)
    c = dict(vis=MMS, imagename=n, field=str(fieldmap()[int(pointing)]), spw=BLK[blk], datacolumn='data', imsize=1600, cell='1arcsec',
             specmode='mfs', gridder='standard', weighting='natural', uvrange='<3250m', niter=0, pblimit=-0.01, calcpsf=True, calcres=True)
    t0 = time.time(); tclean(**c)
    print(f'M2 wide p{pointing} {blk} done ({(time.time() - t0) / 60:.1f} min)', flush=True)


def _img(p, mask=False):
    from casatools import image
    ia = image(); ia.open(p); a = ia.getchunk(getmask=mask)[:, :, 0, 0].T; cs = ia.coordsys(); info = ia.restoringbeam() if not mask else None; ia.close()
    return a, cs


def _radec(cs, x, y):
    if len(x) == 0:                                                               # toworldmany fails on an empty list
        return np.array([]), np.array([])
    w = cs.toworldmany(np.array([np.asarray(x, float), np.asarray(y, float), np.zeros(len(x)), np.zeros(len(x))]))['numeric']
    return np.degrees(w[0]) % 360, np.degrees(w[1])


def _pix(cs, ra, dec):
    p = cs.topixel([np.radians(ra), np.radians(dec), 1, cs.referencevalue()['numeric'][3]])['numeric']   # axes RA, Dec, Stokes (I = 1), Freq
    return p[0], p[1]


def widesum():
    from scipy import ndimage as nd
    pts = pointings(); census_src = _bright_v2_sources(1e-3)
    known = dict(SRC); known.update({s['id']: (s['ra'], s['dec']) for s in census_src})
    dets, resp, prof = [], {}, {}
    for f in sorted(glob.glob(os.path.join(W, 'wide', 'p*_b*.image'))):
        b = os.path.basename(f)[:-6]; p, blk = int(b[1:3]), b[4:]
        I, cs = _img(f); PB, _ = _img(f[:-6] + '.pb')
        sig = 1.4826 * np.median(np.abs(I - np.median(I)))
        yy, xx = np.indices(I.shape); c0 = (I.shape[1] - 1) / 2, (I.shape[0] - 1) / 2; r = np.hypot(xx - c0[0], yy - c0[1]) / 60.0   # arcmin
        if blk not in prof:                                                          # PB(r) of CASA's VLA model at this block
            prof[blk] = [[float(a), float(np.median(PB[(r >= a) & (r < a + 0.1)]))] for a in np.arange(0, 6, 0.1)]
        out_area = (PB < 0.1) & (r < 13.0)
        mx = nd.maximum_filter(I, size=11)
        pk = (I == mx) & out_area & (I >= max(8 * sig, 1e-4))
        ys, xs = np.nonzero(pk); ra, de = _radec(cs, xs, ys)
        for k in range(len(xs)):
            dets.append({'pointing': p, 'blk': blk, 'ra': float(ra[k]), 'dec': float(de[k]), 'peak': float(I[ys[k], xs[k]]), 'snr': float(I[ys[k], xs[k]] / sig),
                         'r_arcmin': float(r[ys[k], xs[k]])})
        for sid, (sra, sde) in known.items():                                        # measured response at each known source position
            x, y = _pix(cs, sra, sde); rr = np.hypot(x - c0[0], y - c0[1]) / 60.0
            if 0 <= x < I.shape[1] and 0 <= y < I.shape[0] and rr < 13.0:
                xi, yi = int(round(x)), int(round(y)); box = I[max(yi - 3, 0):yi + 4, max(xi - 3, 0):xi + 4]
                resp.setdefault(sid, {}).setdefault(str(p), {})[blk] = {'peak': float(box.max()), 'snr': float(box.max() / sig), 'r_arcmin': float(rr),
                                                                          'pb': float(PB[yi, xi]) if 0 <= yi < PB.shape[0] else 0.0, 'sigma': float(sig)}
    # sidelobe test (self-review 2026-11-13): a detection within 10' of S20, A, B or S5 with peak <= 20 % of that source's peak in the SAME image
    # is its dirty-beam sidelobe (the quarter-band PSF has sidelobes up to ~18 % beyond 5"; the first run found 'external' peaks near A and B
    # at a constant 10-13 % of A or B in the images where A or B is bright)
    for d in dets:
        d['sidelobe_of'] = None
        for k in ('S20', 'A', 'B', 'S5'):
            px = resp.get(k, {}).get(str(d['pointing']), {}).get(d['blk'], {}).get('peak')
            if px and sep_arcmin((d['ra'], d['dec']), SRC[k]) < 10 and d['peak'] <= SIDELOBE_FRAC * px:
                d['sidelobe_of'] = k; break
    # cluster detections by sky position (8")
    cl = []
    for d in sorted(dets, key=lambda d: -d['peak']):
        for c in cl:
            if sep_arcmin((c['ra'], c['dec']), (d['ra'], d['dec'])) < 8 / 60:
                c['dets'].append(d); break
        else:
            cl.append({'ra': d['ra'], 'dec': d['dec'], 'dets': [d]})
    for c in cl:
        dk = {k: sep_arcmin((c['ra'], c['dec']), v) for k, v in known.items()}; near = min(dk, key=dk.get)
        inside = min(sep_arcmin((c['ra'], c['dec']), v) for v in pts.values()) < 3.8
        c['n_pointings'] = len({d['pointing'] for d in c['dets'] if not d['sidelobe_of']}); c['max_peak'] = max(d['peak'] for d in c['dets'])
        c['sidelobe_of'] = sorted({d['sidelobe_of'] for d in c['dets'] if d['sidelobe_of']})
        c['nearest_known'] = near; c['nearest_known_arcsec'] = dk[near] * 60
        c['kind'] = ('known source' if dk[near] * 60 <= 5 else f"sidelobe of {'/'.join(c['sidelobe_of'])}" if c['n_pointings'] == 0 else 'near a bright source (sidelobe?)' if dk[near] * 60 <= 90 and near in ('S20', 'A', 'B')
                     else 'inside the mosaic, not in the census' if inside else 'external candidate')
    ext = [c for c in cl if c['kind'] == 'external candidate' and c['n_pointings'] >= 2]
    jsave('M2_wide.json', {'pb_profile': prof, 'clusters': cl, 'external_sources': ext, 'responses': resp, 'n_images': len(glob.glob(os.path.join(W, 'wide', 'p*_b*.image')))})
    print(f"M2 widesum done: {len(dets)} peaks, {len(cl)} clusters, {len(ext)} external candidates in >= 2 pointings: "
          + ', '.join(f"{c['ra']:.4f} {c['dec']:+.4f} ({c['n_pointings']} ptg, {1e3 * c['max_peak']:.2f} mJy)" for c in ext[:10]), flush=True)


# ---------------- M2.1 mask ----------------
def _v2(name):
    from astropy.io import fits
    h = fits.open(V2 + name)[0]; return np.squeeze(h.data).astype(np.float64), h.header


def _bright_v2_sources(fmin):
    """compact sources with PB-corrected peak >= fmin in the v2 final image (peak of each island >= 0.1 mJy/beam)"""
    from astropy.wcs import WCS
    from scipy import ndimage as nd
    I, h = _v2('image.tt0.fits'); P, _ = _v2('image.tt0.pbcor.fits'); A, _ = _v2('alpha.fits'); w = WCS(h).celestial
    lab, n = nd.label(np.nan_to_num(I) >= 1e-4); out = []
    for i, sl in enumerate(nd.find_objects(lab), 1):
        sub = np.where(lab[sl] == i, np.nan_to_num(P[sl]), -np.inf); j = np.unravel_index(np.argmax(sub), sub.shape)
        if sub[j] >= fmin:
            y, x = j[0] + sl[0].start, j[1] + sl[1].start; ra, de = w.pixel_to_world_values(x, y)
            out.append({'id': f'v2_{float(ra):.4f}_{float(de):+.4f}', 'ra': float(ra), 'dec': float(de), 'flux10': float(sub[j]),
                        'alpha': float(A[y, x]) if np.isfinite(A[y, x]) else None})
    for s in out:                                                                    # name the known ones
        for k, v in SRC.items():
            if sep_arcmin((s['ra'], s['dec']), v) * 60 < 5:
                s['id'] = k
    return sorted(out, key=lambda s: -s['flux10'])


ISL_SIG, PEAK_SIG = 3.0, 6.0           # mask islands: boundary and peak in local rms (self-review 2026-11-12: 0.1 mJy/beam kept only 48 sources)
ZONE_RULES = False   # M4 (2026-11-16): True = within 4' of S20 / A apply the same island rules as outside (no part 1 masks),
                     # and reject islands whose peak is within ZONE_CORE_ARCSEC of the source (M4 adds the central 8" disc itself)
ZONE_CORE_ARCSEC = 30.0


def _sigma_map(R, box=120):
    """robust rms of the residual in box x box pixel blocks (60" at 0.5"), expanded to full size; 0 where no data."""
    ny, nx = R.shape; out = np.zeros_like(R)
    for y in range(0, ny, box):
        for x in range(0, nx, box):
            b = R[y:y + box, x:x + box]; v = b[b != 0]
            if v.size > box * box // 4:
                out[y:y + box, x:x + box] = 1.4826 * np.median(np.abs(v - np.median(v)))
    return out


def mask():
    from astropy.io import fits
    from astropy.wcs import WCS
    from scipy import ndimage as nd
    I, h = _v2('image.tt0.fits'); M, _ = _v2('model.tt0.fits'); R, _ = _v2('residual.tt0.fits'); w = WCS(h).celestial
    I = np.nan_to_num(I); M = np.nan_to_num(M); R = np.nan_to_num(R)
    sig = _sigma_map(R)
    cell = abs(h['CDELT2']) * 3600; om = np.pi * h['BMAJ'] * h['BMIN'] * 3600 ** 2 / (4 * np.log(2)) / cell ** 2
    yy0, xx0 = np.indices((1, 1))
    srcpix = {k: [float(v) for v in w.world_to_pixel_values(*c)] for k, c in SRC.items()}
    lab, n = nd.label((I >= ISL_SIG * sig) & (sig > 0)); objs = nd.find_objects(lab)
    keep = np.zeros(I.shape, bool); rows = []
    for i, sl in enumerate(objs, 1):
        isl = lab[sl] == i; sub = np.where(isl, I[sl], 0); j = np.unravel_index(np.argmax(sub), sub.shape)
        y, x = j[0] + sl[0].start, j[1] + sl[1].start
        if I[y, x] < PEAK_SIG * sig[y, x]:
            continue
        ra, de = w.pixel_to_world_values(x, y); ra, de = float(ra), float(de)
        flux = sub.sum() / om
        dl = nd.binary_dilation(isl, iterations=2); msum = float(M[sl][dl].sum())
        frac = msum / flux if flux > 0 else 0.0
        ys, xs = np.nonzero(isl); wts = sub[ys, xs]
        if len(xs) >= 3:
            cx, cy = np.average(xs, weights=wts), np.average(ys, weights=wts)
            cov = np.cov(np.vstack([xs - cx, ys - cy]), aweights=wts); ev, evec = np.linalg.eigh(cov)
            ratio = float(np.sqrt(max(ev[1], 1e-9) / max(ev[0], 1e-9))); ang = float(np.degrees(np.arctan2(evec[1, 1], evec[0, 1])))
        else:
            ratio, ang = 1.0, 0.0
        d = {k: sep_arcmin((ra, de), SRC[k]) for k in SRC}
        zone = [k for k in ('S20', 'A') if d[k] < 4.0]
        reasons = []
        if zone and not ZONE_RULES:
            reasons.append(f'within 4\' of {zone[0]}: part 1 mask used')
        elif zone and d[zone[0]] * 60 < ZONE_CORE_ARCSEC:
            reasons.append(f'within {ZONE_CORE_ARCSEC:.0f}" of {zone[0]}: central disc used')
        else:
            if frac < 0.3 and min(d['S20'], d['A'], d['B']) < 8.0:
                reasons.append(f'mostly residual (model fraction {frac:.2f}) within 8\' of a bright source')
            for k in ('S20', 'A', 'B'):
                if d[k] < 8.0 and ratio > 3:
                    rad = np.degrees(np.arctan2(y - srcpix[k][1], x - srcpix[k][0]))
                    dang = abs((ang - rad + 90) % 180 - 90)
                    if dang < 15:
                        reasons.append(f'radially elongated toward {k} (axis ratio {ratio:.1f}, {dang:.0f} deg off radial)')
            b = int(round(30 / cell)); box = I[max(y - b, 0):y + b + 1, max(x - b, 0):x + b + 1]
            if box.min() <= -max(0.5 * I[y, x], 5 * sig[y, x]):                      # significant on its own (self-review: -0.5 x peak alone hit noise)
                reasons.append(f'negative twin ({1e6 * box.min():.0f} uJy/beam within 30")')
        ok = not reasons
        if ok:
            keep[sl] |= isl
        rows.append({'ra': ra, 'dec': de, 'peak_uJy': float(I[y, x] * 1e6), 'peak_sigma': float(I[y, x] / sig[y, x]), 'flux_mJy': float(flux * 1e3), 'model_fraction': frac, 'axis_ratio': ratio,
                     'n_pix': int(isl.sum()), 'kept': ok, 'reasons': reasons})
    # part 1 masks within 4' of S20 and A, mapped pixel by pixel onto the v2 grid
    from casatools import image
    ia = image(); added = {}
    for k, p in PART1_MASK.items():
        ia.open(p); m = ia.getchunk()[:, :, 0, 0] > 0.5; cs = ia.coordsys(); ia.close()
        xs, ys = np.nonzero(m)
        ra, de = _radec(cs, xs, ys); px, py = w.world_to_pixel_values(ra, de)
        px, py = np.round(px).astype(int), np.round(py).astype(int)
        inside4 = np.array([sep_arcmin((a, b), SRC[k]) < 4.0 for a, b in zip(ra, de)])
        keep[py[inside4], px[inside4]] = True; added[k] = {'mask': p, 'pixels': int(inside4.sum())}
    os.makedirs(PROD, exist_ok=True); os.makedirs(W, exist_ok=True)
    hh = h.copy()
    for k in list(hh.keys()):
        if k.startswith(('CTYPE3', 'CRVAL3', 'CDELT3', 'CRPIX3', 'CUNIT3', 'CTYPE4', 'CRVAL4', 'CDELT4', 'CRPIX4', 'CUNIT4', 'NAXIS3', 'NAXIS4', 'PC3', 'PC4', 'PC0', 'BUNIT')):
            pass
    data = keep.astype(np.float32).reshape((1, 1) + keep.shape) if h['NAXIS'] == 4 else keep.astype(np.float32)
    for p in (os.path.join(PROD, 'M2_mask_mosaic.fits'), os.path.join(W, 'mask_mosaic.fits')):
        fits.PrimaryHDU(data, header=h).writeto(p, overwrite=True)
    nk = sum(r['kept'] for r in rows)
    jsave('M2_mask.json', {'rule': "v2 final tt0 islands >= 3 sigma_local with peak >= 6 sigma_local (sigma_local = robust rms of the v2 residual in 60 arcsec boxes); rejected if model fraction < 0.3 within 8' of S20/A/B, or axis ratio > 3 within 15 deg of radial within 8' of S20/A/B, "
                                   "or a negative pixel <= -max(0.5 x peak, 5 sigma_local) within 30\"; within 4' of S20 and A only the part 1 masks (S20 mask v4, A E_P3 mask)",
                           'n_islands': len(rows), 'n_kept': nk, 'part1': added, 'islands': rows, 'mask_pixels': int(keep.sum())})
    _mask_fig(I, keep, rows, w)
    print(f'M2 mask done: {len(rows)} islands, {nk} kept, {len(rows) - nk} rejected or replaced; {int(keep.sum())} mask pixels', flush=True)


def _mask_fig(I, keep, rows, w):
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    fig = plt.figure(figsize=(18, 11)); ax0 = fig.add_subplot(1, 3, 1)
    s = 1.4826 * np.median(np.abs(I[I != 0])); st = np.arcsinh(I / (3 * s))
    ax0.imshow(st[::4, ::4], origin='lower', cmap='gray_r', vmin=-1, vmax=6)
    ax0.contour(keep[::4, ::4], levels=[0.5], colors='lime', linewidths=0.6)
    for r in rows:
        if not r['kept'] and not r['reasons'][0].startswith('within 4'):
            x, y = w.world_to_pixel_values(r['ra'], r['dec']); ax0.plot(x / 4, y / 4, 'rx', ms=5)
    ax0.set_title('v2 final tt0; green = M2 mask, red x = rejected island', fontsize=10)
    for k, (name, half) in enumerate((('S20', 600), ('A', 600)), 2):
        ax = fig.add_subplot(1, 3, k); x, y = [int(round(float(v))) for v in w.world_to_pixel_values(*SRC[name])]
        sl = (slice(y - half, y + half), slice(x - half, x + half))
        ax.imshow(st[sl], origin='lower', cmap='gray_r', vmin=-1, vmax=6); ax.contour(keep[sl], levels=[0.5], colors='lime', linewidths=0.7)
        for r in rows:
            if not r['kept']:
                xx, yy = w.world_to_pixel_values(r['ra'], r['dec']); xx, yy = float(xx) - (x - half), float(yy) - (y - half)
                if 0 <= xx < 2 * half and 0 <= yy < 2 * half:
                    ax.plot(xx, yy, 'rx' if not r['reasons'][0].startswith('within 4') else 'c+', ms=6)
        ax.set_title(f'{name} ±5\': green = mask (part 1 mask inside 4\'), red x = rejected, cyan + = v2 island replaced', fontsize=9)
    fig.tight_layout()
    for d in ASSETS + [PROD]:
        fig.savefig(os.path.join(d, 'v3_M2_mask.png' if d != PROD else 'M2_mask_review.png'), dpi=100)
    plt.close(fig)


# ---------------- M2.2 census ----------------
def _pb10(prof, r_arcmin, f_ghz=10.0):
    """CASA VLA PB at f from the b95 profile (9.5 GHz) by radius scaling; 0 beyond the model."""
    t = np.array(prof['b95']); rr = r_arcmin * f_ghz / 9.5
    return float(np.interp(rr, t[:, 0] + 0.05, t[:, 1], right=0.0))


def census():
    wd = jload('M2_wide.json'); prof = wd['pb_profile']; pts = pointings()
    srcs = _bright_v2_sources(1e-3)
    if not any(s['id'] == 'B' for s in srcs):
        srcs.append({'id': 'B', 'ra': SRC['B'][0], 'dec': SRC['B'][1], 'flux10': None, 'alpha': None, 'note': 'outside the mosaic; responses measured'})
    for c in wd['external_sources']:
        srcs.append({'id': f"ext_{c['ra']:.4f}_{c['dec']:+.4f}", 'ra': c['ra'], 'dec': c['dec'], 'flux10': None, 'alpha': None, 'note': 'external candidate (M2.0)'})
    pairs = []
    for s in srcs:
        for p, c in pts.items():
            r = sep_arcmin(c, (s['ra'], s['dec'])); pb = _pb10(prof, r)
            meas = wd['responses'].get(s['id'], {}).get(str(p), {})
            m95, m115 = (meas.get(b, {}).get('peak') for b in ('b95', 'b115'))
            snr = max([meas.get(b, {}).get('snr', 0) for b in ('b95', 'b115')] or [0])
            if pb >= 0.1:
                sapp = s['flux10'] * pb if s['flux10'] else (max(v for v in (m95, m115) if v is not None) if meas else None)
                cls = 'bright inside the imaged area' if sapp and sapp >= LIM_IN else 'rest'
                near = bool(sapp and 0.5 * LIM_IN <= sapp <= 2 * LIM_IN)
            else:
                mv = [v for v in (m95, m115) if v is not None]
                sapp = max(mv) if mv and snr >= 5 else None
                cls = 'bright outside the imaged area' if sapp and sapp >= LIM_OUT else 'rest'
                near = bool(sapp and 0.5 * LIM_OUT <= sapp <= 3 * LIM_OUT)
            if r < 13 and (pb >= 0.1 or sapp):
                pairs.append({'source': s['id'], 'pointing': p, 'r_arcmin': r, 'pb10': pb, 'S_app_mJy': None if sapp is None else 1e3 * sapp,
                              'meas_b95_mJy': None if m95 is None else 1e3 * m95, 'meas_b115_mJy': None if m115 is None else 1e3 * m115,
                              'class': cls, 'near_limit': near})
    samples = _select(pairs)
    jsave('M2_census.json', {'limits_mJy': {'inside': 1e3 * LIM_IN, 'outside': 1e3 * LIM_OUT}, 'sources': srcs, 'pairs': pairs, 'samples': samples})
    _census_fig(srcs, pairs, pts)
    n1 = sum(p['class'].startswith('bright inside') for p in pairs); n2 = sum(p['class'].startswith('bright outside') for p in pairs)
    print(f'M2 census done: {len(srcs)} sources, {n1} bright-inside pairs, {n2} bright-outside pairs; samples {samples}', flush=True)


def _select(pairs):
    """~3 pointings near each limit + 1 control; distinct pointings; pointings 60 and 29 (part 1) excluded."""
    used, out = {60, 29}, []
    bright_in = {}
    for p in pairs:
        if p['pb10'] >= 0.1 and p['S_app_mJy']:
            bright_in[p['pointing']] = max(bright_in.get(p['pointing'], 0), p['S_app_mJy'])
    for tgt in (4.0, 2.0, 1.0):
        c = sorted([p for p in pairs if p['pb10'] >= 0.1 and p['S_app_mJy'] and p['pointing'] not in used
                    and abs(bright_in[p['pointing']] - p['S_app_mJy']) < 1e-9], key=lambda p: abs(np.log(p['S_app_mJy'] / tgt)))
        if c:
            out.append({'pointing': c[0]['pointing'], 'type': 'inside', 'source': c[0]['source'], 'S_app_mJy': c[0]['S_app_mJy'], 'target_mJy': tgt}); used.add(c[0]['pointing'])
    for tgt in (0.6, 0.3, 0.15):
        c = sorted([p for p in pairs if p['pb10'] < 0.1 and p['S_app_mJy'] and p['pointing'] not in used and bright_in.get(p['pointing'], 0) < 1.0],
                   key=lambda p: abs(np.log(p['S_app_mJy'] / tgt)))
        if c:
            out.append({'pointing': c[0]['pointing'], 'type': 'outside', 'source': c[0]['source'], 'S_app_mJy': c[0]['S_app_mJy'], 'target_mJy': tgt}); used.add(c[0]['pointing'])
    quiet = [p for p in range(2, 69) if p not in used and bright_in.get(p, 0) < 0.5
             and not any(q['pointing'] == p and q['pb10'] < 0.1 and (q['S_app_mJy'] or 0) >= 0.1 for q in pairs)]
    if quiet:
        out.append({'pointing': quiet[len(quiet) // 2], 'type': 'control', 'source': None, 'S_app_mJy': None, 'target_mJy': None})
    return out


def _census_fig(srcs, pairs, pts):
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(9, 10))
    for p, c in pts.items():
        k = [q['class'] for q in pairs if q['pointing'] == p]
        col = 'C3' if any(x.startswith('bright inside') for x in k) else 'C1' if any(x.startswith('bright outside') for x in k) else '0.7'
        ax.add_patch(plt.Circle(c, 2.1 / 60 / np.cos(np.radians(c[1])), fill=False, color=col, lw=1.2)); ax.text(c[0], c[1], str(p), fontsize=6, ha='center', va='center')
    for s in srcs:
        ax.plot(s['ra'], s['dec'], '*', color='m' if s['id'] in SRC else 'C0', ms=10 if s['id'] in SRC else 5)
        if s['id'] in SRC:
            ax.text(s['ra'], s['dec'] + 0.01, s['id'], color='m', fontsize=9)
    ax.set_xlim(max(c[0] for c in pts.values()) + 0.1, min(c[0] for c in pts.values()) - 0.1); ax.set_aspect(1 / np.cos(np.radians(41.2)))
    ax.set_title('M2 census: red = pointing with a bright source inside its imaged area (S_app >= 2 mJy),\n'
                 'orange = a bright source outside its imaged area (S_app >= 0.2 mJy); stars = sources >= 1 mJy', fontsize=9)
    ax.set_xlabel('RA (deg)'); ax.set_ylabel('Dec (deg)'); fig.tight_layout()
    for d in ASSETS:
        fig.savefig(os.path.join(d, 'v3_M2_census.png'), dpi=110)
    plt.close(fig)


# ---------------- M2.3 R0 images of the samples ----------------
def _r0_mask(pointing):
    """1296 x 0.5" cut of the mosaic mask, centred on the v2 pixel nearest the pointing centre (as part 1 mask0)."""
    from astropy.io import fits
    from astropy.wcs import WCS
    from casatools import image, coordsys
    h = fits.getheader(os.path.join(W, 'mask_mosaic.fits')); m = np.squeeze(fits.getdata(os.path.join(W, 'mask_mosaic.fits'))); w = WCS(h).celestial
    ra, de = pointings()[int(pointing)]; xc, yc = [int(round(float(v))) for v in w.world_to_pixel_values(ra, de)]; N = 1296
    g = (slice(yc - N // 2, yc + N // 2), slice(xc - N // 2, xc + N // 2))
    rac, dec_ = [float(v) for v in w.pixel_to_world_values(xc, yc)]
    cut = np.zeros((N, N), np.float32); src = m[max(g[0].start, 0):g[0].stop, max(g[1].start, 0):g[1].stop]
    cut[max(-g[0].start, 0):max(-g[0].start, 0) + src.shape[0], max(-g[1].start, 0):max(-g[1].start, 0) + src.shape[1]] = src
    p = os.path.join(W, 'r0', f'mask_p{int(pointing):02d}.im'); os.makedirs(os.path.dirname(p), exist_ok=True); shutil.rmtree(p, ignore_errors=True)
    cs = coordsys().newcoordsys(direction=True, spectral=True, stokes=['I'])                     # as part 1 mask0 (e2e.py)
    cs.setreferencepixel([N // 2, N // 2], 'direction'); cs.setunits(['rad', 'rad'], 'direction')
    cs.setreferencevalue([np.radians(rac), np.radians(dec_)], 'direction')
    cs.setincrement([-np.radians(0.5 / 3600), np.radians(0.5 / 3600)], 'direction'); cs.setreferencevalue([1e10], 'spectral')
    ia = image(); ia.fromshape(p, [N, N, 1, 1], csys=cs.torecord(), overwrite=True); ia.putchunk(cut.T[:, :, None, None]); ia.close()
    pc = f"J2000 {rac:.8f}deg {dec_:.8f}deg"
    return p, pc, float(cut.sum())


def r0(pointing):
    from casatasks import tclean
    mk, pc, npx = _r0_mask(pointing); n = os.path.join(W, 'r0', f'R0_p{int(pointing):02d}')
    for x in glob.glob(n + '.*'):
        shutil.rmtree(x, ignore_errors=True)
    c = dict(vis=MMS, field=str(fieldmap()[int(pointing)]), imagename=n, datacolumn='data', imsize=1296, cell='0.5arcsec', phasecenter=pc,
             reffreq='10GHz', gridder='standard', pblimit=0.1, weighting='natural', uvrange='<3250m', specmode='mfs', deconvolver='mtmfs', nterms=2,
             scales=[0, 4, 13], niter=100000, nsigma=3.0, usemask='user', mask=mk, pbcor=True, savemodel='none', parallel=True)
    show('tclean', c); t0 = time.time(); r = tclean(**c)
    jsave(f'M2_r0/p{int(pointing):02d}_call.json', {'call': c, 'mask_pixels': npx, 'wall_min': (time.time() - t0) / 60,
                                                     'stop': (r or {}).get('stopDescription') if isinstance(r, dict) else None})
    print(f'M2 r0 p{pointing} done in {(time.time() - t0) / 60:.1f} min', flush=True)


def r0score(pointing):
    from casatasks import exportfits
    p = int(pointing); n = os.path.join(W, 'r0', f'R0_p{p:02d}'); cen = jload('M2_census.json'); s = next(x for x in cen['samples'] if x['pointing'] == p)
    I, cs = _img(n + '.image.tt0'); R, _ = _img(n + '.residual.tt0'); V, _ = _img(n + '.residual.tt0', True); K, _ = _img(n + '.mask')
    yy, xx = np.indices(R.shape); ok = np.isfinite(R) & (R != 0) & V
    out = {'sample': s}
    mad = lambda v: float(1.4826 * np.median(np.abs(v - np.median(v))))
    out['rms_imaged_area_uJy'] = 1e6 * mad(R[ok & (K < 0.5)]); out['max_abs_res_outside_mask_uJy'] = 1e6 * float(np.abs(R[ok & (K < 0.5)]).max())
    psf = jload('M1_psf_pointings.json')['per_pointing'].get(str(p), {}).get('cut', {})
    out['noise_rel_p60'] = psf.get('noise_rel_p60_cut')
    if s['type'] == 'inside':
        src = next(x for x in cen['sources'] if x['id'] == s['source']); px = _pix(cs, src['ra'], src['dec'])
        r = np.hypot(xx - px[0], yy - px[1]) * 0.5; out['scores'] = img_scores.image_scores(I, R, K, V, r, px)
    elif s['type'] == 'outside':
        src = next(x for x in cen['sources'] if x['id'] == s['source']); c0 = cs.referencevalue()['numeric']
        th = np.radians(pa_deg((np.degrees(c0[0]), np.degrees(c0[1])), (src['ra'], src['dec'])))
        dx, dy = xx - R.shape[1] / 2, yy - R.shape[0] / 2; facing = (-dx * np.sin(th) + dy * np.cos(th)) > 0      # RA increases to the left
        out['rms_half_facing_uJy'] = 1e6 * mad(R[ok & (K < 0.5) & facing]); out['rms_half_away_uJy'] = 1e6 * mad(R[ok & (K < 0.5) & ~facing])
        out['pa_to_source_deg'] = float(np.degrees(th) % 360)
    jsave(f'M2_r0/p{p:02d}_scores.json', out)
    os.makedirs(PROD, exist_ok=True)
    for ext in ('image.tt0', 'image.tt0.pbcor', 'model.tt0', 'residual.tt0', 'mask', 'pb.tt0'):
        if os.path.isdir(f'{n}.{ext}'):
            exportfits(imagename=f'{n}.{ext}', fitsimage=os.path.join(PROD, f'R0_p{p:02d}.{ext}.fits'), overwrite=True)
    print(f"M2 r0score p{p} done: {json.dumps({k: v for k, v in out.items() if k != 'sample'}, default=float)[:400]}", flush=True)


def summary():
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    cen = jload('M2_census.json'); res = []
    for s in cen['samples']:
        f = os.path.join(QA, 'M2_r0', f"p{s['pointing']:02d}_scores.json")
        if os.path.exists(f):
            res.append(json.load(open(f)))
    jsave('M2_summary.json', {'samples': res})
    n = len(res); fig, ax = plt.subplots(1, max(n, 1), figsize=(4.2 * max(n, 1), 4.6))
    ax = np.atleast_1d(ax)
    for a, r in zip(ax, res):
        p = r['sample']['pointing']; R, _ = _img(os.path.join(W, 'r0', f'R0_p{p:02d}.residual.tt0'))
        a.imshow(R * 1e6, origin='lower', cmap='RdBu_r', vmin=-40, vmax=40); a.set_xticks([]); a.set_yticks([])
        t = r['sample']; lab = f"p{p} {t['type']}" + (f": {t['source']} {t['S_app_mJy']:.2f} mJy" if t['source'] else '')
        sc = r.get('scores'); lab += f"\nrms {r['rms_imaged_area_uJy']:.1f} uJy/b" + (f", ring {sc['ring_ratio']:.2f}, max {sc['max_abs_res_sigma']:.1f}σ" if sc else '')
        a.set_title(lab, fontsize=8)
    fig.suptitle('M2 R0 residuals (tt0, ±40 µJy/beam) of the sample pointings', fontsize=10); fig.tight_layout()
    for d in ASSETS:
        fig.savefig(os.path.join(d, 'v3_M2_r0.png'), dpi=100)
    print(f'M2 summary done: {n} samples', flush=True)


# ---------------- M2.0b external candidates on the wide dirty images (user request 2026-11-13) ----------------
def extfig():
    """For each external candidate (qa/M2_wide.json): the wide dirty images (b95, no PB correction) of the two pointings with the highest
    S/N detection that is not tagged as a sidelobe, with the candidate, the imaged-area edge (PB 0.1 at 10 GHz) and the known bright sources
    marked, plus 2' zooms. FITS of these images and a DS9 region file go to products/m2/wide/."""
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    from matplotlib.patches import Circle
    from casatasks import exportfits
    wsum = jload('M2_wide.json'); ext = wsum['external_sources']; r_in = 3.8                       # 'inside' radius used by widesum
    out = os.path.join(PROD, 'wide'); os.makedirs(out, exist_ok=True)
    fig, axs = plt.subplots(len(ext), 4, figsize=(17, 4.3 * len(ext))); axs = np.atleast_2d(axs); rows = []
    for i, c in enumerate(ext):
        best = {}
        for d in sorted(c['dets'], key=lambda d: (d['sidelobe_of'] is not None, -d['snr'])):
            if d['blk'] == 'b95' and d['pointing'] not in best:
                best[d['pointing']] = d
        sel = list(best.values())[:2]
        for j, d in enumerate(sel):
            f = os.path.join(W, 'wide', f"p{d['pointing']:02d}_b95.image"); I, cs = _img(f)
            sig = 1.4826 * np.median(np.abs(I - np.median(I))); x, y = _pix(cs, c['ra'], c['dec']); c0 = (I.shape[1] - 1) / 2
            fits = os.path.join(out, f"wide_p{d['pointing']:02d}_b95.image.fits")
            if not os.path.exists(fits):
                exportfits(imagename=f, fitsimage=fits, overwrite=True)
            ax = axs[i, j]; ext_ = [-(c0 + .5) / 60, (I.shape[1] - c0 - .5) / 60] * 2   # arcmin offsets, east to the left
            ax.imshow(I / sig, origin='lower', cmap='gray_r', vmin=-4, vmax=12, extent=[ext_[1], ext_[0], ext_[2], ext_[3]])
            off = lambda px, py: (-(px - c0) / 60, (py - c0) / 60)
            ax.add_patch(Circle((0, 0), r_in, fill=False, ls='--', color='tab:blue', lw=1))
            ax.add_patch(Circle(off(x, y), 0.5, fill=False, color='red', lw=1.5))
            ax.annotate(f"cand. {i + 1}\n{1e6 * d['peak']:.0f} uJy/beam, {d['snr']:.0f} sigma\nr = {d['r_arcmin']:.1f}'", off(x, y), xytext=(0, 12),
                        textcoords='offset points', color='red', ha='center', va='bottom', fontsize=8)
            for k, v in SRC.items():
                sx, sy = _pix(cs, *v)
                if 0 <= sx < I.shape[1] and 0 <= sy < I.shape[0]:
                    ax.plot(*off(sx, sy), 'x', color='tab:orange', ms=8); ax.annotate(k, off(sx, sy), xytext=(5, 5), textcoords='offset points', color='tab:orange')
            ax.set_title(f"pointing {d['pointing']}, wide dirty, 9.5 GHz block\nsigma = {1e6 * sig:.1f} uJy/beam (whole image)", fontsize=9)
            ax.set_xlabel("RA offset (')"); ax.set_ylabel("Dec offset (')")
            z = axs[i, 2 + j]; b = 60; xi, yi = int(round(x)), int(round(y))
            cut = I[max(yi - b, 0):yi + b + 1, max(xi - b, 0):xi + b + 1]
            z.imshow(cut / sig, origin='lower', cmap='gray_r', vmin=-4, vmax=12, extent=[1, -1, -1, 1])
            z.add_patch(Circle((0, 0), 5 / 60, fill=False, color='red', lw=1)); z.set_title(f"cand. {i + 1}, zoom 2' x 2', pointing {d['pointing']}", fontsize=9)
            z.set_xlabel("RA offset (')")
            rows.append({'candidate': i + 1, 'ra': c['ra'], 'dec': c['dec'], 'pointing': d['pointing'], 'peak_uJy': 1e6 * d['peak'], 'snr': d['snr'],
                         'r_arcmin': d['r_arcmin'], 'sigma_uJy': 1e6 * sig, 'fits': os.path.relpath(fits, v3lib.ROOT)})
    fig.suptitle("M2 external candidates on the wide dirty images (grey: S/N -4..12; blue dashed: imaged-area edge r = 3.8'; red: candidate; orange: S20/A/B/S5)", fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    for d in ASSETS:
        fig.savefig(os.path.join(d, 'v3_M2_ext.png'), dpi=90)
    fig.savefig(os.path.join(PROD, 'M2_external_candidates.png'), dpi=110)
    reg = ['# Region file format: DS9 version 4.1', 'fk5']
    reg += [f"circle({c['ra']:.6f},{c['dec']:.6f},10\") # color=red text={{cand{i + 1}}}" for i, c in enumerate(ext)]
    reg += [f"point({v[0]:.6f},{v[1]:.6f}) # point=x color=orange text={{{k}}}" for k, v in SRC.items()]
    open(os.path.join(out, 'M2_external_candidates.reg'), 'w').write('\n'.join(reg) + '\n')
    jsave('M2_extfig.json', {'rows': rows, 'region_file': 'products/m2/wide/M2_external_candidates.reg'})
    for r in rows:
        print(r, flush=True)


if __name__ == '__main__':
    a = sys.argv[sys.argv.index(next(x for x in sys.argv if x.endswith('m2.py'))) + 1:]
    {'wide': wide, 'widesum': widesum, 'mask': mask, 'census': census, 'r0': r0, 'r0score': r0score, 'summary': summary, 'extfig': extfig}[a[0]](*a[1:])
