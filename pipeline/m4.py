"""M4: the full mosaic, end-to-end (docs/specs/2026-11-15-m4-e2e-design.md). Imaging, self-cal and peel stages on the M4 9 s MMS.
The validated M2 / M3 / M3.5 code is reused with its module paths pointed at M4 (patched below); every input is internal (the pipeline MSs via
m4data.py, the scripts, pipeline/m4_config.json). One MMS holds all 67 pointings; self-cal runs per region:
  region = core pointings (each pointing is core in exactly one region) + a ring of neighbours for the model; a region's solutions are written
  only for its core pointings; images of different regions run in parallel (read-only on the MMS), writes to the MMS run one region at a time.
Bootstrap (replaces M2's use of the v2 products and part 1's masks / models):
  regions   partition -> qa/M4/M4_regions.json
  i0 <r>    R0 joint image of region r from DATA with auto-multithresh (no external mask)            [mpicasa]
  sources   compact sources with PB-corrected peak >= 1 mJy in the I0 region images (+ B from the config) -> qa/M4/M4_sources.json
  pbprof    CASA's VLA PB profile (b95 / b115 blocks) from one pointing's .pb image -> qa/M4/M2_wide.json['pb_profile']
  wide <p> <blk>, widesum   M2.0 wide dirty images and measured responses (m2.wide / m2.widesum with the M4 sources)
  census    M2 census (pairs, classes) from the M4 sources and responses -> qa/M4/M2_census.json
  mask <tag>  M2's mask rule on the region images <tag> stitched onto the mosaic grid; within 4' of S20 / A only the central 8" of the source
              (v2 decision 9: M2 used part 1's masks there; faint real sources near S20 / A are added after self-cal by the mask-additions rule)
              -> <work>/M4/m2/mask_mosaic.fits, qa/M4/M4_mask_<tag>.json
Usage: $PY -I m4.py <stage> [args]   or   mpicasa -n N casa -c m4.py i0 <region>"""
import os, sys, json, glob, time, shutil
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) if '__file__' in dir() else os.environ['REL_PIPE'])
import numpy as np
import v3lib, m2, m3, m3lib, cfg

CFG = cfg.m4_config()                                               # release: from config/m31_xband.toml
# Run label (2026-11-19): 'M4' = the run that made F1; 'M4g' = the gated rerun from R1 (term t-m4g; user 2026-11-19 "Go with option A, the gated
# rerun"), set by the driver run_m4g.sh through the environment. Every folder of a run carries its label, so M4g never writes into M4's folders.
RUN = os.environ.get('M4_RUN', 'M4'); assert RUN in ('M4', 'M4g'), RUN
QA4 = os.path.join(v3lib.ROOT, 'qa', RUN); SHM4 = os.path.join(v3lib.SHM, RUN); MMS4 = os.path.join(SHM4, 'data', 'm4_9s.mms')
IMG4 = os.path.join(SHM4, 'img'); M2W4 = os.path.join(SHM4, 'm2')
GRID = {'nx': 5000, 'ny': 7200, 'crpix': (2501.0, 3601.0), 'crval': (10.53058333333, 41.07668888889), 'cell_arcsec': 0.5}   # mosaic grid (as M2 / M3)

# ---- point the M2 / M3 modules at M4 (all reads and writes) ----
PROD4 = os.path.join(v3lib.ROOT, 'products', RUN.lower()); FIG4 = os.path.join(PROD4, 'figs')
m2.QA = QA4; m2.W = M2W4; m2.MMS = MMS4; m2.PROD = PROD4; m2.ASSETS = [FIG4]          # M2 / M3 figures and products never overwrite M2 / M3 files
for _d in (QA4, PROD4, FIG4):
    os.makedirs(_d, exist_ok=True)
m3.QA = QA4; m3.MMS = MMS4; m3.W3 = IMG4; m3.POS = {k: tuple(v) for k, v in CFG['sources'].items()}
m3.ams = lambda a: MMS4


def regions_load():
    return json.load(open(os.path.join(QA4, 'M4_regions.json')))['regions']


def _apply_regions():
    if not os.path.exists(os.path.join(QA4, 'M4_regions.json')):
        return
    R = regions_load()
    m3.AREAS = {k: {'pointings': v['image'], 'core': v['core'], 'centre_px': tuple(v['centre_px']), 'imsize': v['imsize']} for k, v in R.items()}

    def cal_fields(a, tags):
        fm = m2.fieldmap(); P = list(m3.AREAS[a]['core'])
        for t in tags:
            if t in m3.TAG_POINTINGS:
                P = [p for p in m3.TAG_POINTINGS[t].get(a, []) if p in P]
        return [fm[p] for p in P]
    m3.cal_fields = cal_fields


_apply_regions()
_grid_m3 = m3._grid


def _grid(a, write=True):
    """m3._grid, but before the first M4 mask exists (I0 bootstrap) the phase centre comes from the mosaic grid and no mask is used"""
    if os.path.exists(os.path.join(M2W4, 'mask_mosaic.fits')):
        return _grid_m3(a, write)
    from astropy.wcs import WCS
    w = WCS(naxis=2); w.wcs.crpix = GRID['crpix']; w.wcs.crval = GRID['crval']; w.wcs.cdelt = [-GRID['cell_arcsec'] / 3600, GRID['cell_arcsec'] / 3600]; w.wcs.ctype = ['RA---SIN', 'DEC--SIN']
    xc, yc = m3.AREAS[a]['centre_px']; rac, dec_ = [float(v) for v in w.pixel_to_world_values(xc, yc)]
    assert not write, 'no M4 mask yet'
    return '', f"J2000 {rac:.8f}deg {dec_:.8f}deg", 0.0


m3._grid = _grid


def _off(c, p):
    return np.array([(p[0] - c[0]) * np.cos(np.radians(c[1])) * 60, (p[1] - c[1]) * 60])         # arcmin east, north


def _nice(n):
    """smallest size >= n of the form 2^a 3^b 5^c with an even result (tclean prefers them)"""
    m = int(np.ceil(n / 2.0)) * 2
    while True:
        k = m
        for f in (2, 3, 5):
            while k % f == 0:
                k //= f
        if k == 1:
            return m
        m += 2


def regions():
    """k regions by position: farthest-point seeds from pointing 60, nearest-seed assignment, 10 Lloyd iterations (deterministic);
    the S20 core (60, 68, 59, 56, 67) and the A core (29, 33) are forced into one region each (named s20 / a, the M3 names);
    image set = core + every pointing within RING arcmin of a core pointing; region grid = bounding box + 4.2' on the mosaic grid"""
    K, RING = CFG.get('regions_k', 6), CFG.get('ring_arcmin', 7.5)
    pts = m2.pointings(); P = sorted(pts); c0 = pts[60]; X = np.array([_off(c0, pts[p]) for p in P])
    seeds = [P.index(60)]
    while len(seeds) < K:
        d = np.min([np.hypot(*(X - X[s]).T) for s in seeds], axis=0); seeds.append(int(np.argmax(d)))
    C = X[seeds].copy()
    for _ in range(10):
        lab = np.argmin([np.hypot(*(X - c).T) for c in C], axis=0)
        C = np.array([X[lab == k].mean(axis=0) if (lab == k).any() else C[k] for k in range(K)])
    lab = np.argmin([np.hypot(*(X - c).T) for c in C], axis=0)
    for grp in ([60, 68, 59, 56, 67], [29, 33]):
        k = lab[P.index(grp[0])]
        for p in grp:
            lab[P.index(p)] = k
    names = {}
    for k in range(K):
        mem = [P[i] for i in range(len(P)) if lab[i] == k]
        names[k] = 's20' if 60 in mem else 'a' if 29 in mem else None
    rest = sorted([k for k in range(K) if names[k] is None], key=lambda k: -C[k][1])
    for i, k in enumerate(rest):
        names[k] = f'r{i + 3}'
    from astropy.wcs import WCS
    w = WCS(naxis=2); w.wcs.crpix = GRID['crpix']; w.wcs.crval = GRID['crval']; w.wcs.cdelt = [-GRID['cell_arcsec'] / 3600, GRID['cell_arcsec'] / 3600]; w.wcs.ctype = ['RA---SIN', 'DEC--SIN']
    out = {}
    for k in range(K):
        core = [P[i] for i in range(len(P)) if lab[i] == k]
        img = sorted({q for q in P for p in core if np.hypot(*(_off(pts[p], pts[q]))) <= RING})
        xy = np.array([w.world_to_pixel_values(*pts[q]) for q in img]); m = 4.2 * 120
        x0, x1 = xy[:, 0].min() - m, xy[:, 0].max() + m; y0, y1 = xy[:, 1].min() - m, xy[:, 1].max() + m
        out[names[k]] = {'core': core, 'image': img, 'centre_px': [int(round((x0 + x1) / 2)), int(round((y0 + y1) / 2))], 'imsize': [_nice(x1 - x0), _nice(y1 - y0)]}
    assert sorted(p for v in out.values() for p in v['core']) == P, 'every pointing must be core in exactly one region'
    cfg.check_regions(out)
    json.dump({'rule': regions.__doc__, 'k': K, 'ring_arcmin': RING, 'grid': GRID, 'regions': out}, open(os.path.join(QA4, 'M4_regions.json'), 'w'), indent=1)
    for k, v in sorted(out.items()):
        print(f"M4 region {k}: {len(v['core'])} core {v['core']}, {len(v['image'])} imaged, imsize {v['imsize']}", flush=True)
    print('M4 regions done', flush=True)


def i0(a):
    """R0 joint image of region a from DATA with tclean's auto-multithresh (no external mask), same gridding as M3"""
    from casatasks import tclean
    c, _ = m3._img_call(a, 'I0', write_mask=False, datacolumn='data', usemask='auto-multithresh', mask='', sidelobethreshold=2.0, noisethreshold=4.25,
                        lownoisethreshold=1.5, minbeamfrac=0.3, negativethreshold=0.0, growiterations=75, nsigma=3.0)
    for x in glob.glob(c['imagename'] + '.*'):
        shutil.rmtree(x, ignore_errors=True)
    m2.show('tclean', c); t0 = time.time(); r = tclean(**c)
    m2.jsave(f'M4_img/{a}_I0.json', {'call': c, 'wall_min': (time.time() - t0) / 60})
    print(f'M4 i0 {a} done in {(time.time() - t0) / 60:.1f} min', flush=True)


def _stitch(tag, ext):
    """region images <r>_<tag>.<ext> placed on the mosaic grid (largest PB wins where regions overlap) -> (array ny x nx, header WCS)"""
    out = np.full((GRID['ny'], GRID['nx']), np.nan, np.float32); best = np.zeros_like(out)
    for a, v in regions_load().items():
        f = os.path.join(IMG4, f'{a}_{tag}.{ext}')
        if not os.path.isdir(f):
            continue
        I, _ = m2._img(f); P, _ = m2._img(os.path.join(IMG4, f'{a}_{tag}.pb.tt0'))
        nx, ny = v['imsize']; x0 = v['centre_px'][0] - nx // 2; y0 = v['centre_px'][1] - ny // 2
        ys, xs = slice(max(y0, 0), min(y0 + ny, GRID['ny'])), slice(max(x0, 0), min(x0 + nx, GRID['nx']))
        sub = I[ys.start - y0:ys.stop - y0, xs.start - x0:xs.stop - x0]; pb = np.nan_to_num(P[ys.start - y0:ys.stop - y0, xs.start - x0:xs.stop - x0])
        take = pb > best[ys, xs]; out[ys, xs] = np.where(take, sub, out[ys, xs]); best[ys, xs] = np.where(take, pb, best[ys, xs])
    return out, best


def sources(tag='I0'):
    """M2's census source rule on the M4 images: compact sources (islands >= 0.1 mJy/beam) with PB-corrected peak >= 1 mJy"""
    from scipy import ndimage as nd
    from astropy.wcs import WCS
    I, pb = _stitch(tag, 'image.tt0'); Pc = np.where(pb >= 0.1, I / np.maximum(pb, 1e-3), np.nan)
    w = WCS(naxis=2); w.wcs.crpix = GRID['crpix']; w.wcs.crval = GRID['crval']; w.wcs.cdelt = [-GRID['cell_arcsec'] / 3600, GRID['cell_arcsec'] / 3600]; w.wcs.ctype = ['RA---SIN', 'DEC--SIN']
    lab, n = nd.label(np.nan_to_num(I) >= 1e-4); out = []
    for i, sl in enumerate(nd.find_objects(lab), 1):
        sub = np.where(lab[sl] == i, np.nan_to_num(Pc[sl]), -np.inf); j = np.unravel_index(np.argmax(sub), sub.shape)
        if sub[j] >= 1e-3:
            y, x = j[0] + sl[0].start, j[1] + sl[1].start; ra, de = w.pixel_to_world_values(x, y)
            out.append({'id': f'm4_{float(ra):.4f}_{float(de):+.4f}', 'ra': float(ra), 'dec': float(de), 'flux10': float(sub[j]), 'alpha': None})
    for s in out:
        for k, v in m2.SRC.items():
            if m2.sep_arcmin((s['ra'], s['dec']), v) * 60 < 5:
                s['id'] = k
    out = sorted(out, key=lambda s: -s['flux10'])
    m2.jsave('M4_sources.json', {'rule': sources.__doc__, 'tag': tag, 'sources': out})
    print(f"M4 sources done: {len(out)} with peak >= 1 mJy: " + ', '.join(f"{s['id']} {1e3 * s['flux10']:.1f}" for s in out[:12]), flush=True)


def pbprof():
    """CASA's VLA PB profile at the two wide blocks from a small tclean of pointing 60 (as M2 widesum: median per 0.1' ring)"""
    from casatasks import tclean
    fm = m2.fieldmap(); d = os.path.join(M2W4, 'pbprof'); os.makedirs(d, exist_ok=True); prof = {}
    for blk, spw in (('b95', '8~15'), ('b115', '24~31')):
        n = os.path.join(d, f'p60_{blk}')
        for x in glob.glob(n + '.*'):
            shutil.rmtree(x, ignore_errors=True)
        tclean(vis=MMS4, field=str(fm[60]), spw=spw, imagename=n, imsize=800, cell='1arcsec', specmode='mfs', gridder='standard', pblimit=-0.01,
               niter=0, weighting='natural', uvrange='<3250m')
        PB, _ = m2._img(n + '.pb'); yy, xx = np.indices(PB.shape); c = (PB.shape[1] - 1) / 2, (PB.shape[0] - 1) / 2; r = np.hypot(xx - c[0], yy - c[1]) / 60.0
        prof[blk] = [[float(a), float(np.median(PB[(r >= a) & (r < a + 0.1)]))] for a in np.arange(0, 6, 0.1)]
    p = os.path.join(QA4, 'M2_wide.json'); d0 = json.load(open(p)) if os.path.exists(p) else {}
    d0['pb_profile'] = prof; json.dump(d0, open(p, 'w'), indent=1)
    print(f"M4 pbprof done: PB(3') b95 {np.interp(3.0, *np.array(prof['b95']).T):.3f}, b115 {np.interp(3.0, *np.array(prof['b115']).T):.3f}", flush=True)


def _known():
    s = json.load(open(os.path.join(QA4, 'M4_sources.json')))['sources']
    return [x for x in s]


m2._bright_v2_sources = lambda fmin: [x for x in _known() if x['flux10'] >= fmin] if os.path.exists(os.path.join(QA4, 'M4_sources.json')) else []


def widesum():
    """m2.widesum keeps the pb_profile it computes from the wide images; the M4 pbprof profile is kept as the reference"""
    p = os.path.join(QA4, 'M2_wide.json'); keep = json.load(open(p))['pb_profile']
    m2.widesum(); d = json.load(open(p)); d['pb_profile_wide'] = d['pb_profile']; d['pb_profile'] = keep; json.dump(d, open(p, 'w'), indent=1)
    print('M4 widesum done', flush=True)


def census():
    m2.census(); print('M4 census done', flush=True)


def mask(tag):
    """M2's mask rule on the stitched region images <tag> (image, model, residual); within 4' of S20 / A only the central 8" of the source
    (M2's rule leaves that zone to part 1's masks, which M4 does not read)"""
    from astropy.io import fits
    I, pb = _stitch(tag, 'image.tt0'); M, _ = _stitch(tag, 'model.tt0'); R, _ = _stitch(tag, 'residual.tt0')
    hdr = fits.Header(); hdr['NAXIS'] = 2; hdr['NAXIS1'] = GRID['nx']; hdr['NAXIS2'] = GRID['ny']
    for i, (ct, cr, cv, cd) in enumerate((('RA---SIN', GRID['crpix'][0], GRID['crval'][0], -GRID['cell_arcsec'] / 3600), ('DEC--SIN', GRID['crpix'][1], GRID['crval'][1], GRID['cell_arcsec'] / 3600)), 1):
        hdr[f'CTYPE{i}'] = ct; hdr[f'CRPIX{i}'] = cr; hdr[f'CRVAL{i}'] = cv; hdr[f'CDELT{i}'] = cd; hdr[f'CUNIT{i}'] = 'deg'
    hdr['EQUINOX'] = 2000.0; hdr['RADESYS'] = 'FK5'
    from casatools import image
    a0 = sorted(regions_load())[0]; ia = image(); ia.open(os.path.join(IMG4, f'{a0}_{tag}.image.tt0')); b = ia.restoringbeam(); ia.close()
    hdr['BMAJ'] = b['major']['value'] / 3600; hdr['BMIN'] = b['minor']['value'] / 3600
    os.makedirs(M2W4, exist_ok=True)
    for arr, n in ((I, 'image'), (M, 'model'), (R, 'residual')):
        fits.PrimaryHDU(np.nan_to_num(arr).astype(np.float32), header=hdr).writeto(os.path.join(M2W4, f'stitch_{tag}.{n}.fits'), overwrite=True)
    m2._v2 = lambda name: (lambda d, h: (d, h))(*[np.squeeze(fits.getdata(os.path.join(M2W4, f"stitch_{tag}.{name.split('.')[0]}.fits"))),
                                                   fits.getheader(os.path.join(M2W4, f"stitch_{tag}.{name.split('.')[0]}.fits"))])
    cen = {k: m2.SRC[k] for k in ('S20', 'A')}
    m2.PART1_MASK = {}                                                    # no part 1 masks: built below from the central 8"
    m2.ZONE_RULES = True                                                  # 2026-11-16: within 4' of S20 / A the outside rules, not "part 1 mask used" (sources there were left unmasked)
    m2.mask()
    f = os.path.join(M2W4, 'mask_mosaic.fits'); d = fits.getdata(f); h = fits.getheader(f); k = np.squeeze(d).astype(bool)
    from astropy.wcs import WCS
    w = WCS(h).celestial; yy, xx = np.indices(k.shape); add = {}
    for s, v in cen.items():
        x, y = w.world_to_pixel_values(*v); disc = np.hypot(xx - x, yy - y) <= 8 / GRID['cell_arcsec']; k |= disc; add[s] = int(disc.sum())
    fits.PrimaryHDU(k.astype(np.float32).reshape(d.shape), header=h).writeto(f, overwrite=True)
    st = m2.jload('M2_mask.json'); st.update(m4_tag=tag, m4_central_8arcsec_px=add); m2.jsave(f'M4_mask_{tag}.json', st)
    print(f"M4 mask {tag} done: {st['n_kept']} islands kept of {st['n_islands']}, {int(k.sum())} px (central 8\" of S20 / A: {add})", flush=True)


# ---------------- self-cal and peel stages (M3 code on regions) ----------------
_sm = os.environ.get('M3_SRCMODEL', 'I0')                         # M4's own source models: I0 for the M3.2-type fits, the R5 image for M3.4
cfg.apply(m3, IMG4, _sm)                                           # release: self-cal calls, chain sources, models from the config (phase early / late)
_pairs_m3 = m3.pairs


def _pairs(a):
    """M3's bright-outside pairs, restricted to the region's CORE pointings (a pointing is in several image sets) and without the pairs where the
    source is in the joint model and CASA's PB > 0.01 at 8 GHz (M3.2 lesson: S20 in 56 / 67, A in 33 must not be subtracted)"""
    prof = m2.jload('M2_wide.json')['pb_profile']; pts = m2.pointings(); core = set(m3.AREAS[a]['core'])
    return [(p, s_, S) for p, s_, S in _pairs_m3(a) if p in core and not (s_ in ('S20', 'A') and m2._pb10(prof, m2.sep_arcmin(m3.POS[s_], pts[p]), 8.0) > 0.01)]


m3.pairs = _pairs
for _r in (regions_load() if os.path.exists(os.path.join(QA4, 'M4_regions.json')) else {}):
    m3.INSIDE.setdefault(_r, [])


def predcore(a, tag, sub, kind='field'):
    """m3.predictone restricted to the region's core fields present in this sub-MS (other regions' rows are not touched)"""
    from casatools import table
    from casatasks import tclean
    fm = m2.fieldmap(); core = {fm[p] for p in m3.AREAS[a]['core']}
    tb = table(); tb.open(sub); have = set(np.unique(tb.getcol('FIELD_ID')).tolist()); tb.close(); sel = sorted(core & have)
    if not sel:
        print(f'M3 predictone {a} {tag} {os.path.basename(sub)} done: no core field', flush=True); return
    d = os.path.join(IMG4, f'pred_{a}_{tag}_{kind}'); os.makedirs(d, exist_ok=True); k = os.path.basename(sub).split('.')[-2]
    c, _ = m3._img_call(a, f'pred_{tag}', write_mask=False, vis=sub, field=','.join(map(str, sel)), niter=0, calcres=False, calcpsf=False, usemask='pb', mask='',
                        savemodel='modelcolumn', parallel=False, pbcor=False, startmodel=[os.path.join(IMG4, f'{a}_{tag}_{kind}.model.tt{i}') for i in (0, 1)])
    c['imagename'] = os.path.join(d, f'p{k}')
    for x in glob.glob(c['imagename'] + '.*'):
        shutil.rmtree(x, ignore_errors=True)
    t0 = time.time(); tclean(**c); print(f'M3 predictone {a} {tag} {k} done in {(time.time() - t0) / 60:.1f} min (fields {sel})', flush=True)


def predcheck(a, tag):
    """every sampled row of the region's core fields within 3250 m must hold a predicted model (not the initial 1)"""
    from casatools import table
    fm = m2.fieldmap(); core = {fm[p] for p in m3.AREAS[a]['core']}; tb = table(); n_in = n_unit = 0
    for s_ in sorted(glob.glob(os.path.join(MMS4, 'SUBMSS', '*.ms'))):
        tb.open(s_); F = tb.getcol('FIELD_ID'); idx = np.where(np.isin(F, list(core)))[0]
        for i in idx[np.linspace(0, len(idx) - 1, min(len(idx), 60)).astype(int)] if len(idx) else []:
            u = tb.getcell('UVW', int(i))
            if np.hypot(u[0], u[1]) < 3200 and tb.getcell('ANTENNA1', int(i)) != tb.getcell('ANTENNA2', int(i)):
                n_in += 1; n_unit += bool(np.allclose(tb.getcell('MODEL_DATA', int(i)), 1))
        tb.close()
    out = {'region': a, 'tag': tag, 'rows_sampled': n_in, 'still_initial': n_unit, 'ok': n_unit <= 0.01 * max(n_in, 1)}
    m2.jsave(f'M4_img/{a}_{tag}_predcheck.json', out); print(f'M3 predcheck {a} {tag}: {out}', flush=True); sys.exit(0 if out['ok'] else 3)


def image(a, tag, col='corrected'):
    """joint image of region a (m3.r0 settings, M4 mask)"""
    m3.r0(a, tag, col)


def score(a, tag, ref):
    """per-pointing local rms (core and ring) for every region; for s20 / a the M3 source scores (m3.score)"""
    if a in ('s20', 'a'):
        return m3.score(a, tag, ref)
    import img_scores
    pts = m2.pointings(); out = {'tag': tag, 'ref': ref}
    for t in (ref, tag):
        b = os.path.join(IMG4, f'{a}_{t}'); R, cs = m2._img(b + '.residual.tt0'); K, _ = m2._img(b + '.mask'); P, _ = m2._img(b + '.pb.tt0')
        V = np.isfinite(R) & (R != 0) & (P >= 0.1); yy, xx = np.indices(R.shape); per = {}
        mad = lambda v: float(1.4826 * np.median(np.abs(v - np.median(v))))
        for p in m3.AREAS[a]['pointings']:
            cx, cy = m2._pix(cs, *pts[p]); k = V & (K < 0.5) & (np.hypot(xx - cx, yy - cy) * 0.5 <= 3.8 * 60)
            if k.sum() > 1000:
                per[str(p)] = 1e6 * mad(R[k])
        out[t] = {'rms_core_pointings_uJy': per, 'rms_area_uJy': 1e6 * mad(R[V & (K < 0.5)]), 'source_scores': None}
        print(f"M3 score {a} {t}: rms per pointing {json.dumps({k: round(v, 2) for k, v in per.items()})}; area rms {out[t]['rms_area_uJy']:.2f}", flush=True)
    m2.jsave(f'M3_score_{a}_{tag}.json', out); print(f'M3 score {a} {tag} done', flush=True)


def srcmodels(tag):
    """S20 / A source models (within 10") from the s20 / a region images <tag> -> m3.MODELS for the M3.2 fits"""
    for a in ('s20', 'a'):
        m3.srcmodel(a, tag)
    print(f'M4 srcmodels {tag} done', flush=True)


# peel_b / peel_b2 / mpeel with M4 paths
import peel_b, peel_b2, mpeel
peel_b.W0 = os.path.join(SHM4, 'peelB'); peel_b.ORIG_IS_CURRENT = True; peel_b.REDO_LOG = os.path.join(QA4, 'M4_peelB_allowed.txt')   # peel_b.writeback checks this marker
peel_b2.W0 = os.path.join(SHM4, 'peelB2'); peel_b2.OLD = os.path.join(SHM4, 'peelB', 'p30_peel', 'peel.ms'); mpeel.W0 = os.path.join(SHM4, 'mpeel')


def _calibrate_m4(vis, fid):
    from casatasks import applycal
    tags = ('R1', 'R2')
    c = dict(vis=vis, field=str(fid), gaintable=[m3.tab('a', t) for t in tags], gainfield=['nearest'] * 2, interp=['linear'] * 2,
             calwt=False, applymode='calonly', spwmap=[[0] * 32] * 2)
    m2.show('applycal', c); applycal(**c); return c


peel_b2._calibrate = _calibrate_m4
if RUN != 'M4':
    peel_b2.FIGDIR = FIG4


def bpeel_allow():
    open(peel_b.REDO_LOG, 'w').write('M4: B writeback allowed after the M3.2-type subtraction (marker for peel_b.writeback: redo M3.4 full-g finished)\n')
    print('M4 bpeel_allow done', flush=True)


def maskadd(tprev, tnew):
    """mask additions (replaces M3.5's "also in v2"): compact positive residual peaks >= 5.5 sigma_local in the region images <tnew>, >= 4 sigma
    within 2" in <tprev> (m3lib.persistent_peaks), outside the mask, PB >= 0.2, not within 20" of S20 / A / B -> 3" discs; one list for all
    regions (qa/M4/M3_mask_add_<region>.json, read by m3._grid)"""
    pts = []
    for a in regions_load():
        b0, b1 = os.path.join(IMG4, f'{a}_{tprev}'), os.path.join(IMG4, f'{a}_{tnew}')
        if not (os.path.isdir(b0 + '.residual.tt0') and os.path.isdir(b1 + '.residual.tt0')):
            continue
        R0, cs = m2._img(b0 + '.residual.tt0'); R1, _ = m2._img(b1 + '.residual.tt0'); K, _ = m2._img(b1 + '.mask'); P, _ = m2._img(b1 + '.pb.tt0')
        R0 = np.nan_to_num(R0); R1 = np.nan_to_num(R1); sig = m2._sigma_map(R1)
        ok = np.nan_to_num(P) >= 0.2; yy, xx = np.indices(R1.shape)
        for s_, v in m3.POS.items():
            x, y = m2._pix(cs, *v); ok &= np.hypot(xx - x, yy - y) * 0.5 > 20
        for y, x in m3lib.persistent_peaks(R0, R1, sig, (np.nan_to_num(K) > 0.5) | ~ok):
            ra, de = m2._radec(cs, [x], [y]); pts.append([float(ra[0]), float(de[0]), 3.0, f'{a} {tnew}: {1e6 * R1[y, x]:.1f} uJy ({R1[y, x] / sig[y, x]:.1f} sigma)'])
    uniq = []
    for q in pts:
        if all(m2.sep_arcmin(q[:2], u[:2]) * 60 > 3 for u in uniq):
            uniq.append(q)
    for a in regions_load():
        m2.jsave(f'M3_mask_add_{a}.json', {'rule': maskadd.__doc__, 'tags': [tprev, tnew], 'circles': uniq})
    print(f'M4 maskadd {tprev} {tnew} done: {len(uniq)} discs added', flush=True)


def _area_all():
    m3.AREAS['all'] = {'pointings': list(range(2, 69)), 'core': list(range(2, 69)), 'centre_px': (GRID['nx'] // 2, GRID['ny'] // 2), 'imsize': [GRID['nx'], GRID['ny']]}
    m3.INSIDE.setdefault('all', [])
    circ = []                                                             # mask additions of every region (one list) also for the full mosaic
    for f in glob.glob(os.path.join(QA4, 'M3_mask_add_*.json')):
        if not f.endswith('_all.json'):
            circ = json.load(open(f)).get('circles', circ); break
    m2.jsave('M3_mask_add_all.json', {'rule': 'copy of the region mask additions', 'circles': circ})


def _common_beam(tags=('MP3q', 'MP3', 'MP2e', 'M34m', 'M34')):
    """largest-area restoring beam among the latest region images (user OK 2026-11-15 ~22:40: common beam = the largest beam, no taper).
    The latest image of each region is the first tag in `tags` that exists for it (s20: MP3, a: MP3q, others: M34m).
    2026-11-18 fix: the old loop stopped at the first tag with any image (MP3q: region a only) and so returned a's beam, the smallest."""
    from casatools import image
    ia = image(); best = None
    for r in sorted(regions_load()):
        f = next((x for x in (os.path.join(IMG4, f'{r}_{t}.image.tt0') for t in tags) if os.path.isdir(x)), None)
        if f is None:
            continue
        ia.open(f); b = ia.restoringbeam(); ia.close(); area = b['major']['value'] * b['minor']['value']
        if best is None or area > best[0]:
            best = (area, b['major']['value'], b['minor']['value'], b['positionangle']['value'], os.path.basename(f))
    return best


def final(passno):
    """F1: one joint image of all 67 pointings (CORRECTED, natural, mtmfs 2 terms, flat-noise, uv < 3250 m). Pass 1: M4 mask (compact sources +
    mask additions); pass 2: the same image continued with auto-multithresh (extended emission; user OK 2026-11-15 ~22:40), restored with the
    largest-area beam of the region images (common beam, no taper)"""
    from casatasks import tclean
    _area_all(); bm = _common_beam()
    if passno == '1':
        c, npx = m3._img_call('all', 'F', datacolumn='corrected', restoringbeam=[f'{bm[1]:.4f}arcsec', f'{bm[2]:.4f}arcsec', f'{bm[3]:.2f}deg'])
        for x in glob.glob(c['imagename'] + '.*'):
            shutil.rmtree(x, ignore_errors=True)
    else:
        c, npx = m3._img_call('all', 'F', write_mask=False, datacolumn='corrected', usemask='auto-multithresh', mask='', sidelobethreshold=2.0, noisethreshold=4.25,
                              lownoisethreshold=1.5, minbeamfrac=0.3, negativethreshold=0.0, growiterations=75, calcres=False, calcpsf=False,
                              restoringbeam=[f'{bm[1]:.4f}arcsec', f'{bm[2]:.4f}arcsec', f'{bm[3]:.2f}deg'])
    m2.show('tclean', c); t0 = time.time(); tclean(**c)
    m2.jsave(f'M4_img/all_F_pass{passno}.json', {'call': c, 'common_beam_from': bm, 'mask_pixels': npx, 'wall_min': (time.time() - t0) / 60})
    print(f'M4 final pass {passno} done in {(time.time() - t0) / 60:.1f} min (beam {bm[1]:.2f}" x {bm[2]:.2f}" from {bm[4]})', flush=True)


def restore_common(area='all', tag='F'):
    """restore-only tclean of <area>_<tag> with the common beam (_common_beam): niter 0, no new residual / PSF, model and residual untouched; rewrites
    .image.tt*, .image.tt*.pbcor and .alpha. Skipped when the image already has that beam. 2026-11-18: F1 passes 1-2 were restored with a's beam
    (2.44" x 2.40", the old _common_beam bug), smaller than the joint PSF (2.79" x 2.43")."""
    from casatasks import tclean
    from casatools import image
    if area == 'all':
        _area_all()
    bm = _common_beam(); f = os.path.join(IMG4, f'{area}_{tag}.image.tt0'); ia = image()
    ia.open(f); b0 = ia.restoringbeam(); ia.close()
    if abs(b0['major']['value'] - bm[1]) < 0.005 and abs(b0['minor']['value'] - bm[2]) < 0.005:
        print(f'M4 restore {area}_{tag} skipped: beam already {bm[1]:.2f}" x {bm[2]:.2f}"', flush=True); return
    c, _ = m3._img_call(area, tag, write_mask=False, datacolumn='corrected', usemask='user', mask='', niter=0, calcres=False, calcpsf=False,
                        parallel=False, restoration=True, restoringbeam=[f'{bm[1]:.4f}arcsec', f'{bm[2]:.4f}arcsec', f'{bm[3]:.2f}deg'])
    m2.show('tclean', c); t0 = time.time(); tclean(**c)
    ia.open(f); b1 = ia.restoringbeam(); ia.close()
    assert abs(b1['major']['value'] - bm[1]) < 0.005 and abs(b1['minor']['value'] - bm[2]) < 0.005, f'restore failed: beam {b1}'
    m2.jsave(f'M4_img/{area}_{tag}_restore.json', {'beam_before': [b0['major']['value'], b0['minor']['value'], b0['positionangle']['value']],
             'beam_after': list(bm[1:4]), 'from': bm[4], 'wall_min': (time.time() - t0) / 60})
    print(f'M4 restore {area}_{tag} done in {(time.time() - t0) / 60:.1f} min: beam {b0["major"]["value"]:.2f}" x {b0["minor"]["value"]:.2f}" -> '
          f'{bm[1]:.2f}" x {bm[2]:.2f}" (from {bm[4]})', flush=True)


def finalqa():
    """F2: FITS of the final image (products/m4/), per-pointing local rms, M3 source scores around S20 and A, lines through S20 / A / B"""
    from casatasks import exportfits
    import img_scores
    restore_common('all', 'F')                                            # 2026-11-18: common-beam fix (no-op when already right)
    _area_all(); b = os.path.join(IMG4, 'all_F'); out = {}
    for k in ('image.tt0', 'image.tt0.pbcor', 'residual.tt0', 'model.tt0', 'pb.tt0', 'mask', 'alpha'):
        if os.path.isdir(f'{b}.{k}'):
            exportfits(imagename=f'{b}.{k}', fitsimage=os.path.join(PROD4, f'M31_Xband_v3_{RUN}.{k}.fits'), overwrite=True)
    I, cs = m2._img(b + '.image.tt0'); R, _ = m2._img(b + '.residual.tt0'); K, _ = m2._img(b + '.mask'); P, _ = m2._img(b + '.pb.tt0')
    V = np.isfinite(R) & (R != 0) & (np.nan_to_num(P) >= 0.1); yy, xx = np.indices(R.shape); pts = m2.pointings()
    mad = lambda v: float(1.4826 * np.median(np.abs(v - np.median(v))))
    per = {}
    for p in range(2, 69):
        cx, cy = m2._pix(cs, *pts[p]); k = V & (K < 0.5) & (np.hypot(xx - cx, yy - cy) * 0.5 <= 3.8 * 60)
        if k.sum() > 1000:
            per[str(p)] = round(1e6 * mad(R[k]), 2)
    out['rms_per_pointing_uJy'] = per; out['rms_area_uJy'] = 1e6 * mad(R[V & (K < 0.5)])
    for s_ in ('S20', 'A'):
        px = m2._pix(cs, *m3.POS[s_]); r = np.hypot(xx - px[0], yy - px[1]) * 0.5
        out[s_] = img_scores.image_scores(I, R, K, V, r, px)
    from casatools import image
    ia = image(); ia.open(b + '.image.tt0'); bm = ia.restoringbeam(); ia.close(); beam_px = bm['major']['value'] / 0.5; lines = {}
    for p, s_ in ([x for k, v in sorted(m3.INSIDE.items()) if k != 'all' for x in v] + [(30, 'B')]):
        cx, cy = m2._pix(cs, *pts[p]); sx, sy = m2._pix(cs, *m3.POS[s_])
        ok = (np.hypot(xx - cx, yy - cy) * 0.5 <= 3.8 * 60) & (K < 0.5) & V & (np.hypot(xx - sx, yy - sy) * 0.5 > 10)
        sig = mad(R[ok]); lines[f'{s_} p{p}'] = m3lib.line_stat(R, ok, (sx, sy), sig, beam_px)
    out['lines'] = lines; out['beam_arcsec'] = [bm['major']['value'], bm['minor']['value'], bm['positionangle']['value']]
    m2.jsave('M4_final_qa.json', out)
    print(f"M4 finalqa done: area rms {out['rms_area_uJy']:.2f} uJy; S20 ring {out['S20']['ring_ratio']:.2f}, A ring {out['A']['ring_ratio']:.2f}; lines "
          + ', '.join(f"{k} {v['max_snr']:.1f}" for k, v in lines.items()), flush=True)


# ---------------- gated self-cal (run M4g; term t-gate; tested in the fidelity simulation, pipeline/m4sim_gate.py) ----------------
GATE = {'R1': 2.5, 'R2': 5.0}      # a pointing keeps its solutions of a round only if their median S/N (all solution slots, failed ones included) is >= this


def gate(a, tag):
    """After m3.fixtab: the solutions of every pointing below the threshold are set to gain 1 (the pointing stays at the previous calibration).
    R2 is dropped wherever R1 was dropped (R2 was solved on R1-corrected data). The S/N comes from the untouched gaincal table (<table>.orig).
    -> qa/<run>/M4_gate_<region>_<tag>.json"""
    from casatools import table
    assert RUN == 'M4g', 'the gate belongs to the gated rerun only'
    t = m3.tab(a, tag); tb = table(); inv = {v: k for k, v in m2.fieldmap().items()}
    tb.open(t + '.orig'); Fd = tb.getcol('FIELD_ID'); sn = tb.getcol('SNR')[0, 0]; tb.close()
    prev = m2.jload(f'M4_gate_{a}_R1.json')['pointings'] if tag == 'R2' else {}
    tb.open(t, nomodify=False); G = tb.getcol('CPARAM'); F = tb.getcol('FLAG'); assert not F.any(), 'run m3.fixtab first'
    assert (tb.getcol('FIELD_ID') == Fd).all(), 'table and its .orig differ in rows'; rec = {}
    for f in np.unique(Fd):
        m = Fd == f; med = float(np.median(sn[m])); ok = med >= GATE[tag] and prev.get(str(inv[int(f)]), {'applied': True})['applied']
        rec[str(inv[int(f)])] = {'field_id': int(f), 'snr_median_all_slots': med, 'slots': int(m.sum()), 'applied': bool(ok)}
        if not ok:
            G[:, :, m] = 1.0
    tb.putcol('CPARAM', G); tb.close()
    m2.jsave(f'M4_gate_{a}_{tag}.json', {'region': a, 'tag': tag, 'threshold': GATE[tag], 'table': t, 'pointings': rec})
    print(f"M4 gate {a} {tag} done (S/N >= {GATE[tag]:g}): applied in {sorted(int(p) for p, v in rec.items() if v['applied'])}, "
          f"not applied in {sorted(int(p) for p, v in rec.items() if not v['applied'])}", flush=True)


def r1equal():
    """Start-state check of the gated rerun: the re-solved R1 tables (gaincal output, <table>.orig) against those of the M4 run (data_m4/cal).
    gaincal is deterministic, so equal tables show that DATA, flags, weights and model are those of the M4 R1 solve. Exit 3 if they differ."""
    from casatools import table
    assert RUN == 'M4g'; tb = table(); out = {}; ok = True
    for a in sorted(regions_load()):
        new = m3.tab(a, 'R1') + '.orig'; old = os.path.join(v3lib.ROOT, 'data_m4', 'cal', f'{a}_R1.G.orig'); c = {}
        for k, t in (('new', new), ('old', old)):
            tb.open(t); c[k] = {x: tb.getcol(x) for x in ('CPARAM', 'FLAG', 'SNR', 'FIELD_ID', 'ANTENNA1', 'TIME')}; tb.close()
        same_rows = all(c['new'][x].shape == c['old'][x].shape and (c['new'][x] == c['old'][x]).all() for x in ('FIELD_ID', 'ANTENNA1', 'TIME'))
        r = {'rows': int(c['new']['FIELD_ID'].size), 'same_rows': bool(same_rows)}
        if same_rows:
            fn, fo = c['new']['FLAG'], c['old']['FLAG']; both = ~fn & ~fo; dg = np.abs(c['new']['CPARAM'] - c['old']['CPARAM'])[both]
            r.update(flag_mismatch_frac=float((fn != fo).mean()), dgain_median=float(np.median(dg)), dgain_p999=float(np.percentile(dg, 99.9)), dgain_max=float(dg.max()),
                     dsnr_max=float(np.abs(c['new']['SNR'] - c['old']['SNR'])[both].max()))
            r['ok'] = r['flag_mismatch_frac'] < 0.002 and r['dgain_median'] < 1e-4 and r['dgain_p999'] < 1e-2
        else:
            r['ok'] = False
        ok &= r['ok']; out[a] = r; print(f'  {a}: {r}', flush=True)
    m2.jsave('M4g_r1equal.json', {'what': r1equal.__doc__, 'regions': out, 'ok': bool(ok)})
    print(f"M4 r1equal done: the re-solved R1 tables {'equal' if ok else 'DIFFER from'} the M4 tables", flush=True); sys.exit(0 if ok else 3)


def gatesum(tag):
    """one list for the mosaic: which pointings keep their <tag> solutions -> qa/<run>/M4_gate_<tag>.json"""
    P = {}
    for a in sorted(regions_load()):
        P.update(m2.jload(f'M4_gate_{a}_{tag}.json')['pointings'])
    assert sorted(int(p) for p in P) == list(range(2, 69)), 'not every pointing is in exactly one region table'
    on = sorted(int(p) for p, v in P.items() if v['applied']); off = sorted(int(p) for p, v in P.items() if not v['applied'])
    m2.jsave(f'M4_gate_{tag}.json', {'tag': tag, 'threshold': GATE[tag], 'applied': on, 'not_applied': off, 'pointings': P})
    print(f"M4 gatesum {tag} done: applied in {len(on)} of 67 pointings (S/N >= {GATE[tag]:g}); not applied in {off}", flush=True)


def _null_positions(R, Km, V, rc, r, n=20, seed=5):
    rng = np.random.default_rng(seed); ok = V & (rc <= 3.8 * 60) & (Km < 0.5); cand = np.argwhere(ok & (rc <= 180) & (r > 30)); pos = []
    while len(pos) < n:
        y, x = cand[rng.integers(len(cand))]
        if not (Km[max(y - 40, 0):y + 41, max(x - 40, 0):x + 41] > 0.5).any():
            pos.append((x, y))
    return pos


def linecheck(a, tag, out='REL_linecheck'):
    """line statistic through every chain source of the config in its R5 pointings, joint image <a>_<tag>, against the null of the same pointing
    (the statistic at 20 random positions; terms t-line-stat, t-line-null; code of the S5 / S4 tests) -> qa/M4/<out>_<a>_<tag>.json"""
    from casatools import image
    if a == 'all':
        _area_all()
    b = os.path.join(IMG4, f'{a}_{tag}'); R, cs = m2._img(b + '.residual.tt0'); K, _ = m2._img(b + '.mask'); P, _ = m2._img(b + '.pb.tt0')
    ia = image(); ia.open(b + '.image.tt0'); bm = ia.restoringbeam(); ia.close(); beam_px = bm['major']['value'] / 0.5
    V = np.isfinite(R) & (R != 0) & (np.nan_to_num(P) >= 0.1); yy, xx = np.indices(R.shape); pts = m2.pointings(); rec = {}
    for lab, v in cfg.chain('late').items():
        for p in v['r5_pointings']:
            if a != 'all' and p not in m3.AREAS[a]['pointings']:
                continue
            cx, cy = m2._pix(cs, *pts[p]); sx, sy = m2._pix(cs, *v['position']); rc = np.hypot(xx - cx, yy - cy) * 0.5; r = np.hypot(xx - sx, yy - sy) * 0.5
            ok = (rc <= 3.8 * 60) & (K < 0.5) & V & (r > 10); sig = float(1.4826 * np.median(np.abs(R[ok] - np.median(R[ok]))))
            ls = m3lib.line_stat(R, ok, (sx, sy), sig, beam_px); pos = _null_positions(R, K, V, rc, r)
            nul = [m3lib.line_stat(R, (rc <= 3.8 * 60) & (K < 0.5) & V & (np.hypot(xx - x, yy - y) * 0.5 > 10), (x, y), sig, beam_px)['max_snr'] for x, y in pos]
            rec[f'{lab} p{p}'] = {'line_snr': ls['max_snr'], 'pa_deg': ls['pa_deg'], 'null_median_p90_max': [float(np.median(nul)), float(np.percentile(nul, 90)), float(np.max(nul))],
                                  'rms_uJy': sig * 1e6, 'pass': bool(ls['max_snr'] <= np.percentile(nul, 90))}
            print(f"  {lab} p{p}: line S/N {ls['max_snr']:.1f} (PA {ls['pa_deg']}), null median / 90 % / max {[round(x, 1) for x in rec[f'{lab} p{p}']['null_median_p90_max']]}, rms {sig * 1e6:.2f} uJy", flush=True)
    m2.jsave(f'{out}_{a}_{tag}.json', {'image': f'{a}_{tag}', 'what': linecheck.__doc__, 'sources': rec})
    print(f'REL linecheck {a} {tag} done: ' + ', '.join(f"{k} {v['line_snr']:.1f}/{v['null_median_p90_max'][1]:.1f}" for k, v in rec.items()), flush=True)


STAGES = {'regions': regions, 'i0': i0, 'sources': sources, 'pbprof': pbprof, 'widesum': widesum, 'census': census, 'mask': mask,
          'wide': lambda p, b: m2.wide(int(p), b), 'predcore': predcore, 'predcheck': predcheck, 'image': image, 'score': score, 'srcmodels': srcmodels,
          'bpeel_allow': bpeel_allow, 'maskadd': maskadd, 'final': final, 'finalqa': finalqa, 'restore': restore_common, 'gate': gate, 'gatesum': gatesum, 'r1equal': r1equal, 'linecheck': linecheck, 'npairs': lambda r: print(f'REL npairs {r} {len(m3.pairs(r))}', flush=True), 'm3': lambda fn, *a: getattr(m3, fn)(*a), 'peel_b': lambda fn, *a: getattr(peel_b, fn)(*a),
          'peel_b2': lambda fn, *a: getattr(peel_b2, fn)(*a), 'mpeel': lambda fn, *a: getattr(mpeel, fn)(*a)}

if __name__ == '__main__':
    a = sys.argv[sys.argv.index(next(x for x in sys.argv if x.endswith('m4.py'))) + 1:]
    STAGES[a[0]](*a[1:])
