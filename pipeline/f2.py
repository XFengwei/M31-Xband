"""F2: clean of the faint extended emission (user 2026-11-24: "could we start an additional clean of them from the current sky model? ... how to
clean those faint structures, accurately"). Design and pass criteria: docs/specs/2026-11-24-f2-extended-clean.md; terms t-f2, t-ext-mask, t-ridge.

Test region first (user 2026-11-24: "Do the first two as you suggested"): region r6 (18 pointings; holds the user's ridge in pointings 16 and 20).
Two data sets of the region, imaged the same way:
  A  = the F1 data of the region (CORRECTED_DATA of the M4 MMS in its final state), nothing added
  B  = A + artificial ridges (t-ridge) of known flux at emission-free places
Stages (run from imaging_v3/logs/F2):
  split                  F1 CORRECTED of the r6 fields -> <work>/F2/test/r6A.mms (DATA); r6B.mms = a copy
  ridges                 true-sky model of the artificial ridges -> test/inj.model.tt0 / tt1, qa/F2/F2_ridges.json
  predict [njob] / predictone <subms>   MODEL_DATA of B = PB_pointing x ridges (predict-only tclean per sub-MS, as m4sim.py)
  fill                   DATA of B += MODEL_DATA
  mkset <set> <factor>   further set = A + factor x (ridge visibilities of B), same sites; qa/F2/F2_ridges_<set>.json (2026-11-24: set C,
                         factor 0.24, because the dirty image shows uncleaned 30" emission 4-5x brighter than its sky value: the user's ridge
                         is about 1 uJy/beam true, and B's ridges (2.5-10) are 2-10 times brighter than it)
  base <A|B>             region image with the F1-run model of the region (r6_M34m.model) and no cleaning: the state F1's first pass left   [mpicasa]
  pass2 <A|B>            F1's second pass (the same call: auto-multithresh, 3 sigma per pixel, scales 0, 4, 13), continued on <set>_F          [mpicasa]
  detect <set> <round>   extended-emission mask (t-ext-mask) from the smoothed images of the current state -> test/<set>_ext<round>.mask
  ext <set> <round> ...  continued clean with large scales inside the mask                                                                    [mpicasa]
Everything is written under <work>/F2, qa/F2 and logs/F2. The M4 MMS copy and all F1 files are only read."""
import os, sys, glob, json, shutil, time, subprocess
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) if '__file__' in dir() else os.environ['REL_PIPE'])
import numpy as np
import v3lib

F2 = os.path.join(v3lib.SHM, 'F2'); T = os.path.join(F2, 'test'); QA = os.path.join(v3lib.ROOT, 'qa', 'F2'); LOG = os.path.join(v3lib.LOGS, 'F2')
MMS = os.path.join(v3lib.SHM, 'M4', 'data', 'm4_9s.mms'); OLD = None                               # release: the F2 test's reference images are not used by the whole-map route
REG = 'r6'; CALL0 = json.load(open(os.path.join(v3lib.ROOT, 'qa', 'M4', 'M4_img', f'{REG}_I0.json')))['call']      # the region's grid as F1's run used it
FIELDS = CALL0['field']; IMSIZE = CALL0['imsize']; PC = CALL0['phasecenter']
BEAM_F1 = (3.0353, 2.4162)                                              # arcsec: restoring beam of the delivered F1 image; unit of the ridge brightness
BEAM_PX = 1.1331 * BEAM_F1[0] * BEAM_F1[1] / 0.25                       # its area in 0.5" pixels
ANG = 330.0               # deg from +x of the image (the user's box angle); sky PA about 60 deg
UVMAX = 3250.0            # m; every imaging call has uvrange '<3250m'
for _d in (T, QA, LOG):
    os.makedirs(_d, exist_ok=True)


def jsave(name, d):
    json.dump(d, open(os.path.join(QA, name), 'w'), indent=1)


def ms(s):
    return os.path.join(T, f'{REG}{s}.mms')


def subs(s):
    return sorted(glob.glob(ms(s) + '/SUBMSS/*.ms'))


def call(name, s, **kw):
    """the imaging call of the F1 run for this region (m3._img_call), on the test data"""
    c = dict(vis=ms(s), field=FIELDS, imagename=os.path.join(T, name), datacolumn='data', imsize=IMSIZE, cell='0.5arcsec', phasecenter=PC, reffreq='10GHz',
             gridder='mosaic', mosweight=True, conjbeams=True, pblimit=0.1, weighting='natural', uvrange='<3250m', specmode='mfs', deconvolver='mtmfs',
             nterms=2, scales=[0, 4, 13], niter=1000000, nsigma=3.0, usemask='user', mask='', pbcor=True, savemodel='none', parallel=True)
    c.update(kw); return c


def _get(path):
    from casatools import image
    ia = image(); ia.open(path); d = ia.getchunk(); ia.close(); return d


def split():
    from casatasks import mstransform
    from casatools import table
    for s in 'AB':
        shutil.rmtree(ms(s), ignore_errors=True)
    c = dict(vis=MMS, outputvis=ms('A'), field=FIELDS, datacolumn='corrected', reindex=False, keepflags=True, createmms=True, separationaxis='auto', numsubms=16)
    print('mstransform', c, flush=True); t0 = time.time(); mstransform(**c)
    tb = table(); tb.open(ms('A')); n = tb.nrows(); f = np.unique(tb.getcol('FIELD_ID')); cols = tb.colnames(); tb.close()
    assert sorted(f.tolist()) == sorted(int(x) for x in FIELDS.split(',')), f
    assert 'CORRECTED_DATA' not in cols and 'DATA' in cols
    subprocess.check_call(['cp', '-a', ms('A'), ms('B')])
    jsave('F2_split.json', {'call': c, 'rows': n, 'fields': f.tolist(), 'note': 'DATA of r6A.mms = CORRECTED_DATA of the M4 MMS (the data F1 was imaged from); r6B.mms = copy'})
    print(f'F2 split done in {(time.time() - t0) / 60:.1f} min: {n} rows, {len(subs("A"))} sub-MSs', flush=True)


RIDGES = []            # filled from qa/F2/F2_ridges_sites.json by ridges()


def ridge_image(shape, sites):
    """sum of the artificial ridges on the region grid, Jy/pixel, array [x, y]. One ridge: Gaussian across (FWHM w), flat along over the length L
    between the half-power points of its Gaussian ends (same sigma as across), peak brightness b in uJy per F1 beam (BEAM_F1), true sky"""
    xx, yy = np.meshgrid(np.arange(shape[0], dtype=np.float32), np.arange(shape[1], dtype=np.float32), indexing='ij')
    d = (np.cos(np.radians(ANG)), np.sin(np.radians(ANG))); out = np.zeros(shape, np.float64); info = []
    for r in sites:
        sg = r['fwhm_arcsec'] / 0.5 / 2.3548; hl = r['length_arcmin'] * 60 / 0.5 / 2
        v = (xx - r['x']) * d[0] + (yy - r['y']) * d[1]; u = -(xx - r['x']) * d[1] + (yy - r['y']) * d[0]
        e = np.clip(np.abs(v) - (hl - 1.1774 * sg), 0, None)                      # Gaussian ends: half power at |v| = hl
        m = r['peak_uJy_per_F1beam'] * 1e-6 / BEAM_PX * np.exp(-0.5 * (u / sg) ** 2) * np.exp(-0.5 * (e / sg) ** 2)
        out += m; info.append(dict(r, flux_mJy=float(m.sum() * 1e3), peak_Jy_per_pixel=float(m.max())))
    return out.astype(np.float32), info


def ridges():
    """the artificial ridges as a true-sky model image (tt0; tt1 = alpha tt0 with alpha -0.5 at 10 GHz)"""
    from casatools import image
    sites = json.load(open(os.path.join(QA, 'F2_ridges_sites.json')))['ridges']; ref = os.path.join(OLD, f'{REG}_M34m.model.tt0')
    ia = image(); ia.open(ref); sh = ia.shape(); ia.close(); assert list(sh[:2]) == list(IMSIZE)
    m, info = ridge_image(tuple(sh[:2]), sites); alpha = -0.5
    pb = np.squeeze(_get(os.path.join(OLD, f'{REG}_M34m.pb.tt0'))); K = np.squeeze(_get(os.path.join(OLD, f'{REG}_M34m.mask')))
    for r in info:
        f = (ridge_image(tuple(sh[:2]), [dict(r, peak_uJy_per_F1beam=1.0)])[0] > 0.1e-6 / BEAM_PX)      # footprint: above 10 % of the peak
        r.update(pb_min=float(np.nanmin(pb[f])), pb_mean=float(np.nanmean(pb[f])), old_mask_pixels=int((K[f] > 0).sum()), footprint_pixels=int(f.sum()))
        assert r['pb_min'] >= 0.5, r
    for t, fac in ((0, 1.0), (1, alpha)):
        o = os.path.join(T, f'inj.model.tt{t}'); shutil.rmtree(o, ignore_errors=True); shutil.copytree(os.path.join(OLD, f'{REG}_M34m.model.tt{t}'), o)
        ia.open(o); ia.putchunk((m * fac).reshape(sh)); ia.close()
    jsave('F2_ridges.json', {'angle_deg_from_image_x': ANG, 'beam_F1_arcsec': BEAM_F1, 'beam_pixels': BEAM_PX, 'alpha': alpha, 'ridges': info,
                             'note': 'true sky (Jy/pixel); MODEL_DATA = PB_pointing x model by a predict-only tclean'})
    print('F2 ridges done: ' + '; '.join(f"{r['name']} at ({r['x']}, {r['y']}) peak {r['peak_uJy_per_F1beam']} uJy/beam, FWHM {r['fwhm_arcsec']}\", "
                                         f"{r['length_arcmin']}', flux {r['flux_mJy']:.3f} mJy, PB {r['pb_min']:.2f}-{r['pb_mean']:.2f}" for r in info), flush=True)


def predictone(sub):
    from casatasks import tclean
    d = os.path.join(T, 'pred'); os.makedirs(d, exist_ok=True); k = os.path.basename(sub).split('.')[-2]
    c = call('pred', 'B', vis=sub, field='', niter=0, calcres=False, calcpsf=False, usemask='pb', mask='', savemodel='modelcolumn', parallel=False, pbcor=False,
             startmodel=[os.path.join(T, 'inj.model.tt0'), os.path.join(T, 'inj.model.tt1')])
    c['imagename'] = os.path.join(d, f'p{k}')
    for x in glob.glob(c['imagename'] + '.*'):
        shutil.rmtree(x, ignore_errors=True)
    t0 = time.time(); tclean(**c); print(f'F2 predictone {k} done in {(time.time() - t0) / 60:.1f} min', flush=True)


def predict(njob='16'):
    t0 = time.time(); S = subs('B'); run = []
    for i, s_ in enumerate(S):
        while sum(p.poll() is None for p in run) >= int(njob):
            time.sleep(2)
        run.append(subprocess.Popen([v3lib.PY, '-I', os.path.abspath(__file__), 'predictone', s_], stdout=open(os.path.join(LOG, f'pred_{i:02d}.out'), 'w'),
                                    stderr=subprocess.STDOUT, cwd=LOG, env=dict(os.environ, OMP_NUM_THREADS='2')))
    rc = [p.wait() for p in run]; assert not any(rc), f'predict failed: {rc}'
    shutil.rmtree(os.path.join(T, 'pred'), ignore_errors=True)
    print(f'F2 predict done in {(time.time() - t0) / 60:.1f} min ({len(S)} sub-MSs)', flush=True)


def fill():
    """DATA of B = DATA of A + MODEL_DATA (the artificial ridges); checked row by row against A"""
    from casatools import table
    tb = table(); ta = table(); t0 = time.time(); tot = 0.0; n_ = 0; mx = 0.0
    for sa, sb in zip(subs('A'), subs('B')):
        ta.open(sa); tb.open(sb, nomodify=False); nr = tb.nrows(); assert nr == ta.nrows(); step = 200000
        assert 'MODEL_DATA' in tb.colnames()
        for r0 in range(0, nr, step):
            n = min(step, nr - r0); M = tb.getcol('MODEL_DATA', r0, n); D = ta.getcol('DATA', r0, n)
            far = np.hypot(*tb.getcol('UVW', r0, n)[:2]) >= UVMAX; M[:, :, far] = 0      # tclean leaves MODEL_DATA = 1 on rows outside its uvrange
            tb.putcol('DATA', D + M, r0, n); tot += float(np.abs(M).sum()); n_ += int(M[:, :, ~far].size); mx = max(mx, float(np.abs(M).max()))
        ta.close(); tb.close()
    assert tot > 0
    jsave('F2_fill.json', {'mean_abs_model_Jy': tot / n_, 'max_abs_model_Jy': mx, 'values': n_})
    print(f'F2 fill done in {(time.time() - t0) / 60:.1f} min: mean |ridge visibility| {tot / n_ * 1e6:.3f} uJy, max {mx * 1e6:.1f} uJy', flush=True)


def fillfix():
    """repair of the first fill (2026-11-24): rows of B outside the imaged uv range had MODEL_DATA = 1 added (tclean does not predict there and
    the column default is 1). They are in no image (every call has uvrange < 3250 m), but B must equal A there. Also counts unflagged rows
    inside the range that got no ridge visibility (must be 0)."""
    from casatools import table
    tb = table(); ta = table(); nfar = 0; nfix = 0; nzero = 0; nrows = 0; tot = 0.0; nin = 0; mx = 0.0; dmax = 0.0
    for sa, sb in zip(subs('A'), subs('B')):
        ta.open(sa); tb.open(sb, nomodify=False); nr = tb.nrows(); step = 200000
        for r0 in range(0, nr, step):
            n = min(step, nr - r0); far = np.hypot(*tb.getcol('UVW', r0, n)[:2]) >= UVMAX; M = tb.getcol('MODEL_DATA', r0, n)
            DA = ta.getcol('DATA', r0, n); DB = tb.getcol('DATA', r0, n); nrows += n; nfar += int(far.sum())
            if far.any():
                nfix += int(np.any(DB[:, :, far] != DA[:, :, far], axis=(0, 1)).sum()); DB[:, :, far] = DA[:, :, far]; tb.putcol('DATA', DB, r0, n)
            F = tb.getcol('FLAG', r0, n); z = np.all(M == 0, axis=(0, 1)) & ~far & ~np.all(F, axis=(0, 1)); nzero += int(z.sum())
            Mi = M[:, :, ~far]; tot += float(np.abs(Mi).sum()); nin += Mi.size; mx = max(mx, float(np.abs(Mi).max())) if Mi.size else mx
            dmax = max(dmax, float(np.abs(DB[:, :, ~far] - DA[:, :, ~far] - Mi).max())) if Mi.size else dmax
        ta.close(); tb.close()
    out = {'rows': nrows, 'rows_outside_uvrange': nfar, 'rows_repaired': nfix, 'unflagged_rows_inside_with_zero_model': nzero,
           'mean_abs_model_inside_Jy': tot / nin, 'max_abs_model_inside_Jy': mx, 'max_abs_B_minus_A_minus_model_inside': dmax}
    jsave('F2_fillfix.json', out); print('F2 fillfix done: ' + json.dumps(out), flush=True)


def ridge_list(s):
    """the injected ridges of set <s> (B: F2_ridges.json; others: F2_ridges_<s>.json written by mkset)"""
    f = os.path.join(QA, 'F2_ridges.json' if s == 'B' else f'F2_ridges_{s}.json')
    return json.load(open(f))['ridges'] if os.path.exists(f) else []


def mkset(s, factor):
    """set <s> = A + factor x MODEL_DATA of B (the ridge visibilities; zero outside the imaged uv range). Linear, so the ridges of <s> are those of B
    scaled by <factor>. Writes F2_ridges_<s>.json."""
    from casatools import table
    f = float(factor); assert s not in ('A', 'B')
    if not os.path.isdir(ms(s)):
        subprocess.run(['cp', '-a', ms('A'), ms(s)], check=True)
    tb = table(); ta = table(); tm = table(); t0 = time.time(); tot = 0.0; n_ = 0
    for sa, sb, sc in zip(subs('A'), subs('B'), subs(s)):
        ta.open(sa); tm.open(sb); tb.open(sc, nomodify=False); nr = tb.nrows(); assert nr == ta.nrows() == tm.nrows(); step = 200000
        for r0 in range(0, nr, step):
            n = min(step, nr - r0); M = tm.getcol('MODEL_DATA', r0, n); far = np.hypot(*tm.getcol('UVW', r0, n)[:2]) >= UVMAX; M[:, :, far] = 0
            assert np.array_equal(ta.getcol('UVW', r0, n), tb.getcol('UVW', r0, n))
            tb.putcol('DATA', ta.getcol('DATA', r0, n) + f * M, r0, n); tot += float(np.abs(f * M[:, :, ~far]).sum()); n_ += int(M[:, :, ~far].size)
        ta.close(); tm.close(); tb.close()
    R = json.load(open(os.path.join(QA, 'F2_ridges.json')))
    for r in R['ridges']:
        r['name'] = f"{s}{r['peak_uJy_per_F1beam'] * f:g}"
        for k in ('peak_uJy_per_F1beam', 'flux_mJy', 'peak_Jy_per_pixel'):
            r[k] = r[k] * f
    R.update(set=s, factor=f, made_from='B', mean_abs_model_inside_Jy=tot / n_)
    jsave(f'F2_ridges_{s}.json', R)
    print(f"F2 mkset {s} done in {(time.time() - t0) / 60:.1f} min: factor {f}; ridges " + ', '.join(f"{r['name']} ({r['flux_mJy']:.3f} mJy)" for r in R['ridges']), flush=True)


def mknull(s, parity, src='A'):
    """null set <s>: copy of <src> (after subtract, so CORRECTED = DATA - F-state model) with CORRECTED_DATA sign-flipped on every second integration
    (integration index = rint((TIME - T0) / INTERVAL), flipped where index % 2 == <parity>). Adjacent integrations sample nearly the same uv cells, so
    the sky cancels and the noise stays. Parity 0 and 1 give exactly opposite sets (N and M = -N): mean of their clean models = clean bias."""
    from casatools import table
    p = int(parity); assert s not in ('A', 'B', 'C') and len(s) == 1
    if not os.path.isdir(ms(s)):
        subprocess.run(['cp', '-a', ms(src), ms(s)], check=True)
    tb = table(); t0 = time.time(); T0 = None
    for sub in subs(src):
        tb.open(sub); t = tb.getcol('TIME'); tb.close(); T0 = t.min() if T0 is None else min(T0, t.min())
    wf = wn = 0.0; nf = nr_ = 0
    for sub in subs(s):
        tb.open(sub, nomodify=False); assert 'CORRECTED_DATA' in tb.colnames(); nr = tb.nrows(); step = 200000
        for r0 in range(0, nr, step):
            n = min(step, nr - r0); k = np.rint((tb.getcol('TIME', r0, n) - T0) / tb.getcol('INTERVAL', r0, n)).astype(np.int64); fl = (k % 2) == p
            Cd = tb.getcol('CORRECTED_DATA', r0, n); Cd[:, :, fl] *= -1; tb.putcol('CORRECTED_DATA', Cd, r0, n)
            W = tb.getcol('WEIGHT', r0, n).sum(axis=0) * ~np.all(tb.getcol('FLAG', r0, n), axis=(0, 1)); wf += float(W[fl].sum()); wn += float(W[~fl].sum())
            nf += int(fl.sum()); nr_ += n
        tb.close()
    out = {'set': s, 'from': src, 'parity': p, 'rows': nr_, 'rows_flipped': nf, 'weight_fraction_flipped': wf / (wf + wn), 'T0': T0}
    jsave(f'F2_mknull_{s}.json', out); print(f'F2 mknull {s} done in {(time.time() - t0) / 60:.1f} min: ' + json.dumps(out), flush=True)


def nullcheck(sn='N', sm='M', sa='A'):
    """null sets: <sn>_R = -<sm>_R, same noise rms as <sa>_R, sky gone (no bright sources, no correlation with <sa>_R)"""
    g = lambda n: np.nan_to_num(np.squeeze(_get(os.path.join(T, f'{n}_R.residual'))).astype(np.float64))
    N, M, A = g(sn), g(sm), g(sa); pb = np.squeeze(_get(os.path.join(T, f'{sa}_R.pb'))); ok = np.isfinite(pb) & (pb >= 0.2)
    sig = RR(A[ok]); br = ok & (A >= 10 * sig)
    out = {'rms_A_uJy': sig * 1e6, 'rms_N_uJy': RR(N[ok]) * 1e6, 'rms_M_uJy': RR(M[ok]) * 1e6, 'max_abs_N_plus_M_uJy': float(np.abs(N + M)[ok].max() * 1e6),
           'corr_N_A': float(np.corrcoef(N[ok], A[ok])[0, 1]), 'n_bright_A_px': int(br.sum()),
           'A_over_N_on_bright_px_median': float(np.median(A[br]) / max(np.median(np.abs(N[br])), 1e-12)) if br.any() else None,
           'max_N_over_rmsN': float(np.abs(N[ok]).max() / RR(N[ok]))}
    jsave('F2_nullcheck.json', out); print('F2 nullcheck done: ' + json.dumps(out), flush=True)
    assert out['max_abs_N_plus_M_uJy'] < 1e-2 * out['rms_N_uJy'] and 0.8 < out['rms_N_uJy'] / out['rms_A_uJy'] < 1.2 and abs(out['corr_N_A']) < 0.1


def measure_null(xn, xm, masknpy, ridges_of='C'):
    """clean bias from the null pair: per mask island, model flux of <xn> and <xm> (sky units, mJy); bias = mean, noise part = half difference.
    The islands holding the ridge footprints of set <ridges_of> are the P3 control islands (limit 10 % of the C1.2 flux)."""
    from scipy import ndimage
    g = lambda p: np.nan_to_num(np.squeeze(_get(os.path.join(T, p))).astype(np.float64))
    pb = g(f'{xn[0]}_R.pb'); ok = pb >= 0.2; w = np.where(ok, 1.0 / np.maximum(pb, 0.01), 0.0)
    bm = _beam(os.path.join(T, 'A_F.image.tt0')); bpx = 1.1331 * bm[0] * bm[1] / 0.25
    K = np.load(os.path.join(T, masknpy)); lab, nl = ndimage.label(K); Mn, Mm = g(f'{xn}.model') * w, g(f'{xm}.model') * w
    R = ridge_list(ridges_of); foot = {}
    for r in R:
        m1 = ridge_image(pb.shape, [dict(r, peak_uJy_per_F1beam=1.0)])[0]; f = m1 > 0.1 * m1.max()
        for k in np.unique(lab[f]):
            if k > 0:
                foot[int(k)] = r['name']
    isl = []
    for k in range(1, nl + 1):
        ci = lab == k; a, b = float(Mn[ci].sum() * 1e3), float(Mm[ci].sum() * 1e3)
        isl.append({'island': k, 'pixels': int(ci.sum()), 'beams': float(ci.sum() / bpx), 'ridge': foot.get(k), 'model_N_mJy': a, 'model_M_mJy': b,
                    'bias_mJy': (a + b) / 2, 'noise_part_mJy': (a - b) / 2, 'bias_uJy_per_beam': (a + b) / 2 / (ci.sum() / bpx) * 1e3})
    tot_n, tot_m = float(Mn[K].sum() * 1e3), float(Mm[K].sum() * 1e3)
    ref = next((x for x in R if abs(x['peak_uJy_per_F1beam'] - 1.2) < 1e-6), R[1]); lim = 0.1 * ref['flux_mJy']
    out = {'N': xn, 'M': xm, 'mask': masknpy, 'beam_px': bpx, 'islands': isl, 'mask_total_N_mJy': tot_n, 'mask_total_M_mJy': tot_m,
           'mask_bias_mJy': (tot_n + tot_m) / 2, 'mask_bias_uJy_per_beam': (tot_n + tot_m) / 2 / (K.sum() / bpx) * 1e3,
           'P3_limit_mJy': lim, 'P3_null': all(abs(i['bias_mJy']) <= lim for i in isl if i['ridge'])}
    jsave(f'F2_measure_null_{xn}_{xm}.json', out)
    print(f"F2 measure_null {xn} {xm} done: P3 (bias in ridge islands <= {lim:.3f} mJy) {out['P3_null']}; mask total N {tot_n:+.3f} M {tot_m:+.3f} mJy, "
          f"bias {out['mask_bias_mJy']:+.3f} mJy = {out['mask_bias_uJy_per_beam']:+.4f} uJy/beam over {K.sum() / bpx:.0f} beams", flush=True)
    for i in isl:
        print(f"  island {i['island']} ({i['beams']:.0f} beams{', ' + i['ridge'] if i['ridge'] else ''}): N {i['model_N_mJy']:+.3f} M {i['model_M_mJy']:+.3f} "
              f"-> bias {i['bias_mJy']:+.3f} mJy ({i['bias_uJy_per_beam']:+.4f} uJy/beam), noise part {i['noise_part_mJy']:+.3f}", flush=True)


def _clear(name):
    for x in glob.glob(os.path.join(T, name) + '.*'):
        shutil.rmtree(x, ignore_errors=True)


def check_pb(name):
    """stop on an empty primary beam (CASA 6.7.6: parallel mosaic tclean writes pb = 0 and leaves the weight image unnormalised whenever a model
    exists while PSF and PB are made; found in v2 on 2026-10-27 and again here on 2026-11-24)"""
    mx = float(np.nanmax(_get(_p(name, 'pb'))))
    if not mx > 0.5:
        raise RuntimeError(f'{name}.pb.tt0 max is {mx}: empty primary beam, image not usable')


def base(s):
    """<set>_F: the region imaged with the model the F1 run had for it (r6_M34m.model: mask + mask additions, 3 sigma), no cleaning. For A the
    residual must reproduce r6_M34m.residual (checked by `basecheck`). Two passes because of the CASA bug named in `check_pb`: PSF, weights and
    PB without a model; then the model is copied in and the residual is made with calcpsf=False."""
    from casatasks import tclean
    name = f'{s}_F'; _clear(name); t0 = time.time()
    c1 = call(name, s, niter=0, calcres=False, calcpsf=True, restoration=False, pbcor=False)
    print('tclean', c1, flush=True); tclean(**c1); check_pb(name); t1 = time.time()
    for t in (0, 1):
        dst = os.path.join(T, f'{name}.model.tt{t}'); shutil.rmtree(dst, ignore_errors=True); shutil.copytree(os.path.join(OLD, f'{REG}_M34m.model.tt{t}'), dst)
    c2 = call(name, s, niter=0, mask=os.path.join(OLD, f'{REG}_M34m.mask'), calcres=True, calcpsf=False, restart=True)
    print('tclean', c2, flush=True); tclean(**c2); check_pb(name)
    jsave(f'F2_img_{name}_base.json', {'call_psf': c1, 'call': c2, 'wall_min_psf': (t1 - t0) / 60, 'wall_min': (time.time() - t0) / 60})
    print(f'F2 base {s} done in {(time.time() - t0) / 60:.1f} min', flush=True)


def basecheck(s='B'):
    """A_F against the F1 run's region image (same model, same data except the later peel of pointing 68), and B_F - A_F against the ridges"""
    rr = lambda x: float(1.4826 * np.median(np.abs(x - np.median(x)))); out = {}
    ra = np.squeeze(_get(os.path.join(T, 'A_F.residual.tt0'))); ro = np.squeeze(_get(os.path.join(OLD, f'{REG}_M34m.residual.tt0'))); pb = np.squeeze(_get(os.path.join(T, 'A_F.pb.tt0')))
    ok = np.isfinite(pb) & (pb >= 0.2); d = (ra - ro)[ok]
    out['A_minus_old'] = {'rms_old_uJy': rr(ro[ok]) * 1e6, 'rms_A_uJy': rr(ra[ok]) * 1e6, 'rms_diff_uJy': rr(d) * 1e6, 'max_abs_diff_uJy': float(np.abs(d).max() * 1e6)}
    ma = np.squeeze(_get(os.path.join(T, 'A_F.model.tt0'))); mo = np.squeeze(_get(os.path.join(OLD, f'{REG}_M34m.model.tt0')))
    out['model'] = {'sum_old_mJy': float(mo.sum() * 1e3), 'sum_A_mJy': float(ma.sum() * 1e3), 'max_abs_diff_Jy': float(np.abs(ma - mo).max())}
    if os.path.isdir(os.path.join(T, f'{s}_F.residual.tt0')):
        rb = np.squeeze(_get(os.path.join(T, f'{s}_F.residual.tt0'))); R = {'ridges': ridge_list(s)}; dd = np.nan_to_num(rb - ra)
        from scipy import ndimage
        out[f'{s}_minus_A'] = []
        for r in R['ridges']:
            m1 = ridge_image(ra.shape, [dict(r, peak_uJy_per_F1beam=1.0)])[0] * BEAM_PX * 1e6; core = m1 > 0.5
            exp = r['peak_uJy_per_F1beam'] * float(np.nanmean((m1 * pb)[core]))          # flat-noise image: sky x PB; the dirty ridge keeps about this level
            out[f'{s}_minus_A'].append({'name': r['name'], 'mean_diff_core_uJy': float(dd[core].mean() * 1e6), 'expected_sky_x_PB_uJy_per_F1beam': exp,
                                     'note': 'dirty difference in Jy per dirty beam; lower than the sky value by the missing short spacings and the PSF bowl'})
    jsave('F2_basecheck.json' if s == 'B' else f'F2_basecheck_{s}.json', out); print('F2 basecheck done: ' + json.dumps(out), flush=True)


def pass2(s):
    """F1's second pass on <set>_F: the call of m4.final('2') (auto-multithresh continued on the existing image set; 3 sigma per pixel)"""
    from casatasks import tclean
    name = f'{s}_F'
    c = call(name, s, usemask='auto-multithresh', mask='', sidelobethreshold=2.0, noisethreshold=4.25, lownoisethreshold=1.5, minbeamfrac=0.3, negativethreshold=0.0,
             growiterations=75, calcres=False, calcpsf=False)
    print('tclean', c, flush=True); t0 = time.time(); r = tclean(**c)
    jsave(f'F2_img_{name}_pass2.json', {'call': c, 'wall_min': (time.time() - t0) / 60}); print(f'F2 pass2 {s} done in {(time.time() - t0) / 60:.1f} min', flush=True)


# ---------------------------------------------------------------- extended-emission mask (t-ext-mask)
RR = lambda x: float(1.4826 * np.median(np.abs(x - np.median(x))))


def _clip_rms(x, it=5):
    x = x[np.isfinite(x)]; s = RR(x)
    for _ in range(it):
        s = RR(x[np.abs(x - np.median(x)) < 3 * s])
    return s


def _beam(path):
    from casatools import image
    ia = image(); ia.open(path); b = ia.restoringbeam(); ia.close(); b = b['beams']['*0']['*0'] if 'beams' in b else b
    return b['major']['value'], b['minor']['value'], b['positionangle']['value']


def _gauss_kernel_conv(a, bmaj, bmin, pa):
    """a (array [x, y], Jy/pixel) convolved with a unit-peak elliptical Gaussian (FWHM arcsec, PA deg east of north) -> Jy/beam"""
    from scipy import signal
    n = int(4 * bmaj / 0.5) | 1; x, y = np.meshgrid(np.arange(n) - n // 2, np.arange(n) - n // 2, indexing='ij')   # x east-left (RA decreases with x), y north
    t = np.radians(pa); e = -x * 0.5; nn = y * 0.5; mj = e * np.sin(t) + nn * np.cos(t); mn = e * np.cos(t) - nn * np.sin(t)
    k = np.exp(-4 * np.log(2) * ((mj / bmaj) ** 2 + (mn / bmin) ** 2))
    return signal.fftconvolve(a, k, mode='same')


def _p(name, kind):
    """path of image <kind> (residual, model, image, pb, mask, psf) of image set <name>: '<kind>.tt0' for mtmfs sets, '<kind>' for single-term sets"""
    for x in (f'{name}.{kind}.tt0', f'{name}.{kind}'):
        if os.path.isdir(os.path.join(T, x)):
            return os.path.join(T, x)
    raise FileNotFoundError(f'{name}.{kind}')


def dimage(name, ref):
    """detection image D of image set <name> (flat-noise, Jy/beam): residual + (model - model of <ref>) convolved with the restoring beam;
    valid where the mosaic PB >= 0.2"""
    r = np.squeeze(_get(_p(name, 'residual'))).astype(np.float64); pb = np.squeeze(_get(_p(name, 'pb')))
    ok = np.isfinite(pb) & (pb >= 0.2); r = np.where(ok, np.nan_to_num(r), 0.0)
    if name != ref:
        dm = np.squeeze(_get(_p(name, 'model'))).astype(np.float64) - (np.squeeze(_get(_p(ref, 'model'))) if ref != '-' else 0.0)
        if np.any(dm != 0):
            r = r + np.where(ok, _gauss_kernel_conv(dm, *_beam(_p(name, 'image'))), 0.0)
    return r, ok, pb


def smooth_sn(D, ok, fwhm):
    """D smoothed with a Gaussian of FWHM arcsec (weights of the valid area renormalised; kept where the weight >= 0.8), its clipped robust rms"""
    from scipy import ndimage
    sg = fwhm / 0.5 / 2.3548; w = ndimage.gaussian_filter(ok.astype(np.float32), sg); G = ndimage.gaussian_filter(D.astype(np.float32), sg) / np.maximum(w, 1e-3)
    G[~ok | (w < 0.8)] = np.nan; return G, _clip_rms(G)


def islands(D, ok, seed20, seed40, grow, min_arcmin2=0.25, sigfix=None):
    """t-ext-mask rule -> boolean mask, list of islands. sigfix {20: Jy, 40: Jy}: noise of the smoothed images given (e.g. from a null set)
    instead of the robust rms of D itself"""
    from scipy import ndimage
    out = np.zeros(D.shape, bool); sig = {}
    for fw, sd in ((20, seed20), (40, seed40)):
        G, s = smooth_sn(D, ok, fw); s = sigfix[fw] if sigfix else s; sig[fw] = s; g = np.nan_to_num(G / s, nan=-99.0)
        lab, n = ndimage.label(g >= grow)
        keep = np.unique(lab[(g >= sd) & (lab > 0)]); out |= np.isin(lab, keep) & (lab > 0)
    lab, n = ndimage.label(out); area = ndimage.sum(out, lab, range(1, n + 1)); minpx = min_arcmin2 * 3600 / 0.25
    for i, a_ in enumerate(area, 1):
        if a_ < minpx:
            out[lab == i] = False
    lab, n = ndimage.label(out); isl = []
    for i in range(1, n + 1):
        q = lab == i; c = ndimage.center_of_mass(q); isl.append({'id': i, 'pixels': int(q.sum()), 'arcmin2': float(q.sum() * 0.25 / 3600), 'x': float(c[0]), 'y': float(c[1])})
    return out, isl, sig, lab


def detect(name, ref, rnd, seed20='4', seed40='3.5', grow='2', signull=''):
    """extended mask of image set <name> (D relative to <ref>) -> test/<name>_ext<rnd>.mask (+ .npy), qa/F2/F2_detect_<name>_<rnd>.json, figure.
    signull: name_round of a detect run on a null set (e.g. N_R_null): its smoothed-image noise is used as sigma (t-ext-mask, null-sigma variant)"""
    from casatools import image
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    sf = {int(k): v * 1e-6 for k, v in json.load(open(os.path.join(QA, f'F2_detect_{signull}.json')))['sigma_uJy'].items()} if signull else None
    D, ok, pb = dimage(name, ref); m, isl, sig, lab = islands(D, ok, float(seed20), float(seed40), float(grow), sigfix=sf)
    mneg, ineg, _, _ = islands(-D, ok, float(seed20), float(seed40), float(grow), sigfix=sf)
    o = os.path.join(T, f'{name}_ext{rnd}.mask'); shutil.rmtree(o, ignore_errors=True); shutil.copytree(_p(name, 'mask') if os.path.isdir(os.path.join(T, f'{name}.mask')) else _p(name, 'pb'), o)
    ia = image(); ia.open(o); sh = ia.shape(); ia.putchunk(m.astype(np.float32).reshape(sh)); ia.close(); np.save(os.path.join(T, f'{name}_ext{rnd}.npy'), m)
    rid = []
    if True:
        for r in ridge_list(name[0]):
            f = ridge_image(D.shape, [dict(r, peak_uJy_per_F1beam=1.0)])[0] > 0.1e-6 / BEAM_PX
            rid.append({'name': r['name'], 'footprint_pixels': int(f.sum()), 'footprint_in_mask': float(m[f].mean()), 'islands': sorted(int(v) for v in np.unique(lab[f]) if v > 0)})
    out = {'name': name, 'ref': ref, 'round': rnd, 'rule': {'seed20': float(seed20), 'seed40': float(seed40), 'grow': float(grow), 'min_arcmin2': 0.25, 'sigma_from': signull or 'robust rms of D'},
           'sigma_uJy': {str(k): v * 1e6 for k, v in sig.items()}, 'mask_pixels': int(m.sum()), 'mask_fraction_of_valid': float(m.sum() / ok.sum()), 'islands': isl,
           'negative_islands': len(ineg), 'negative_pixels': int(mneg.sum()), 'ridges': rid}
    jsave(f'F2_detect_{name}_{rnd}.json', out)
    fig, ax = plt.subplots(1, 2, figsize=(15, 9.5))
    for a_, fw in zip(ax, (20, 40)):
        G, s = smooth_sn(D, ok, fw); s = sig[fw]; a_.imshow((G / s).T, origin='lower', vmin=-5, vmax=5, cmap='RdBu_r'); a_.contour(m.T.astype(float), [0.5], colors='k', linewidths=0.6)
        a_.contour(mneg.T.astype(float), [0.5], colors='g', linewidths=0.5); a_.set_title(f'{name} round {rnd}: D smoothed to {fw}" (S/N); black = mask, green = rule on -D')
    plt.tight_layout(); plt.savefig(os.path.join(QA, f'F2_detect_{name}_{rnd}.png'), dpi=60); plt.close()
    print(f"F2 detect {name} round {rnd} done: sigma 20\" {sig[20] * 1e6:.2f}, 40\" {sig[40] * 1e6:.2f} uJy/beam; {len(isl)} islands, {int(m.sum())} pixels "
          f"({m.sum() / ok.sum() * 100:.1f} % of the area); on -D: {len(ineg)} islands, {int(mneg.sum())} pixels; ridges in mask: "
          + ', '.join(f"{r['name']} {r['footprint_in_mask']:.2f}" for r in rid), flush=True)


def maskunion(out, *names):
    """test/<out>.mask (+ .npy) = union of the boolean masks test/<name>.npy (e.g. the rule mask before the clean and the one found in the
    residual after it); grid template = test/<names[0]>.mask"""
    from casatools import image
    m = np.zeros_like(np.load(os.path.join(T, names[0] + '.npy')), dtype=bool)
    for n in names:
        m |= np.load(os.path.join(T, n + '.npy'))
    o = os.path.join(T, out + '.mask'); shutil.rmtree(o, ignore_errors=True); shutil.copytree(os.path.join(T, names[0] + '.mask'), o)
    ia = image(); ia.open(o); sh = ia.shape(); ia.putchunk(m.astype(np.float32).reshape(sh)); ia.close(); np.save(os.path.join(T, out + '.npy'), m)
    jsave(f'F2_maskunion_{out}.json', {'out': out, 'from': list(names), 'pixels': int(m.sum()), 'pixels_each': {n: int(np.load(os.path.join(T, n + '.npy')).sum()) for n in names}})
    print(f'F2 maskunion {out} done: {int(m.sum())} pixels from ' + ', '.join(names), flush=True)


def carta(run, masks='', sets='C,A'):
    """FITS for viewing in CARTA -> imaging_v3/F2_carta/<run>/ (true-sky units, i.e. / PB_mosaic where PB >= 0.2, NaN elsewhere):
    <s>_before (F1 state), <s>_<run>_after (F2 = F1-state image - F1-state residual + <s>_<run>.image), <s>_<run>_residual,
    <s>_<run>_model_restored (what the extended clean added), both images smoothed to 20 arcsec (imsmooth targetres), the masks
    <masks> (comma list of test/<s>_<name>.npy names, '{s}' replaced by the set), C - A before/after (the injected ridges alone) and the ridge footprints."""
    from casatools import image
    from casatasks import exportfits, imsmooth
    out = os.path.join(v3lib.ROOT, 'F2_carta', run); os.makedirs(out, exist_ok=True); tmp = os.path.join(T, f'carta_{run}'); os.makedirs(tmp, exist_ok=True)
    g = lambda p: np.squeeze(_get(os.path.join(T, p))).astype(np.float64)
    pb = g('A_F.pb.tt0'); ok = np.isfinite(pb) & (pb >= 0.2); tpl = os.path.join(T, 'A_F.image.tt0')
    def put(name, arr, unit='Jy/beam', smooth=False, sky=True):
        c = os.path.join(tmp, name + '.im'); shutil.rmtree(c, ignore_errors=True); shutil.copytree(tpl, c)
        a = np.where(ok, np.nan_to_num(arr) / (pb if sky else 1.0), np.nan)
        ia = image(); ia.open(c); sh = ia.shape(); ia.putchunk(a.reshape(sh).astype(np.float32)); ia.setbrightnessunit(unit); ia.close()
        exportfits(imagename=c, fitsimage=os.path.join(out, name + '.fits'), overwrite=True, dropdeg=True)
        if smooth:                                   # NaN would spread through the convolution: smooth with 0 outside, blank afterwards
            ia.open(c); ia.putchunk(np.nan_to_num(a).reshape(sh).astype(np.float32)); ia.close()
            c2 = os.path.join(tmp, name + '_smooth20arcsec.im'); shutil.rmtree(c2, ignore_errors=True)
            imsmooth(imagename=c, kernel='gauss', major='20arcsec', minor='20arcsec', pa='0deg', targetres=True, outfile=c2)
            ia.open(c2); b = np.squeeze(ia.getchunk()); ia.putchunk(np.where(ok, b, np.nan).reshape(sh).astype(np.float32)); ia.close()
            exportfits(imagename=c2, fitsimage=os.path.join(out, name + '_smooth20arcsec.fits'), overwrite=True, dropdeg=True)
    img = {}
    for s in sets.split(','):
        bef = g(f'{s}_F.image.tt0'); aft = bef - g(f'{s}_F.residual.tt0') + g(f'{s}_{run}.image'); img[s] = (bef, aft)
        put(f'{s}_before', bef, smooth=True); put(f'{s}_{run}_after', aft, smooth=True); put(f'{s}_{run}_residual', g(f'{s}_{run}.residual'))
        put(f'{s}_{run}_model_restored', g(f'{s}_{run}.image') - g(f'{s}_{run}.residual'))
        for m in [x for x in masks.split(',') if x]:
            nm = m.replace('{s}', s); put(f'mask_{nm}', np.load(os.path.join(T, nm + '.npy')).astype(np.float64), unit='', sky=False)
    if 'C' in img and 'A' in img:
        put(f'CminusA_before', img['C'][0] - img['A'][0], smooth=True); put(f'CminusA_{run}_after', img['C'][1] - img['A'][1], smooth=True)
        fp = np.zeros(pb.shape)
        for i, r in enumerate(ridge_list('C'), 1):
            m1 = ridge_image(pb.shape, [dict(r, peak_uJy_per_F1beam=1.0)])[0]; fp[m1 > 0.1 * m1.max()] = i
        put('ridge_footprints_C', fp, unit='', sky=False)
    shutil.rmtree(tmp, ignore_errors=True)
    readme = os.path.join(out, 'README.txt')
    open(readme, 'w').write(f"""F2 ridge test, run {run}, region r6 (18 pointings), written {time.strftime('%Y-%m-%d %H:%M UTC', time.gmtime())} by pipeline/f2.py carta.
All images in true-sky units (Jy/beam of the F1 restoring beam, divided by the mosaic PB, blank where PB < 0.2); *_smooth20arcsec = smoothed to 20 arcsec (Jy per 20" beam: values are ~60x those per F1 beam for smooth emission; S/N is what to compare).
Set A = F1 data of the region. Set C = A + three artificial ridges (C2.4, C1.2, C0.6; ~1.4x, 0.7x, 0.35x the user's ridge).
<s>_before            : F1 state of the region (F1 image as F1's run left it)
<s>_{run}_after        : F2 = F1 state with the uncleaned residual replaced by the extended clean ({run}): restored model + residual
<s>_{run}_residual     : residual after {run} (Jy per DIRTY beam: extended emission left here looks 3.6-5x brighter than it is)
<s>_{run}_model_restored : what {run} put into the model, restored with the F1 beam
mask_*               : 1 = inside the mask ({masks})
CminusA_*            : C - A = the injected ridges alone (noise cancels); before vs after shows the troughs going away
ridge_footprints_C   : 1, 2, 3 = footprints of C2.4, C1.2, C0.6
""")
    print(f'F2 carta {run} done: {len(os.listdir(out))} files in {out}', flush=True)


def ext(s, name, src, maskfrom, scales, thr_uJy, niter='100000', gain='0.1', cyclefactor='1.0', smallscalebias='0.0', cycleniter='-1'):
    """continued clean of <src> under the new name <name> with large scales inside the extended mask <maskfrom>.mask.
    scales e.g. 40,80 (pixels); threshold in uJy/beam (nsigma off)"""
    from casatasks import tclean
    if name != src:
        _clear(name)
        for x in glob.glob(os.path.join(T, src) + '.*'):
            e = x[len(os.path.join(T, src)):]
            if e.startswith(('.image', '.alpha')):
                continue
            shutil.copytree(x, os.path.join(T, name) + e)
    shutil.rmtree(os.path.join(T, name + '.mask'), ignore_errors=True)
    c = call(name, s, calcres=False, calcpsf=False, scales=[int(v) for v in scales.split(',')], nsigma=0.0, threshold=f'{float(thr_uJy)}uJy', niter=int(niter),
             gain=float(gain), cyclefactor=float(cyclefactor), smallscalebias=float(smallscalebias), cycleniter=int(cycleniter), mask=os.path.join(T, maskfrom + '.mask'))
    print('tclean', c, flush=True); t0 = time.time(); r = tclean(**c)
    try:
        summ = {k: (v.tolist() if hasattr(v, 'tolist') else v) for k, v in r.items() if k in ('iterdone', 'nmajordone', 'stopcode', 'niter', 'threshold', 'nsigma')} if isinstance(r, dict) else None
    except Exception:
        summ = None
    jsave(f'F2_img_{name}_ext.json', {'call': c, 'src': src, 'wall_min': (time.time() - t0) / 60, 'summary': summ})
    print(f'F2 ext {s} {name} done in {(time.time() - t0) / 60:.1f} min', flush=True)


# ---------------------------------------------------------------- single-term route (2026-11-24, after experiment X1)
# X1 (mtmfs, nterms 2, scales 40,80) showed that at this S/N the Taylor-1 residual is noise amplified by the inverse Hessian and drives the
# peak search (component tt1/tt0 = +5 on the user's ridge, -13 on noise). So the extended clean uses one term (flat spectrum at 10 GHz):
# the F1-state model (both terms) is subtracted from the visibilities and the residual visibilities are cleaned with deconvolver multiscale.
def sky(src):
    """flat-noise model of image set <src> -> true-sky model test/<src>_sky.model.tt0/tt1 (model / PB_mosaic where PB >= 0.1; m3lib.flatsky)"""
    from casatools import image
    pb = np.squeeze(_get(os.path.join(T, f'{src}.pb.tt0')))
    for t in (0, 1):
        o = os.path.join(T, f'{src}_sky.model.tt{t}'); shutil.rmtree(o, ignore_errors=True); shutil.copytree(os.path.join(T, f'{src}.model.tt{t}'), o)
        ia = image(); ia.open(o); m = ia.getchunk(); sh = m.shape
        ia.putchunk(np.where(pb >= 0.1, np.squeeze(m) / np.maximum(pb, 1e-12), 0.0).reshape(sh).astype(np.float32)); ia.close()


def subone(s, src, sub):
    """one sub-MS of set <s>: MODEL_DATA = prediction of <src>_sky (both terms, imager's mosaic gridder), CORRECTED_DATA = DATA - MODEL_DATA"""
    from casatasks import tclean, clearcal, uvsub
    d = os.path.join(T, f'pred_{s}'); os.makedirs(d, exist_ok=True); k = os.path.basename(sub).split('.')[-2]
    clearcal(vis=sub, addmodel=True)
    c = call('pred', s, vis=sub, field='', niter=0, calcres=False, calcpsf=False, usemask='pb', mask='', savemodel='modelcolumn', parallel=False, pbcor=False,
             startmodel=[os.path.join(T, f'{src}_sky.model.tt{t}') for t in (0, 1)])
    c['imagename'] = os.path.join(d, f'p{k}')
    for x in glob.glob(c['imagename'] + '.*'):
        shutil.rmtree(x, ignore_errors=True)
    t0 = time.time(); tclean(**c); uvsub(vis=sub)
    print(f'F2 subone {s} {k} done in {(time.time() - t0) / 60:.1f} min', flush=True)


def subtract(s, src, njob='16'):
    """CORRECTED_DATA of set <s> = DATA - model of image set <src> (all sub-MSs, <njob> at a time)"""
    t0 = time.time(); sky(src); S = subs(s); run = []
    for i, s_ in enumerate(S):
        while sum(p.poll() is None for p in run) >= int(njob):
            time.sleep(2)
        run.append(subprocess.Popen([v3lib.PY, '-I', os.path.abspath(__file__), 'subone', s, src, s_], stdout=open(os.path.join(LOG, f'sub_{s}_{i:02d}.out'), 'w'),
                                    stderr=subprocess.STDOUT, cwd=LOG, env=dict(os.environ, OMP_NUM_THREADS='2')))
    rc = [p.wait() for p in run]; assert not any(rc), f'subtract failed: {rc}'
    shutil.rmtree(os.path.join(T, f'pred_{s}'), ignore_errors=True)
    jsave(f'F2_subtract_{s}.json', {'set': s, 'model_of': src, 'subms': len(S), 'wall_min': (time.time() - t0) / 60})
    print(f'F2 subtract {s} done in {(time.time() - t0) / 60:.1f} min (model of {src}, {len(S)} sub-MSs)', flush=True)


def call1(name, s, src, **kw):
    """single-term imaging call on CORRECTED_DATA (= DATA - model of <src>), restoring beam = that of <src> (so F2 = F1 state + this set adds up)"""
    b = _beam(os.path.join(T, f'{src}.image.tt0'))
    c = call(name, s, datacolumn='corrected', deconvolver='multiscale', nterms=1, scales=[40, 80], restoringbeam=[f'{b[0]}arcsec', f'{b[1]}arcsec', f'{b[2]}deg'])
    c.update(kw); return c


def resid(s, src):
    """<s>_R: single-term dirty image of the residual visibilities (no model -> no zero-PB bug); must reproduce <src>.residual.tt0 (residcheck)"""
    from casatasks import tclean
    name = f'{s}_R'; _clear(name); t0 = time.time()
    c = call1(name, s, src, niter=0, usemask='user', mask='', pbcor=False); print('tclean', c, flush=True); tclean(**c); check_pb(name)
    jsave(f'F2_img_{name}.json', {'call': c, 'wall_min': (time.time() - t0) / 60}); print(f'F2 resid {s} done in {(time.time() - t0) / 60:.1f} min', flush=True)


def residcheck(s, src):
    r1 = np.squeeze(_get(os.path.join(T, f'{s}_R.residual'))); r0 = np.squeeze(_get(os.path.join(T, f'{src}.residual.tt0'))); pb = np.squeeze(_get(os.path.join(T, f'{s}_R.pb')))
    ok = np.isfinite(pb) & (pb >= 0.2); d = (r1 - r0)[ok]
    out = {'set': s, 'src': src, 'rms_src_uJy': RR(r0[ok]) * 1e6, 'rms_R_uJy': RR(r1[ok]) * 1e6, 'rms_diff_uJy': RR(d) * 1e6, 'max_abs_diff_uJy': float(np.abs(d).max() * 1e6),
           'mean_diff_uJy': float(d.mean() * 1e6), 'pb_max_diff': float(np.nanmax(np.abs(pb - np.squeeze(_get(os.path.join(T, f'{src}.pb.tt0'))))[ok]))}
    jsave(f'F2_residcheck_{s}.json', out); print('F2 residcheck done: ' + json.dumps(out), flush=True)
    assert out['rms_diff_uJy'] < 0.1 * out['rms_src_uJy'], 'single-term residual does not reproduce the F1-state residual'


def ext1(s, name, src, maskfrom, scales, thr_uJy, niter='100000', gain='0.1', cyclefactor='1.0', smallscalebias='0.0', cycleniter='-1'):
    """single-term extended clean: copy of <s>_R under <name>, continued (no new PSF / residual) with <scales> inside <maskfrom>.mask"""
    from casatasks import tclean
    _clear(name)
    for x in glob.glob(os.path.join(T, f'{s}_R') + '.*'):
        e = x[len(os.path.join(T, f'{s}_R')):]
        if not e.startswith(('.image', '.mask', '.model')):
            shutil.copytree(x, os.path.join(T, name) + e)
    c = call1(name, s, src, calcres=False, calcpsf=False, scales=[int(v) for v in scales.split(',')], nsigma=0.0, threshold=f'{float(thr_uJy)}uJy', niter=int(niter),
              gain=float(gain), cyclefactor=float(cyclefactor), smallscalebias=float(smallscalebias), cycleniter=int(cycleniter), mask=os.path.join(T, maskfrom + '.mask'),
              pbcor=True)
    print('tclean', c, flush=True); t0 = time.time(); r = tclean(**c)
    summ = {k: (v.tolist() if hasattr(v, 'tolist') else v) for k, v in r.items() if k in ('iterdone', 'nmajordone', 'stopcode')} if isinstance(r, dict) else None
    jsave(f'F2_img_{name}_ext1.json', {'call': c, 'src': src, 'wall_min': (time.time() - t0) / 60, 'summary': summ})
    print(f'F2 ext1 {s} {name} done in {(time.time() - t0) / 60:.1f} min: {summ}', flush=True)


def measure1(xs, xa, masknpy, nrand='300'):
    """single-term route, pass criteria P1-P4 (spec): <xs> = extended clean of an injected set (B or C), <xa> = the same clean of set A with the same
    mask (<masknpy>: test/<name>.npy of detect). F2 image = F-state image - F-state residual + <x>.image (all flat-noise; / PB for sky units)."""
    from scipy import ndimage
    S, A = xs[0], xa[0]; R = ridge_list(S); rng = np.random.default_rng(1)
    g = lambda path: np.squeeze(_get(path)).astype(np.float64)
    pb = g(os.path.join(T, f'{S}_F.pb.tt0')); ok = np.isfinite(pb) & (pb >= 0.2); w = np.where(ok, 1.0 / np.maximum(pb, 0.01), 0.0)
    bm = _beam(os.path.join(T, f'{S}_F.image.tt0')); bpx = 1.1331 * bm[0] * bm[1] / 0.25
    def f2img(x, s):
        return np.nan_to_num(g(os.path.join(T, f'{s}_F.image.tt0')) - g(os.path.join(T, f'{s}_F.residual.tt0')) + g(os.path.join(T, f'{x}.image')))
    I0s, I0a = np.nan_to_num(g(os.path.join(T, f'{S}_F.image.tt0'))), np.nan_to_num(g(os.path.join(T, f'{A}_F.image.tt0')))
    I2s, I2a = f2img(xs, S), f2img(xa, A)
    Ms, Ma = g(os.path.join(T, f'{xs}.model')), g(os.path.join(T, f'{xa}.model'))
    MFs, MFa = g(os.path.join(T, f'{S}_F.model.tt0')), g(os.path.join(T, f'{A}_F.model.tt0'))
    K = np.load(os.path.join(T, masknpy)); lab, nl = ndimage.label(K)
    Kall = K | (g(os.path.join(T, f'{A}_F.mask')) > 0) | (g(os.path.join(T, f'{S}_F.mask')) > 0)
    free = ok & ~ndimage.binary_dilation(Kall, iterations=40)                       # noise-only area for error estimates
    ra0 = np.nan_to_num(g(os.path.join(T, f'{A}_F.residual.tt0')))
    def rand_sums(shape_mask, img, n):
        ys, xs_ = np.nonzero(shape_mask); cy, cx = int(ys.mean()), int(xs_.mean()); out = []
        for _ in range(int(n) * 20):
            dy, dx = rng.integers(-pb.shape[0], pb.shape[0]), rng.integers(-pb.shape[1], pb.shape[1])
            Y, X = ys + dy, xs_ + dx
            if Y.min() < 0 or X.min() < 0 or Y.max() >= pb.shape[0] or X.max() >= pb.shape[1] or not free[Y, X].all():
                continue
            out.append(float((img[Y, X] * w[Y, X]).sum()))
            if len(out) >= int(n):
                break
        return np.array(out)
    d = (np.cos(np.radians(ANG)), np.sin(np.radians(ANG)))
    xx, yy = np.meshgrid(np.arange(pb.shape[0], dtype=np.float32), np.arange(pb.shape[1], dtype=np.float32), indexing='ij')
    out = {'set': xs, 'control': xa, 'mask': masknpy, 'beam_arcsec': bm, 'beam_px': bpx, 'ridges': [], 'control_islands': []}
    ctrl = np.zeros_like(K)
    for r in R:
        m1 = ridge_image(pb.shape, [dict(r, peak_uJy_per_F1beam=1.0)])[0]; f = m1 > 0.1 * m1.max(); inj = r['flux_mJy'] * 1e-3
        peak = r['peak_Jy_per_pixel'] * bpx                                         # sky peak per restoring beam of the region
        v = (xx - r['x']) * d[0] + (yy - r['y']) * d[1]; u = -(xx - r['x']) * d[1] + (yy - r['y']) * d[0]
        strip = (np.abs(u) >= 72) & (np.abs(u) <= 144) & (np.abs(v) <= r['length_arcmin'] * 60 / 0.5 / 2 - 60) & ok
        isl = [int(k) for k in np.unique(lab[f]) if k > 0]; ci = np.isin(lab, isl); ctrl |= ci
        err = rand_sums(f, ra0, nrand).std() / bpx if True else 0
        rec = {'name': r['name'], 'injected_mJy': inj * 1e3, 'peak_uJy_per_beam': peak * 1e6,
               'recovery_F2': float(((I2s - I2a) * w)[f].sum() / bpx / inj), 'recovery_before': float(((I0s - I0a) * w)[f].sum() / bpx / inj),
               'model_recovery_F2': float((((Ms - Ma) + (MFs - MFa)) * w)[f].sum() / inj), 'model_recovery_pass2_only': float(((MFs - MFa) * w)[f].sum() / inj),
               'alone_F2': float((I2s * w)[f].sum() / bpx / inj), 'alone_error': float(err / inj),
               'trough_F2_over_peak': float(((I2s - I2a) * w)[strip].mean() / peak), 'trough_before_over_peak': float(((I0s - I0a) * w)[strip].mean() / peak),
               'footprint_in_mask': float(K[f].mean()), 'islands': isl}
        out['ridges'].append(rec)
    for k in sorted(set(np.unique(lab[ctrl])) - {0}):
        ci = lab == k; e = rand_sums(ci, ra0, nrand)
        out['control_islands'].append({'island': int(k), 'pixels': int(ci.sum()), 'model_flux_mJy': float((Ma * w)[ci].sum() * 1e3),
                                       'image_change_mJy': float(((I2a - I0a) * w)[ci].sum() / bpx * 1e3), 'error_mJy': float(e.std() / bpx * 1e3), 'n_random': int(len(e))})
    o = ok & ~ndimage.binary_dilation(Kall, iterations=10)
    ra1 = np.nan_to_num(g(os.path.join(T, f'{xa}.residual')))
    sig = RR(ra0[ok]); pk = ndimage.maximum_filter(I0a, size=7) == I0a; src = pk & ok & (I0a >= 10 * sig)
    ys, xs2 = np.nonzero(src); above = []
    yy2, xx2 = np.mgrid[-20:21, -20:21]; ann = (np.hypot(yy2, xx2) >= 10) & (np.hypot(yy2, xx2) <= 20)
    for y, x in zip(ys, xs2):
        if 20 <= y < pb.shape[0] - 20 and 20 <= x < pb.shape[1] - 20:
            b0 = I0a[y, x] - np.median(I0a[y - 20:y + 21, x - 20:x + 21][ann]); b1 = I2a[y, x] - np.median(I2a[y - 20:y + 21, x - 20:x + 21][ann])
            above.append((b1 / b0 - 1, bool(K[y, x])))
    ab = np.array([v for v, _ in above]); inm = np.array([m for _, m in above])
    out['P4'] = {'rms_outside_masks_ratio': RR(ra1[o]) / RR(ra0[o]), 'n_sources_10sigma': int(src.sum()),
                 'source_peak_change_max_abs': float(np.abs(I2a[src] / I0a[src] - 1).max()) if src.any() else None,
                 'source_peak_change_median': float(np.median(I2a[src] / I0a[src] - 1)) if src.any() else None,
                 'source_above_local_bg_change_max_abs': float(np.abs(ab).max()) if len(ab) else None,
                 'source_above_local_bg_change_max_abs_in_ext_mask': float(np.abs(ab[inm]).max()) if inm.any() else None,
                 'note': 'peak change includes the diffuse background under a source (dirty scale before, restored scale after); the judged quantity is the '
                         'peak above the local background (median in a 5-10 arcsec annulus)'}
    ref = next((x for x in R if abs(x['peak_uJy_per_F1beam'] - (1.2 if S == 'C' else 5.0)) < 1e-6), R[1])
    lim = 0.1 * ref['flux_mJy']
    judged = [x for x in out['ridges'] if x['name'] != R[-1]['name']]
    out['pass'] = {'P1': all(0.85 <= x['recovery_F2'] <= 1.15 for x in judged), 'P2': all(abs(x['trough_F2_over_peak']) <= 0.10 for x in judged),
                   'P3': all(abs(c['model_flux_mJy']) <= lim and abs(c['image_change_mJy']) <= 2 * c['error_mJy'] for c in out['control_islands']),
                   'P3_note': 'judged on the model flux put into each control island (deterministic); the image-sum change is only checked against 2 errors, its error is ~10x the limit',
                   'P3_limit_mJy': lim, 'P4': 0.98 <= out['P4']['rms_outside_masks_ratio'] <= 1.02 and (out['P4']['source_above_local_bg_change_max_abs'] or 0) < 0.01}
    jsave(f'F2_measure1_{xs}_{xa}.json', out)
    print(f'F2 measure1 {xs} {xa} done: pass {out["pass"]}', flush=True)
    for x in out['ridges']:
        print(f"  {x['name']}: recovery F2 {x['recovery_F2']:.3f} (before {x['recovery_before']:.3f}; model {x['model_recovery_F2']:.3f}, pass-2 part {x['model_recovery_pass2_only']:.3f}; "
              f"alone {x['alone_F2']:.3f} +- {x['alone_error']:.3f}); trough {x['trough_F2_over_peak']:+.3f} (before {x['trough_before_over_peak']:+.3f}); in mask {x['footprint_in_mask']:.2f}", flush=True)
    for c in out['control_islands']:
        print(f"  control island {c['island']} ({c['pixels']} px): model {c['model_flux_mJy']:+.3f} mJy, image change {c['image_change_mJy']:+.3f} +- {c['error_mJy']:.3f} mJy", flush=True)
    print(f"  P4: {out['P4']}", flush=True)


def measure(na, nb, ra='A_F', rb='B_F'):
    """ridge test: image sets <na> (set A) and <nb> (set B) against the injected ridges; ra / rb = the states before the extended clean"""
    R = ridge_list(nb[0]); out = {'A': na, 'B': nb, 'ridges': [], 'control': []}
    g = lambda n, e: np.squeeze(_get(os.path.join(T, f'{n}{e}'))).astype(np.float64)
    pb = g(nb, '.pb.tt0'); ok = np.isfinite(pb) & (pb >= 0.2); bm = _beam(os.path.join(T, f'{nb}.image.tt0')); bpx = 1.1331 * bm[0] * bm[1] / 0.25
    ia_, ib_ = np.nan_to_num(g(na, '.image.tt0')), np.nan_to_num(g(nb, '.image.tt0')); dI = np.where(ok, (ib_ - ia_) / np.maximum(pb, 0.01), 0.0)     # PB-corrected difference, Jy/beam
    ma, mb, ma0, mb0 = g(na, '.model.tt0'), g(nb, '.model.tt0'), g(ra, '.model.tt0'), g(rb, '.model.tt0')
    r0 = np.where(ok, (np.nan_to_num(g(rb, '.image.tt0')) - np.nan_to_num(g(ra, '.image.tt0'))) / np.maximum(pb, 0.01), 0.0)
    sig = RR(g(nb, '.residual.tt0')[ok]); d = (np.cos(np.radians(ANG)), np.sin(np.radians(ANG)))
    xx, yy = np.meshgrid(np.arange(pb.shape[0], dtype=np.float32), np.arange(pb.shape[1], dtype=np.float32), indexing='ij')
    mk = os.path.join(T, f'{nb}.mask'); K = np.squeeze(_get(mk)) > 0
    for r in R:
        m1 = ridge_image(pb.shape, [dict(r, peak_uJy_per_F1beam=1.0)])[0] * BEAM_PX * 1e6; f = m1 > 0.1; peak = r['peak_Jy_per_pixel'] * bpx
        v = (xx - r['x']) * d[0] + (yy - r['y']) * d[1]; u = -(xx - r['x']) * d[1] + (yy - r['y']) * d[0]; hl = r['length_arcmin'] * 60
        strip = (np.abs(u) >= 72) & (np.abs(u) <= 144) & (np.abs(v) <= hl - 60)
        inj = r['flux_mJy'] * 1e-3; n = int(f.sum()); err = sig * np.sqrt(n * bpx) / bpx / float(np.mean(pb[f])) / inj
        e = {'name': r['name'], 'peak_uJy_per_F1beam': r['peak_uJy_per_F1beam'], 'injected_mJy': r['flux_mJy'],
             'recovery_BminusA': float(dI[f].sum() / bpx / inj), 'recovery_BminusA_before': float(r0[f].sum() / bpx / inj),
             'recovery_B_alone': float((np.where(ok, ib_ / np.maximum(pb, 0.01), 0)[f].sum() / bpx) / inj), 'A_alone_over_injected': float((np.where(ok, ia_ / np.maximum(pb, 0.01), 0)[f].sum() / bpx) / inj),
             'noise_error_of_one_image': float(err),
             'model_flux_BminusA_over_injected': float((((mb - mb0) - (ma - ma0)) / np.maximum(pb, 0.01))[ok].sum() / inj) if False else float((np.where(ok, ((mb - mb0) - (ma - ma0)) / np.maximum(pb, 0.01), 0))[f | (np.abs(u) <= 90) & (np.abs(v) <= hl + 60)].sum() / inj),
             'trough_BminusA_over_peak': float(dI[strip].mean() / peak), 'trough_before_over_peak': float(r0[strip].mean() / peak),
             'footprint_in_mask': float(K[f].mean()), 'footprint_pixels': n}
        out['ridges'].append(e)
        # control: the same footprint in A (noise only): what the extended clean changed there
        ia0 = np.nan_to_num(g(ra, '.image.tt0'))
        out['control'].append({'name': r['name'], 'A_model_added_mJy': float(np.where(ok, (ma - ma0) / np.maximum(pb, 0.01), 0)[f].sum() * 1e3),
                               'A_image_sum_change_mJy': float(np.where(ok, (ia_ - ia0) / np.maximum(pb, 0.01), 0)[f].sum() / bpx * 1e3),
                               'A_image_sum_before_mJy': float(np.where(ok, ia0 / np.maximum(pb, 0.01), 0)[f].sum() / bpx * 1e3),
                               'noise_error_mJy': float(err * inj * 1e3), 'injected_mJy': r['flux_mJy']})
    free = ok & ~K & ~(np.squeeze(_get(os.path.join(T, f'{rb}.mask'))) > 0)
    out['rms_outside_masks_uJy'] = {n_: RR(np.nan_to_num(g(n_, '.image.tt0'))[free]) * 1e6 for n_ in (ra, na, rb, nb)}
    out['model_sum_mJy'] = {n_: float(g(n_, '.model.tt0').sum() * 1e3) for n_ in (ra, na, rb, nb)}
    jsave(f'F2_measure_{na}_{nb}.json', out)
    print(f'F2 measure {na} {nb} done:', flush=True)
    for e, c in zip(out['ridges'], out['control']):
        print(f"  {e['name']} ({e['peak_uJy_per_F1beam']} uJy/beam, {e['injected_mJy']:.2f} mJy): recovery B-A {e['recovery_BminusA']:.3f} (before {e['recovery_BminusA_before']:.3f}); "
              f"B alone {e['recovery_B_alone']:.3f} +- {e['noise_error_of_one_image']:.3f} (A alone {e['A_alone_over_injected']:+.3f}); model B-A {e['model_flux_BminusA_over_injected']:.3f}; "
              f"trough {e['trough_BminusA_over_peak']:+.3f} (before {e['trough_before_over_peak']:+.3f}); in mask {e['footprint_in_mask']:.2f}; "
              f"control A: model {c['A_model_added_mJy']:+.3f} mJy, image sum change {c['A_image_sum_change_mJy']:+.3f} mJy (error {c['noise_error_mJy']:.3f})", flush=True)
    print('  rms outside masks (uJy): ' + json.dumps({k: round(v, 3) for k, v in out['rms_outside_masks_uJy'].items()}) + '; model sums (mJy): ' + json.dumps({k: round(v, 3) for k, v in out['model_sum_mJy'].items()}), flush=True)


STAGES = {'split': split, 'ridges': ridges, 'predict': predict, 'predictone': predictone, 'fill': fill, 'fillfix': fillfix, 'mkset': mkset, 'base': base, 'basecheck': basecheck, 'pass2': pass2,
          'detect': detect, 'ext': ext, 'measure': measure, 'sky': sky, 'subone': subone, 'subtract': subtract,
          'resid': resid, 'residcheck': residcheck, 'ext1': ext1, 'measure1': measure1, 'mknull': mknull, 'nullcheck': nullcheck, 'measure_null': measure_null, 'maskunion': maskunion, 'carta': carta}
if __name__ == '__main__':
    av = sys.argv[sys.argv.index(next(x for x in sys.argv if x.endswith('f2.py'))) + 1:]
    STAGES[av[0]](*av[1:])
