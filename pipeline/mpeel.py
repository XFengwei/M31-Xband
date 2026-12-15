"""Mosaic peel of the bright source in its own pointings, as part 1's e2e P2 / P3 (user 2026-11-15: "I confirm to go fro 1-3", item 1):
A in pointings 29 and 33, S20 in 60, 68 and 59, each pointing separately. Why: the remaining strips through A (PA 70 in 29, PA 126 in 33) are
antenna-based, time-dependent and the same in all spws (qa/M3_linevis_a_M34p.json); M3.4 has one static response per (EB, spw, pol).
prep <area> <K> <mtag> <p>   K = P2 | P3; mtag = joint image whose model is used; own work dir <work>/M3/mpeel/<area>_<K>_p<p>:
  work.ms   CORRECTED of pointing p from the area MMS (same field / spw ids) as DATA = X
  F, S      the mosaic gridder's prediction (predict-only tclean, as m3.predictone) of the joint model of <mtag> / PB_mosaic: F = field part
            (everything outside 10" of S20 / A / B), S = source part (within 10" of the area's source)
  DATA := X - F (source-only data), MODEL := S, then (e2e.psolve):
     P2: gaincal G ap solint 60 s, combine '' (per spw and pol), refant m3.REFANT, minsnr 3, minblperant 4, uv < 3250 m, solnorm False
     P2i: as P2 with solint inf (one scan per pointing per EB; 2026-11-15: P2 in p59 decorrelated, injection 'inside' 0.934)
     P2c: as P2 with spws combined (combine 'spw', apply spwmap all -> 0; 2026-11-15: fewer, higher-S/N solutions for 59 / 68)
     P2g: as P2 with spws combined within 8 groups of 4 (8 gaincal runs, spw 'k~k+3', combine 'spw', append; apply spwmap group -> first spw)
          (2026-11-15: P2c keeps the unmodelled flux, K6 0.98, but not the line removal; per spw removes the lines, K6 0.89)
     P3: blcal ap solint inf (one scan per pointing per EB), combine spw, freqdep False, uv < 3250 m, solnorm False
  applycal calonly, calwt False (P2 interp linear; P3 interp nearest, spwmap all spws -> 0): CORRECTED = G^-1 (X - F)
  check: dirty images (spw 8~15, gridder standard) of the source residual before (X - F - S) and after (G^-1 (X - F) - S) on a copy:
         |peak| within 10" of the source, rms, line statistic through the source -> accepted if the line is not stronger and the rms is not up > 5 %
  -> qa/M3_mpeel_<area>_<K>_p<p>.json
writeback <area> <K> <p> [umin]: rows of field p within 3250 m (and >= umin metres, default 0; K6 test 2026-11-15: shorter rows keep X) in the area MMS matched by (time, ant1, ant2, ddid); area CORRECTED must equal X (|diff| <= 1e-5 Jy),
  then CORRECTED := G^-1 (X - F) + F (the field model added back uncorrupted, as e2e 'addback'). DATA is not changed.
  -> qa/M3_mpeel_<area>_<K>_p<p>_writeback.json"""
import sys, os, glob, json, shutil, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from multiprocessing import get_context
import m2, m3, m3lib, v3lib
from peel_b import _keys

W0 = os.path.join(v3lib.SHM, 'M3', 'mpeel')
UVR = '<3250m'


def wdir(a, K, p):
    return os.path.join(W0, f'{a}_{K}_p{p}')


def _predict(a, mtag, kind, vis, W):
    from casatasks import tclean
    c, _ = m3._img_call(a, f'pred_{mtag}', write_mask=False, vis=vis, field='', niter=0, calcres=False, calcpsf=False, usemask='pb', mask='', savemodel='modelcolumn',
                        parallel=False, pbcor=False, startmodel=[os.path.join(m3.W3, f'{a}_{mtag}_{kind}fs.model.tt{i}') for i in (0, 1)])
    c['imagename'] = os.path.join(W, f'pred_{kind}')
    for x in glob.glob(c['imagename'] + '.*'):
        shutil.rmtree(x, ignore_errors=True)
    m2.show('tclean', c); tclean(**c)


def _rowsin(tb):
    U = tb.getcol('UVW'); return np.hypot(U[0], U[1]) < 3250


def _cols(vis, fn):
    from casatools import table
    tb = table(); tb.open(vis, nomodify=False); n = tb.nrows()
    for r0 in range(0, n, 200000):
        m = min(200000, n - r0); fn(tb, r0, m)
    tb.close()


def _dirty(args):
    W, col, name, pc, src = args
    from casatasks import tclean
    from casatools import image
    os.chdir(W)
    tclean(vis='chk.ms', spw='8~15', imagename=f'chk_{name}', datacolumn=col, imsize=1600, cell='1arcsec', phasecenter=pc, stokes='I', specmode='mfs',
           gridder='standard', pblimit=-0.01, weighting='natural', uvrange=UVR, niter=0, pbcor=False)
    ia = image(); ia.open(f'chk_{name}.image'); cs = ia.coordsys(); I = ia.getchunk()[:, :, 0, 0].T.astype(float); f0 = cs.referencevalue()['numeric'][3]; ia.close()
    px = cs.topixel([np.radians(src[0]), np.radians(src[1]), 1, f0])['numeric'][:2]; yy, xx = np.indices(I.shape); r = np.hypot(xx - px[0], yy - px[1])
    ok = np.isfinite(I) & (np.hypot(xx - 800, yy - 800) <= 6 * 60) & (r > 10)
    sig = float(1.4826 * np.median(np.abs(I[ok] - np.median(I[ok]))))
    out = {'abs_peak_uJy_src': float(np.abs(I[r <= 10]).max() * 1e6), 'rms_uJy': sig * 1e6, 'line_through_src': m3lib.line_stat(I, ok, (px[0], px[1]), sig, 2.5)}
    np.save(os.path.join(W, f'chk_{name}.npy'), I); return name, out


def prep(a, K, mtag, p):
    from casatasks import mstransform, gaincal, blcal, applycal
    from casatools import table
    p = int(p); assert K in ('P2', 'P2i', 'P2c', 'P2e', 'P2g', 'P3'); fid = m2.fieldmap()[p]; src = m3.POS[m3.SRC_OF[a]]
    assert p in [q for q, _ in m3.INSIDE[a]], f'p{p} not a source pointing of {a}'
    cen = m2.pointings()[p]; pc = f'J2000 {cen[0]:.6f}deg {cen[1]:.6f}deg'; W = wdir(a, K, p); t0 = time.time()
    for kind in ('field', 'src'):
        for i in (0, 1):
            assert os.path.isdir(os.path.join(m3.W3, f'{a}_{mtag}_{kind}fs.model.tt{i}')), f'missing {a}_{mtag}_{kind}fs model'
    res = {'area': a, 'K': K, 'model_tag': mtag, 'pointing': p, 'field_id': fid, 'when': time.strftime('%Y-%m-%d %H:%M UTC', time.gmtime())}
    if os.path.exists(W):
        os.rename(W, f'{W}.aside_{int(time.time())}')
    os.makedirs(W); os.chdir(W)
    c = dict(vis=m3.ams(a), outputvis='work.ms', field=str(fid), datacolumn='corrected', reindex=False, keepflags=True, createmms=False)
    m2.show('mstransform', c); mstransform(**c)
    tb = table(); tb.open('work.ms'); res['rows'] = tb.nrows(); tb.close()
    _predict(a, mtag, 'field', 'work.ms', W)
    tb.open('work.ms'); inn = _rowsin(tb); F = tb.getcol('MODEL_DATA'); tb.close(); F[:, :, ~inn] = 0; np.save('F.npy', F)
    _cols('work.ms', lambda t, r0, m: t.putcol('DATA', t.getcol('DATA', r0, m) - F[:, :, r0:r0 + m], r0, m)); del F
    _predict(a, mtag, 'src', 'work.ms', W)
    print(f'{a} {K} p{p}: work.ms, F and S done', round((time.time() - t0) / 60, 1), 'min', flush=True)
    t = os.path.join(W, f'{K}.tab')
    if K == 'P2g':
        c = dict(vis='work.ms', caltable=t, field='', solint='60s', combine='spw', calmode='ap', solnorm=False, refant=m3.REFANT, uvrange=UVR, minsnr=3, minblperant=4,
                 gaintype='G', parang=False)
        for g in range(8):
            cg = dict(c, spw=f'{4 * g}~{4 * g + 3}', append=g > 0); m2.show('gaincal', cg); gaincal(**cg)
        c['spw'] = 'groups of 4, append'
        ca = dict(vis='work.ms', gaintable=[t], interp=['linear'], calwt=False, applymode='calonly', spwmap=[[4 * (i // 4) for i in range(32)]])
    elif K in ('P2', 'P2i', 'P2c', 'P2e'):      # P2e (release, S4 test 2026-11-27): spws combined and solint inf = one solution per EB visit
        c = dict(vis='work.ms', caltable=t, field='', solint='inf' if K in ('P2i', 'P2e') else '60s', combine='spw' if K in ('P2c', 'P2e') else '', calmode='ap', solnorm=False, refant=m3.REFANT, uvrange=UVR, minsnr=3, minblperant=4,
                 gaintype='G', parang=False); m2.show('gaincal', c); gaincal(**c)
        ca = dict(vis='work.ms', gaintable=[t], interp=['linear'], calwt=False, applymode='calonly', **({'spwmap': [[0] * 32]} if K in ('P2c', 'P2e') else {}))
    else:
        c = dict(vis='work.ms', caltable=t, field='', solint='inf', combine='spw', freqdep=False, calmode='ap', solnorm=False, uvrange=UVR)
        m2.show('blcal', c); blcal(**c)
        ca = dict(vis='work.ms', gaintable=[t], interp=['nearest'], spwmap=[[0] * 32], calwt=False, applymode='calonly')
    res['solve_call'] = c; res['apply_call'] = ca
    tb.open(t); G = tb.getcol('CPARAM'); FL = tb.getcol('FLAG'); O = tb.getcol('OBSERVATION_ID'); tb.close(); ok = ~FL
    res['solutions'] = {'flagged_frac': float(FL.mean()), 'amp_median': float(np.median(np.abs(G[ok]))), 'amp_p5_p95': [float(np.percentile(np.abs(G[ok]), q)) for q in (5, 95)],
                        'phase_p95_deg': float(np.percentile(np.abs(np.degrees(np.angle(G[ok]))), 95)),
                        'flagged_per_obs': {int(o): round(float(FL[..., O == o].mean()), 3) for o in sorted(set(O.tolist()))}}
    print(f"{a} {K} p{p}: solutions flagged {100 * res['solutions']['flagged_frac']:.1f} %, |g| median {res['solutions']['amp_median']:.3f}, 5-95 % "
          f"{[round(x, 3) for x in res['solutions']['amp_p5_p95']]}, |phase| 95 % {res['solutions']['phase_p95_deg']:.1f} deg", flush=True)
    m2.show('applycal', ca); applycal(**ca)
    # check on a copy: DATA := X - F - S (before), CORRECTED := G^-1 (X - F) - S (after)
    shutil.copytree('work.ms', 'chk.ms')
    _cols('chk.ms', lambda t_, r0, m: (t_.putcol('DATA', t_.getcol('DATA', r0, m) - t_.getcol('MODEL_DATA', r0, m), r0, m),
                                        t_.putcol('CORRECTED_DATA', t_.getcol('CORRECTED_DATA', r0, m) - t_.getcol('MODEL_DATA', r0, m), r0, m)))
    with get_context('spawn').Pool(2) as pool:
        chk = dict(pool.map(_dirty, [(W, 'data', 'before', pc, src), (W, 'corrected', 'after', pc, src)]))
    shutil.rmtree('chk.ms')
    b, f_ = chk['before'], chk['after']; reasons = []
    if f_['line_through_src']['max_snr'] > b['line_through_src']['max_snr']:
        reasons.append(f"line through the source stronger ({b['line_through_src']['max_snr']:.1f} -> {f_['line_through_src']['max_snr']:.1f})")
    if f_['rms_uJy'] > 1.05 * b['rms_uJy']:
        reasons.append(f"rms up ({b['rms_uJy']:.2f} -> {f_['rms_uJy']:.2f} uJy)")
    res.update(check=chk, accepted=not reasons, reasons=reasons, wall_min=(time.time() - t0) / 60)
    for n, v in chk.items():
        print(f"{a} {K} p{p} {n}: |peak| within 10\" {v['abs_peak_uJy_src']:.1f} uJy, rms {v['rms_uJy']:.2f} uJy, line through the source S/N "
              f"{v['line_through_src']['max_snr']:.1f} (PA {v['line_through_src']['pa_deg']})", flush=True)
    m3.jsave(f'M3_mpeel_{a}_{K}_p{p}.json', res)
    print(f'M3 mpeel prep {a} {K} p{p} done in {res["wall_min"]:.1f} min: accepted {res["accepted"]} {reasons}', flush=True)


def writeback(a, K, p, umin=0):
    from casatools import table
    umin = float(umin); p = int(p); fid = m2.fieldmap()[p]; W = wdir(a, K, p); t0 = time.time()
    pr = m3.jload(f'M3_mpeel_{a}_{K}_p{p}.json'); assert pr['accepted'], f'prep {a} {K} p{p} not accepted: {pr["reasons"]}'
    assert not os.path.exists(os.path.join(m3.QA, f'M3_mpeel_{a}_{K}_p{p}_writeback.json')), 'already written back'
    tb = table(); tb.open(os.path.join(W, 'work.ms')); kw = _keys(tb); inn = _rowsin(tb); U = tb.getcol('UVW'); D = tb.getcol('DATA'); Cw = tb.getcol('CORRECTED_DATA'); tb.close()
    inn &= np.hypot(U[0], U[1]) >= umin; del U
    F = np.load(os.path.join(W, 'F.npy')); X = D + F; NEW = Cw + F; del D, Cw
    plan = []; seen = np.zeros(len(kw), bool); md = 0.0; nrow = 0
    for s_ in sorted(glob.glob(os.path.join(m3.ams(a), 'SUBMSS', '*.ms'))):          # pass 1: match and verify
        tb.open(s_); Fd = tb.getcol('FIELD_ID'); rows = np.where(Fd == fid)[0]
        if len(rows):
            idx = m3lib.match_rows(_keys(tb, rows), kw); assert (idx >= 0).all(), f'{s_}: rows of p{p} not in work.ms'; seen[idx] = True
            sel = inn[idx]; rows, idx = rows[sel], idx[sel]
            if len(rows):
                C = tb.getcol('CORRECTED_DATA')[:, :, rows]; md = max(md, float(np.abs(C - X[:, :, idx]).max())); plan.append((s_, rows, idx))
        tb.close()
    assert seen.all(), f'{(~seen).sum()} work rows not in {a}.mms'
    assert md <= 1e-5, f'{a}.mms CORRECTED differs from work.ms X by {md:.2e} Jy: not the expected state'
    for s_, rows, idx in plan:                                                          # pass 2: write
        tb.open(s_, nomodify=False); C = tb.getcol('CORRECTED_DATA'); C[:, :, rows] = NEW[:, :, idx]; tb.putcol('CORRECTED_DATA', C); tb.close(); nrow += len(rows)
    m3.jsave(f'M3_mpeel_{a}_{K}_p{p}_writeback.json', {'rows_within_3250m': nrow, 'umin_m': umin, 'column': 'CORRECTED_DATA (DATA unchanged)', 'max_abs_diff_before_Jy': md,
                                                       'wall_min': (time.time() - t0) / 60, 'when': time.strftime('%Y-%m-%d %H:%M UTC', time.gmtime())})
    print(f'M3 mpeel writeback {a} {K} p{p} done: {nrow} rows, {a}.mms vs X max |diff| {md:.2e} Jy', flush=True)


if __name__ == '__main__':
    {'prep': prep, 'writeback': writeback}[sys.argv[1]](*sys.argv[2:])
