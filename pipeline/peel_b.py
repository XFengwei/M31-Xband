"""Source B in the A area: v2-style peel instead of M3.2's rank-1 subtraction (user 2026-11-14: "Yes. The plan for B is OK to me", after the independent
test peel_b_test.py on pointing 30: B left 2.3 % vs 21 % with rank-1).

prep <p> <mode>   (mode peel | static), in its own work dir <work>/M3/peelB/p<p>_<mode>; the A-area data (a.mms) are NOT touched:
  orig.ms   DATA of pointing p from the M1 9 s MMS (same field / spw ids, reindex=False)
  cur.ms    orig - every net-subtracted M3.2 pair of p (M3_sub_a.json; rank-1 x point-source model, m3._subone) = the current a.mms DATA of p
  peel.ms   orig - the M3.2 pairs of p except B (A keeps its rank-1 subtraction), then B removed the v2 way (imaging_v2/pipeline/s_oob_pointing.py):
            apparent-sky model of p in 8 groups of 4 spws (gridder standard, pblimit -0.01, mtmfs nterms 2, natural, uv < 3250 m, masks 20" on B and
            A + 3.2' main lobe, nsigma 4);
            peel:   everything but B removed -> gaincal T p 40 s combine spw, then G ap inf combine spw (on B only; refant m3.REFANT, minsnr 3,
                    minblperant 4, uv < 3250 m) -> CORRECTED = DATA - (gains x B model)
            static: CORRECTED = DATA - B model
  check: dirty images (spw 8~15, 1", natural, uv < 3250 m) of cur DATA and peel CORRECTED: |peak| at B and A, rms (MAD), line statistic through B;
  accepted (m3lib.peel_accept) only if the B peak is lower, the line through B is not stronger and the rms is not up > 5 %.
  -> qa/M3_peelB_p<p>_<mode>.json, docs/assets/v3_M3_peelB_p<p>_<mode>.png
writeback <p> <mode>   only after the redo (run_m3redo.sh) has finished and only for an accepted prep: rows of field p in a.mms matched to cur.ms
  (time, ant1, ant2, ddid); a.mms DATA must equal cur.ms DATA (|diff| <= 1e-5 Jy), then a.mms DATA := peel.ms CORRECTED for those rows.
  Logged in qa/M3_sub_a.json (history + 'peelB') and qa/M3_peelB_writeback_p<p>.json.
Usage: python3 -I peel_b.py prep <p> <mode> | writeback <p> <mode>"""
import sys, os, json, shutil, time, glob
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from multiprocessing import get_context
import m2, m3, m3lib, v3lib

GROUPS = [f'{4 * k}~{4 * k + 3}' for k in range(8)]
UVR = '<3250m'
SRC = {'B': m2.SRC['B'], 'A': m2.SRC['A']}
REDO_LOG = os.path.join(v3lib.LOGS, 'M3', 'driver_m3redo.out')
W0 = os.path.join(v3lib.SHM, 'M3', 'peelB')
ORIG_IS_CURRENT = False   # M3: orig.ms comes from the M1 MMS (nothing subtracted). M4 (m4.py sets True): m3.MMS is the one MMS that M3.2's
                          # subtraction already wrote, so orig.ms IS the current state: cur.ms = orig unchanged, peel.ms = orig + B's rank-1 term
                          # (= orig - the pairs except B, as in M3). Without this, M4 subtracted the pairs twice (writeback check: 1.17e-2 Jy, 2026-11-16).


def wdir(p, mode):
    return os.path.join(W0, f'p{p}_{mode}')


def circ(v, r):
    return f'circle[[{v[0]:.6f}deg, {v[1]:.6f}deg], {r}]'


def net_pairs(p):
    """M3.2 pairs of pointing p that are currently subtracted from a.mms DATA (net sign +1)"""
    net = m3.jload('M3_sub_a.json')['net_subtracted_per_pair']
    return sorted(k.split()[1] for k, v in net.items() if int(k.split()[0]) == p and v == 1)


def terms(p, sources):
    fit_ = m3.jload('M3_fit_a_before.json'); z = np.load(os.path.join(m3.QA, 'M3_fit_a_before.npz')); fid = m2.fieldmap()[p]
    return [(fid, s_, z[f"p{p}_{s_}_a"], z[f"p{p}_{s_}_b"], fit_['obs']) for s_ in sources]


def group_image(args):
    W, k, pc = args
    from casatasks import tclean
    os.chdir(W)
    tclean(vis='peel.ms', spw=GROUPS[k], imagename=f'g{k}', datacolumn='data', imsize=3200, cell='0.5arcsec', phasecenter=pc, stokes='I', specmode='mfs',
           gridder='standard', pblimit=-0.01, deconvolver='mtmfs', nterms=2, weighting='natural', uvrange=UVR, usemask='user', mask='all.crtf',
           niter=50000, nsigma=4.0, pbcor=False)
    return k


def dirty(args):
    W, vis, col, name, pc = args
    from casatasks import tclean
    from casatools import image
    os.chdir(W)
    tclean(vis=vis, spw='8~15', imagename=f'chk_{name}', datacolumn=col, imsize=1600, cell='1arcsec', phasecenter=pc, stokes='I', specmode='mfs',
           gridder='standard', pblimit=-0.01, weighting='natural', uvrange=UVR, niter=0, pbcor=False)
    ia = image(); ia.open(f'chk_{name}.image'); cs = ia.coordsys(); I = ia.getchunk()[:, :, 0, 0].T.astype(float); f0 = cs.referencevalue()['numeric'][3]
    out = {}; pix = {}
    for n, v in SRC.items():
        px = cs.topixel([np.radians(v[0]), np.radians(v[1]), 1, f0])['numeric']; x, y = int(round(px[0])), int(round(px[1])); pix[n] = (px[0], px[1])
        inside = 4 <= x < 1596 and 4 <= y < 1596
        out[f'abs_peak_mJy_{n}'] = float(np.abs(I[y - 4:y + 5, x - 4:x + 5]).max() * 1e3) if inside else None
    ia.close()
    yy, xx = np.indices(I.shape); r_c = np.hypot(xx - 800, yy - 800)
    ok = np.isfinite(I) & (r_c * 1.0 <= 6 * 60)
    ok_far = ok & (np.hypot(xx - pix['B'][0], yy - pix['B'][1]) > 60) & (np.hypot(xx - pix['A'][0], yy - pix['A'][1]) > 30)
    sig = float(1.4826 * np.median(np.abs(I[ok_far] - np.median(I[ok_far]))))
    out['rms_uJy'] = sig * 1e6
    out['line_through_B'] = m3lib.line_stat(I, ok_far, pix['B'], sig, 3.5)
    np.save(os.path.join(W, f'chk_{name}.npy'), I); out['pix'] = {k: list(v) for k, v in pix.items()}
    return name, out


def prep(p, mode):
    from casatasks import mstransform, ft, uvsub, gaincal, clearcal, immath, makemask, split
    from casatools import table, calibrater, image
    assert mode in ('peel', 'static'), mode
    p = int(p); fid = m2.fieldmap()[p]; cen = m2.pointings()[p]; pc = f'J2000 {cen[0]:.6f}deg {cen[1]:.6f}deg'; W = wdir(p, mode)
    have = net_pairs(p); assert 'B' in have, f'B is not subtracted in p{p}: {have}'
    sepB = m3._sep_arcmin(cen, SRC['B']); assert sepB < 12.0, f'B {sepB:.1f} arcmin from p{p}: outside the 26.7 arcmin model image'
    t0 = time.time(); res = {'pointing': p, 'field_id': fid, 'mode': mode, 'centre': cen, 'B_sep_arcmin': sepB, 'uvrange': UVR, 'net_pairs_before': have,
                             'when': time.strftime('%Y-%m-%d %H:%M UTC', time.gmtime())}
    if os.path.exists(W):
        os.rename(W, f'{W}.aside_{int(time.time())}')
    os.makedirs(W); os.chdir(W)
    mstransform(vis=m3.MMS, outputvis='orig.ms', field=str(fid), datacolumn='data', reindex=False, keepflags=True, createmms=False)
    for c in ('cur.ms', 'peel.ms'):
        shutil.copytree('orig.ms', c)
    m3.ams = lambda a: os.path.join(W, 'orig.ms')                                    # metadata from the copy (same field / spw ids)
    keepA = [s_ for s_ in have if s_ != 'B']
    res['peel_rank1_terms'] = keepA; res['orig_is_current'] = ORIG_IS_CURRENT
    if ORIG_IS_CURRENT:                                                              # M4: orig = current DATA (all pairs already subtracted)
        res['cur_rows'] = 0
        res['peel_rank1_rows'] = m3._subone((os.path.join(W, 'peel.ms'), 'a', terms(p, ['B']), -1.0))   # add B's rank-1 term back
    else:
        res['cur_rows'] = m3._subone((os.path.join(W, 'cur.ms'), 'a', terms(p, have), 1.0))
        res['peel_rank1_rows'] = m3._subone((os.path.join(W, 'peel.ms'), 'a', terms(p, keepA), 1.0)) if keepA else 0
    print(f'p{p} {mode}: copies done ({have} rank-1 in cur.ms, {keepA} in peel.ms)', round((time.time() - t0) / 60, 1), 'min', flush=True)

    open('all.crtf', 'w').write('\n'.join(['#CRTFv0'] + [circ(v, '20arcsec') for v in SRC.values()] + [circ(cen, '3.2arcmin')]) + '\n')
    for n, v in SRC.items():
        open(f'src_{n}.crtf', 'w').write('#CRTFv0\n' + circ(v, '20arcsec') + '\n')
    with get_context("spawn").Pool(8) as pool:
        pool.map(group_image, [(W, k, pc) for k in range(8)])
    print(f'p{p} {mode}: group images done', round((time.time() - t0) / 60, 1), 'min', flush=True)
    ia = image(); reff = {}
    for k in range(8):
        ia.open(f'g{k}.model.tt0'); reff[k] = float(ia.coordsys().referencevalue()['numeric'][3]); ia.close()
    for n in SRC:
        makemask(mode='copy', inpimage='g0.model.tt0', inpmask=f'src_{n}.crtf', output=f'm_{n}.mask', overwrite=True)
    res['model_flux_mJy'] = {}
    for n in SRC:
        fl = []
        for k in range(8):
            ia.open(f'g{k}.model.tt0'); M = ia.getchunk(); ia.close(); ia.open(f'm_{n}.mask'); K = ia.getchunk(); ia.close(); fl.append(float((M * K).sum() * 1e3))
        res['model_flux_mJy'][n] = fl

    def sel_model(names, k, tag, keep=True):
        outs = []
        for t in ('tt0', 'tt1'):
            ims = [f'g{k}.model.{t}'] + [f'm_{n}.mask' for n in names]; s_ = '+'.join(f'IM{i + 1}' for i in range(len(names)))
            out = f'{tag}_g{k}.{t}'; immath(imagename=ims, expr=f'IM0*({s_})' if keep else f'IM0*(1-({s_}))', outfile=out); outs.append(out)
        return outs

    def predict(vis, models, incremental=False):
        for k, g in enumerate(GROUPS):
            ft(vis=vis, spw=g, model=models[k], nterms=2, reffreq=f'{reff[k]}Hz', usescratch=True, incremental=incremental)

    pm = [sel_model(['B'], k, 'bmod') for k in range(8)]
    tb = table()
    if mode == 'peel':
        clearcal(vis='peel.ms', addmodel=True)
        predict('peel.ms', [sel_model(['B'], k, 'rest', keep=False) for k in range(8)]); uvsub(vis='peel.ms')
        split(vis='peel.ms', outputvis='only.ms', datacolumn='corrected', keepmms=False)
        clearcal(vis='only.ms', addmodel=True); predict('only.ms', pm)
        gp = dict(vis='only.ms', caltable='peel_p.G', gaintype='T', calmode='p', solint='40s', combine='spw', refant=m3.REFANT, minsnr=3.0, minblperant=4, uvrange=UVR)
        ga = dict(vis='only.ms', caltable='peel_ap.G', gaintype='G', calmode='ap', solint='inf', combine='spw', refant=m3.REFANT, minsnr=3.0, minblperant=4,
                  uvrange=UVR, gaintable=['peel_p.G'], spwmap=[[0] * 32])
        res['gaincal_calls'] = {'p': gp, 'ap': ga}
        m2.show('gaincal', gp); gaincal(**gp); m2.show('gaincal', ga); gaincal(**ga)
        for c in ('peel_p.G', 'peel_ap.G'):
            tb.open(c); fl = tb.getcol('FLAG'); G = tb.getcol('CPARAM'); tb.close(); ok = ~fl
            res[c] = {'flagged_frac': float(fl.mean()), 'amp_median': float(np.median(np.abs(G[ok]))) if ok.any() else None,
                      'amp_p5_p95': [float(np.percentile(np.abs(G[ok]), 5)), float(np.percentile(np.abs(G[ok]), 95))] if ok.any() else None,
                      'phase_spread_deg': float(np.degrees(np.std(np.angle(G[ok])))) if ok.any() else None}
        predict('peel.ms', pm)
        cb = calibrater(); cb.open('peel.ms', addcorr=False, addmodel=False)
        cb.setapply(table='peel_p.G', spwmap=[0] * 32, interp='linear'); cb.setapply(table='peel_ap.G', spwmap=[0] * 32, interp='linear'); cb.corrupt(); cb.close()
    else:
        clearcal(vis='peel.ms', addmodel=True); predict('peel.ms', pm)
    tb.open('peel.ms', nomodify=False)
    for r0 in range(0, tb.nrows(), 200000):
        n = min(200000, tb.nrows() - r0); tb.putcol('CORRECTED_DATA', tb.getcol('DATA', r0, n), r0, n)
    tb.close(); uvsub(vis='peel.ms')
    print(f'p{p} {mode}: B removed', round((time.time() - t0) / 60, 1), 'min', flush=True)

    with get_context("spawn").Pool(2) as pool:
        chk = dict(pool.map(dirty, [(W, 'cur.ms', 'data', 'rank1', pc), (W, 'peel.ms', 'corrected', mode, pc)]))
    res['check'] = chk; res['accepted'], res['reasons'] = m3lib.peel_accept(chk['rank1'], chk[mode]); res['wall_min'] = (time.time() - t0) / 60
    for n, v in chk.items():
        print(f"p{p} {n}: |peak| B {v['abs_peak_mJy_B']:.4f} mJy, A {v['abs_peak_mJy_A']}, rms {v['rms_uJy']:.2f} uJy, line through B S/N "
              f"{v['line_through_B']['max_snr']:.1f} (PA {v['line_through_B']['pa_deg']})", flush=True)
    m3.jsave(f'M3_peelB_p{p}_{mode}.json', res)
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(14, 7.4)); s = chk[mode]['rms_uJy'] * 1e-6
    for i, n in enumerate(('rank1', mode)):
        I = np.load(os.path.join(W, f'chk_{n}.npy')); ax[i].imshow(I, origin='lower', cmap='gray', vmin=-4 * s, vmax=4 * s, extent=[800, -800, -800, 800])
        for k_, c_ in (('B', 'c'), ('A', 'r')):
            x, y = chk[n]['pix'][k_]; ax[i].plot(800 - x, y - 800, 'o', mfc='none', mec=c_, ms=14)
        ax[i].set_title(f"p{p} {dict(rank1='M3.2 rank-1 (current)', peel='v2 peel of B', static='static B model')[n]}: B {chk[n]['abs_peak_mJy_B']:.3f} mJy, "
                        f"rms {chk[n]['rms_uJy']:.1f} uJy, line S/N {chk[n]['line_through_B']['max_snr']:.0f}", fontsize=10)
        ax[i].set_xlabel('arcsec (east left)')
    plt.tight_layout(); plt.savefig(os.path.join(v3lib.ROOT, 'products', 'm4', 'figs', f'v3_M3_peelB_p{p}_{mode}.png'), dpi=60)
    print(f'M3 peelB prep p{p} {mode} done in {res["wall_min"]:.1f} min: accepted {res["accepted"]} {res["reasons"]}', flush=True)


def _keys(tb, rows=None):
    T = tb.getcol('TIME') if rows is None else tb.getcol('TIME')[rows]
    a1 = tb.getcol('ANTENNA1'); a2 = tb.getcol('ANTENNA2'); dd = tb.getcol('DATA_DESC_ID')
    if rows is not None:
        a1, a2, dd = a1[rows], a2[rows], dd[rows]
    return np.stack([np.round(T * 100).astype(np.int64), a1, a2, dd], 1)


def writeback(p, mode):
    from casatools import table
    p = int(p); fid = m2.fieldmap()[p]; W = wdir(p, mode)
    assert os.path.exists(REDO_LOG) and 'redo M3.4 full-g finished' in open(REDO_LOG).read(), 'redo not finished: a.mms in use'
    pr = m3.jload(f'M3_peelB_p{p}_{mode}.json'); assert pr['accepted'], f'prep p{p} {mode} not accepted: {pr["reasons"]}'
    assert 'B' in net_pairs(p), f'B rank-1 no longer subtracted in p{p} (already written back?)'
    tb = table(); t0 = time.time()
    tb.open(os.path.join(W, 'cur.ms')); kc = _keys(tb); Dc = tb.getcol('DATA'); tb.close()
    tb.open(os.path.join(W, 'peel.ms')); kp = _keys(tb); Dp = tb.getcol('CORRECTED_DATA'); tb.close()
    assert np.array_equal(kc, kp), 'cur.ms and peel.ms rows differ'
    seen = np.zeros(len(kc), bool); maxdiff = 0.0; nrow = 0; plan = []
    for s_ in sorted(glob.glob(os.path.join(m3.ams('a'), 'SUBMSS', '*.ms'))):           # pass 1: match and verify, nothing written
        tb.open(s_); F = tb.getcol('FIELD_ID'); rows = np.where(F == fid)[0]
        if len(rows):
            idx = m3lib.match_rows(_keys(tb, rows), kc); assert (idx >= 0).all(), f'{s_}: rows of p{p} not in cur.ms'
            D = tb.getcol('DATA')[:, :, rows]; maxdiff = max(maxdiff, float(np.abs(D - Dc[:, :, idx]).max())); seen[idx] = True; plan.append((s_, rows, idx))
        tb.close()
    assert seen.all(), f'{(~seen).sum()} cur.ms rows not found in a.mms'
    assert maxdiff <= 1e-5, f'a.mms DATA differs from cur.ms by {maxdiff:.2e} Jy: not the expected state'
    for s_, rows, idx in plan:                                                          # pass 2: write
        tb.open(s_, nomodify=False); D = tb.getcol('DATA'); D[:, :, rows] = Dp[:, :, idx]; tb.putcol('DATA', D); tb.close(); nrow += len(rows)
    log = m3.jload('M3_sub_a.json')
    log['history'].append({'sign': -1.0, 'when': time.strftime('%Y-%m-%d %H:%M UTC', time.gmtime()), 'rows_changed': nrow, 'pairs': [(p, 'B')],
                           'model': f'rank-1 B term removed and replaced by the v2-style {mode} of B (peel_b.py, qa/M3_peelB_p{p}_{mode}.json)'})
    log['net_subtracted_per_pair'][f'{p} B'] -= 1; log.setdefault('peelB', {})[str(p)] = mode; m3.jsave('M3_sub_a.json', log)
    m3.jsave(f'M3_peelB_writeback_p{p}.json', {'mode': mode, 'rows': nrow, 'max_abs_diff_before_Jy': maxdiff, 'wall_min': (time.time() - t0) / 60,
                                               'when': time.strftime('%Y-%m-%d %H:%M UTC', time.gmtime())})
    print(f'M3 peelB writeback p{p} {mode} done: {nrow} rows, a.mms vs cur.ms max |diff| {maxdiff:.2e} Jy', flush=True)


if __name__ == '__main__':
    {'prep': prep, 'writeback': writeback}[sys.argv[1]](*sys.argv[2:])
