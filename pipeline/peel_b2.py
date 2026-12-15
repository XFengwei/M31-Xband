"""B re-peel in pointing 30 after the self-cal, as in v2 (user 2026-11-15: "I confirm to go fro 1-3", item 2).
The first peel (peel_b.py) solved B's gains on data with the pipeline calibration only; the line through B at PA 8 deg is antenna-based and
time-dependent (qa/M3_linevis_a_M34p.json). Here B is peeled again with the same v2 recipe, on data calibrated with R1p + R2p (the p30 calibration).
prep <mode>  (mode grpbl, 2026-11-15 15:00: amplitude per scan solved in 8 groups of 4 spws (B sits near the PB null, where an antenna pointing
             error changes B's amplitude strongly with frequency) + blcal as bl;
             mode inf | 60s = amplitude solint; bl = amplitude per scan + blcal ap per EB, combine spw, on the B-only data with both gain tables
             pre-applied, added 2026-11-15 11:20: the line through B behaves like the A strips that P3 removed), own work dir <work>/M3/peelB2/p30_<mode>; a.mms is NOT touched:
  in.ms     DATA of the first peel's input (peelB/p30_peel/peel.ms DATA = pipeline data - non-B pairs; B still in)
  old.ms    DATA = the first peel's output (peel.ms CORRECTED = the current a.mms DATA of p30)
  both calibrated with R1p + R2p (the call of m3.apply for p30); old.ms CORRECTED must equal a.mms CORRECTED of p30 (|diff| <= 1e-5 Jy)
  peel.ms   DATA = in.ms CORRECTED (calibrated, B in) -> v2 recipe as peel_b.py (8 groups of 4 spws, masks 20" on B and A + 3.2' main lobe, nsigma 4;
            everything but B removed; gaincal T p 40 s combine spw, then G ap <mode> combine spw; refant m3.REFANT, minsnr 3, minblperant 4,
            uv < 3250 m) -> CORRECTED = DATA - gains x B model
  check: dirty images (spw 8~15) of old.ms CORRECTED (current state) and peel.ms CORRECTED; accepted by m3lib.peel_accept
  -> qa/M3_peelB2_p30_<mode>.json, docs/assets/v3_M3_peelB2_p30_<mode>.png
writeback <mode>: rows of field 30 in a.mms matched to old.ms; a.mms CORRECTED must equal old.ms CORRECTED, then a.mms CORRECTED := peel.ms CORRECTED.
  DATA is not changed (CORRECTED of p30 is then no longer applycal(DATA); logged in qa/M3_peelB2_writeback_p30.json)."""
import sys, os, json, shutil, time, glob
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from multiprocessing import get_context
import m2, m3, m3lib, v3lib
import peel_b
from peel_b import GROUPS, UVR, SRC, circ, group_image, dirty, _keys

P = 30
W0 = os.path.join(v3lib.SHM, 'M3', 'peelB2')
OLD = os.path.join(v3lib.SHM, 'M3', 'peelB', 'p30_peel', 'peel.ms')
FIGDIR = os.path.join(v3lib.ROOT, 'products', 'm4', 'figs')        # the M4g run sets its own figure folder (m4.py), so M3's figure is not overwritten


def wdir(mode):
    return os.path.join(W0, f'p{P}_{mode}')


def _calibrate(vis, fid):
    from casatasks import applycal
    tags = ('R1p', 'R2p')
    c = dict(vis=vis, field=str(fid), gaintable=[m3.tab('a', t) for t in tags], gainfield=['nearest'] * 2, interp=['linear'] * 2,
             calwt=False, applymode='calonly', spwmap=[[0] * 32] * 2)
    m2.show('applycal', c); applycal(**c); return c


def _a_rows(fid, k_ref):
    """(sub-MS, rows, index into k_ref) for every row of field fid in a.mms"""
    from casatools import table
    tb = table(); plan = []; seen = np.zeros(len(k_ref), bool)
    for s_ in sorted(glob.glob(os.path.join(m3.ams('a'), 'SUBMSS', '*.ms'))):
        tb.open(s_); F = tb.getcol('FIELD_ID'); rows = np.where(F == fid)[0]
        if len(rows):
            idx = m3lib.match_rows(_keys(tb, rows), k_ref); assert (idx >= 0).all(), f'{s_}: rows of p{P} not in the work MS'; seen[idx] = True; plan.append((s_, rows, idx))
        tb.close()
    assert seen.all(), f'{(~seen).sum()} work rows not in a.mms'
    return plan


def prep(mode):
    from casatasks import ft, uvsub, gaincal, clearcal, immath, makemask, split
    from casatools import table, calibrater, image
    assert mode in ('inf', '60s', 'bl', 'grpbl'), mode
    fid = m2.fieldmap()[P]; cen = m2.pointings()[P]; pc = f'J2000 {cen[0]:.6f}deg {cen[1]:.6f}deg'; W = wdir(mode); t0 = time.time()
    assert m3.jload('M3_sub_a.json').get('peelB', {}).get(str(P)) == 'peel', 'p30 first peel not written back'
    res = {'pointing': P, 'field_id': fid, 'mode': mode, 'uvrange': UVR, 'when': time.strftime('%Y-%m-%d %H:%M UTC', time.gmtime())}
    if os.path.exists(W):
        os.rename(W, f'{W}.aside_{int(time.time())}')
    os.makedirs(W); os.chdir(W)
    tb = table()
    for c in ('in.ms', 'old.ms'):
        shutil.copytree(OLD, c)
    tb.open('old.ms', nomodify=False)                                                   # old.ms DATA := first peel's output
    for r0 in range(0, tb.nrows(), 200000):
        n = min(200000, tb.nrows() - r0); tb.putcol('DATA', tb.getcol('CORRECTED_DATA', r0, n), r0, n)
    tb.close()
    res['applycal'] = _calibrate('in.ms', fid); _calibrate('old.ms', fid)
    # frame check: old.ms CORRECTED must be the current a.mms CORRECTED of p30, or (if a re-peel is written) that mode's peel.ms CORRECTED
    tb.open('old.ms'); ko = _keys(tb); Co = tb.getcol('CORRECTED_DATA'); tb.close(); md = 0.0
    wb = os.path.join(m3.QA, f'M3_peelB2_writeback_p{P}.json')
    if os.path.exists(wb):
        wm = m3.jload(os.path.basename(wb))['mode']; tb.open(os.path.join(wdir(wm), 'peel.ms')); kq = _keys(tb); Cq = tb.getcol('CORRECTED_DATA'); tb.close()
        Co_cur = Cq[:, :, m3lib.match_rows(ko, kq)]; res['frame_check_against'] = f'written mode {wm}'; del Cq
    else:
        Co_cur = Co; res['frame_check_against'] = 'first peel'
    for s_, rows, idx in _a_rows(fid, ko):
        tb.open(s_); C = tb.getcol('CORRECTED_DATA')[:, :, rows]; tb.close(); md = max(md, float(np.abs(C - Co_cur[:, :, idx]).max()))
    res['frame_check_max_abs_diff_Jy'] = md; print(f'p{P} {mode}: old.ms CORRECTED vs a.mms CORRECTED max |diff| {md:.2e} Jy', flush=True)
    assert md <= 1e-5, f'calibrated frame differs from a.mms CORRECTED by {md:.2e} Jy'
    del Co, Co_cur
    split(vis='in.ms', outputvis='peel.ms', datacolumn='corrected', keepmms=False)
    print(f'p{P} {mode}: calibrated copies done', round((time.time() - t0) / 60, 1), 'min', flush=True)

    open('all.crtf', 'w').write('\n'.join(['#CRTFv0'] + [circ(v, '20arcsec') for v in SRC.values()] + [circ(cen, '3.2arcmin')]) + '\n')
    for n, v in SRC.items():
        open(f'src_{n}.crtf', 'w').write('#CRTFv0\n' + circ(v, '20arcsec') + '\n')
    with get_context("spawn").Pool(8) as pool:
        pool.map(group_image, [(W, k, pc) for k in range(8)])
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
    print(f'p{P} {mode}: group images done; B model per group (mJy) {[round(x, 3) for x in res["model_flux_mJy"]["B"]]}', flush=True)

    def sel_model(names, k, tag, keep=True):
        outs = []
        for t in ('tt0', 'tt1'):
            ims = [f'g{k}.model.{t}'] + [f'm_{n}.mask' for n in names]; s_ = '+'.join(f'IM{i + 1}' for i in range(len(names)))
            out = f'{tag}_g{k}.{t}'; immath(imagename=ims, expr=f'IM0*({s_})' if keep else f'IM0*(1-({s_}))', outfile=out); outs.append(out)
        return outs

    def predict(vis, models):
        for k, g in enumerate(GROUPS):
            ft(vis=vis, spw=g, model=models[k], nterms=2, reffreq=f'{reff[k]}Hz', usescratch=True, incremental=False)

    pm = [sel_model(['B'], k, 'bmod') for k in range(8)]
    clearcal(vis='peel.ms', addmodel=True)
    predict('peel.ms', [sel_model(['B'], k, 'rest', keep=False) for k in range(8)]); uvsub(vis='peel.ms')
    split(vis='peel.ms', outputvis='only.ms', datacolumn='corrected', keepmms=False)
    clearcal(vis='only.ms', addmodel=True); predict('only.ms', pm)
    gp = dict(vis='only.ms', caltable='peel_p.G', gaintype='T', calmode='p', solint='40s', combine='spw', refant=m3.REFANT, minsnr=3.0, minblperant=4, uvrange=UVR)
    ga = dict(vis='only.ms', caltable='peel_ap.G', gaintype='G', calmode='ap', solint='inf' if mode in ('bl', 'grpbl') else mode, combine='spw', refant=m3.REFANT, minsnr=3.0, minblperant=4,
              uvrange=UVR, gaintable=['peel_p.G'], spwmap=[[0] * 32])
    res['gaincal_calls'] = {'p': gp, 'ap': ga}
    m2.show('gaincal', gp); gaincal(**gp)
    apmap = [0] * 32
    if mode == 'grpbl':
        for g in range(8):
            cg = dict(ga, spw=f'{4 * g}~{4 * g + 3}', append=g > 0); m2.show('gaincal', cg); gaincal(**cg)
        apmap = [4 * (i // 4) for i in range(32)]; res['gaincal_calls']['ap'] = dict(ga, spw='groups of 4, append')
    else:
        m2.show('gaincal', ga); gaincal(**ga)
    tabs = ['peel_p.G', 'peel_ap.G']
    if mode in ('bl', 'grpbl'):
        from casatasks import blcal
        gb = dict(vis='only.ms', caltable='peel_bl.M', solint='inf', combine='spw', freqdep=False, calmode='ap', solnorm=False, uvrange=UVR,
                  gaintable=['peel_p.G', 'peel_ap.G'], spwmap=[[0] * 32, apmap])
        res['gaincal_calls']['bl'] = gb; m2.show('blcal', gb); blcal(**gb); tabs.append('peel_bl.M')
    for c in tabs:
        tb.open(c); fl = tb.getcol('FLAG'); G = tb.getcol('CPARAM'); tb.close(); ok = ~fl
        res[c] = {'flagged_frac': float(fl.mean()), 'amp_median': float(np.median(np.abs(G[ok]))) if ok.any() else None,
                  'amp_p5_p95': [float(np.percentile(np.abs(G[ok]), 5)), float(np.percentile(np.abs(G[ok]), 95))] if ok.any() else None,
                  'phase_spread_deg': float(np.degrees(np.std(np.angle(G[ok])))) if ok.any() else None}
        print(f"p{P} {mode}: {c} flagged {100 * res[c]['flagged_frac']:.1f} %, |g| median {res[c]['amp_median']}, 5-95 % {res[c]['amp_p5_p95']}", flush=True)
    predict('peel.ms', pm)
    cb = calibrater(); cb.open('peel.ms', addcorr=False, addmodel=False)
    cb.setapply(table='peel_p.G', spwmap=[0] * 32, interp='linear'); cb.setapply(table='peel_ap.G', spwmap=apmap, interp='linear')
    if mode in ('bl', 'grpbl'):
        cb.setapply(table='peel_bl.M', spwmap=[0] * 32, interp='nearest')
    cb.corrupt(); cb.close()
    tb.open('peel.ms', nomodify=False)
    for r0 in range(0, tb.nrows(), 200000):
        n = min(200000, tb.nrows() - r0); tb.putcol('CORRECTED_DATA', tb.getcol('DATA', r0, n), r0, n)
    tb.close(); uvsub(vis='peel.ms')
    print(f'p{P} {mode}: B removed', round((time.time() - t0) / 60, 1), 'min', flush=True)

    with get_context("spawn").Pool(2) as pool:
        chk = dict(pool.map(dirty, [(W, 'old.ms', 'corrected', 'current', pc), (W, 'peel.ms', 'corrected', 'repeel', pc)]))
    res['check'] = chk; res['accepted'], res['reasons'] = m3lib.peel_accept(chk['current'], chk['repeel']); res['wall_min'] = (time.time() - t0) / 60
    for n, v in chk.items():
        print(f"p{P} {n}: |peak| B {v['abs_peak_mJy_B']:.4f} mJy, rms {v['rms_uJy']:.2f} uJy, line through B S/N {v['line_through_B']['max_snr']:.1f} (PA {v['line_through_B']['pa_deg']})", flush=True)
    m3.jsave(f'M3_peelB2_p{P}_{mode}.json', res)
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(14, 7.4)); s = chk['repeel']['rms_uJy'] * 1e-6
    for i, n in enumerate(('current', 'repeel')):
        I = np.load(os.path.join(W, f'chk_{n}.npy')); ax[i].imshow(I, origin='lower', cmap='gray', vmin=-4 * s, vmax=4 * s, extent=[800, -800, -800, 800])
        x, y = chk[n]['pix']['B']; ax[i].plot(800 - x, y - 800, 'o', mfc='none', mec='c', ms=14)
        ax[i].set_title(f"p{P} {dict(current='current (first peel, R1p+R2p)', repeel=f'B re-peeled after self-cal, {mode}')[n]}: B {chk[n]['abs_peak_mJy_B']:.3f} mJy, "
                        f"rms {chk[n]['rms_uJy']:.1f} uJy, line S/N {chk[n]['line_through_B']['max_snr']:.0f}", fontsize=10)
        ax[i].set_xlabel('arcsec (east left)')
    plt.tight_layout(); plt.savefig(os.path.join(FIGDIR, f'v3_M3_peelB2_p{P}_{mode}.png'), dpi=60)
    print(f'M3 peelB2 prep p{P} {mode} done in {res["wall_min"]:.1f} min: accepted {res["accepted"]} {res["reasons"]}', flush=True)


def writeback(mode):
    from casatools import table
    fid = m2.fieldmap()[P]; W = wdir(mode); t0 = time.time()
    pr = m3.jload(f'M3_peelB2_p{P}_{mode}.json'); assert pr['accepted'], f'prep {mode} not accepted: {pr["reasons"]}'
    assert not os.path.exists(os.path.join(m3.QA, f'M3_peelB2_writeback_p{P}.json')), 'already written back'
    tb = table()
    tb.open(os.path.join(W, 'old.ms')); ko = _keys(tb); Co = tb.getcol('CORRECTED_DATA'); tb.close()
    tb.open(os.path.join(W, 'peel.ms')); kp = _keys(tb); Cp = tb.getcol('CORRECTED_DATA'); tb.close()
    j = m3lib.match_rows(ko, kp); assert (j >= 0).all() and len(kp) == len(ko), 'old.ms and peel.ms hold different rows'
    Cp = Cp[:, :, j]                                                                    # split re-sorts rows (2026-11-15): reorder to old.ms
    plan = _a_rows(fid, ko); md = 0.0; nrow = 0
    for s_, rows, idx in plan:                                                          # pass 1: verify
        tb.open(s_); C = tb.getcol('CORRECTED_DATA')[:, :, rows]; tb.close(); md = max(md, float(np.abs(C - Co[:, :, idx]).max()))
    assert md <= 1e-5, f'a.mms CORRECTED differs from old.ms CORRECTED by {md:.2e} Jy: not the expected state'
    for s_, rows, idx in plan:                                                          # pass 2: write
        tb.open(s_, nomodify=False); C = tb.getcol('CORRECTED_DATA'); C[:, :, rows] = Cp[:, :, idx]; tb.putcol('CORRECTED_DATA', C); tb.close(); nrow += len(rows)
    m3.jsave(f'M3_peelB2_writeback_p{P}.json', {'mode': mode, 'rows': nrow, 'column': 'CORRECTED_DATA (DATA unchanged)', 'max_abs_diff_before_Jy': md,
                                                'wall_min': (time.time() - t0) / 60, 'when': time.strftime('%Y-%m-%d %H:%M UTC', time.gmtime())})
    print(f'M3 peelB2 writeback p{P} {mode} done: {nrow} rows, a.mms vs old.ms CORRECTED max |diff| {md:.2e} Jy', flush=True)


def revert(mode):
    """a.mms CORRECTED of p30 must equal this mode's peel.ms CORRECTED (the written state); then := old.ms CORRECTED (first peel, R1p+R2p)"""
    from casatools import table
    fid = m2.fieldmap()[P]; W = wdir(mode); t0 = time.time(); wb = os.path.join(m3.QA, f'M3_peelB2_writeback_p{P}.json')
    assert os.path.exists(wb) and m3.jload(os.path.basename(wb))['mode'] == mode, f'{mode} is not the written mode'
    tb = table(); tb.open(os.path.join(W, 'old.ms')); ko = _keys(tb); Co = tb.getcol('CORRECTED_DATA'); tb.close()
    tb.open(os.path.join(W, 'peel.ms')); kp = _keys(tb); Cp = tb.getcol('CORRECTED_DATA'); tb.close(); Cp = Cp[:, :, m3lib.match_rows(ko, kp)]
    plan = _a_rows(fid, ko); md = 0.0; nrow = 0
    for s_, rows, idx in plan:
        tb.open(s_); C = tb.getcol('CORRECTED_DATA')[:, :, rows]; tb.close(); md = max(md, float(np.abs(C - Cp[:, :, idx]).max()))
    assert md <= 1e-5, f'a.mms CORRECTED is not the written {mode} state ({md:.2e} Jy)'
    for s_, rows, idx in plan:
        tb.open(s_, nomodify=False); C = tb.getcol('CORRECTED_DATA'); C[:, :, rows] = Co[:, :, idx]; tb.putcol('CORRECTED_DATA', C); tb.close(); nrow += len(rows)
    d = m3.jload(os.path.basename(wb)); d.update(reverted=time.strftime('%Y-%m-%d %H:%M UTC', time.gmtime()), revert_check_Jy=md)
    m3.jsave(f'M3_peelB2_writeback_p{P}_{mode}_reverted.json', d); os.remove(wb)
    print(f'M3 peelB2 revert p{P} {mode} done: {nrow} rows back to the first peel ({md:.2e} Jy)', flush=True)


if __name__ == '__main__':
    {'prep': prep, 'writeback': writeback, 'revert': revert}[sys.argv[1]](*sys.argv[2:])
