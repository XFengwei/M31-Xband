"""F2 on the whole map (user 2026-11-24 ~20:45: "simply use the current E2 method to go on for the whole map", after the S5 peel decision).
The tested F2 stages (pipeline/f2.py) on F1's full grid: f2's globals are pointed at the full mosaic (67 pointings, 5000 x 7200, F1's call)
and its own folders; set name 'W' (whole map). Steps (run_f2full.sh):
  split          allW.mms: DATA = CORRECTED of the M4 MMS (M4/data/m4_9s.mms; holds the S5 peel since 2026-11-24), all 67 fields
  fstate         W_F.* = copy of F1's joint image set (M4/img/all_F.*: model, residual, pb, psf, mask, image), the start state
  [s5 <K>]       not used since the F1 remake (S5 is peeled in the M4 data); kept for the record
  subtract W W_F CORRECTED = DATA - prediction of F1's model; resid W W_F (single-term dirty image of it); residcheck W W_F
  detect / ext1 / maskunion as E2 of the test (rule 4 / 3.5 / 2 sigma, min 0.25 arcmin^2; scales 40, 80 px; gain 0.1; depth per mask area)
  final          F2 = W_F.image.tt0 - W_F.residual.tt0 + W_E2.image (F1's common beam)
Folders: <work>/F2/full, qa/F2full, logs/F2full. F1 files are only read."""
import os, sys, json, time, subprocess, shutil, glob
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) if '__file__' in dir() else os.environ['REL_PIPE'])
import numpy as np
import v3lib
import f2

f2.REG = 'all'; f2.CALL0 = json.load(open(os.path.join(v3lib.ROOT, 'qa', 'M4', 'M4_img', 'all_F_pass2.json')))['call']
f2.FIELDS = f2.CALL0['field']; f2.IMSIZE = f2.CALL0['imsize']; f2.PC = f2.CALL0['phasecenter']
f2.T = os.path.join(f2.F2, 'full'); f2.QA = os.path.join(v3lib.ROOT, 'qa', 'F2full'); f2.LOG = os.path.join(v3lib.LOGS, 'F2full')
for _d in (f2.T, f2.QA, f2.LOG):
    os.makedirs(_d, exist_ok=True)
F1SET = os.path.join(v3lib.SHM, 'M4', 'img', 'all_F')    # the new F1 (2026-11-25, S20 / S17 / S5 peeled; S5 already in the M4 data, so no s5 stage)


def split():
    from casatasks import mstransform
    from casatools import table
    o = f2.ms('W'); assert not os.path.exists(o), f'{o} exists'
    c = dict(vis=f2.MMS, outputvis=o, field=f2.FIELDS, datacolumn='corrected', reindex=False, keepflags=True, createmms=True, separationaxis='auto', numsubms=64)
    print('mstransform', c, flush=True); t0 = time.time(); mstransform(**c)
    tb = table(); tb.open(o); n = tb.nrows(); fl = np.unique(tb.getcol('FIELD_ID')); cols = tb.colnames(); tb.close()
    assert sorted(fl.tolist()) == sorted(int(x) for x in f2.FIELDS.split(',')) and 'CORRECTED_DATA' not in cols
    f2.jsave('F2full_split.json', {'call': c, 'rows': n, 'fields': len(fl), 'wall_min': (time.time() - t0) / 60})
    print(f'F2 split W done in {(time.time() - t0) / 60:.1f} min: {n} rows, {len(f2.subs("W"))} sub-MSs', flush=True)


def fstate():
    t0 = time.time(); out = {}
    for x in sorted(glob.glob(F1SET + '.*')):
        e = x[len(F1SET):]; d = os.path.join(f2.T, 'W_F' + e); shutil.rmtree(d, ignore_errors=True); shutil.copytree(x, d); out[e] = d
    f2.check_pb('W_F'); b = f2._beam(os.path.join(f2.T, 'W_F.image.tt0'))
    f2.jsave('F2full_fstate.json', {'from': F1SET + '.*', 'copied': sorted(out), 'beam_arcsec': b, 'wall_min': (time.time() - t0) / 60})
    print(f'F2 fstate done: {len(out)} images, beam {b}', flush=True)


def s5(K):
    import s5peel
    s5peel.writeback_into(K, f2.ms('W'))


def subtract(s, src, njob='16'):
    """f2.subtract, spawning this module (so that the subprocesses see the full-map settings)"""
    t0 = time.time(); f2.sky(src); S = f2.subs(s); run = []
    for i, s_ in enumerate(S):
        while sum(p.poll() is None for p in run) >= int(njob):
            time.sleep(2)
        run.append(subprocess.Popen([v3lib.PY, '-I', os.path.abspath(__file__), 'subone', s, src, s_], stdout=open(os.path.join(f2.LOG, f'sub_{s}_{i:02d}.out'), 'w'),
                                    stderr=subprocess.STDOUT, cwd=f2.LOG, env=dict(os.environ, OMP_NUM_THREADS='2')))
    rc = [p.wait() for p in run]; assert not any(rc), f'subtract failed: {rc}'
    shutil.rmtree(os.path.join(f2.T, f'pred_{s}'), ignore_errors=True)
    f2.jsave(f'F2_subtract_{s}.json', {'set': s, 'model_of': src, 'subms': len(S), 'wall_min': (time.time() - t0) / 60})
    print(f'F2 subtract {s} done in {(time.time() - t0) / 60:.1f} min (model of {src}, {len(S)} sub-MSs)', flush=True)


def niter_for(mask, ref_px='238175', ref_niter='1200'):
    """depth per mask area as in the test (E2: 1200 iterations for 238175 mask pixels)"""
    n = int(np.load(os.path.join(f2.T, mask + '.npy')).sum()); k = max(int(round(int(ref_niter) * n / int(ref_px), -2)), 1200)
    print(f'F2 niter {mask} {k} {n}', flush=True)


def dropisland(out, src, px, py):
    """<out>.mask/.npy = mask <src> without the island (scipy default 4-connected labels, as in the inspection) that holds pixel (px, py).
    Used 2026-11-25 (user: option B) to drop the island near RA 10.20 Dec 40.93 where E2 made a +/- model pair."""
    from casatools import image
    from scipy import ndimage
    m = np.load(os.path.join(f2.T, src + '.npy')); lab, n = ndimage.label(m); k = int(lab[int(px), int(py)]); assert k > 0, 'pixel not in the mask'
    o = m & (lab != k); np.save(os.path.join(f2.T, out + '.npy'), o)
    d = os.path.join(f2.T, out + '.mask'); shutil.rmtree(d, ignore_errors=True); shutil.copytree(os.path.join(f2.T, src + '.mask'), d)
    ia = image(); ia.open(d); sh = ia.shape(); ia.putchunk(o.astype(np.float32).reshape(sh)); ia.close()
    f2.jsave(f'F2full_dropisland_{out}.json', {'out': out, 'src': src, 'pixel': [int(px), int(py)], 'island_label': k, 'island_pixels': int((lab == k).sum()),
                                               'pixels_before': int(m.sum()), 'pixels_after': int(o.sum())})
    print(f'F2 dropisland {out} done: island {k} ({int((lab == k).sum())} px) removed, {int(o.sum())} px left', flush=True)


def final(e='W_E2', u='W_U'):
    """F2 = F1 state with its residual replaced by the extended clean: W_F.image.tt0 - W_F.residual.tt0 + <e>.image -> W_F2.image (+ .pbcor),
    with <e>.residual as the new residual; mask = F1's mask OR <u>"""
    from casatools import image
    g = lambda n: np.squeeze(f2._get(os.path.join(f2.T, n))).astype(np.float64)
    img = g('W_F.image.tt0') - g('W_F.residual.tt0') + g(e + '.image'); pb = g('W_F.pb.tt0')
    for n, a in (('W_F2.image', img), ('W_F2.image.pbcor', np.where(pb >= 0.1, img / np.maximum(pb, 1e-6), np.nan))):
        o = os.path.join(f2.T, n); shutil.rmtree(o, ignore_errors=True); shutil.copytree(os.path.join(f2.T, 'W_F.image.tt0'), o)
        ia = image(); ia.open(o); sh = ia.shape(); ia.putchunk(a.reshape(sh).astype(np.float32)); ia.close()
    o = os.path.join(f2.T, 'W_F2.mask'); shutil.rmtree(o, ignore_errors=True); shutil.copytree(os.path.join(f2.T, 'W_F.mask'), o)
    m = (g('W_F.mask') > 0.5) | np.load(os.path.join(f2.T, u + '.npy'))
    ia = image(); ia.open(o); sh = ia.shape(); ia.putchunk(m.astype(np.float32).reshape(sh)); ia.close()
    f2.jsave('F2full_final.json', {'image': f'W_F2.image = W_F.image.tt0 - W_F.residual.tt0 + {e}.image', 'residual': f'{e}.residual', 'mask': f'W_F.mask | {u}',
                                   'beam_arcsec': f2._beam(os.path.join(f2.T, 'W_F.image.tt0'))})
    print('F2 final done', flush=True)


def dropisland_radec(out, src, ra, dec, near_arcsec='30'):
    """release: as dropisland, with the island named by a sky position (deg) instead of a pixel. The island is the one that holds the position,
    else the nearest island within <near_arcsec>; if there is none, <out> = <src> and the record says so (nothing to drop in this run)."""
    from casatools import image
    from scipy import ndimage
    ia = image(); ia.open(os.path.join(f2.T, src + '.mask')); cs = ia.coordsys(); ia.close()
    w = cs.referencevalue(format='n')['numeric']; w[0], w[1] = np.radians(float(ra)), np.radians(float(dec)); px, py = [int(round(v)) for v in cs.topixel(w)['numeric'][:2]]
    m = np.load(os.path.join(f2.T, src + '.npy')); lab, n = ndimage.label(m); k = int(lab[px, py]) if 0 <= px < m.shape[0] and 0 <= py < m.shape[1] else 0; how = 'holds the position'
    if k == 0:
        r = int(round(float(near_arcsec) / 0.5)); x0, y0 = max(px - r, 0), max(py - r, 0); sub = lab[x0:px + r + 1, y0:py + r + 1]; ij = np.argwhere(sub > 0)
        if len(ij):
            d = np.hypot(ij[:, 0] + x0 - px, ij[:, 1] + y0 - py); j = ij[np.argmin(d)]
            if d.min() <= r:
                k = int(sub[j[0], j[1]]); how = f'nearest island, {d.min() * 0.5:.1f} arcsec away'
    if k == 0:
        np.save(os.path.join(f2.T, out + '.npy'), m); d_ = os.path.join(f2.T, out + '.mask'); shutil.rmtree(d_, ignore_errors=True); shutil.copytree(os.path.join(f2.T, src + '.mask'), d_)
        f2.jsave(f'F2full_dropisland_{out}.json', {'out': out, 'src': src, 'position_deg': [float(ra), float(dec)], 'pixel': [px, py], 'island_label': None,
                                                   'note': f'no island within {near_arcsec} arcsec: nothing dropped', 'pixels_after': int(m.sum())})
        print(f'F2 dropisland {out} done: no island at the position, {out} = {src}', flush=True); return
    ij = np.argwhere(lab == k)[0]; dropisland(out, src, int(ij[0]), int(ij[1]))
    p = os.path.join(f2.QA, f'F2full_dropisland_{out}.json'); d_ = json.load(open(p)); d_.update(position_deg=[float(ra), float(dec)], position_pixel=[px, py], chosen=how); json.dump(d_, open(p, 'w'), indent=1)


STAGES = dict(f2.STAGES, dropisland_radec=dropisland_radec,  split=split, fstate=fstate, s5=s5, subtract=subtract, niter=niter_for, final=final, dropisland=dropisland)
if __name__ == '__main__':
    av = sys.argv[sys.argv.index(next(x for x in sys.argv if x.endswith('f2full.py'))) + 1:]
    STAGES[av[0]](*av[1:])
