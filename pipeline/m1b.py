"""M1b: time averaging of the M1 MMS to 9 s, 8 MHz channels kept (user 2026-11-13; analysis qa/M2_mms_size.json).
  avg              mstransform of the 3 s MMS (64 sub-MS) to 9 s (MMS in -> MMS out, sub-MS in parallel; run under mpicasa)
  check            per (obs, pointing): row ratio and unflagged weight (conserved within 0.1 %; the row-based flagged fraction is not
                   conserved by averaging, first check run 2026-11-13); obs 13 and ea14/obs 1 still 100 % flagged; FIELD table unchanged
  r0 <pointing>    R0 image from the 9 s MMS with exactly the M2 R0 settings (mpicasa)
  r0score <p>      scores of the 9 s R0 image, as for the M2 R0 image
  compare          9 s vs 3 s (M2) scores for pointings 59 and 38 -> verdict
  cleanup          delete the 3 s MMS in the work folder (user OK 2026-11-13, only if check and compare are ok); the disk backup stays
Usage: $PY -I m1b.py <stage> [args]   (run from imaging_v3/logs)"""
import glob, json, os, shutil, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import v3lib, m1lib, m1, m2, img_scores

MMS3 = m1.MMS; MMS9 = os.path.join(v3lib.SHM, 'M1', 'm31_m1_9s.mms'); W = os.path.join(v3lib.SHM, 'M1b')
SAMPLES = (59, 38)
show, jload, jsave = m1.show, m1.jload, m1.jsave


def avg():
    from casatasks import mstransform
    from casatools import table
    shutil.rmtree(MMS9, ignore_errors=True)
    c = dict(vis=MMS3, outputvis=MMS9, datacolumn='data', timeaverage=True, timebin='9s', keepflags=True)
    show('mstransform', c); t0 = time.time(); mstransform(**c)
    tb = table(); tb.open(MMS3); n3 = tb.nrows(); tb.close(); tb.open(MMS9); n9 = tb.nrows(); tb.close()
    jsave('M1b_avg.json', {'call': c, 'rows_3s': n3, 'rows_9s': n9, 'ratio': n9 / n3, 'gb_3s': m1.gb(MMS3), 'gb_9s': m1.gb(MMS9),
                           'n_subms': len(glob.glob(os.path.join(MMS9, 'SUBMSS', '*.ms'))), 'wall_min': (time.time() - t0) / 60})
    print(f'M1b avg done in {(time.time() - t0) / 60:.1f} min: rows {n3} -> {n9} ({n9 / n3:.3f}), {m1.gb(MMS9):.1f} GB', flush=True)


def _pairs_sub(sub):
    """{(obs, field): [rows, flagged samples, samples, unflagged weight]} of one sub-MS, chunked numpy reads (no TaQL group-by)."""
    from casatools import table
    tb = table(); tb.open(sub); N = tb.nrows(); acc = {}
    for s0 in range(0, N, 1000000):
        m = min(1000000, N - s0); o = tb.getcol('OBSERVATION_ID', s0, m); f = tb.getcol('FIELD_ID', s0, m)
        F = tb.getcol('FLAG', s0, m); Wt = tb.getcol('WEIGHT', s0, m)                       # F (corr, chan, row), W (corr, row)
        good = ~F; nf = F.sum(axis=(0, 1)); ne = F.shape[0] * F.shape[1]; ws = (good * Wt[:, None, :]).sum(axis=(0, 1))
        key = o.astype(np.int64) * 1000 + f
        for k in np.unique(key):
            w = key == k; a = acc.setdefault(int(k), [0, 0, 0, 0.0])
            a[0] += int(w.sum()); a[1] += int(nf[w].sum()); a[2] += int(w.sum()) * ne; a[3] += float(ws[w].sum())
    tb.close(); return acc


def per_pair(ms):
    from multiprocessing import Pool
    with Pool(32) as P:
        parts = P.map(_pairs_sub, sorted(glob.glob(os.path.join(ms, 'SUBMSS', '*.ms'))))
    acc = {}
    for d in parts:
        for k, v in d.items():
            a = acc.setdefault(k, [0, 0, 0, 0.0]); a[:] = [a[i] + v[i] for i in range(4)]
    names = _names(ms); n2p = m1.name2pointing()
    return [{'obs': k // 1000, 'pointing': n2p[names[k % 1000]], 'rows': v[0], 'flagged': v[1] / v[2], 'wsum': v[3]} for k, v in sorted(acc.items())]


def check():
    from casatools import table
    if _names(MMS9) != _names(MMS3):                                                  # field IDs (= pointing numbers) must not be re-indexed
        print('M1b check: FIELD table differs from the 3 s MMS', flush=True); sys.exit(3)
    t0 = time.time(); before = per_pair(MMS3); after = per_pair(MMS9)
    problems = m1lib.avg_problems(before, after)
    per_obs = {}
    for o in sorted({r['obs'] for r in after}):
        w = [r for r in after if r['obs'] == o]; per_obs[o] = float(np.average([r['flagged'] for r in w], weights=[r['rows'] for r in w]))
    tb = table(); tb.open(MMS9 + '/ANTENNA'); an = list(tb.getcol('NAME')); tb.close(); ant_full = {}
    for o, a in m1.FLAG_ANT:
        i = an.index(a); tb.open(MMS9)
        q = tb.query(f'OBSERVATION_ID=={o} && (ANTENNA1=={i} || ANTENNA2=={i})', columns='FLAG'); ant_full[(o, a)] = float(q.getcol('FLAG').mean()); q.close(); tb.close()
    problems += m1lib.flag_problems(per_obs, m1.FLAG_OBS, ant_full)
    b = {(r['obs'], r['pointing']): r for r in before}
    wr = [r['wsum'] / b[(r['obs'], r['pointing'])]['wsum'] for r in after if b.get((r['obs'], r['pointing']), {}).get('wsum')]
    dflag = [r['flagged'] - b[(r['obs'], r['pointing'])]['flagged'] for r in after if (r['obs'], r['pointing']) in b]
    out = {'verdict': 'ok' if not problems else 'problems', 'problems': problems, 'n_pairs': len(before),
           'row_ratio_total': sum(r['rows'] for r in after) / sum(r['rows'] for r in before),
           'weight_ratio': {'min': min(wr), 'max': max(wr), 'total': sum(r['wsum'] for r in after) / sum(r['wsum'] for r in before)},
           'flag_change_pct_info': {'min': 100 * min(dflag), 'median': 100 * float(np.median(dflag)), 'max': 100 * max(dflag)},
           'per_obs_flagged': {str(k): v for k, v in per_obs.items()}, 'ant_flagged': {f'{o} {a}': v for (o, a), v in ant_full.items()},
           'before': before, 'after': after, 'wall_min': (time.time() - t0) / 60,
           'note': 'first run (2026-11-13) tested the row-based flagged fraction (<= 2 % drop): wrong test, 825 of 870 pairs failed although the unflagged weight was conserved'}
    jsave('M1b_checks.json', out)
    print(f"M1b check {out['verdict']}: {len(problems)} problems; {len(before)} pairs; row ratio {out['row_ratio_total']:.4f}; "
          f"weight ratio {out['weight_ratio']}; flag change (info) {out['flag_change_pct_info']}", flush=True)
    for p in problems[:20]:
        print('  ', p, flush=True)
    sys.exit(0 if not problems else 3)


def _names(ms):
    from casatools import table
    tb = table(); tb.open(ms + '/FIELD'); n = list(tb.getcol('NAME')); tb.close(); return n


def r0(pointing):
    """Same call as m2.r0, only vis and imagename differ."""
    from casatasks import tclean
    p = int(pointing); m3 = jload(f'M2_r0/p{p:02d}_call.json')['call']
    mk, pc, npx = m2._r0_mask(p); os.makedirs(W, exist_ok=True); n = os.path.join(W, f'R0_9s_p{p:02d}')
    for x in glob.glob(n + '.*'):
        shutil.rmtree(x, ignore_errors=True)
    c = dict(m3, vis=MMS9, imagename=n, mask=mk)
    diff = {k: (m3.get(k), v) for k, v in c.items() if m3.get(k) != v}
    assert set(diff) <= {'vis', 'imagename', 'mask'}, diff
    show('tclean', c); t0 = time.time(); tclean(**c)
    jsave(f'M1b_r0/p{p:02d}_call.json', {'call': c, 'differs_from_M2': {k: list(v) for k, v in diff.items()}, 'wall_min': (time.time() - t0) / 60})
    print(f'M1b r0 p{p} done in {(time.time() - t0) / 60:.1f} min', flush=True)


def _scores(n, p):
    I, cs = m2._img(n + '.image.tt0'); R, _ = m2._img(n + '.residual.tt0'); V, _ = m2._img(n + '.residual.tt0', True); K, _ = m2._img(n + '.mask')
    ok = np.isfinite(R) & (R != 0) & V; mad = lambda v: float(1.4826 * np.median(np.abs(v - np.median(v))))
    out = {'rms_imaged_area_uJy': 1e6 * mad(R[ok & (K < 0.5)]), 'max_abs_res_outside_mask_uJy': 1e6 * float(np.abs(R[ok & (K < 0.5)]).max()),
           'peak_image_mJy': 1e3 * float(np.nanmax(I))}
    s = next(x for x in jload('M2_census.json')['samples'] if x['pointing'] == p)
    if s['type'] == 'inside':
        src = next(x for x in jload('M2_census.json')['sources'] if x['id'] == s['source']); px = m2._pix(cs, src['ra'], src['dec'])
        yy, xx = np.indices(R.shape); r = np.hypot(xx - px[0], yy - px[1]) * 0.5; out['scores'] = img_scores.image_scores(I, R, K, V, r, px)
    return out


def r0score(pointing):
    p = int(pointing); out = {'9s': _scores(os.path.join(W, f'R0_9s_p{p:02d}'), p), '3s': _scores(os.path.join(m2.W, 'r0', f'R0_p{p:02d}'), p)}
    jsave(f'M1b_r0/p{p:02d}_scores.json', out)
    print(f"M1b r0score p{p}: 3 s rms {out['3s']['rms_imaged_area_uJy']:.2f}, 9 s rms {out['9s']['rms_imaged_area_uJy']:.2f} uJy", flush=True)


def compare():
    res, problems = {}, []
    for p in SAMPLES:
        d = jload(f'M1b_r0/p{p:02d}_scores.json'); a, b = d['3s'], d['9s']
        s3 = dict(a.get('scores', {}), rms_uJy=a['rms_imaged_area_uJy'], peak_mJy=a.get('scores', {}).get('peak_mJy', a['peak_image_mJy']))
        s9 = dict(b.get('scores', {}), rms_uJy=b['rms_imaged_area_uJy'], peak_mJy=b.get('scores', {}).get('peak_mJy', b['peak_image_mJy']))
        pr = m1lib.score_problems(s3, s9); problems += [f'pointing {p}: {x}' for x in pr]
        res[str(p)] = {'3s': {k: s3.get(k) for k in m1lib.SCORE_TOL}, '9s': {k: s9.get(k) for k in m1lib.SCORE_TOL}, 'problems': pr}
    out = {'verdict': 'ok' if not problems else 'problems', 'problems': problems, 'tolerance': m1lib.SCORE_TOL, 'pointings': res}
    jsave('M1b_compare.json', out)
    print(f"M1b compare {out['verdict']}: " + json.dumps(res, default=float)[:900], flush=True)
    sys.exit(0 if not problems else 3)


def cleanup():
    assert jload('M1b_checks.json')['verdict'] == 'ok' and jload('M1b_compare.json')['verdict'] == 'ok', 'M1b not verified: nothing removed'
    bk = jload('M1_backup.json'); assert bk['ok'] and os.path.isdir(os.path.join(m1.BACKUP, 'm31_m1.mms')), 'backup missing: nothing removed'
    freed = m1.gb(MMS3); shutil.rmtree(MMS3)
    jsave('M1b_cleanup.json', {'removed': [MMS3], 'gb': freed, 'backup_kept': os.path.join(m1.BACKUP, 'm31_m1.mms'), 'backup_record': {k: bk[k] for k in ('dst', 'n_files', 'gb', 'ok')},
                               'when': time.strftime('%Y-%m-%d %H:%M UTC', time.gmtime()), 'authorised': 'user 2026-11-13: delete the 3 s MMS in RAM once the 9 s MMS is verified; keep the disk backup'})
    print(f'M1b cleanup done: {freed:.0f} GB freed (3 s MMS in the work folder); backup on disk kept', flush=True)


if __name__ == '__main__':
    a = sys.argv[sys.argv.index(next(x for x in sys.argv if x.endswith('m1b.py'))) + 1:]
    {'avg': avg, 'check': check, 'r0': r0, 'r0score': r0score, 'compare': compare, 'cleanup': cleanup}[a[0]](*a[1:])
