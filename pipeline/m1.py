"""M1: data for all 67 pointings (mms stage under mpicasa: serial createmms re-reads the input per sub-MS, ~10 h for 102 GB) (design part 2 §3; user decisions 2026-11-12).
Per EB: split of all its target pointings from the read-only pipeline MS (CORRECTED, width 4, RR+LL, ALL baselines kept; the
3250 m cut is applied at imaging), v3 extra flags, obs 13 fully flagged, ea14 flagged in obs 1. Then concat of the 25 EBs ->
one MMS (64 sub-MS; POINTING not copied). Checks against the pipeline row counts; PSF of every pointing (all baselines and
<= 3250 m: beam and relative noise); backup of the MMS to disk; removal of the per-EB splits and the concat MS (user OK
2026-11-12, only after the checks pass).
Stages: split <eb> | concat | mms | check | psf <pointing> <all|cut> | psfsum | backup_verify | cleanup
Usage: $PY -I m1.py <stage> [args]   (run from imaging_v3/logs)"""
import glob, json, os, shutil, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import v3lib, m1lib, s_v0split

W = os.path.join(v3lib.SHM, 'M1'); SPL = os.path.join(W, 'split'); CV = os.path.join(W, 'all.ms'); MMS = os.path.join(W, 'm31_m1.mms')
QA = os.path.join(v3lib.ROOT, 'qa'); BACKUP = os.path.join(v3lib.ROOT, 'data_m1')
FLAG_OBS = [13]; FLAG_ANT = [(1, 'ea14')]


def show(name, c):
    print(name + '(' + ', '.join(f'{k}={v!r}' for k, v in c.items()) + ')', flush=True)


def jload(n):
    return json.load(open(os.path.join(QA, n)))


def jsave(n, d):
    p = os.path.join(QA, n); os.makedirs(os.path.dirname(p), exist_ok=True)
    json.dump(d, open(p + '.tmp', 'w'), indent=1); os.replace(p + '.tmp', p)


def gb(p):
    return sum(os.path.getsize(os.path.join(d, f)) for d, _, fs in os.walk(p) for f in fs) / 1e9


def name2pointing():
    return {v['name']: int(k) for k, v in jload('pointings.json').items()}


def per_field(ms, n2p=None):
    """[{'obs', 'pointing', 'rows', 'flagged'}] per (observation, field), from OBSERVATION_ID, FIELD_ID and FLAG read in chunks
    (casatools TaQL group-by fails here: 'Unable to create table')."""
    from casatools import table
    tb = table(); tb.open(ms + '/FIELD'); names = list(tb.getcol('NAME')); tb.close()
    tb.open(ms); N = tb.nrows(); acc = {}
    for s in range(0, N, 1000000):
        m = min(1000000, N - s); o = tb.getcol('OBSERVATION_ID', s, m); f = tb.getcol('FIELD_ID', s, m)
        F = tb.getcol('FLAG', s, m); nf = F.sum(axis=(0, 1)); ne = F.shape[0] * F.shape[1]
        key = o.astype(np.int64) * 1000 + f
        for k in np.unique(key):
            w = key == k; a = acc.setdefault(int(k), [0, 0, 0]); a[0] += int(w.sum()); a[1] += int(nf[w].sum()); a[2] += int(w.sum()) * ne
    tb.close()
    n2p = n2p or name2pointing()
    return [{'obs': k // 1000, 'pointing': n2p[names[k % 1000]], 'rows': v[0], 'flagged': v[1] / v[2]} for k, v in sorted(acc.items())]


def field_rows(ms):
    """{field_id: rows} from FIELD_ID only."""
    from casatools import table
    tb = table(); tb.open(ms); f = tb.getcol('FIELD_ID'); tb.close()
    u, n = np.unique(f, return_counts=True); return dict(zip(u.tolist(), n.tolist()))


# ---------------- split (one EB) ----------------
def split(eb):
    from casatasks import split as casa_split, flagdata
    from casatools import table
    t0 = time.time(); m = jload('eb_map.json')[eb]; src = os.path.join(v3lib.PIPE_ROOT, m['folder'], m['ms'])
    tb = table(); tb.open(src + '/FIELD'); names = list(tb.getcol('NAME')); tb.close()
    tf = m1lib.target_fields(names, name2pointing())
    os.makedirs(SPL, exist_ok=True); o = os.path.join(SPL, f'{eb}.ms'); shutil.rmtree(o, ignore_errors=True)
    c = dict(vis=src, outputvis=o, field=','.join(n for n, _ in tf), datacolumn='corrected', width=4, correlation='RR,LL',
             timebin='0s', keepflags=True)
    show('split', c); casa_split(**c)
    calls, skipped = [], []
    obs = int(eb[2:])
    extra = s_v0split.extra_flags(eb) + ([{'mode': 'manual'}] if obs in FLAG_OBS else []) \
        + [{'mode': 'manual', 'antenna': a} for ob, a in FLAG_ANT if ob == obs]
    for fl in extra:
        show('flagdata', dict(vis=o, flagbackup=False, **fl))
        try:
            flagdata(vis=o, flagbackup=False, **fl); calls.append(fl)
        except RuntimeError as e:                    # a time window with no data of these pointings
            if 'NullSelection' not in str(e):
                raise
            skipped.append(fl); print(f'  flag selects no rows here, skipped: {fl}', flush=True)
    pf = per_field(o)
    fp = field_rows(src)
    n2p = name2pointing(); exp = {str(n2p[names[f]]): {eb: {'rows': int(n)}} for f, n in fp.items() if names[f] in n2p}
    mism = m1lib.row_mismatches({(eb, r['pointing']): r['rows'] for r in pf}, exp)
    out = {'call': c, 'rows_vs_pipeline': 'equal' if not mism else [list(x) for x in mism], 'n_pointings': len(tf), 'flag_calls': calls, 'flag_skipped': skipped, 'gb': gb(o),
           'rows': {str(r['pointing']): r['rows'] for r in pf}, 'flagged': {str(r['pointing']): r['flagged'] for r in pf},
           'wall_min': (time.time() - t0) / 60}
    jsave(f'M1_split/{eb}.json', out)
    print(f"M1 split {eb} done: {len(tf)} pointings, {out['gb']:.1f} GB, {out['wall_min']:.1f} min", flush=True)


# ---------------- concat + MMS ----------------
def concat():
    from casatasks import concat as casa_concat
    from casatools import table
    parts = [os.path.join(SPL, f'eb{o:02d}.ms') for o in v3lib.EB25]
    miss = [p for p in parts if not os.path.isdir(p)]
    assert not miss, f'missing splits {miss}'
    shutil.rmtree(CV, ignore_errors=True)
    c = dict(vis=parts, concatvis=CV, copypointing=False); show('concat', dict(c, vis=f'{len(parts)} EB splits eb00..eb24'))
    t0 = time.time(); casa_concat(**c)
    tb = table(); tb.open(CV + '/FIELD'); names = list(tb.getcol('NAME')); tb.close()
    n2p = name2pointing(); fmap = {str(i): n2p[n] for i, n in enumerate(names)}
    tb.open(CV + '/OBSERVATION'); tr = tb.getcol('TIME_RANGE')[0]; tb.close()
    t_in = []
    for p in parts:
        tb.open(p + '/OBSERVATION'); t_in.append(float(tb.getcol('TIME_RANGE')[0][0])); tb.close()
    assert np.allclose(tr, t_in), 'concat OBSERVATION order differs from eb00..eb24'
    jsave('M1_fields.json', {'field_id_to_pointing': fmap, 'obs_id_is_eb_number': True, 'note': 'concat FIELD IDs of the M1 MMS'})
    print(f'M1 concat done in {(time.time() - t0) / 60:.1f} min, {gb(CV):.1f} GB, {len(names)} fields', flush=True)


def mms():
    from casatasks import mstransform
    from casatools import table
    tb = table()
    for sub in ('POINTING', 'SYSPOWER'):
        if os.path.isdir(os.path.join(CV, sub)):
            tb.open(os.path.join(CV, sub), nomodify=False); n = tb.nrows(); tb.removerows(list(range(n))); tb.close()
            print(f'{sub}: removed {n} rows on {CV}', flush=True)
    shutil.rmtree(MMS, ignore_errors=True); shutil.rmtree(MMS + '.data', ignore_errors=True)
    c = dict(vis=CV, outputvis=MMS, createmms=True, separationaxis='auto', numsubms=64, datacolumn='data', keepflags=True)
    show('mstransform', c); t0 = time.time(); mstransform(**c)
    tb.open(CV); n_cv = tb.nrows(); tb.close(); tb.open(MMS); n_m = tb.nrows(); tb.close()
    assert n_cv == n_m, f'MMS rows {n_m} != concat rows {n_cv}'
    print(f'M1 mms done in {(time.time() - t0) / 60:.1f} min, {gb(MMS):.1f} GB, {n_m} rows', flush=True)


# ---------------- checks ----------------
def check():
    from casatools import table
    pf = per_field(MMS); problems = []
    tot = {}
    for r in pf:
        tot[r['pointing']] = tot.get(r['pointing'], 0) + r['rows']
    size = jload('M1_size.json')['per_pointing']
    problems += [f"pointing {p}: MMS rows {tot.get(int(p))}, pipeline {v['rows']}" for p, v in size.items() if tot.get(int(p)) != v['rows']]
    sp = {os.path.basename(f)[:-5]: json.load(open(f)) for f in glob.glob(os.path.join(QA, 'M1_split', 'eb*.json'))}
    for r in pf:
        s = sp[f"eb{r['obs']:02d}"]
        if s['rows'].get(str(r['pointing'])) != r['rows'] or abs(s['flagged'][str(r['pointing'])] - r['flagged']) > 1e-9:
            problems.append(f"obs {r['obs']} pointing {r['pointing']}: MMS differs from its split")
    per_obs = {}
    for o in sorted({r['obs'] for r in pf}):
        w = [r for r in pf if r['obs'] == o]; per_obs[o] = float(np.average([r['flagged'] for r in w], weights=[r['rows'] for r in w]))
    tb = table(); tb.open(MMS + '/ANTENNA'); an = list(tb.getcol('NAME')); tb.close()
    ant_full = {}
    for o, a in FLAG_ANT:
        i = an.index(a)
        tb.open(MMS); q = tb.query(f'OBSERVATION_ID=={o} && (ANTENNA1=={i} || ANTENNA2=={i})', columns='FLAG')
        ant_full[(o, a)] = float(q.getcol('FLAG').mean()); q.close(); tb.close()
    problems += m1lib.flag_problems(per_obs, FLAG_OBS, ant_full)
    out = {'verdict': 'ok' if not problems else 'problems', 'problems': problems, 'per_obs_flagged': {str(k): v for k, v in per_obs.items()},
           'ant_flagged': {f'{o} {a}': v for (o, a), v in ant_full.items()}, 'per_obs_pointing': pf, 'mms_gb': gb(MMS),
           'split_rows_vs_pipeline': {k: v.get('rows_vs_pipeline') for k, v in sp.items()}}
    problems += [f'{k}: split rows differ from the pipeline MS' for k, v in sp.items() if v.get('rows_vs_pipeline') != 'equal']
    out['problems'] = problems; out['verdict'] = 'ok' if not problems else 'problems'
    jsave('M1_checks.json', out)
    print(f"M1 check {out['verdict']}: {len(problems)} problems; MMS {out['mms_gb']:.1f} GB", flush=True)
    for p in problems[:20]:
        print('  ', p, flush=True)
    sys.exit(0 if not problems else 3)


# ---------------- PSF per pointing ----------------
def psf_stats(n):
    from casatools import image
    ia = image(); ia.open(n + '.psf'); P = ia.getchunk()[:, :, 0, 0]; b = ia.restoringbeam(); ia.close()
    ia.open(n + '.sumwt'); sw = float(ia.getchunk().sum()); ia.close()
    c = np.array(np.unravel_index(np.argmax(P), P.shape)); yy, xx = np.indices(P.shape); r = np.hypot(xx - c[1], yy - c[0]) * 0.5
    bmaj, bmin = b['major']['value'], b['minor']['value']; om_g = np.pi * bmaj * bmin / (4 * np.log(2)) / 0.25
    prof = [float(P[(r >= a) & (r < a + 0.5)].mean()) for a in np.arange(0, 20, 0.5)]
    null = next((i * 0.5 for i, v in enumerate(prof) if v <= 0), 20.0)
    return {'bmaj': bmaj, 'bmin': bmin, 'bpa': b['positionangle']['value'], 'sumwt': sw, 'first_null_arcsec': null,
            'dirty_area_over_gauss': float(P[r < null].sum() / om_g), 'max_sidelobe_out_5arcsec': float(P[r > 5].max())}


def psf(pointing, case):
    from casatasks import tclean
    fmap = {v: k for k, v in jload('M1_fields.json')['field_id_to_pointing'].items()}
    d = os.path.join(W, 'psf'); os.makedirs(d, exist_ok=True); n = os.path.join(d, f'p{int(pointing):02d}_{case}')
    for x in glob.glob(n + '.*'):
        shutil.rmtree(x, ignore_errors=True)
    c = dict(vis=MMS, imagename=n, field=fmap[int(pointing)], datacolumn='data', imsize=512, cell='0.5arcsec', specmode='mfs',
             gridder='standard', weighting='natural', niter=0, calcres=False, calcpsf=True, pblimit=-0.01,
             uvrange='<3250m' if case == 'cut' else '')
    t0 = time.time(); tclean(**c); s = psf_stats(n); s['wall_min'] = (time.time() - t0) / 60
    jsave(f'M1_psf/p{int(pointing):02d}_{case}.json', s)
    print(f"M1 psf p{pointing} {case}: {s['bmaj']:.2f}x{s['bmin']:.2f} sumwt {s['sumwt']:.3g} ({s['wall_min']:.1f} min)", flush=True)


def psfsum():
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    pts = jload('pointings.json'); out = {}
    for f in sorted(glob.glob(os.path.join(QA, 'M1_psf', 'p*_*.json'))):
        b = os.path.basename(f)[:-5]; p, case = b[1:].split('_'); p = str(int(p)); out.setdefault(p, {})[case] = json.load(open(f))
    ref = out.get('60', {}).get('cut', {}).get('sumwt')
    for p, d in out.items():
        for case, s in d.items():
            s['noise_rel_p60_cut'] = float(np.sqrt(ref / s['sumwt'])) if ref else None
    summ = {}
    for reg, sel in (('2-28', lambda p: int(p) <= 28), ('29-68', lambda p: int(p) > 28)):
        for case in ('all', 'cut'):
            v = [d[case] for p, d in out.items() if sel(p) and case in d]
            if v:
                summ[f'{reg} {case}'] = {q: [float(np.min([x[q] for x in v])), float(np.median([x[q] for x in v])), float(np.max([x[q] for x in v]))]
                                         for q in ('bmaj', 'bmin', 'noise_rel_p60_cut', 'dirty_area_over_gauss')}
    jsave('M1_psf_pointings.json', {'per_pointing': out, 'summary_min_median_max': summ})
    fig, ax = plt.subplots(1, 3, figsize=(16, 6))
    for k, (case, q, lab) in enumerate((('cut', 'area', 'beam area, <= 3250 m (arcsec²)'), ('all', 'area', 'beam area, all baselines (arcsec²)'),
                                         ('cut', 'noise_rel_p60_cut', 'noise relative to pointing 60, <= 3250 m'))):
        xs, ys, vs = [], [], []
        for p, d in out.items():
            if case in d:
                s = d[case]; xs.append(pts[p]['ra']); ys.append(pts[p]['dec'])
                vs.append(np.pi * s['bmaj'] * s['bmin'] / (4 * np.log(2)) if q == 'area' else s[q])
        sc = ax[k].scatter(xs, ys, c=vs, s=260, cmap='viridis'); plt.colorbar(sc, ax=ax[k], shrink=0.8); ax[k].invert_xaxis()
        for p in out:
            ax[k].text(pts[p]['ra'], pts[p]['dec'], p, fontsize=6, ha='center', va='center', color='w')
        ax[k].set_title(lab, fontsize=10); ax[k].set_xlabel('RA (deg)'); ax[k].set_ylabel('Dec (deg)')
    fig.suptitle('M1: natural-weighted beam and relative noise per pointing (PSF of each pointing, tclean niter 0)', fontsize=11)
    fig.tight_layout()
    for d in (os.path.join(v3lib.ROOT, 'products', 'figs'),):
        fig.savefig(os.path.join(d, 'v3_M1_psf_map.png'), dpi=110)
    print('M1 psfsum done', json.dumps(summ), flush=True)


# ---------------- backup check, cleanup ----------------
def backup_verify():
    dst = os.path.join(BACKUP, os.path.basename(MMS))
    def files(root):
        return {os.path.relpath(os.path.join(d, f), root): os.path.getsize(os.path.join(d, f)) for d, _, fs in os.walk(root) for f in fs}
    a, b = files(MMS), files(dst)
    bad = [k for k in a if b.get(k) != a[k]] + [k for k in b if k not in a]
    out = {'src': MMS, 'dst': dst, 'n_files': len(a), 'gb': sum(a.values()) / 1e9, 'mismatches': bad[:20], 'ok': not bad}
    jsave('M1_backup.json', out); print(f"M1 backup {'ok' if not bad else 'MISMATCH'}: {len(a)} files, {out['gb']:.1f} GB", flush=True)
    sys.exit(0 if not bad else 4)


def cleanup():
    c = jload('M1_checks.json'); assert c['verdict'] == 'ok', 'checks did not pass: nothing removed'
    freed = gb(SPL) + gb(CV)
    shutil.rmtree(SPL); shutil.rmtree(CV)
    jsave('M1_cleanup.json', {'removed': [SPL, CV], 'gb': freed, 'when': time.strftime('%Y-%m-%d %H:%M UTC', time.gmtime()),
                              'authorised': 'user 2026-11-12: delete once the MMS passes the checks'})
    print(f'M1 cleanup done: {freed:.0f} GB freed (EB splits and concat MS)', flush=True)


if __name__ == '__main__':
    a = sys.argv[sys.argv.index(next(x for x in sys.argv if x.endswith('m1.py'))) + 1:]    # also under 'casa -c m1.py ...' (mpicasa)
    st, args = a[0], a[1:]
    {'split': split, 'concat': concat, 'mms': mms, 'check': check, 'psf': psf, 'psfsum': psfsum,
     'backup_verify': backup_verify, 'cleanup': cleanup}[st](*args)
