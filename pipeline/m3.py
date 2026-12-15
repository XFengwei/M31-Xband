"""M3: joint self-cal, tested on the S20 and A areas (design part 2 §3; plan agreed with the user 2026-11-13).
  resp       M3.1 response test (READ-ONLY on the 9 s MMS): S20's part 1 model (pointing 60, P3, components within 10") is Fourier-transformed
             exactly (separable sum over its 41 x 41 pixel grid, no primary beam) at S20's position in pointings 60, 68, 59, 56, 67, and at
             5 control positions at the same distance from each pointing centre (PA + 60 k deg); per (pointing, obs, scan, spw, polarisation)
             the response g = sum w conj(M) D / sum w |M|^2 (the bsub fit of part 1, with the full model instead of a point);
             also per 9 s integration (S20 only, all spws together; each pointing has ONE ~2 min scan per EB);
             DATA = pipeline calibration; baselines <= 3250 m. -> qa/M3_resp.npz
  respsum    response vs the CASA PB, EB-to-EB and scan-to-scan scatter, RR/LL, controls; criteria fixed beforehand -> qa/M3_resp.json + figure
  --- M3.2 subtraction of bright sources outside the imaged area (test areas 's20', 'a'; working copies, the 9 s MMS is not changed) ---
  area <a>           working MMS of the area's pointings (mstransform, reindex=False: field IDs as in the M1 MMS, mapped by qa/M1_fields.json) (mpicasa)
  r0 <a> <tag>       joint R0 mosaic of the area (mosaic gridder, mosweight, conjbeams, mtmfs 2 terms, scales 0/4/13, PB limit 0.1, <= 3250 m,
                     natural, nsigma 3, M2 mask cut on the v2 grid) from DATA (mpicasa)
  fieldmodel <a> <tag>  the tag's model with everything within 10" of S20, A and B set to 0 -> <tag>_field.model.tt0/1
  predict <a> <tag>  MODEL_DATA = <tag>_field model predicted into every pointing (mosaic gridder, niter 0) (mpicasa)
  fit <a> <label>    per pointing with bright-outside pairs (M2 census, S_app >= 0.3 mJy): joint fit of the sources' responses on DATA - MODEL_DATA per
                     (EB, spw, pol) + 5 controls per source; rank-1 a(EB) b(spw, pol) and chi2 of none / EB-constant / rank-1 -> qa/M3_fit_<a>_<label>.json/.npz
  sub <a> [sign]     DATA -= a(EB) b(spw, pol) M_src for every pair (sign +1 adds back) -> qa/M3_sub_<a>.json
  strips <a> <t0> <t1>  line statistic through each pair's source over that pointing's imaged area, joint residuals t0 vs t1 -> qa/M3_strips_<a>.json
Usage: $PY -I m3.py <stage> [args]   (run from imaging_v3/logs)"""
import glob, json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import v3lib, m2, m3lib

MMS = os.path.join(v3lib.SHM, 'M1', 'm31_m1_9s.mms'); QA = os.path.join(v3lib.ROOT, 'qa')
S20_MODEL = os.path.join(v3lib.SHM, 'E2E', 's20', 'P3_src.model.tt{}')        # part 1 final (P3) model of S20, components within 10"
S20 = m2.SRC['S20']; CORE = [60, 68, 59, 56, 67]; C_LIGHT = 299792458.0; NPOS = 6; HALF = 20   # model cut 41 x 41 px of 0.5"
# decision criteria, fixed before the run (design part 2 §3, M3.1)
CRIT = {'pb_agree': 0.05,          # |measured / CASA-PB ratio - 1| <= 5 %: the PB model is good enough for that pointing
        'eb_scatter': 0.10,        # EB-to-EB scatter of the response >= 10 %: per-pointing step needed (spec §3/§4)
        'scan_excess': 0.05}       # scan-to-scan excess scatter within an EB < 5 %: a fitted response per (EB, spw, pol) is enough; else P2/P3
jsave, jload = m2.jsave, m2.jload


def _lmn(pos, a0, d0):
    ra, de = np.radians(pos[0]), np.radians(pos[1])
    l = np.cos(de) * np.sin(ra - a0); m = np.sin(de) * np.cos(d0) - np.cos(de) * np.sin(d0) * np.cos(ra - a0)
    return np.array([l, m, np.sqrt(1 - l * l - m * m) - 1])


def positions(a0, d0):
    """S20 + 5 controls at the same distance from the phase centre (degrees), as part 1 _bpos."""
    e = (S20[0] - np.degrees(a0)) * np.cos(np.radians(S20[1])); n = S20[1] - np.degrees(d0); r = np.hypot(e, n); pa = np.arctan2(e, n); out = [list(S20)]
    for k in range(1, NPOS):
        p = pa + np.radians(60 * k); de = np.degrees(d0) + r * np.cos(p); out.append([np.degrees(a0) + r * np.sin(p) / np.cos(np.radians(de)), de])
    return out


def model_grid():
    """(S0, S1, dl, dm): tt0/tt1 cut (41 x 41) centred on S20's pixel, pixel offsets in radians (l to the east = -x)."""
    from casatools import image
    ia = image(); out = []
    for t in (0, 1):
        ia.open(S20_MODEL.format(t)); M = ia.getchunk()[:, :, 0, 0]; cs = ia.coordsys(); ia.close()       # M[x, y]
        px = cs.topixel([np.radians(S20[0]), np.radians(S20[1]), 1, 1e10])['numeric'][:2]; xc, yc = int(round(px[0])), int(round(px[1]))
        out.append(M[xc - HALF:xc + HALF + 1, yc - HALF:yc + HALF + 1].astype(np.float64))
        if t == 0:
            inc = cs.increment()['numeric'][:2]; off = (px[0] - xc, px[1] - yc)
            ref = cs.referencevalue()['numeric']; f0 = ref[3] if len(ref) > 3 else 1e10
    k = np.arange(-HALF, HALF + 1)
    dl = -(k - off[0]) * abs(inc[0]); dm = (k - off[1]) * abs(inc[1])          # radians; S20 itself at the cut's fractional centre
    return out[0], out[1], dl, dm, f0


def _acc(path):
    """Per sub-MS: {(field, obs, scan, spw): [N (pos, corr) complex, W (corr) = sum w |M|^2, n vis]}."""
    from casatools import table
    S0, S1, dl, dm, f0 = model_grid()
    tb = table(); tb.open(os.path.join(MMS, 'FIELD')); pd = tb.getcol('PHASE_DIR')[:, 0, :]; tb.close()
    tb.open(os.path.join(MMS, 'SPECTRAL_WINDOW')); fr = [tb.getcell('CHAN_FREQ', i) for i in range(tb.nrows())]; tb.close()
    tb.open(os.path.join(MMS, 'DATA_DESCRIPTION')); dd2spw = tb.getcol('SPECTRAL_WINDOW_ID'); tb.close()
    fmap = m2.fieldmap(); fids = [fmap[p] for p in CORE]
    lmn = {f: np.array([_lmn(q, pd[0, f], pd[1, f]) for q in positions(pd[0, f], pd[1, f])]) for f in fids}
    tb.open(path); q = tb.query(f"FIELD_ID IN [{','.join(map(str, fids))}] && ANTENNA1 != ANTENNA2"); n = q.nrows(); acc = {}; acct = {}
    for s in range(0, n, 20000):
        m = min(20000, n - s); g = lambda c: q.getcol(c, s, m)
        U = g('UVW'); DD = g('DATA_DESC_ID'); O = g('OBSERVATION_ID'); F = g('FIELD_ID'); SC = g('SCAN_NUMBER'); TT = g('TIME')
        X = g('DATA'); w = np.where(g('FLAG'), 0.0, g('WEIGHT')[:, None, :]); keep = np.hypot(U[0], U[1]) < 3250
        key = np.stack([F, O, SC, DD])
        for kk in np.unique(key[:, keep], axis=1).T:
            f, o, sc, dd = (int(v) for v in kk); sel = keep & (F == f) & (O == o) & (SC == sc) & (DD == dd); sp = int(dd2spw[dd])
            lam = C_LIGHT / fr[sp]                                                            # chan
            uu = U[0, sel][:, None] / lam[None]; vv = U[1, sel][:, None] / lam[None]; ww = U[2, sel][:, None] / lam[None]   # row, chan (wavelengths)
            El = np.exp(2j * np.pi * uu[:, :, None] * dl[None, None]); Em = np.exp(2j * np.pi * vv[:, :, None] * dm[None, None])
            x = (fr[sp] - f0) / f0
            T0 = np.einsum('rcj,jk,rck->rc', El, S0, Em); T1 = np.einsum('rcj,jk,rck->rc', El, S1, Em)
            Ms = T0 + T1 * x[None]                                                            # model structure at offset 0 (row, chan)
            ph = np.exp(2j * np.pi * (uu[:, :, None] * lmn[f][None, None, :, 0] + vv[:, :, None] * lmn[f][None, None, :, 1]
                                      + ww[:, :, None] * lmn[f][None, None, :, 2]))           # row, chan, pos
            Mp = Ms[:, :, None] * ph
            ws = w[:, :, sel]                                                                 # corr, chan, row
            Nn = np.einsum('rcp,qcr->pq', np.conj(Mp), ws * X[:, :, sel])
            Wd = np.einsum('rc,qcr->q', np.abs(Ms) ** 2, ws)
            a = acc.setdefault((f, o, sc, sp), [np.zeros((NPOS, 2), complex), np.zeros(2), 0])
            a[0] += Nn; a[1] += Wd; a[2] += int(sel.sum())
            Nr = np.einsum('rc,qcr->rq', np.conj(Mp[:, :, 0]), ws * X[:, :, sel]); Wr = np.einsum('rc,qcr->rq', np.abs(Ms) ** 2, ws)   # per row, S20 only
            tt = np.round(TT[sel], 1)
            for t in np.unique(tt):
                k = tt == t; b = acct.setdefault((f, o, sc, float(t)), [np.zeros(2, complex), np.zeros(2)]); b[0] += Nr[k].sum(0); b[1] += Wr[k].sum(0)
    q.close(); tb.close(); return acc, acct


def resp():
    from multiprocessing import Pool
    t0 = time.time(); subs = sorted(glob.glob(os.path.join(MMS, 'SUBMSS', '*.ms')))
    S0, S1, dl, dm, f0 = model_grid()
    print(f'M3 resp: model {S0.sum() * 1e3:.3f} mJy (tt0 sum in the 41 x 41 cut), tt1 {S1.sum() * 1e3:.3f}, reffreq {f0 / 1e9:.2f} GHz; '
          f'{len(subs)} sub-MS, pointings {CORE}', flush=True)
    with Pool(32) as P:
        parts = P.map(_acc, subs)
    acc, acct = {}, {}
    for d, dt in parts:
        for k, v in d.items():
            a = acc.setdefault(k, [np.zeros((NPOS, 2), complex), np.zeros(2), 0]); a[0] += v[0]; a[1] += v[1]; a[2] += v[2]
        for k, v in dt.items():
            b = acct.setdefault(k, [np.zeros(2, complex), np.zeros(2)]); b[0] += v[0]; b[1] += v[1]
    keys = sorted(acc); inv = {v: k for k, v in m2.fieldmap().items()}; kt = sorted(acct)
    np.savez(os.path.join(QA, 'M3_resp.npz'), keys=np.array([[inv[k[0]], k[1], k[2], k[3]] for k in keys]),
             N=np.array([acc[k][0] for k in keys]), W=np.array([acc[k][1] for k in keys]), n=np.array([acc[k][2] for k in keys]),
             tkeys=np.array([[inv[k[0]], k[1], k[2], k[3]] for k in kt]), tN=np.array([acct[k][0] for k in kt]), tW=np.array([acct[k][1] for k in kt]))
    print(f'M3 resp done in {(time.time() - t0) / 60:.1f} min: {len(keys)} cells (pointing, obs, scan, spw)', flush=True)


def _rs(v):
    """robust relative scatter: 1.4826 MAD / |median|"""
    v = np.asarray(v, float); md = np.median(v); return float(1.4826 * np.median(np.abs(v - md)) / abs(md)) if md else float('nan')


def respsum():
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    from casatools import table
    d = np.load(os.path.join(QA, 'M3_resp.npz')); K = d['keys']; N = d['N']; W = d['W']
    tb = table(); tb.open(os.path.join(MMS, 'SPECTRAL_WINDOW')); nu = np.array([tb.getcell('CHAN_FREQ', i).mean() for i in range(tb.nrows())]); tb.close()
    prof = jload('M2_wide.json')['pb_profile']; pts = m2.pointings(); r = {p: m2.sep_arcmin(S20, pts[p]) for p in CORE}
    PB = {p: np.array([m2._pb10(prof, r[p], f / 1e9) for f in nu]) for p in CORE}
    obs = sorted(set(K[:, 1].tolist())); ns = len(nu)
    g = {p: np.full((len(obs), ns, 2), np.nan, complex) for p in CORE}; Wc = {p: np.zeros((len(obs), ns, 2)) for p in CORE}; ctl = {p: [] for p in CORE}
    for k, n_, w_ in zip(K, N, W):
        p, o, sc, sp = (int(x) for x in k); i = obs.index(o)
        g[p][i, sp] = n_[0] / np.maximum(w_, 1e-30); Wc[p][i, sp] = w_; ctl[p].append(np.abs(n_[1:] / np.maximum(w_, 1e-30)[None]).ravel())
    G = {p: (np.nansum(np.where(np.isnan(g[p]), 0, g[p]) * Wc[p], 1) / np.maximum(Wc[p].sum(1), 1e-30)) for p in CORE}    # (obs, pol), spw combined
    sG = {p: 1 / np.sqrt(np.maximum(Wc[p].sum(1), 1e-30)) for p in CORE}
    out = {'criteria': CRIT, 'r_arcmin': r, 'note': 'one ~2 min scan per pointing per EB: EB-to-EB = scan-to-scan; within-scan from the 9 s fits',
           'model': 'part 1 P3 model of S20 within 10" (apparent in pointing 60) -> expected response = PB_X / PB_60 if the CASA PB were exact', 'pointings': {}}
    rows = []
    for p in CORE:
        ok = Wc[p].sum((1, 2)) > 0
        # (a) measured / CASA-PB ratio, per spw (median over EBs and pols), normalised by pointing 60 in the same EB/spw/pol
        rat = np.abs(g[p]) / np.abs(g[60]); exp_ = PB[p] / PB[60]
        mpb = np.nanmedian(rat.reshape(len(obs), ns, 2)[ok], axis=(0, 2)) / np.where(PB[p] >= 0.02, exp_, np.nan)   # CASA PB is 0 past ~4.5' (9.5 GHz)
        # (b) EB-to-EB scatter of the spw-combined response, normalised by pointing 60 in the same EB (per pol)
        a = np.abs(G[p][ok] / G[60][ok]); sa = a * np.hypot(sG[p][ok] / np.abs(G[p][ok]), sG[60][ok] / np.abs(G[60][ok]))
        sc_raw = [_rs(a[:, q]) for q in (0, 1)]; noise = [float(np.median(sa[:, q] / a[:, q])) for q in (0, 1)]
        exc = [float(np.sqrt(max(sc_raw[q] ** 2 - noise[q] ** 2, 0))) for q in (0, 1)]
        un = np.abs(G[p][ok]); sc_un = [_rs(un[:, q]) for q in (0, 1)]                 # without the pointing-60 normalisation
        # (c) RR/LL and (d) phase relative to pointing 60
        rl = np.abs(G[p][ok][:, 0]) / np.abs(G[p][ok][:, 1]); ph = np.degrees(np.angle(G[p][ok] / G[60][ok]))
        # (e) within-scan (9 s) excess scatter of the S20 response, per (EB, pol), relative to the scan mean
        tk = d['tkeys']; m = tk[:, 0] == p; ws = []
        for o in obs:
            mm = m & (tk[:, 1] == o)
            if mm.sum() < 4:
                continue
            t = tk[mm, 3]; o_ = np.argsort(t); t = t[o_]; tn = d['tN'][mm][o_]; tw = d['tW'][mm][o_]
            b = np.concatenate([[0], np.cumsum(np.diff(t) > 4.5)])                     # merge time stamps of one 9 s integration (they differ by < 1 s)
            bn = np.array([tn[b == i].sum(0) for i in range(b.max() + 1)]); bw = np.array([tw[b == i].sum(0) for i in range(b.max() + 1)])
            for q in (0, 1):
                good = bw[:, q] > 0.1 * np.median(bw[:, q])
                if good.sum() < 4:
                    continue
                mu = bn[good, q].sum() / bw[good, q].sum(); gt = bn[good, q] / bw[good, q]
                ws.append(float(np.sqrt(max(np.mean(np.abs(gt - mu) ** 2 - 1 / bw[good, q]), 0)) / abs(mu)))
        cl = np.concatenate(ctl[p]); snr = np.abs(G[p][ok]) / sG[p][ok]
        k1 = ok & (np.array(obs) != 1); a1 = np.abs(G[p][k1] / G[60][k1]); rl1 = np.abs(G[p][k1][:, 0]) / np.abs(G[p][k1][:, 1])   # without obs 1 (worst atmosphere)
        wo1 = {'eb_scatter_robust': [_rs(a1[:, q]) for q in (0, 1)], 'eb_scatter_std_over_mean': [float(a1[:, q].std() / a1[:, q].mean()) for q in (0, 1)],
               'rr_over_ll_mean_std': [float(rl1.mean()), float(rl1.std())], 'p60_abs_g_RR_range': [float(np.abs(G[60][k1][:, 0]).min()), float(np.abs(G[60][k1][:, 0]).max())]}
        res = {'PB_casa_10GHz': float(np.interp(10e9, nu, PB[p])), 'expected_ratio_10GHz': float(np.interp(10e9, nu, exp_)),
               'measured_over_pb': {'median_spw': float(np.nanmedian(mpb)), 'low4': float(np.nanmedian(mpb[:4])), 'high4': float(np.nanmedian(mpb[-4:])) if np.isfinite(mpb[-4:]).any() else None,
                                    'n_spw_pb_ge_0.02': int(np.isfinite(mpb).sum()), 'per_spw': [None if not np.isfinite(v) else float(v) for v in mpb]},
               'eb_scatter_rel_p60': {'RR': sc_raw[0], 'LL': sc_raw[1], 'noise': noise, 'excess': exc}, 'eb_scatter_unnormalised': {'RR': sc_un[0], 'LL': sc_un[1]},
               'rr_over_ll': {'median': float(np.median(rl)), 'min': float(rl.min()), 'max': float(rl.max())},
               'phase_rel_p60_deg': {'median': float(np.median(ph)), 'rms': float(1.4826 * np.median(np.abs(ph - np.median(ph))))},
               'within_scan_excess': {'median': float(np.median(ws)) if ws else None, 'p90': float(np.percentile(ws, 90)) if ws else None},
               'without_obs1': wo1, 'snr_per_eb_pol_median': float(np.median(snr)), 'control_over_s20_median': float(np.median(cl) / np.median(np.abs(G[p][ok])))}
        out['pointings'][str(p)] = res
    w60 = out['pointings']['60']['within_scan_excess']['median'] or 0
    for p in CORE:
        x = out['pointings'][str(p)]; x['within_scan_excess_beyond_p60'] = float(np.sqrt(max((x['within_scan_excess']['median'] or 0) ** 2 - w60 ** 2, 0)))
        x['verdict'] = {'pb_ok': abs(x['measured_over_pb']['median_spw'] - 1) <= CRIT['pb_agree'],
                        'per_pointing_step_needed': (max(x['eb_scatter_rel_p60']['excess']) >= CRIT['eb_scatter'] or max(x['without_obs1']['eb_scatter_robust']) >= CRIT['eb_scatter']
                                                     or abs(x['measured_over_pb']['median_spw'] - 1) > CRIT['pb_agree']),
                        'response_per_eb_enough': x['within_scan_excess_beyond_p60'] < CRIT['scan_excess']}
    jsave('M3_resp.json', out)
    # figure
    fig, ax = plt.subplots(1, 4, figsize=(21, 4.8)); cols = dict(zip(CORE, ['k', 'tab:blue', 'tab:red', 'tab:green', 'tab:purple']))
    for p in CORE:
        if p == 60:
            continue
        rat = np.abs(g[p]) / np.abs(g[60]); okk = Wc[p].sum((1, 2)) > 0
        for q, mk in ((0, 'o'), (1, 's')):
            ax[0].plot(nu / 1e9, np.nanmedian(rat[okk][:, :, q], 0), mk, color=cols[p], ms=4, mfc='none' if q else cols[p])
        ax[0].plot(nu / 1e9, PB[p] / PB[60], '-', color=cols[p], label=f'{p} (r = {r[p]:.1f}\')')
        a = np.abs(G[p][okk] / G[60][okk]) / out['pointings'][str(p)]['expected_ratio_10GHz']; x = np.arange(okk.sum())
        ax[1].plot(x, a[:, 0], 'o-', color=cols[p], ms=4); ax[1].plot(x, a[:, 1], 's--', color=cols[p], ms=4, mfc='none')
        ax[2].plot(x, np.abs(G[p][okk][:, 0]) / np.abs(G[p][okk][:, 1]), 'o-', color=cols[p], ms=4, label=str(p))
        ax[3].plot(x, np.degrees(np.angle(G[p][okk] / G[60][okk]))[:, 0], 'o-', color=cols[p], ms=4); ax[3].plot(x, np.degrees(np.angle(G[p][okk] / G[60][okk]))[:, 1], 's--', color=cols[p], ms=4, mfc='none')
    okk = Wc[60].sum((1, 2)) > 0; ax[2].plot(np.arange(okk.sum()), np.abs(G[60][okk][:, 0]) / np.abs(G[60][okk][:, 1]), 'o-', color='k', ms=4, label='60')
    ax[0].set(xlabel='frequency (GHz)', ylabel='|g_X / g_60|', title='Response vs frequency (dots RR, squares LL; lines CASA PB ratio)'); ax[0].legend(fontsize=8)
    ax[1].set(xlabel='EB (in time order)', ylabel='|g_X / g_60| / PB ratio at 10 GHz', title='Response per EB, all spws (filled RR, open LL)'); ax[1].axhline(1, color='grey', lw=.5)
    ax[2].set(xlabel='EB (in time order)', ylabel='|g_RR| / |g_LL|', title='RR / LL per EB'); ax[2].legend(fontsize=8); ax[2].axhline(1, color='grey', lw=.5)
    ax[3].set(xlabel='EB (in time order)', ylabel='phase of g_X / g_60 (deg)', title='Phase per EB relative to pointing 60')
    fig.suptitle("M3.1: S20's response in its core pointings (pipeline calibration, 9 s data, <= 3250 m; S20 model from part 1 P3, apparent in pointing 60)", fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    for dd in m2.ASSETS:
        fig.savefig(os.path.join(dd, 'v3_M3_resp.png'), dpi=90)
    for p in CORE:
        x = out['pointings'][str(p)]
        print(f"M3 respsum p{p}: r {r[p]:.2f}', PB10 {x['PB_casa_10GHz']:.3f}, meas/PB {x['measured_over_pb']['median_spw']:.3f} (low {x['measured_over_pb']['low4']:.3f}, high {x['measured_over_pb']['high4']}, n spw {x['measured_over_pb']['n_spw_pb_ge_0.02']}); "
              f"EB scatter RR {x['eb_scatter_rel_p60']['RR']:.3f} LL {x['eb_scatter_rel_p60']['LL']:.3f} (noise {x['eb_scatter_rel_p60']['noise'][0]:.3f}); RR/LL {x['rr_over_ll']['median']:.3f} "
              f"[{x['rr_over_ll']['min']:.3f}, {x['rr_over_ll']['max']:.3f}]; phase rms {x['phase_rel_p60_deg']['rms']:.1f} deg; within-scan {x['within_scan_excess']['median']}; "
              f"S/N {x['snr_per_eb_pol_median']:.0f}; ctl/S20 {x['control_over_s20_median']:.3f}; verdict {x['verdict']}", flush=True)


# ---------------- M3.2 ----------------
W3 = os.path.join(v3lib.SHM, 'M3')
AREAS = {'s20': {'pointings': [60, 68, 59, 56, 67, 55, 61, 2, 7, 57, 6, 46, 58, 45, 66, 8, 54], 'centre_px': (3082, 3533), 'imsize': [2700, 2500]},
         'a': {'pointings': [29, 33, 32, 30, 34, 31, 36], 'centre_px': (1924, 5775), 'imsize': [1920, 1600]}}
SMIN = 0.3                                                   # mJy apparent: lower end of the agreed outside limit (0.3-0.5 mJy)
MODELS = {'S20': os.path.join(v3lib.SHM, 'E2E', 's20', 'P3_src.model.tt{}'), 'A': os.path.join(v3lib.SHM, 'E2E', 'a', 'P3_src.model.tt{}'), 'B': None}
POS = {'S20': m2.SRC['S20'], 'A': m2.SRC['A'], 'B': m2.SRC['B']}


def ams(a):
    return os.path.join(W3, f'{a}.mms')


def fids(a):
    fm = m2.fieldmap(); return [fm[p] for p in AREAS[a]['pointings']]


def pairs(a):
    """bright-outside pairs in the area from the M2 census: [(pointing, source, S_app mJy)]"""
    c = jload('M2_census.json'); P = AREAS[a]['pointings']
    return sorted([(p['pointing'], p['source'], p['S_app_mJy']) for p in c['pairs'] if p['pointing'] in P and p['class'].startswith('bright outside')
                   and (p['S_app_mJy'] or 0) >= SMIN and p['source'] in POS], key=lambda x: (x[0], x[1]))


def fitlist(a):
    """pairs + nuisance terms: a bright source INSIDE the imaged area of a pair pointing (removed from the field model) is fitted jointly
    but never subtracted. [(pointing, source, S_app, subtract?)]"""
    c = jload('M2_census.json'); pp = {p for p, _, _ in pairs(a)}
    nu = [(p['pointing'], p['source'], p['S_app_mJy'], False) for p in c['pairs'] if p['pointing'] in pp and p['class'].startswith('bright inside') and p['source'] in POS]
    return sorted([(p, s_, S, True) for p, s_, S in pairs(a)] + nu, key=lambda x: (x[0], x[1]))


def area(a):
    from casatasks import mstransform
    import shutil
    os.makedirs(W3, exist_ok=True); shutil.rmtree(ams(a), ignore_errors=True)
    c = dict(vis=MMS, outputvis=ams(a), field=','.join(map(str, fids(a))), datacolumn='data', reindex=False, keepflags=True,
             createmms=True, separationaxis='auto', numsubms=32)
    m2.show('mstransform', c); t0 = time.time(); mstransform(**c)
    from casatools import table
    tb = table(); tb.open(ams(a)); n = tb.nrows(); f = np.unique(tb.getcol('FIELD_ID')); tb.close()
    assert sorted(f.tolist()) == sorted(fids(a)), (f, fids(a))
    jsave(f'M3_area_{a}.json', {'call': c, 'rows': n, 'field_ids': f.tolist(), 'gb': float(sum(os.path.getsize(os.path.join(r, x)) for r, _, fs in os.walk(ams(a)) for x in fs) / 1e9)})
    print(f'M3 area {a} done in {(time.time() - t0) / 60:.1f} min: {n} rows, fields {f.tolist()}', flush=True)


def _grid(a, write=True):
    """mask cut of the area on the v2 grid (CASA image) + phase centre (as m2._r0_mask, rectangular); write=False: phase centre only"""
    from astropy.io import fits
    from astropy.wcs import WCS
    from casatools import image, coordsys
    import shutil
    mf = os.path.join(m2.W, 'mask_mosaic.fits'); h = fits.getheader(mf); m = np.squeeze(fits.getdata(mf)); w = WCS(h).celestial
    madd = os.path.join(QA, f'M3_mask_add_{a}.json')                     # 2026-11-15 (user OK, item 3): v2 clean-mask islands of listed faint sources
    if os.path.exists(madd):
        d_ = jload(f'M3_mask_add_{a}.json')
        if d_.get('positions'):                                           # v2 mask islands (M3.5); M4 lists only circles (no v2 input)
            v2m = np.squeeze(fits.getdata(os.path.join(v3lib.ROOT, d_['v2_mask'])))
            assert v2m.shape == m.shape, 'v2 mask not on the M2 mask grid'
            cen = [tuple(float(x) for x in w.world_to_pixel_values(q[0], q[1]))[::-1] for q in d_['positions']]
            m = m3lib.mask_add(m, v2m, cen, d_['r_arcsec'] / 0.5)
        for q in d_.get('circles', []):                                  # [ra, dec, r_arcsec, note]: sources seen in v2's image but not in its mask
            m = m3lib.mask_circles(m, [tuple(float(x) for x in w.world_to_pixel_values(q[0], q[1]))[::-1]], q[2] / 0.5)
    xc, yc = AREAS[a]['centre_px']; nx, ny = AREAS[a]['imsize']
    cut = np.zeros((ny, nx), np.float32); y0, x0 = yc - ny // 2, xc - nx // 2
    src = m[max(y0, 0):y0 + ny, max(x0, 0):x0 + nx]; cut[max(-y0, 0):max(-y0, 0) + src.shape[0], max(-x0, 0):max(-x0, 0) + src.shape[1]] = src
    rac, dec_ = [float(v) for v in w.pixel_to_world_values(xc, yc)]
    if not write:                                                         # parallel predicts must not rewrite the shared mask image
        return '', f"J2000 {rac:.8f}deg {dec_:.8f}deg", float(cut.sum())
    p = os.path.join(W3, f'{a}_mask.im'); shutil.rmtree(p, ignore_errors=True)
    cs = coordsys().newcoordsys(direction=True, spectral=True, stokes=['I'])
    cs.setreferencepixel([nx // 2, ny // 2], 'direction'); cs.setunits(['rad', 'rad'], 'direction')
    cs.setreferencevalue([np.radians(rac), np.radians(dec_)], 'direction')
    cs.setincrement([-np.radians(0.5 / 3600), np.radians(0.5 / 3600)], 'direction'); cs.setreferencevalue([1e10], 'spectral')
    ia = image(); ia.fromshape(p, [nx, ny, 1, 1], csys=cs.torecord(), overwrite=True); ia.putchunk(cut.T[:, :, None, None]); ia.close()
    return p, f"J2000 {rac:.8f}deg {dec_:.8f}deg", float(cut.sum())


def _img_call(a, tag, write_mask=True, **kw):
    mk, pc, npx = _grid(a, write_mask)
    c = dict(vis=ams(a), field=','.join(map(str, fids(a))), imagename=os.path.join(W3, f'{a}_{tag}'), datacolumn='data', imsize=AREAS[a]['imsize'],
             cell='0.5arcsec', phasecenter=pc, reffreq='10GHz', gridder='mosaic', mosweight=True, conjbeams=True, pblimit=0.1, weighting='natural',
             uvrange='<3250m', specmode='mfs', deconvolver='mtmfs', nterms=2, scales=[0, 4, 13], niter=1000000, nsigma=3.0, usemask='user', mask=mk,
             pbcor=True, savemodel='none', parallel=True)
    c.update(kw); return c, npx


def r0(a, tag, col='data'):
    from casatasks import tclean
    import shutil
    c, npx = _img_call(a, tag, datacolumn=col)
    for x in glob.glob(c['imagename'] + '.*'):                            # image products only (never a calibration table)
        if os.path.basename(x)[len(os.path.basename(c['imagename'])):].startswith(('.image', '.model', '.residual', '.psf', '.pb', '.mask', '.sumwt', '.weight', '.alpha', '.gridwt', '.image.pbcor')):
            shutil.rmtree(x, ignore_errors=True)
    m2.show('tclean', c); t0 = time.time(); r = tclean(**c)
    jsave(f'M3_img/{a}_{tag}.json', {'call': c, 'mask_pixels': npx, 'wall_min': (time.time() - t0) / 60,
                                     'stop': (r or {}).get('stopDescription') if isinstance(r, dict) else None})
    print(f'M3 r0 {a} {tag} done in {(time.time() - t0) / 60:.1f} min', flush=True)


def fieldmodel(a, tag):
    from casatools import image
    import shutil
    ia = image(); out = {}
    for t in (0, 1):
        src = os.path.join(W3, f'{a}_{tag}.model.tt{t}'); o = os.path.join(W3, f'{a}_{tag}_field.model.tt{t}'); shutil.rmtree(o, ignore_errors=True)
        shutil.copytree(src, o); ia.open(o); M = ia.getchunk(); cs = ia.coordsys(); xx, yy = np.indices(M.shape[:2]); keep = np.ones(M.shape[:2], bool)
        for k, v in POS.items():
            px = cs.topixel([np.radians(v[0]), np.radians(v[1]), 1, 1e10])['numeric'][:2]
            ins = np.hypot(xx - px[0], yy - px[1]) * 0.5 <= SRC_R.get(k, 10)
            if t == 0:
                out[k + '_removed_mJy'] = float(M[:, :, 0, 0][ins].sum() * 1e3)
            keep &= ~ins
        M = np.where(keep[:, :, None, None], M, 0)
        if t == 0:
            out['field_model_mJy'] = float(M.sum() * 1e3)
        ia.putchunk(M); ia.close()
    jsave(f'M3_img/{a}_{tag}_fieldmodel.json', out); print(f'M3 fieldmodel {a} {tag} done: {out}', flush=True)


def predict(a, tag):
    from casatasks import tclean
    import shutil
    c, _ = _img_call(a, f'{tag}_pred', niter=0, calcpsf=True, calcres=True, usemask='pb', mask='', savemodel='modelcolumn',
                     startmodel=[os.path.join(W3, f'{a}_{tag}_field.model.tt{i}') for i in (0, 1)])
    for x in glob.glob(c['imagename'] + '.*'):
        shutil.rmtree(x, ignore_errors=True)
    m2.show('tclean', c); t0 = time.time(); tclean(**c)
    jsave(f'M3_img/{a}_{tag}_predict.json', {'call': c, 'wall_min': (time.time() - t0) / 60})
    print(f'M3 predict {a} {tag} done in {(time.time() - t0) / 60:.1f} min', flush=True)


def _ctl_positions(src, a0, d0):
    e = (src[0] - np.degrees(a0)) * np.cos(np.radians(src[1])); n = src[1] - np.degrees(d0); r = np.hypot(e, n); pa = np.arctan2(e, n); out = [list(src)]
    for k in range(1, NPOS):
        p = pa + np.radians(60 * k); de = np.degrees(d0) + r * np.cos(p); out.append([np.degrees(a0) + r * np.sin(p) / np.cos(np.radians(de)), de])
    return out


def _src_grid(name):
    """(S0, S1, dl, dm, f0) of a source model cut, or None for a point source (B). The cut holds the whole model: half-size 20 px (10"), or the
    source's model radius if that is larger (m3.SRC_R; S4: 20"). A model with flux outside the cut is refused: the M3.4 replacement adds the
    CASA prediction of the whole model and subtracts only the cut, so the part outside would be added a second time (bug found 2026-11-30)."""
    if MODELS[name] is None:
        return None
    from casatools import image
    ia = image(); out = []; H = max(HALF, int(np.ceil(2.0 * SRC_R.get(name, 10))))
    for t in (0, 1):
        ia.open(MODELS[name].format(t)); M = ia.getchunk()[:, :, 0, 0]; cs = ia.coordsys(); ia.close()
        px = cs.topixel([np.radians(POS[name][0]), np.radians(POS[name][1]), 1, 1e10])['numeric'][:2]; xc, yc = int(round(px[0])), int(round(px[1]))
        out.append(M[xc - H:xc + H + 1, yc - H:yc + H + 1].astype(np.float64))
        assert abs(np.abs(M).sum() - np.abs(out[-1]).sum()) <= 1e-6 * max(np.abs(M).sum(), 1e-30), f'{name}: source model tt{t} has flux outside the {2 * H + 1} px cut'
        if t == 0:
            inc = cs.increment()['numeric'][:2]; off = (px[0] - xc, px[1] - yc); ref = cs.referencevalue()['numeric']; f0 = ref[3] if len(ref) > 3 else 1e10
    k = np.arange(-H, H + 1)
    return out[0], out[1], -(k - off[0]) * abs(inc[0]), (k - off[1]) * abs(inc[1]), f0


def _struct(grid, uu, vv, nu):
    """model structure (row, chan) at offset 0 from the source position; 1 for a point source"""
    if grid is None:
        return np.ones(uu.shape, complex)
    S0, S1, dl, dm, f0 = grid
    El = np.exp(2j * np.pi * uu[:, :, None] * dl[None, None]); Em = np.exp(2j * np.pi * vv[:, :, None] * dm[None, None])
    return np.einsum('rcj,jk,rck->rc', El, S0, Em) + np.einsum('rcj,jk,rck->rc', El, S1, Em) * ((nu - f0) / f0)[None]


def _meta3(ms):
    from casatools import table
    tb = table(); tb.open(os.path.join(ms, 'FIELD')); pd = tb.getcol('PHASE_DIR')[:, 0, :]; tb.close()
    tb.open(os.path.join(ms, 'SPECTRAL_WINDOW')); fr = [tb.getcell('CHAN_FREQ', i) for i in range(tb.nrows())]; tb.close()
    tb.open(os.path.join(ms, 'DATA_DESCRIPTION')); dd2spw = tb.getcol('SPECTRAL_WINDOW_ID'); tb.close()
    return pd, fr, dd2spw


_COL = 'DATA'                                                  # data column of the response fits (respin: CORRECTED_DATA)


def _fitacc(args):
    """per sub-MS: {(field, obs, spw): [Nvec (K sources x NPOS, pol), Wmat (K, K, pol), Wctl (K, pol)]} on DATA - MODEL_DATA"""
    path, a, plist = args
    from casatools import table
    pd, fr, dd2spw = _meta3(ams(a)); fm = m2.fieldmap()
    byf = {}
    for p, s_, _, _ in plist:
        byf.setdefault(fm[p], []).append(s_)
    grids = {s_: _src_grid(s_) for s_ in {x[1] for x in plist}}
    lmn = {f: {s_: np.array([_lmn(q, pd[0, f], pd[1, f]) for q in _ctl_positions(POS[s_], pd[0, f], pd[1, f])]) for s_ in ss} for f, ss in byf.items()}
    tb = table(); tb.open(path); q = tb.query(f"FIELD_ID IN [{','.join(map(str, byf))}] && ANTENNA1 != ANTENNA2"); n = q.nrows(); acc = {}
    hasm = 'MODEL_DATA' in q.colnames()
    for s0 in range(0, n, 20000):
        m = min(20000, n - s0); g = lambda c: q.getcol(c, s0, m)
        U = g('UVW'); DD = g('DATA_DESC_ID'); O = g('OBSERVATION_ID'); F = g('FIELD_ID')
        X = g('MODEL_DATA') if _COL == 'MODEL_DATA' else g(_COL) - (g('MODEL_DATA') if hasm else 0); w = np.where(g('FLAG'), 0.0, g('WEIGHT')[:, None, :]); keep = np.hypot(U[0], U[1]) < 3250
        for kk in np.unique(np.stack([F, O, DD])[:, keep], axis=1).T:
            f, o, dd = (int(v) for v in kk); sel = keep & (F == f) & (O == o) & (DD == dd); sp = int(dd2spw[dd]); nu = fr[sp]; lam = C_LIGHT / nu
            uu, vv, ww = (U[i, sel][:, None] / lam[None] for i in range(3)); ws = w[:, :, sel]; xs = ws * X[:, :, sel]
            Ms = []
            for s_ in byf[f]:
                L = lmn[f][s_]; st = _struct(grids[s_], uu, vv, nu)
                ph = np.exp(2j * np.pi * (uu[:, :, None] * L[None, None, :, 0] + vv[:, :, None] * L[None, None, :, 1] + ww[:, :, None] * L[None, None, :, 2]))
                Ms.append(st[:, :, None] * ph)                                          # row, chan, pos
            K = len(Ms); Nv = np.zeros((K, NPOS, 2), complex); Wm = np.zeros((K, K, 2), complex); Wc = np.zeros((K, 2))
            for i in range(K):
                Nv[i] = np.einsum('rcp,qcr->pq', np.conj(Ms[i]), xs)
                Wc[i] = np.einsum('rc,qcr->q', np.abs(Ms[i][:, :, 0]) ** 2, ws)
                for j in range(K):
                    Wm[i, j] = np.einsum('rc,qcr->q', np.conj(Ms[i][:, :, 0]) * Ms[j][:, :, 0], ws)
            b = acc.setdefault((f, o, sp), [np.zeros((K, NPOS, 2), complex), np.zeros((K, K, 2), complex), np.zeros((K, 2))])
            b[0] += Nv; b[1] += Wm; b[2] += Wc
    q.close(); tb.close(); return acc


def fit(a, label):
    from multiprocessing import Pool
    t0 = time.time(); plist = fitlist(a); fm = m2.fieldmap()
    subs = sorted(glob.glob(os.path.join(ams(a), 'SUBMSS', '*.ms')))
    with Pool(min(32, len(subs))) as P:
        parts = P.map(_fitacc, [(s_, a, plist) for s_ in subs])
    acc = {}
    for d in parts:
        for k, v in d.items():
            b = acc.setdefault(k, [np.zeros_like(v[0]), np.zeros_like(v[1]), np.zeros_like(v[2])]); b[0] += v[0]; b[1] += v[1]; b[2] += v[2]
    obs = sorted({k[1] for k in acc}); ns = 32; res = {'pairs': [], 'obs': obs, 'label': label, 'smin_mJy': SMIN}; arrays = {}
    byp = {}
    for p, s_, S, subtr in plist:
        byp.setdefault(p, []).append((s_, S, subtr))
    for p, ss in sorted(byp.items()):
        f = fm[p]; K = len(ss)
        g = np.zeros((K, len(obs), ns, 2), complex); D = np.zeros((K, len(obs), ns, 2)); gc = np.zeros((K, NPOS - 1, len(obs), ns, 2), complex)
        for (ff, o, sp), (Nv, Wm, Wc) in acc.items():
            if ff != f:
                continue
            i = obs.index(o)
            for q in (0, 1):
                if np.abs(np.diag(Wm[:, :, q])).min() <= 0:
                    continue
                x = np.linalg.solve(Wm[:, :, q], Nv[:, 0, q]); g[:, i, sp, q] = x
                Ci = np.linalg.inv(Wm[:, :, q]); D[:, i, sp, q] = 1 / np.maximum(np.real(np.diag(Ci)), 1e-30)
                gc[:, :, i, sp, q] = Nv[:, 1:, q] / np.maximum(Wc[:, q], 1e-30)[:, None]
        for k, (s_, S, subtr) in enumerate(ss):
            fmod = m3lib.fit_models(g[k], D[k]); A, B = fmod['a'], fmod['b']
            snr = float(np.abs((D[k] * g[k]).sum()) / np.sqrt(D[k].sum())) if D[k].sum() else 0.0
            ctl = float(np.median(np.abs((D[k][None] * gc[k]).sum((1, 2, 3)) / np.maximum(D[k].sum(), 1e-30))))
            amp = float(np.abs((D[k] * g[k]).sum() / max(D[k].sum(), 1e-30)))
            res['pairs'].append({'pointing': p, 'source': s_, 'S_app_census_mJy': S, 'subtract': subtr, 'with': [x[0] for x in ss if x[0] != s_],
                                 'response_mean_abs': amp, 'snr_all': snr, 'controls_mean_abs': ctl,
                                 'chi2': fmod['chi2'], 'dof': fmod['dof'],
                                 'a_abs': np.abs(A).tolist(), 'a_phase_deg': np.degrees(np.angle(A)).tolist(),
                                 'b_abs_median': float(np.median(np.abs(B))), 'rr_over_ll': float(np.median(np.abs(B[:, 0]) / np.maximum(np.abs(B[:, 1]), 1e-30)))})
            arrays[f'p{p}_{s_}_g'] = g[k]; arrays[f'p{p}_{s_}_D'] = D[k]; arrays[f'p{p}_{s_}_a'] = A; arrays[f'p{p}_{s_}_b'] = B
            print(f"M3 fit {a} {label} p{p} {s_}{'' if subtr else ' (nuisance, not subtracted)'}: |g| {amp:.4f} (S/N {snr:.0f}; controls {ctl:.4f}); chi2/dof none {fmod['chi2']['none'] / fmod['dof']['none']:.2f}, "
                  f"EB-const {fmod['chi2']['eb_constant'] / fmod['dof']['eb_constant']:.2f}, rank-1 {fmod['chi2']['rank1'] / fmod['dof']['rank1']:.2f}", flush=True)
    np.savez(os.path.join(QA, f'M3_fit_{a}_{label}.npz'), **arrays); jsave(f'M3_fit_{a}_{label}.json', res)
    print(f'M3 fit {a} {label} done in {(time.time() - t0) / 60:.1f} min: {len(res["pairs"])} pairs', flush=True)


def _subone(args):
    path, a, terms, sign = args[:4]; col = args[4] if len(args) > 4 else 'DATA'     # terms: [(field, source, A (obs index), B (spw, pol), obs list)]
    # col DATA: DATA -= sign * model (subtraction); col MODEL_DATA: MODEL_DATA += sign * model (fitted-response term in the self-cal model)
    from casatools import table
    pd, fr, dd2spw = _meta3(ams(a)); grids = {s_: _src_grid(s_) for s_ in {t[1] for t in terms}}
    tb = table(); tb.open(path, nomodify=False); n = tb.nrows(); nmod = 0
    for s0 in range(0, n, 20000):
        m = min(20000, n - s0); U = tb.getcol('UVW', s0, m); DD = tb.getcol('DATA_DESC_ID', s0, m); O = tb.getcol('OBSERVATION_ID', s0, m); F = tb.getcol('FIELD_ID', s0, m)
        Dt = tb.getcol(col, s0, m); ch = False
        for f, s_, A, B, obs in terms:
            L = _lmn(POS[s_], pd[0, f], pd[1, f])
            for o in np.unique(O[F == f]):
                if o not in obs:
                    continue
                for dd in np.unique(DD[(F == f) & (O == o)]):
                    sel = (F == f) & (O == o) & (DD == dd); sp = int(dd2spw[dd]); nu = fr[sp]; lam = C_LIGHT / nu
                    uu, vv, ww = (U[i, sel][:, None] / lam[None] for i in range(3))
                    mv = _struct(grids[s_], uu, vv, nu) * np.exp(2j * np.pi * (uu * L[0] + vv * L[1] + ww * L[2]))      # row, chan
                    r = A[obs.index(o)] * B[sp]                                                                      # pol
                    Dt[:, :, sel] += (-1 if col == 'DATA' else 1) * sign * (r[:, None, None] * mv.T[None]); ch = True; nmod += int(sel.sum())
        if ch:
            tb.putcol(col, Dt, s0, m)
    tb.close(); return nmod


def sub(a, sign='1', only=''):
    """only: comma list of pointings to restrict to (e.g. '56,67' to add those pairs back with sign -1)"""
    from multiprocessing import Pool
    sign = float(sign); fit_ = jload(f'M3_fit_{a}_before.json'); z = np.load(os.path.join(QA, f'M3_fit_{a}_before.npz')); fm = m2.fieldmap(); obs = fit_['obs']
    sel = {int(x) for x in only.split(',') if x}
    use = [p for p in fit_['pairs'] if p['subtract'] and (not sel or p['pointing'] in sel)]
    terms = [(fm[p['pointing']], p['source'], z[f"p{p['pointing']}_{p['source']}_a"], z[f"p{p['pointing']}_{p['source']}_b"], obs) for p in use]
    subs = sorted(glob.glob(os.path.join(ams(a), 'SUBMSS', '*.ms'))); t0 = time.time()
    with Pool(min(32, len(subs))) as P:
        nm = sum(P.map(_subone, [(s_, a, terms, sign) for s_ in subs]))
    log = jload(f'M3_sub_{a}.json') if os.path.exists(os.path.join(QA, f'M3_sub_{a}.json')) else {'history': []}
    log['history'].append({'sign': sign, 'when': time.strftime('%Y-%m-%d %H:%M UTC', time.gmtime()), 'rows_changed': nm,
                           'pairs': [(p['pointing'], p['source']) for p in use], 'model': 'rank-1 a(EB) b(spw, pol) x source model, from M3_fit_<a>_before'})
    net = {}
    for h in log['history']:
        for pp in h['pairs']:
            net[f'{pp[0]} {pp[1]}'] = net.get(f'{pp[0]} {pp[1]}', 0) + h['sign']
    log['net_subtracted_per_pair'] = net; log.pop('net_subtracted', None); jsave(f'M3_sub_{a}.json', log)
    print(f"M3 sub {a} sign {sign:+.0f} done in {(time.time() - t0) / 60:.1f} min: {nm} rows changed; pairs {[tuple(x) for x in log['history'][-1]['pairs']]}; net per pair {net}", flush=True)


def strips(a, t0_, t1_):
    """line statistic through each pair's source, over that pointing's imaged area in the joint residual (tt0), outside the mask"""
    from casatools import image
    ia = image(); pts = m2.pointings(); out = {'pairs': []}
    def load(tag):
        b = os.path.join(W3, f'{a}_{tag}'); ia.open(b + '.residual.tt0'); R = ia.getchunk()[:, :, 0, 0].T; cs = ia.coordsys(); ia.close()
        ia.open(b + '.mask'); K = ia.getchunk()[:, :, 0, 0].T; ia.close(); return R, K, cs
    imgs = {t: load(t) for t in (t0_, t1_)}
    ia.open(os.path.join(W3, f'{a}_{t0_}.image.tt0')); bm = ia.restoringbeam(); ia.close(); beam_px = bm['major']['value'] / 0.5
    for p, s_, S in pairs(a):
        row = {'pointing': p, 'source': s_, 'S_app_census_mJy': S}
        for t, (R, K, cs) in imgs.items():
            yy, xx = np.indices(R.shape); cx, cy = m2._pix(cs, *pts[p]); sx, sy = m2._pix(cs, *POS[s_])
            ok = (np.hypot(xx - cx, yy - cy) * 0.5 <= 3.8 * 60) & (K < 0.5) & np.isfinite(R) & (R != 0)
            sig = float(1.4826 * np.median(np.abs(R[ok] - np.median(R[ok]))))
            row[t] = dict(m3lib.line_stat(R, ok, (sx, sy), sig, beam_px), sigma_uJy=1e6 * sig)
        out['pairs'].append(row)
        print(f"M3 strips {a} p{p} {s_}: {t0_} {row[t0_]['max_snr']:.1f} (PA {row[t0_]['pa_deg']}) -> {t1_} {row[t1_]['max_snr']:.1f} (PA {row[t1_]['pa_deg']}); "
              f"sigma {row[t0_]['sigma_uJy']:.2f} -> {row[t1_]['sigma_uJy']:.2f} uJy", flush=True)
    jsave(f'M3_strips_{a}.json', out); print(f'M3 strips {a} done', flush=True)



# ---------------- M3.3 preparation: bright sources INSIDE the imaged area enter the self-cal model with their fitted response ----------------
INSIDE = {'s20': [(60, 'S20'), (68, 'S20'), (59, 'S20'), (56, 'S20'), (67, 'S20')], 'a': [(29, 'A'), (33, 'A')]}
# user 2026-11-13: fitted response instead of the CASA PB; 2026-11-14: 56, 67 (S20) and 33 (A) added (source at the PB edge, kept in the data, fixed in M3.4)


def fitin(a, label, only='', col='DATA'):
    """joint fit (as `fit`) of the inside bright sources on DATA - MODEL_DATA (MODEL = field model without S20/A/B) -> qa/M3_fitin_<a>_<label>;
    only: comma list of pointings, appended to an existing label file (2026-11-14: 56, 67, 33)"""
    from multiprocessing import Pool
    sel = {int(x) for x in only.split(',') if x}
    t0 = time.time(); fm = m2.fieldmap(); plist = [(p, s_, None, False) for p, s_ in INSIDE[a] if not sel or p in sel]
    subs = sorted(glob.glob(os.path.join(ams(a), 'SUBMSS', '*.ms')))
    with Pool(min(32, len(subs))) as P:
        parts = P.map(_fitacc_col, [(s_, a, plist, col) for s_ in subs])
    acc = {}
    for d in parts:
        for k, v in d.items():
            b = acc.setdefault(k, [np.zeros_like(v[0]), np.zeros_like(v[1]), np.zeros_like(v[2])]); b[0] += v[0]; b[1] += v[1]; b[2] += v[2]
    obs = sorted({k[1] for k in acc}); res = {'obs': obs, 'label': label, 'column': col, 'pairs': []}; arrays = {}
    if sel:
        res = jload(f'M3_fitin_{a}_{label}.json'); assert res['obs'] == obs, 'EB list differs'
        res['pairs'] = [x for x in res['pairs'] if x['pointing'] not in sel]; z0 = np.load(os.path.join(QA, f'M3_fitin_{a}_{label}.npz')); arrays = {k: z0[k] for k in z0.files}
    for p, s_ in [x for x in INSIDE[a] if not sel or x[0] in sel]:
        f = fm[p]; g = np.zeros((len(obs), 32, 2), complex); D = np.zeros((len(obs), 32, 2))
        for (ff, o, sp), (Nv, Wm, Wc) in acc.items():
            if ff == f:
                for q in (0, 1):
                    if Wm[0, 0, q].real > 0:
                        g[obs.index(o), sp, q] = Nv[0, 0, q] / Wm[0, 0, q]; D[obs.index(o), sp, q] = Wm[0, 0, q].real
        fmod = m3lib.fit_models(g, D); A, B = fmod['a'], fmod['b']
        res['pairs'].append({'pointing': p, 'source': s_, 'response_mean_abs': float(np.abs((D * g).sum() / max(D.sum(), 1e-30))),
                             'chi2': fmod['chi2'], 'dof': fmod['dof'], 'a_abs': np.abs(A).tolist(), 'rr_over_ll': float(np.median(np.abs(B[:, 0]) / np.maximum(np.abs(B[:, 1]), 1e-30)))})
        arrays[f'p{p}_{s_}_a'] = A; arrays[f'p{p}_{s_}_b'] = B; arrays[f'p{p}_{s_}_g'] = g; arrays[f'p{p}_{s_}_D'] = D
        print(f"M3 fitin {a} {label} p{p} {s_}: |g| {res['pairs'][-1]['response_mean_abs']:.4f}; chi2/dof rank-1 {fmod['chi2']['rank1'] / fmod['dof']['rank1']:.2f}; RR/LL {res['pairs'][-1]['rr_over_ll']:.3f}", flush=True)
    np.savez(os.path.join(QA, f'M3_fitin_{a}_{label}.npz'), **arrays); jsave(f'M3_fitin_{a}_{label}.json', res)
    print(f'M3 fitin {a} {label} done in {(time.time() - t0) / 60:.1f} min', flush=True)


def modeladd(a, label, only=''):
    """MODEL_DATA += a(EB) b(spw, pol) M_src for the inside bright sources (after `predict` of the field model); only: comma list of pointings"""
    from multiprocessing import Pool
    sel = {int(x) for x in only.split(',') if x}
    fit_ = jload(f'M3_fitin_{a}_{label}.json'); z = np.load(os.path.join(QA, f'M3_fitin_{a}_{label}.npz')); fm = m2.fieldmap(); obs = fit_['obs']
    terms = [(fm[p['pointing']], p['source'], z[f"p{p['pointing']}_{p['source']}_a"], z[f"p{p['pointing']}_{p['source']}_b"], obs) for p in fit_['pairs'] if not sel or p['pointing'] in sel]
    subs = sorted(glob.glob(os.path.join(ams(a), 'SUBMSS', '*.ms'))); t0 = time.time()
    with Pool(min(32, len(subs))) as P:
        nm = sum(P.map(_subone, [(s_, a, terms, 1.0, 'MODEL_DATA') for s_ in subs]))
    rec = jload(f'M3_modeladd_{a}_{label}.json') if os.path.exists(os.path.join(QA, f'M3_modeladd_{a}_{label}.json')) else {'history': []}
    rec.setdefault('history', []).append({'terms': [(t[1], int(t[0])) for t in terms], 'rows': nm, 'when': time.strftime('%Y-%m-%d %H:%M UTC', time.gmtime())})
    jsave(f'M3_modeladd_{a}_{label}.json', rec)
    print(f'M3 modeladd {a} {label} done in {(time.time() - t0) / 60:.1f} min: {nm} rows', flush=True)



# ---------------- M3.3 joint self-cal (calls as part 1 e2e: gaincal G, combine='', refant ea16,ea02,ea05, <= 3250 m, minsnr 3, minblperant 4;
#                  applycal linear, calwt False, calonly) ----------------
REFANT = 'ea16,ea02,ea05'
# source-model radius in arcsec per source (field model without it, source model within it); 10" for every M4 source. Tests may set it (J41sc: 20" for a double)
SRC_R = {}
SC = {'R1': ('inf', 'p', 'spw', 'T'), 'R2': ('30s', 'p', 'spw', 'T'), 'R5': ('inf', 'ap', 'spw', 'G')}
# (solint, calmode, combine, gaintype). Part 1 route R1/R2/R5 on solint and calmode; spws (and polarisations for phase) combined since 2026-11-14:
# the first R1 with one solution per spw and polarisation flagged 86 % (faint pointings S/N 3-4)


# R5 (amplitude + phase per scan) only on the pointings with per-scan S/N >= 35 per polarisation (user 2026-11-14: "go R5 for the pointings that you
# recommend only"); medium pointings 45, 56, 67, 33, 30 (S/N 14-19) and all others keep R1 + R2
TAG_POINTINGS = {'R5': {'s20': [60, 68, 59], 'a': [29]}}
# Redo with the field model on the right scale (user 2026-11-14 18:00: "fix selfcal model scale, and repeat R1-R5 before M4"): tags R1f, R2f, R5f
# use exactly the approved calls of R1, R2, R5; only the model changes (field model / PB_mosaic, m3.fsmodel; flatnoise finding of M3.4)
SC.update({t + 'f': SC[t] for t in ('R1', 'R2', 'R5')}); TAG_POINTINGS['R5f'] = TAG_POINTINGS['R5']
# A area after the v2-style peel of B (user 2026-11-14 ~20:30: "Yes. The plan for B is OK to me"; peel_b.py): tags R1p, R2p, R5p, same calls
SC.update({t + 'p': SC[t] for t in ('R1', 'R2', 'R5')}); TAG_POINTINGS['R5p'] = TAG_POINTINGS['R5']


def cal_fields(a, tags):
    """field IDs a solve or apply of these tags acts on: the area's pointings, restricted to every tag's own pointing list"""
    P = list(AREAS[a]['pointings'])
    for t in tags:
        if t in TAG_POINTINGS:
            P = [p for p in TAG_POINTINGS[t][a] if p in P]
    fm = m2.fieldmap(); return [fm[p] for p in P]


def tab(a, tag):
    # own directory (2026-11-14): the imaging stage's cleanup of '<area>_<tag>.*' deleted '<area>_R1.G' when R1 was imaged
    d = os.path.join(W3, 'cal'); os.makedirs(d, exist_ok=True); return os.path.join(d, f'{a}_{tag}.G')


def solve(a, tag, *pre):
    from casatasks import gaincal
    from casatools import table
    import shutil
    solint, mode, comb, gt = SC[tag]; shutil.rmtree(tab(a, tag), ignore_errors=True)
    c = dict(vis=ams(a), caltable=tab(a, tag), field=','.join(map(str, cal_fields(a, [tag]))), solint=solint, combine=comb, gaintype=gt, calmode=mode, solnorm=False,
             refant=REFANT, uvrange='<3250m', minsnr=3.0, minblperant=4)
    for t in pre:
        assert os.path.isdir(tab(a, t)), f'missing calibration table {tab(a, t)}'
    if pre:
        c.update(gaintable=[tab(a, t) for t in pre], gainfield=['nearest'] * len(pre), interp=['linear'] * len(pre), spwmap=[[0] * 32 if 'spw' in SC[t][2].split(',') else [] for t in pre])
    m2.show('gaincal', c); t0 = time.time(); gaincal(**c)
    assert os.path.isdir(tab(a, tag)), f'gaincal wrote no table {tab(a, tag)}'
    per, ff = solstats(a, tag)
    out = {'call': c, 'flagged_frac': ff, 'per_pointing': per, 'wall_min': (time.time() - t0) / 60}
    jsave(f'M3_solve_{a}_{tag}.json', out)
    for p_, v in per.items():
        print(f"  pointing {p_}: flagged {100 * v['flagged_frac']:.1f} %, S/N {v['snr_median']:.0f}, phase spread {v['phase_spread_deg']}", flush=True)
    print(f"M3 solve {a} {tag} done in {(time.time() - t0) / 60:.1f} min; flagged {100 * out['flagged_frac']:.1f} %", flush=True)


def apply(a, *tags):
    from casatasks import applycal
    gf = os.environ.get('M3_GAINFIELD', 'nearest')                          # test switch: '' = old behaviour (interpolation across pointings)
    for t in tags:
        assert os.path.isdir(tab(a, t)), f'missing calibration table {tab(a, t)}'
    # gainfield 'nearest' (2026-11-14): each pointing takes ITS OWN solutions. Without it applycal interpolated in time across pointings (one scan per pointing
    # per EB), and a pointing whose solution was flagged got a neighbour's: A's coherent flux in pointing 29 fell to 0.59-0.88 in 11 of 14 EBs.
    c = dict(vis=ams(a), field=','.join(map(str, cal_fields(a, tags))), gaintable=[tab(a, t) for t in tags], gainfield=[gf] * len(tags), interp=['linear'] * len(tags),
             calwt=False, applymode='calonly', spwmap=[[0] * 32 if 'spw' in SC[t][2].split(',') else [] for t in tags])
    m2.show('applycal', c); t0 = time.time(); applycal(**c)
    jsave(f'M3_apply_{a}_{tags[-1]}.json', {'call': c, 'wall_min': (time.time() - t0) / 60}); print(f'M3 apply {a} {tags[-1]} done in {(time.time() - t0) / 60:.1f} min', flush=True)


def _fitacc_col(args):
    path, a, plist, col = args
    global _COL
    _COL = col
    return _fitacc((path, a, plist))


def respin(a, label, prior):
    """M3.1 repeated on CORRECTED (user 2026-11-13): response of the inside sources = prior fitted response (in MODEL) + fit of CORRECTED - MODEL"""
    from multiprocessing import Pool
    fm = m2.fieldmap(); plist = [(p, s_, None, False) for p, s_ in INSIDE[a]]; z = np.load(os.path.join(QA, f'M3_fitin_{a}_{prior}.npz'))
    obs_p = jload(f'M3_fitin_{a}_{prior}.json')['obs']
    subs = sorted(glob.glob(os.path.join(ams(a), 'SUBMSS', '*.ms')))
    with Pool(min(32, len(subs))) as P:
        parts = P.map(_fitacc_col, [(s_, a, plist, 'CORRECTED_DATA') for s_ in subs])
    acc = {}
    for d in parts:
        for k, v in d.items():
            b = acc.setdefault(k, [np.zeros_like(v[0]), np.zeros_like(v[1]), np.zeros_like(v[2])]); b[0] += v[0]; b[1] += v[1]; b[2] += v[2]
    obs = sorted({k[1] for k in acc}); res = {'label': label, 'prior': prior, 'obs': obs, 'pointings': {}}; G = {}
    for p, s_ in INSIDE[a]:
        f = fm[p]; g = np.zeros((len(obs), 32, 2), complex); D = np.zeros((len(obs), 32, 2))
        A0 = z[f'p{p}_{s_}_a']; B0 = z[f'p{p}_{s_}_b']
        for (ff, o, sp), (Nv, Wm, Wc) in acc.items():
            if ff == f:
                for q in (0, 1):
                    if Wm[0, 0, q].real > 0:
                        i = obs.index(o); g[i, sp, q] = Nv[0, 0, q] / Wm[0, 0, q] + (A0[obs_p.index(o)] * B0[sp, q] if o in obs_p else 0); D[i, sp, q] = Wm[0, 0, q].real
        Gp = (g * D).sum(1) / np.maximum(D.sum(1), 1e-30); G[p] = Gp; ok = D.sum((1, 2)) > 0
        res['pointings'][str(p)] = {'source': s_, 'abs_g_median': float(np.median(np.abs(Gp[ok]))),
                                    'rr_over_ll': float(np.median(np.abs(Gp[ok][:, 0]) / np.abs(Gp[ok][:, 1]))), 'abs_g_per_eb_RR': np.abs(Gp[:, 0]).tolist()}
    if 60 in G:
        for p in (68, 59):
            ok = (np.abs(G[p]).sum(1) > 0) & (np.abs(G[60]).sum(1) > 0); r_ = np.abs(G[p][ok] / G[60][ok])
            res['pointings'][str(p)]['eb_scatter_rel_p60_robust'] = [_rs(r_[:, q]) for q in (0, 1)]
            res['pointings'][str(p)]['eb_scatter_rel_p60_robust_no_obs1'] = [_rs(r_[np.array(obs)[ok] != 1][:, q]) for q in (0, 1)]
            res['pointings'][str(p)]['phase_rel_p60_rms_deg'] = float(np.degrees(np.angle(G[p][ok] / G[60][ok])).std())
    jsave(f'M3_respin_{a}_{label}.json', res)
    for p, v in res['pointings'].items():
        print(f"M3 respin {a} {label} p{p}: {json.dumps({k: v_ for k, v_ in v.items() if k != 'abs_g_per_eb_RR'}, default=float)}", flush=True)
    print(f'M3 respin {a} {label} done', flush=True)


def score(a, tag, ref):
    """joint images tag vs ref: local rms over each core pointing's imaged area outside the mask; ring ratio, max |residual| within 4' of S20 / A"""
    import img_scores
    from casatools import image
    ia = image(); pts = m2.pointings(); core = {'s20': ('S20', [60, 68, 59]), 'a': ('A', [29, 33])}[a]; out = {'tag': tag, 'ref': ref}
    for t in (ref, tag):
        b = os.path.join(W3, f'{a}_{t}'); I, cs = m2._img(b + '.image.tt0'); R, _ = m2._img(b + '.residual.tt0'); K, _ = m2._img(b + '.mask'); P, _ = m2._img(b + '.pb.tt0')
        V = np.isfinite(R) & (R != 0) & (P >= 0.1); px = m2._pix(cs, *POS[core[0]]); yy, xx = np.indices(R.shape); r = np.hypot(xx - px[0], yy - px[1]) * 0.5
        sc = img_scores.image_scores(I, R, K, V, r, px); mad = lambda v: float(1.4826 * np.median(np.abs(v - np.median(v))))
        per = {}
        for p in AREAS[a]['pointings']:                                   # all pointings (2026-11-14; first version: core pointings only)
            cx, cy = m2._pix(cs, *pts[p]); k = V & (K < 0.5) & (np.hypot(xx - cx, yy - cy) * 0.5 <= 3.8 * 60); per[str(p)] = 1e6 * mad(R[k])
        out[t] = {'source_scores': sc, 'rms_core_pointings_uJy': per, 'rms_area_uJy': 1e6 * mad(R[V & (K < 0.5)])}
        print(f"M3 score {a} {t}: {core[0]} peak {sc['peak_mJy']:.3f} mJy, local rms {sc['rms_uJy']:.2f}, ring ratio {sc['ring_ratio']:.2f}, max|res| {sc['max_abs_res_sigma']:.1f} sigma; "
              f"rms per pointing {json.dumps({k: round(v, 2) for k, v in per.items()})}; area rms {out[t]['rms_area_uJy']:.2f}", flush=True)
    jsave(f'M3_score_{a}_{tag}.json', out); print(f'M3 score {a} {tag} done', flush=True)



# ---------------- fast predict (2026-11-13): tclean predict-only on each sub-MS as a standalone MS, run in parallel ----------------
# The MPI predict on the MMS wrote MODEL_DATA serially through the lock of sub-MS 0000 (S20 area: 17 % after 1.5 h); one sub-MS alone:
# 0.4 min for 0.46 M rows (test on a copy of sub-MS 31). Rows beyond 3250 m keep MODEL_DATA = 1 (not selected; never used).
def predictone(a, tag, sub, kind='field'):
    from casatasks import tclean
    import shutil
    d = os.path.join(W3, f'pred_{a}_{tag}' + ('' if kind == 'field' else f'_{kind}')); os.makedirs(d, exist_ok=True); k = os.path.basename(sub).split('.')[-2]
    c, _ = _img_call(a, f'pred_{tag}', write_mask=False, vis=sub, field='', niter=0, calcres=False, calcpsf=False, usemask='pb', mask='', savemodel='modelcolumn',
                     parallel=False, pbcor=False, startmodel=[os.path.join(W3, f'{a}_{tag}_{kind}.model.tt{i}') for i in (0, 1)])
    c['imagename'] = os.path.join(d, f'p{k}')
    for x in glob.glob(c['imagename'] + '.*'):
        shutil.rmtree(x, ignore_errors=True)
    t0 = time.time(); tclean(**c); print(f'M3 predictone {a} {tag} {k} done in {(time.time() - t0) / 60:.1f} min', flush=True)


def predcheck(a, tag):
    """every sampled row within 3250 m must hold a predicted model (not the initial 1)"""
    from casatools import table
    tb = table(); n_in = n_unit = 0
    for s_ in sorted(glob.glob(os.path.join(ams(a), 'SUBMSS', '*.ms'))):
        tb.open(s_); n = tb.nrows()
        for i in np.linspace(0, n - 1, 150).astype(int):
            u = tb.getcell('UVW', int(i))
            if np.hypot(u[0], u[1]) < 3200 and tb.getcell('ANTENNA1', int(i)) != tb.getcell('ANTENNA2', int(i)):
                n_in += 1; n_unit += bool(np.allclose(tb.getcell('MODEL_DATA', int(i)), 1))
        tb.close()
    out = {'tag': tag, 'rows_sampled_within_3200m': n_in, 'still_initial': n_unit, 'ok': n_unit <= 0.01 * n_in}
    jsave(f'M3_img/{a}_{tag}_predcheck.json', out); print(f'M3 predcheck {a} {tag}: {out}', flush=True)
    sys.exit(0 if out['ok'] else 3)



def m32fig():
    """R0 vs R0S joint residuals around the strongest subtracted pairs (S20 in 56 and 54, B in 30, A in 33) -> docs/assets/v3_M3_sub.png"""
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    pts = m2.pointings(); sel = [('s20', 56, 'S20'), ('s20', 54, 'S20'), ('a', 30, 'B'), ('a', 33, 'A')]
    fig, ax = plt.subplots(2, len(sel), figsize=(4.4 * len(sel), 8.8))
    for j, (a, p, s_) in enumerate(sel):
        for i, t in enumerate(('R0', 'R0S')):
            R, cs = m2._img(os.path.join(W3, f'{a}_{t}.residual.tt0')); cx, cy = m2._pix(cs, *pts[p]); sx, sy = m2._pix(cs, *POS[s_])
            h = int(4.2 * 120); x0, y0 = int(cx) - h, int(cy) - h; cut = R[max(y0, 0):y0 + 2 * h, max(x0, 0):x0 + 2 * h]
            ax[i, j].imshow(1e6 * cut, origin='lower', cmap='RdBu_r', vmin=-40, vmax=40, extent=[(max(x0, 0) - cx) * -0.5 / 60, (max(x0, 0) + cut.shape[1] - cx) * -0.5 / 60,
                                                                                           (max(y0, 0) - cy) * 0.5 / 60, (max(y0, 0) + cut.shape[0] - cy) * 0.5 / 60])
            ax[i, j].add_patch(plt.Circle((0, 0), 3.8, fill=False, ls='--', color='k', lw=.8))
            ax[i, j].annotate(f'{s_} ->', ((sx - cx) * -0.5 / 60, (sy - cy) * 0.5 / 60), color='k', fontsize=9, annotation_clip=False)
            ax[i, j].set_title(f'{a} area {t}: pointing {p}, {s_} subtracted' if t == 'R0S' else f'{a} area {t}: pointing {p}', fontsize=9)
            ax[i, j].set_xlim(4.2, -4.2); ax[i, j].set_ylim(-4.2, 4.2); ax[i, j].set_xlabel("RA offset (')")
    fig.suptitle('M3.2: joint residuals before (R0, top) and after (R0S, bottom) the subtraction of bright sources outside the imaged area (tt0, +-40 uJy/beam; dashed: r = 3.8\')', fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    for d in m2.ASSETS:
        fig.savefig(os.path.join(d, 'v3_M3_sub.png'), dpi=85)
    print('M3 m32fig done', flush=True)



def overview(t0='R0', t1='R0S'):
    """full-area R0 and R0S joint residuals with every pointing's imaged area (r = 3.8') labelled by pointing number; subtracted pairs in green,
    pairs where the subtraction conflicts with the joint model (source in the model and CASA PB > 0 there) in red; DS9 regions for the FITS"""
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    pts = m2.pointings(); prof = jload('M2_wide.json')['pb_profile']; P = os.path.join(v3lib.ROOT, 'products', 'm3')
    for a in ('s20', 'a'):
        pr = pairs(a); conflict = {p for p, s_, _ in pr if s_ in ('S20', 'A') and m2._pb10(prof, m2.sep_arcmin(POS[s_], pts[p]), 8.0) > 0.01}
        subd = {p for p, _, _ in pr}
        kept = set()
        if t1 != 'R0S':                                                    # after the fix (2026-11-14): colour by the recorded net subtraction
            net = jload(f'M3_sub_{a}.json').get('net_subtracted_per_pair', {})
            kept = {int(k.split()[0]) for k, v in net.items() if v == 0}; subd = {int(k.split()[0]) for k, v in net.items() if v == 1}; conflict = set()
        fig, ax = plt.subplots(1, 2, figsize=(19, 9.5) if a == 's20' else (17, 7.6))
        for j, t in enumerate((t0, t1)):
            R, cs = m2._img(os.path.join(W3, f'{a}_{t}.residual.tt0')); ny, nx = R.shape
            ax[j].imshow(1e6 * R, origin='lower', cmap='RdBu_r', vmin=-40, vmax=40, extent=[nx * 0.25 / 60, -nx * 0.25 / 60, -ny * 0.25 / 60, ny * 0.25 / 60])
            c0 = ((nx - 1) / 2, (ny - 1) / 2); off = lambda x, y: (-(x - c0[0]) * 0.5 / 60, (y - c0[1]) * 0.5 / 60)
            for p in AREAS[a]['pointings']:
                x, y = m2._pix(cs, *pts[p]); o = off(x, y); col = 'red' if p in conflict else 'darkorange' if p in kept else 'green' if p in subd else 'k'
                ax[j].add_patch(plt.Circle(o, 3.8, fill=False, color=col, lw=1.0 if col == 'k' else 1.6, ls='-' if col != 'k' else '--'))
                ax[j].text(*o, str(p), color=col, ha='center', va='center', fontsize=11, weight='bold')
            for k, v in POS.items():
                x, y = m2._pix(cs, *v); o = off(x, y)
                if abs(o[0]) < nx * 0.25 / 60 and abs(o[1]) < ny * 0.25 / 60:
                    ax[j].plot(*o, 'x', color='darkorange', ms=12, mew=2); ax[j].text(o[0] - 0.3, o[1] + 0.3, k, color='darkorange', fontsize=12, weight='bold')
            ax[j].set_title(f"{'S20' if a == 's20' else 'A'} area, joint {t} residual (tt0, +-40 uJy/beam)" + {'R0': ' - pipeline calibration', 'R0S': ' - after the M3.2 subtraction',
                            'R1': ' - after R1 (phase, per scan)', 'R2': ' - after R2 (phase, 30 s)',
                            'R5': ' - after R5 (amp+phase, 60/68/59, 29)', 'M34': ' - after M3.4 (source replaced by the CASA prediction)'}.get(t, ''), fontsize=11)
            ax[j].set_xlabel("RA offset (')"); ax[j].set_ylabel("Dec offset (')")
        if t1 == 'R0S':
            fig.suptitle(f"Circles: each pointing's imaged area (r = 3.8', number = pointing). Green: a bright source outside the imaged area was subtracted; "
                         f"red: subtracted although the source is in the joint model and CASA's PB is > 0 there ({', '.join(map(str, sorted(conflict))) or 'none'}).", fontsize=10)
        else:
            fig.suptitle(f"Circles: each pointing's imaged area (r = 3.8', number = pointing). Green: bright source outside the imaged area subtracted; "
                         f"orange: source at the PB edge kept in the data, fitted response in the self-cal model ({', '.join(map(str, sorted(kept))) or 'none'}; fixed in M3.4).", fontsize=10)
        fig.tight_layout(rect=[0, 0, 1, 0.95])
        nm = f'v3_M3_overview_{a}.png' if (t0, t1) == ('R0', 'R0S') else f'v3_M3_overview_{a}_{t1}.png'
        for d in m2.ASSETS:
            fig.savefig(os.path.join(d, nm), dpi=80)
        reg = ['# Region file format: DS9 version 4.1', 'fk5']
        for p in AREAS[a]['pointings']:
            col = 'red' if p in conflict else 'green' if p in subd else 'white'
            reg.append(f'circle({pts[p][0]:.6f},{pts[p][1]:.6f},228") # color={col} width=2 text={{{p}}}')
        reg += [f'point({v[0]:.6f},{v[1]:.6f}) # point=x color=orange text={{{k}}}' for k, v in POS.items()]
        open(os.path.join(P, f'{"s20area" if a == "s20" else "aarea"}_pointings.reg'), 'w').write('\n'.join(reg) + '\n')
        print(f'M3 overview {a}: conflict pairs {sorted(conflict)}', flush=True)
    print('M3 overview done', flush=True)



def solstats(a, tag):
    """per pointing: flagged fraction, median S/N, phase spread = rms over unflagged solutions of the phase relative to the median over antennas of the
    same (EB, scan, spw, pol) solution set (a phase common to all antennas cancels on every baseline and is not counted; first version counted it)"""
    from casatools import table
    tb = table(); tb.open(tab(a, tag)); G = tb.getcol('CPARAM')[:, 0, :]; F = tb.getcol('FLAG')[:, 0, :]; S = tb.getcol('SNR')[:, 0, :]
    T = tb.getcol('TIME'); Fd = tb.getcol('FIELD_ID'); SP = tb.getcol('SPECTRAL_WINDOW_ID'); tb.close(); inv = {v: k for k, v in m2.fieldmap().items()}
    ph = np.angle(G); rel = np.full(ph.shape, np.nan)
    key = np.round(T, 0) * 1000 + SP
    for k in np.unique(key):
        m = key == k
        for q in range(G.shape[0]):
            ok = m & ~F[q]
            if ok.sum() >= 3:
                z = np.exp(1j * ph[q, ok]); ref = np.angle(np.median(z.real) + 1j * np.median(z.imag)); rel[q, ok] = np.angle(z * np.exp(-1j * ref))
    per = {}
    for f in sorted(set(Fd.tolist())):
        k = Fd == f; ok = ~F[:, k]; r_ = rel[:, k][ok & np.isfinite(rel[:, k])]
        per[str(inv[f])] = {'flagged_frac': float(F[:, k].mean()), 'snr_median': float(np.median(S[:, k][ok])) if ok.any() else 0.0,
                            'phase_spread_deg': float(np.degrees(np.sqrt(np.mean(r_ ** 2)))) if r_.size else None,
                            'amp_scatter_pct': float(100 * 1.4826 * np.median(np.abs(np.abs(G[:, k][ok]) - np.median(np.abs(G[:, k][ok]))))) if ok.any() else None}
    return per, float(F.mean())


def restat(a, tag):
    """recompute the solution statistics of an existing table into qa/M3_solve_<a>_<tag>.json"""
    d = jload(f'M3_solve_{a}_{tag}.json'); per, ff = solstats(a, tag); d['per_pointing'] = per; d['flagged_frac'] = ff
    d['note'] = 'statistics recomputed 2026-11-13: phase spread relative to the per-solution-set median (the first version counted the common phase)'; jsave(f'M3_solve_{a}_{tag}.json', d)
    for p_, v in per.items():
        print(f"  pointing {p_}: flagged {100 * v['flagged_frac']:.1f} %, S/N {v['snr_median']:.0f}, phase spread {v['phase_spread_deg']}", flush=True)
    print(f'M3 restat {a} {tag} done', flush=True)



def fixtab(a, tag):
    """Make a joint solution table safe to apply (2026-11-14). (1) Re-reference every solution set (field, time, spw, pol) to a median phase of 0
    (the 'flex' reference continuity across pointings left arbitrary common offsets, e.g. 152 deg; a common phase cancels on every baseline).
    (2) Flagged solutions -> gain 1 and unflagged, so that antenna stays at the previous calibration in that interval instead of applycal taking the
    nearest unflagged solution of another EB (days away; e.g. outer B-configuration antennas with < minblperant baselines <= 3250 m).
    Without this, applying the joint R1 table cut A's coherent flux in pointing 29 to 0.51-0.88 in 11 of 14 EBs."""
    from casatools import table
    import shutil
    t = tab(a, tag); bak = t + '.orig'
    if not os.path.isdir(bak):
        shutil.copytree(t, bak)
    tb = table(); tb.open(bak); G = tb.getcol('CPARAM'); F = tb.getcol('FLAG'); T = tb.getcol('TIME'); Fd = tb.getcol('FIELD_ID'); SP = tb.getcol('SPECTRAL_WINDOW_ID'); tb.close()
    G = G.copy(); nflag = int(F.sum()); key = Fd.astype(np.int64) * 10 ** 12 + np.round(T * 10).astype(np.int64) * 100 + SP
    for k in np.unique(key):
        m = key == k
        for q in range(G.shape[0]):
            ok = m & ~F[q, 0]
            if ok.sum():
                z = G[q, 0, ok] / np.abs(G[q, 0, ok]); ref = np.median(z.real) + 1j * np.median(z.imag); ref /= abs(ref) if abs(ref) else 1
                G[q, :, m] = G[q, :, m] * np.conj(ref)
    G[F] = 1.0
    tb.open(t, nomodify=False); tb.putcol('CPARAM', G); tb.putcol('FLAG', np.zeros_like(F)); tb.close()
    jsave(f'M3_fixtab_{a}_{tag}.json', {'table': t, 'original': bak, 'solutions': int(F.size), 'flagged_set_to_unity': nflag})
    print(f'M3 fixtab {a} {tag} done: {nflag} of {F.size} flagged solutions set to 1; sets re-referenced to median phase 0', flush=True)



# ---------------- M3.4 (user 2026-11-14 08:50 "GO with your suggest"): D' = D - r M_src + P_CASA[M_joint] ----------------
# In the pointings where S20/A is in the joint model with PB_CASA > 0 (INSIDE: 60, 68, 59, 56, 67; 29, 33) the source in the data is replaced by the
# mosaic gridder's own prediction of the joint model's source components, so the data hold the source exactly as the imager expects it.
# M_src = the latest joint model within 10" of the source (the same cut that `fieldmodel` removes; field + src = the whole model);
# r = rank-1 response of that model fitted on CORRECTED - P[field]; P_CASA = predict-only tclean of the src model (same gridder settings as imaging).
# Rows beyond 3250 m are not changed (no prediction there; never imaged). CORRECTED is rewritten; DATA is untouched, so applycal restores the R5 state.
SRC_OF = {'s20': 'S20', 'a': 'A'}
if os.environ.get('M3_SRCMODEL'):                                  # source model cut of a joint image instead of part 1's P3 model (M3.4)
    MODELS.update({SRC_OF[k]: os.path.join(W3, f"{k}_{os.environ['M3_SRCMODEL']}_src.model.tt{{}}") for k in SRC_OF})


def srcmodel(a, tag):
    """<a>_<tag>_src.model.tt0/1 = the tag's model within 10" of the area's bright source, 0 elsewhere"""
    from casatools import image
    import shutil
    ia = image(); out = {}
    for t in (0, 1):
        src = os.path.join(W3, f'{a}_{tag}.model.tt{t}'); o = os.path.join(W3, f'{a}_{tag}_src.model.tt{t}'); shutil.rmtree(o, ignore_errors=True)
        shutil.copytree(src, o); ia.open(o); M = ia.getchunk(); cs = ia.coordsys(); v = POS[SRC_OF[a]]
        px = cs.topixel([np.radians(v[0]), np.radians(v[1]), 1, 1e10])['numeric'][:2]; k = m3lib.disc(M.shape[:2], px, 2.0 * SRC_R.get(SRC_OF[a], 10))   # radius in px (0.5" cells); 10" unless SRC_R says
        M = np.where(k[:, :, None, None], M, 0); ia.putchunk(M); ia.close(); out[f'tt{t}_sum'] = float(M.sum())
    out['flux_mJy'] = 1e3 * out['tt0_sum']; jsave(f'M3_img/{a}_{tag}_srcmodel.json', out); print(f'M3 srcmodel {a} {tag} done: {out}', flush=True)


def fsmodel(a, tag, kind):
    """<a>_<tag>_<kind>fs.model.tt0/1 = <a>_<tag>_<kind>.model / <a>_<tag>.pb.tt0 (PB_mosaic >= 0.1): the input for a predict-only tclean
    (normtype 'flatnoise': the imager's major cycle predicts PB_p M / PB_mosaic, the predict-only run PB_p M; test on p60 2026-11-14 09:05:
    data / M 1.00, predict-only 0.84 = PB, predict-only of M / PB_mosaic 0.97-1.03)"""
    from casatools import image
    import shutil
    ia = image(); ia.open(os.path.join(W3, f'{a}_{tag}.pb.tt0')); pb = ia.getchunk(); ia.close(); out = {}
    for t in (0, 1):
        o = os.path.join(W3, f'{a}_{tag}_{kind}fs.model.tt{t}'); shutil.rmtree(o, ignore_errors=True); shutil.copytree(os.path.join(W3, f'{a}_{tag}_{kind}.model.tt{t}'), o)
        ia.open(o); M = ia.getchunk(); ia.putchunk(m3lib.flatsky(M, pb)); out[f'tt{t}'] = [float(M.sum()), float(ia.getchunk().sum())]; ia.close()
    jsave(f'M3_img/{a}_{tag}_{kind}fs.json', out); print(f'M3 fsmodel {a} {tag} {kind} done: sums before/after {out}', flush=True)


def _pbmos(a, tag, src):
    from casatools import image
    ia = image(); ia.open(os.path.join(W3, f'{a}_{tag}.pb.tt0')); cs = ia.coordsys(); v = POS[src]
    px = cs.topixel([np.radians(v[0]), np.radians(v[1]), 1, 1e10])['numeric'][:2]; P = ia.getchunk(); ia.close()
    return float(P[int(round(px[0])), int(round(px[1])), 0, 0])


def _sep_arcmin(p1, p2):
    a1, d1, a2, d2 = (np.radians(x) for x in (*p1, *p2))
    return float(np.degrees(np.arccos(np.clip(np.sin(d1) * np.sin(d2) + np.cos(d1) * np.cos(d2) * np.cos(a1 - a2), -1, 1))) * 60)


def pfit(a, label, base):
    """MODEL_DATA = P_CASA[src model / PB_mosaic]: fit it against the DFT of the src model per (EB, spw, pol); it must equal PB_CASA(r, f_spw) / PB_mosaic(src) x M
    (units / position / sign check before any data are written). Core pointings (60, 68, 59; 29) within 5 %, edge pointings (56, 67; 33) within 15 %;
    phase within 5 deg for all."""
    from multiprocessing import Pool
    fm = m2.fieldmap(); plist = [(p, s_, None, False) for p, s_ in INSIDE[a]]; pts = m2.pointings(); prof = jload('M2_wide.json')['pb_profile']
    subs = sorted(glob.glob(os.path.join(ams(a), 'SUBMSS', '*.ms')))
    with Pool(min(32, len(subs))) as P:
        parts = P.map(_fitacc_col, [(s_, a, plist, 'MODEL_DATA') for s_ in subs])
    acc = {}
    for d in parts:
        for k, v in d.items():
            b = acc.setdefault(k, [np.zeros_like(v[0]), np.zeros_like(v[1]), np.zeros_like(v[2])]); b[0] += v[0]; b[1] += v[1]; b[2] += v[2]
    _, fr, _ = _meta3(ams(a)); fghz = np.array([np.mean(f) / 1e9 for f in fr]); obs = sorted({k[1] for k in acc}); res = {'label': label, 'pointings': {}}; bad = []
    for p, s_ in INSIDE[a]:
        f = fm[p]; g = np.zeros((len(obs), 32, 2), complex); D = np.zeros((len(obs), 32, 2))
        for (ff, o, sp), (Nv, Wm, Wc) in acc.items():
            if ff == f:
                for q in (0, 1):
                    if Wm[0, 0, q].real > 0:
                        g[obs.index(o), sp, q] = Nv[0, 0, q] / Wm[0, 0, q]; D[obs.index(o), sp, q] = Wm[0, 0, q].real
        r_ = _sep_arcmin(pts[p], POS[s_]); pm = _pbmos(a, base, s_); pb = np.array([m2._pb10(prof, r_, x) for x in fghz]) / pm; edge = p in (56, 67, 33)
        v = m3lib.pcheck(g, D, pb, tol=0.15 if edge else 0.05); v.update(r_arcmin=r_, pb_10GHz=m2._pb10(prof, r_, 10.0), pb_mosaic_at_source=pm, edge=edge); res['pointings'][str(p)] = v
        print(f"M3 pfit {a} p{p} {s_}: r {r_:.2f}', P_CASA / (PB / PB_mos x M) median {v['ratio_median']:.4f}, phase {v['phase_deg']:.2f} deg -> {'ok' if v['ok'] else 'FAIL'}", flush=True)
        if not v['ok']:
            bad.append(p)
    res['ok'] = not bad; jsave(f'M3_pfit_{a}_{label}.json', res)
    assert not bad, f'P_CASA check failed in {bad}'
    print(f'M3 pfit {a} {label} done', flush=True)


def _replone(args):
    path, a, terms = args
    from casatools import table
    pd, fr, dd2spw = _meta3(ams(a)); grids = {s_: _src_grid(s_) for s_ in {t[1] for t in terms}}
    tb = table(); tb.open(path, nomodify=False); n = tb.nrows(); nmod = 0
    for s0 in range(0, n, 20000):
        m = min(20000, n - s0); U = tb.getcol('UVW', s0, m); DD = tb.getcol('DATA_DESC_ID', s0, m); O = tb.getcol('OBSERVATION_ID', s0, m); F = tb.getcol('FIELD_ID', s0, m)
        inner = np.hypot(U[0], U[1]) < 3250
        if not np.isin(F[inner], [t[0] for t in terms]).any():
            continue
        X = tb.getcol('CORRECTED_DATA', s0, m); P = tb.getcol('MODEL_DATA', s0, m)
        for f, s_, Rc, obs in terms:
            L = _lmn(POS[s_], pd[0, f], pd[1, f])
            for o in np.unique(O[(F == f) & inner]):
                for dd in np.unique(DD[(F == f) & (O == o) & inner]):
                    sel = (F == f) & (O == o) & (DD == dd) & inner; sp = int(dd2spw[dd]); nu = fr[sp]; lam = C_LIGHT / nu
                    uu, vv, ww = (U[i, sel][:, None] / lam[None] for i in range(3))
                    mv = _struct(grids[s_], uu, vv, nu) * np.exp(2j * np.pi * (uu * L[0] + vv * L[1] + ww * L[2]))
                    r = Rc[obs.index(o), sp] if o in obs else np.zeros(2, complex)
                    if not np.any(r):                         # no fitted response (no data in that EB): leave the rows unchanged
                        continue
                    X[:, :, sel] = m3lib.replace_src(X[:, :, sel], r, mv, P[:, :, sel]); nmod += int(sel.sum())
        tb.putcol('CORRECTED_DATA', X, s0, m)
    tb.close(); return nmod


def replace(a, label, mode='rank1'):
    """CORRECTED = CORRECTED - r M_src + MODEL_DATA (= P_CASA[src model]) in the INSIDE pointings, baselines < 3250 m. Refuses to run twice on the
    same calibrated data (a new applycal must come in between). mode 'rank1': r = a(EB) b(spw, pol); 'fullg' (user 2026-11-14 18:00): r = the
    measured response of each (EB, spw, pol) cell (m3lib.cell_response)"""
    from multiprocessing import Pool
    assert jload(f'M3_pfit_{a}_{label}.json')['ok'], 'P_CASA check not passed'
    last_apply = max(os.path.getmtime(x) for x in glob.glob(os.path.join(QA, f'M3_apply_{a}_*.json'))); rec = os.path.join(QA, f'M3_replace_{a}_{label}.json')
    assert not (os.path.exists(rec) and os.path.getmtime(rec) > last_apply), 'CORRECTED already replaced since the last applycal'
    fit_ = jload(f'M3_fitin_{a}_{label}.json'); z = np.load(os.path.join(QA, f'M3_fitin_{a}_{label}.npz')); fm = m2.fieldmap(); obs = fit_['obs']
    k_ = lambda p, x: z[f"p{p['pointing']}_{p['source']}_{x}"]
    terms = [(fm[p['pointing']], p['source'], m3lib.cell_response(k_(p, 'g'), k_(p, 'a'), k_(p, 'b'), mode), obs) for p in fit_['pairs']]
    subs = sorted(glob.glob(os.path.join(ams(a), 'SUBMSS', '*.ms'))); t0 = time.time()
    with Pool(min(32, len(subs))) as P:
        nm = sum(P.map(_replone, [(s_, a, terms) for s_ in subs]))
    jsave(f'M3_replace_{a}_{label}.json', {'rows': nm, 'pointings': [p['pointing'] for p in fit_['pairs']], 'source_model': MODELS[SRC_OF[a]],
                                          'when': time.strftime('%Y-%m-%d %H:%M UTC', time.gmtime()), 'rule': "CORRECTED - r M_src + P_CASA[M_src], uvdist < 3250 m", 'response': mode})
    print(f'M3 replace {a} {label} done in {(time.time() - t0) / 60:.1f} min: {nm} rows', flush=True)


def strips_in(a, t0_, t1_):
    """line statistic through S20 / A in each INSIDE pointing (as `strips`), joint residuals t0 vs t1 -> qa/M3_stripsin_<a>_<t1>.json"""
    from casatools import image
    ia = image(); pts = m2.pointings(); out = {'pairs': []}; imgs = {}
    for t in (t0_, t1_):
        b = os.path.join(W3, f'{a}_{t}'); ia.open(b + '.residual.tt0'); R = ia.getchunk()[:, :, 0, 0].T; cs = ia.coordsys(); ia.close()
        ia.open(b + '.mask'); K = ia.getchunk()[:, :, 0, 0].T; ia.close(); imgs[t] = (R, K, cs)
    ia.open(os.path.join(W3, f'{a}_{t0_}.image.tt0')); bm = ia.restoringbeam(); ia.close(); beam_px = bm['major']['value'] / 0.5
    for p, s_ in INSIDE[a]:
        row = {'pointing': p, 'source': s_}
        for t, (R, K, cs) in imgs.items():
            yy, xx = np.indices(R.shape); cx, cy = m2._pix(cs, *pts[p]); sx, sy = m2._pix(cs, *POS[s_])
            ok = (np.hypot(xx - cx, yy - cy) * 0.5 <= 3.8 * 60) & (K < 0.5) & np.isfinite(R) & (R != 0) & (np.hypot(xx - sx, yy - sy) * 0.5 > 10)
            sig = float(1.4826 * np.median(np.abs(R[ok] - np.median(R[ok]))))
            row[t] = dict(m3lib.line_stat(R, ok, (sx, sy), sig, beam_px), sigma_uJy=1e6 * sig)
        out['pairs'].append(row)
        print(f"M3 strips_in {a} p{p} {s_}: {t0_} {row[t0_]['max_snr']:.1f} (PA {row[t0_]['pa_deg']}) -> {t1_} {row[t1_]['max_snr']:.1f} (PA {row[t1_]['pa_deg']}); "
              f"sigma {row[t0_]['sigma_uJy']:.2f} -> {row[t1_]['sigma_uJy']:.2f} uJy", flush=True)
    jsave(f'M3_stripsin_{a}_{t1_}.json', out); print(f'M3 strips_in {a} done', flush=True)


if __name__ == '__main__':
    a = sys.argv[sys.argv.index(next(x for x in sys.argv if x.endswith('m3.py'))) + 1:]
    {'resp': resp, 'respsum': respsum, 'area': area, 'r0': r0, 'fieldmodel': fieldmodel, 'predict': predict, 'fit': fit, 'sub': sub,
     'strips': strips, 'fitin': fitin, 'modeladd': modeladd, 'solve': solve, 'apply': apply, 'respin': respin, 'score': score,
     'predictone': predictone, 'predcheck': predcheck, 'm32fig': m32fig, 'overview': overview, 'restat': restat, 'fixtab': fixtab,
     'srcmodel': srcmodel, 'fsmodel': fsmodel, 'pfit': pfit, 'replace': replace, 'strips_in': strips_in}[a[0]](*a[1:])
