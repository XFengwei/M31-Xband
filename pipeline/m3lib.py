"""M3 pure helpers (no CASA; tested in tests/test_m3lib.py)."""
import numpy as np


def rank1(g, D, it=200):
    """Response g (EB, spw, pol) with inverse-variance weights D -> a(EB) b(spw, pol), mean |a| = 1 over EBs with data (part 1 bsub)."""
    ok = D.sum((1, 2)) > 0; a = ok.astype(complex); b = np.zeros(g.shape[1:], complex)
    for _ in range(it):
        b = (D * np.conj(a)[:, None, None] * g).sum(0) / np.maximum((D * np.abs(a)[:, None, None] ** 2).sum(0), 1e-30)
        a = (D * np.conj(b)[None] * g).sum((1, 2)) / np.maximum((D * np.abs(b)[None] ** 2).sum((1, 2)), 1e-30)
        a[~ok] = 0; s = np.abs(a[ok]).mean(); a /= s; b *= s
    return a, b


def fit_models(g, D):
    """chi2 (sum D |g - model|^2) and degrees of freedom for: none (0), eb_constant b(spw, pol), rank1 a(EB) b(spw, pol)."""
    ok = D > 0; n = int(ok.sum()); nE = int((D.sum((1, 2)) > 0).sum()); nB = int((D.sum(0) > 0).sum())
    bc = (D * g).sum(0) / np.maximum(D.sum(0), 1e-30); a, b = rank1(g, D)
    chi = lambda m: float((D * np.abs(g - m) ** 2)[ok].sum())
    return {'chi2': {'none': chi(0), 'eb_constant': chi(bc[None]), 'rank1': chi(a[:, None, None] * b[None])},
            'dof': {'none': 2 * n, 'eb_constant': 2 * (n - nB), 'rank1': 2 * (n - nB - nE + 1)}, 'a': a, 'b': b, 'bc': bc}


def line_stat(R, ok, src_xy, sigma, beam_px, width=1.5, pa_step=1.0):
    """Strip statistic: for lines through the source position (pixel x, y; may lie outside the image) at position angle PA
    (east of north; east = -x, north = +y), the mean of R over pixels within `width` of the line where ok, as S/N:
    mean / (sigma / sqrt(n_indep)), n_indep = line length in pixels / beam_px. Returns the maximum |S/N| and its PA."""
    yy, xx = np.indices(R.shape); dx = xx[ok] - src_xy[0]; dy = yy[ok] - src_xy[1]; v = R[ok]
    best = {'max_snr': 0.0, 'pa_deg': None, 'n_px': 0}
    for pa in np.arange(0, 180, pa_step):
        t = np.radians(pa); d = np.abs(dx * np.cos(t) + dy * np.sin(t))          # distance to the line along (-sin t, cos t)
        k = d <= width
        if k.sum() < 3 * beam_px:
            continue
        n_ind = max(k.sum() / (2 * width) / beam_px, 1.0); snr = float(v[k].mean() / (sigma / np.sqrt(n_ind)))
        if abs(snr) > abs(best['max_snr']):
            best = {'max_snr': snr, 'pa_deg': float(pa), 'n_px': int(k.sum())}
    best['max_snr'] = abs(best['max_snr']) if best['pa_deg'] is not None else 0.0
    return best


# ---- M3.4 (user 2026-11-14): D' = D - r M_src + P_CASA[M_joint] in the pointings where the source is in the joint model with PB_CASA > 0
def replace_src(X, r, mv, P):
    """X (pol, chan, row) data; r (pol,) fitted response; mv (row, chan) source model visibilities without PB; P (pol, chan, row) the mosaic
    gridder's prediction of the same source components. Returns X - r M + P."""
    return X - r[:, None, None] * mv.T[None] + P


def pcheck(g, D, pb, tol=0.05, ptol_deg=5.0, pbmin=0.02):
    """g (obs, spw, pol): fit of the CASA prediction P against the DFT source model M; pb (spw,): CASA PB at the source. The prediction must equal
    PB x M: weighted median over spws of |g| / pb within tol of 1 and the mean phase within ptol_deg."""
    w = D.sum((0, 2)); ok = (w > 0) & (pb >= pbmin)                     # PB < 0.02: ratio meaningless (CASA PB 0 beyond its model)
    gs = (g * D).sum((0, 2))[ok] / w[ok]; ratio = np.abs(gs) / pb[ok]
    rm = float(np.median(ratio)); ph = float(np.degrees(np.angle((gs * w[ok]).sum())))
    return {'ratio_median': rm, 'ratio_per_spw': ratio.tolist(), 'phase_deg': ph, 'ok': bool(abs(rm - 1) <= tol and abs(ph) <= ptol_deg)}


def disc(shape, px, radius_px):
    """boolean (shape) of pixels within radius_px of px (index 0, index 1)"""
    i, j = np.indices(shape); return np.hypot(i - px[0], j - px[1]) <= radius_px


def mask_add(base, v2, centres, radius_px):
    """base clean mask OR the v2 clean-mask pixels within radius_px of any centre (row, col); same pixel grid. Returns a new array."""
    out = np.array(base, dtype=np.float32, copy=True); near = np.zeros(out.shape, bool)
    for c in centres:
        near |= disc(out.shape, c, radius_px)
    out[near & (np.asarray(v2) > 0.5)] = 1.0
    return out


def mask_circles(base, centres, radius_px):
    """base clean mask OR discs of radius_px around each centre (row, col). Returns a new array."""
    out = np.array(base, dtype=np.float32, copy=True)
    for c in centres:
        out[disc(out.shape, c, radius_px)] = 1.0
    return out


def persistent_peaks(R_prev, R_new, sig, masked, thr=5.5, thr_prev=4.0, match_px=4, box=9):
    """compact positive residual peaks (local maxima in box x box) >= thr sigma in R_new, outside the mask, with >= thr_prev sigma in R_prev
    within match_px pixels (a real source persists between consecutive self-cal rounds; noise and artefacts move). Returns [(row, col)]."""
    from scipy import ndimage as nd
    s = np.where(sig > 0, sig, np.inf); z = R_new / s; zp = R_prev / s
    pk = (z == nd.maximum_filter(z, size=box)) & (z >= thr) & ~masked
    zpm = nd.maximum_filter(zp, size=2 * match_px + 1)
    return [(int(y), int(x)) for y, x in zip(*np.nonzero(pk & (zpm >= thr_prev)))]


def flatsky(M, pb, pblimit=0.1):
    """model of a normtype='flatnoise' mosaic -> the input a predict-only tclean needs: M / PB_mosaic where PB_mosaic >= pblimit, else 0.
    (2026-11-14 test on pointing 60: the predict-only run gives PB_p M; the imager's own major cycle predicts PB_p M / PB_mosaic, which the data follow.)"""
    return np.where(pb >= pblimit, M / np.maximum(pb, 1e-12), 0.0)


def cell_response(g, A, B, mode='rank1'):
    """response used by the M3.4 replacement, (obs, spw, pol): 'rank1' = a(obs) b(spw, pol); 'fullg' (user 2026-11-14 18:00) = the measured g of
    each cell, falling back to a b where the cell has no measurement (g == 0)"""
    ab = A[:, None, None] * B[None]
    return ab if mode == 'rank1' else np.where(g != 0, g, ab)


def match_rows(ka, kb):
    """index into kb of each row of ka (integer key rows, e.g. time*10, ant1, ant2, ddid); -1 where ka's key is not in kb. Keys must be unique."""
    ka = np.ascontiguousarray(ka, dtype=np.int64); kb = np.ascontiguousarray(kb, dtype=np.int64)
    va = ka.view([('', np.int64)] * ka.shape[1]).ravel(); vb = kb.view([('', np.int64)] * kb.shape[1]).ravel()
    assert len(np.unique(va)) == len(va) and len(np.unique(vb)) == len(vb), 'duplicate row keys'
    o = np.argsort(vb); i = np.searchsorted(vb[o], va); i = np.clip(i, 0, len(vb) - 1)
    hit = vb[o][i] == va
    return np.where(hit, o[i], -1)


def peel_accept(r1, pe, rms_tol=1.05):
    """accept the peel of B in a pointing only if, against the rank-1 state in the same dirty image: the |peak| at B is lower, the strongest line
    through B is not stronger, and the rms is not up by more than 5 %. Returns (ok, reasons)."""
    bad = []
    if not pe['abs_peak_mJy_B'] < r1['abs_peak_mJy_B']:
        bad.append(f"B peak {r1['abs_peak_mJy_B']:.3f} -> {pe['abs_peak_mJy_B']:.3f} mJy")
    if pe['line_through_B']['max_snr'] > r1['line_through_B']['max_snr']:
        bad.append(f"line S/N {r1['line_through_B']['max_snr']:.1f} -> {pe['line_through_B']['max_snr']:.1f}")
    if pe['rms_uJy'] > rms_tol * r1['rms_uJy']:
        bad.append(f"rms {r1['rms_uJy']:.2f} -> {pe['rms_uJy']:.2f} uJy")
    return not bad, bad
