#!/usr/bin/env python3
"""Verification of a finished release run against a reference delivery (the images delivered on 2026-11-26, now in ../delivery_2026-11-26;
since 2026-12-04 ../delivery holds the images of the verified run itself).
Tolerances fixed before the run (docs/specs/2026-11-27-release-pipeline-design.md, section 5):
  F1   rms per pointing within 2 %; peak of the 20 brightest compact sources within 2 % or 1 sigma; stripe line S/N at the chain sources <= null 90 %
  F2   extended model flux within 3 %; number of extended-mask islands within +- 2
  SB   rms per sub-band within 3 %; alpha of the 10 brightest sources within +- 0.1
  self-cal   R5 gates passed; peels accepted (the run stops otherwise); number of mask additions
Usage: <casa>/bin/python3 verify.py <reference delivery folder> <reference qa/M4 folder>   (here: ../delivery_2026-11-26 ../qa/M4)      -> qa/verify.json, VERIFY.md; exit 0 if all pass
Bit identity is not expected (parallel clean order, solver noise)."""
import os, sys, json, glob, numpy as np
from astropy.io import fits
from astropy.wcs import WCS
from scipy import ndimage as nd
ROOT = os.path.dirname(os.path.abspath(__file__))
REF, REFQA = sys.argv[1], sys.argv[2]; NEW = os.environ.get('REL_VERIFY_NEW', os.path.join(ROOT, 'delivery')); QA = os.environ.get('REL_VERIFY_QA', os.path.join(ROOT, 'qa', 'M4'))   # the overrides are for the self-test (reference against itself)
mad = lambda v: float(1.4826 * np.median(np.abs(v - np.median(v))))
g = lambda d, n: np.squeeze(fits.getdata(os.path.join(d, n))).astype(np.float64)
rows = []


def add(group, what, ref, new, tol, ok, note=''):
    rows.append({'group': group, 'measure': what, 'reference': ref, 'rerun': new, 'tolerance': tol, 'pass': bool(ok), 'note': note})
    print(f"{'ok  ' if ok else 'FAIL'} {group}: {what}: reference {ref}, rerun {new} (tolerance {tol}) {note}", flush=True)


def f1():
    P = 'fullband/M31_Xband_v3_M4.'; pts = json.load(open(os.path.join(ROOT, 'meta', 'pointings.json'))); out = {}
    for lab, d in (('ref', REF), ('new', NEW)):
        R = g(d, P + 'residual.tt0.fits'); K = g(d, P + 'mask.fits'); pb = np.nan_to_num(g(d, P + 'pb.tt0.fits')); I = g(d, P + 'image.tt0.pbcor.fits')
        w = WCS(fits.getheader(os.path.join(d, P + 'residual.tt0.fits'))).celestial; V = np.isfinite(R) & (R != 0) & (pb >= 0.1); yy, xx = np.indices(R.shape); per = {}
        for p, v in pts.items():
            cx, cy = w.world_to_pixel_values(v['ra'], v['dec']); k = V & (K < 0.5) & (np.hypot(xx - cx, yy - cy) * 0.5 <= 3.8 * 60)
            if k.sum() > 1000:
                per[p] = 1e6 * mad(R[k])
        out[lab] = {'per': per, 'area': 1e6 * mad(R[V & (K < 0.5)]), 'I': I, 'pb': pb, 'R': R}
    r, n = out['ref'], out['new']
    dev = {p: n['per'][p] / r['per'][p] - 1 for p in r['per'] if p in n['per']}; worst = max(dev, key=lambda p: abs(dev[p]))
    add('F1', 'rms per pointing (worst pointing)', f"p{worst} {r['per'][worst]:.2f} uJy", f"{n['per'][worst]:.2f} uJy ({100 * dev[worst]:+.1f} %)", '2 %', abs(dev[worst]) <= 0.02,
        f"{sum(abs(v) > 0.02 for v in dev.values())} of {len(dev)} pointings outside; median change {100 * np.median(list(dev.values())):+.2f} %")
    add('F1', 'rms of the whole map', f"{r['area']:.3f} uJy", f"{n['area']:.3f} uJy", '2 %', abs(n['area'] / r['area'] - 1) <= 0.02)
    I = np.where(r['pb'] >= 0.2, np.nan_to_num(r['I']), 0); mx = (nd.maximum_filter(I, size=41) == I) & (I > 0); pk = np.argwhere(mx); pk = pk[np.argsort(-I[pk[:, 0], pk[:, 1]])][:20]
    bad = []; worst = (0, None)
    for y, x in pk:
        a = I[y, x]; b = np.nanmax(n['I'][y - 3:y + 4, x - 3:x + 4]); sig = r['area'] * 1e-6 / r['pb'][y, x]; d = b / a - 1
        if abs(d) > abs(worst[0]):
            worst = (d, f'{1e3 * a:.3f} -> {1e3 * b:.3f} mJy')
        if abs(d) > 0.02 and abs(b - a) > sig:
            bad.append(f'({x},{y}) {1e3 * a:.3f} -> {1e3 * b:.3f} mJy')
    add('F1', 'peak of the 20 brightest sources (largest change)', worst[1], f'{100 * worst[0]:+.2f} %', '2 % or 1 sigma', not bad, '; '.join(bad))
    lc = json.load(open(os.path.join(QA, 'REL_linecheck_all_F.json')))['sources']
    for k, v in lc.items():
        add('F1', f'stripe line S/N through {k}', 'null 90 % ' + f"{v['null_median_p90_max'][1]:.1f}", f"{v['line_snr']:.1f}", '<= null 90 %', v['pass'], f"null max {v['null_median_p90_max'][2]:.1f}")


def f2():
    P = 'f2/M31_Xband_v3_F2.'; F = 'fullband/M31_Xband_v3_M4.'; o = {}
    for lab, d in (('ref', REF), ('new', NEW)):
        ext = g(d, P + 'model.fits') - g(d, F + 'model.tt0.fits'); m = (g(d, P + 'mask.fits') > 0.5) & ~(g(d, F + 'mask.fits') > 0.5)
        o[lab] = (1e3 * float(ext.sum()), int(nd.label(m)[1]), 1e6 * mad(g(d, P + 'residual.fits')[np.nan_to_num(g(d, P + 'pb.fits')) >= 0.2]))
    add('F2', 'extended model flux', f"{o['ref'][0]:.2f} mJy", f"{o['new'][0]:.2f} mJy", '3 %', abs(o['new'][0] / o['ref'][0] - 1) <= 0.03)
    add('F2', 'islands of the extended mask outside the F1 mask', o['ref'][1], o['new'][1], '+- 2', abs(o['new'][1] - o['ref'][1]) <= 2)
    add('F2', 'residual rms (PB >= 0.2)', f"{o['ref'][2]:.3f} uJy", f"{o['new'][2]:.3f} uJy", '3 %', abs(o['new'][2] / o['ref'][2] - 1) <= 0.03)


def sb():
    a = json.load(open(os.path.join(REFQA, 'M4_subbands.json'))); b = json.load(open(os.path.join(QA, 'M4_subbands.json')))
    for n in '1234':
        x, y = a[f'SB{n}']['rms_area_uJy'], b[f'SB{n}']['rms_area_uJy']
        add('SB', f'SB{n} rms', f'{x:.2f} uJy', f'{y:.2f} uJy', '3 %', abs(y / x - 1) <= 0.03)
    A = json.load(open(os.path.join(REFQA, 'M4_subband_alpha.json')))['sources'][:10]; B = json.load(open(os.path.join(QA, 'M4_subband_alpha.json')))['sources']; bad = []; worst = 0
    for s in A:
        m = min(B, key=lambda t: np.hypot((t['ra_deg'] - s['ra_deg']) * np.cos(np.radians(s['dec_deg'])), t['dec_deg'] - s['dec_deg']))
        d = m['alpha_sb'] - s['alpha_sb']; worst = d if abs(d) > abs(worst) else worst
        if abs(d) > 0.1:
            bad.append(f"{s['ra_deg']:.4f} {s['dec_deg']:+.4f}: {s['alpha_sb']:+.2f} -> {m['alpha_sb']:+.2f}")
    add('SB', 'alpha of the 10 brightest sources (largest change)', '', f'{worst:+.3f}', '+- 0.1', not bad, '; '.join(bad))


def selfcal():
    gates = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(QA, 'REL_r5gate_*.json')))]; tags = json.load(open(os.path.join(QA, 'REL_r5_tags.json')))
    add('self-cal', 'R5 gates', 'all pass with R5', ', '.join(f"{k} {v}" for k, v in sorted(tags.items())), 'R5 in every region', all(v == 'R5' for v in tags.values()),
        '; '.join(f"{x['region']} {x['tag']} {'pass' if x['ok'] else 'FAIL'}" for x in gates))
    a = len(json.load(open(os.path.join(REFQA, 'M3_mask_add_all.json')))['circles']); b = len(json.load(open(os.path.join(QA, 'M3_mask_add_all.json')))['circles'])
    add('self-cal', 'mask additions', a, b, 'reported (the rule now also keeps 20" around S5 and S4 free)', True)
    wb = sorted(os.path.basename(f)[9:-15] for f in glob.glob(os.path.join(QA, 'M3_mpeel_*_writeback.json')))
    add('self-cal', 'peels written back', 'a_P3_p29, a_P3_p33, s20_P2_p59, s20_P2_p60, s20_P2g_p68, s20_P3_p60 (+ S5 by hand)', ', '.join(wb), 'the config list', len(wb) == 6)


if __name__ == '__main__':
    for f in (f1, f2, sb, selfcal):
        try:
            f()
        except Exception as e:
            add(f.__name__, 'could not be measured', '', f'{type(e).__name__}: {e}', '', False)
    ok = all(r['pass'] for r in rows); json.dump({'reference': REF, 'pass': ok, 'rows': rows}, open(os.path.join(ROOT, 'qa', 'verify.json'), 'w'), indent=1)
    L = ['# Verification of the release run', '', f"Reference: the delivery of 2026-11-26. Result: **{'all within tolerance' if ok else 'differences outside tolerance, see below'}**.", '',
         '| | Measure | Reference | Rerun | Tolerance | Result | Note |', '|---|---|---|---|---|---|---|']
    L += [f"| {r['group']} | {r['measure']} | {r['reference']} | {r['rerun']} | {r['tolerance']} | {'pass' if r['pass'] else '**FAIL**'} | {r['note']} |" for r in rows]
    L += ['', '## Intended differences', '', '- **S5:** R5 on pointing 22 + full-gain replacement, instead of the P3 peel with a model from a finished F1.',
          '- **S4:** new; R5 on pointing 35 + full-gain replacement, no peel (the reference has S4 untreated).',
          '- **F2 island:** left out by sky position instead of by pixel.']
    open(os.path.join(ROOT, 'VERIFY.md'), 'w').write('\n'.join(L) + '\n'); print('verify', 'PASS' if ok else 'FAIL'); sys.exit(0 if ok else 1)
