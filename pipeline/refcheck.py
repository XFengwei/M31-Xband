"""Check of the shared input against an earlier 9 s MMS made by the same code (site.toml: reference_9s): for three pointings (60, 22, 35) the
rows, sorted by (time, antennas, spw), must hold the same DATA, FLAG and WEIGHT. Usage: refcheck.py <new mms> <reference mms>; exit 3 if not."""
import os, sys, json, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v3lib
from casatools import table

new, ref = sys.argv[-2:]; tb = table(); out = {'new': new, 'reference': ref, 'pointings': {}}; ok = True


def fid(ms, name):
    tb.open(ms + '/FIELD'); n = list(tb.getcol('NAME')); tb.close(); return n.index(name)


pts = json.load(open(os.path.join(v3lib.ROOT, 'meta', 'pointings.json')))
for p in (60, 22, 35):
    name = pts[str(p)]['name']; got = []
    for ms in (new, ref):
        f = fid(ms, name); tb.open(ms); q = tb.query(f'FIELD_ID=={f}', sortlist='TIME,ANTENNA1,ANTENNA2,DATA_DESC_ID')
        got.append({c: q.getcol(c) for c in ('DATA', 'FLAG', 'WEIGHT', 'TIME')}); q.close(); tb.close()
    a, b = got; r = {'rows_new': int(a['TIME'].size), 'rows_ref': int(b['TIME'].size)}
    if a['DATA'].shape == b['DATA'].shape:
        both = ~a['FLAG'] & ~b['FLAG']; d = np.abs(a['DATA'] - b['DATA'])[both]
        r.update(flag_equal=bool((a['FLAG'] == b['FLAG']).all()), data_max_absdiff=float(d.max()) if d.size else 0.0,
                 data_median_abs=float(np.median(np.abs(b['DATA'][both]))) if d.size else 0.0, weight_max_absdiff=float(np.abs(a['WEIGHT'] - b['WEIGHT']).max()))
        r['ok'] = r['flag_equal'] and r['data_max_absdiff'] <= 1e-6 * max(r['data_median_abs'], 1e-12) + 1e-9 and r['weight_max_absdiff'] <= 1e-3
    else:
        r['ok'] = False
    ok &= r['ok']; out['pointings'][str(p)] = r; print(f'REL refcheck p{p}: {r}', flush=True)
out['ok'] = bool(ok); os.makedirs(os.path.join(v3lib.ROOT, 'qa'), exist_ok=True); json.dump(out, open(os.path.join(v3lib.ROOT, 'qa', 'REL_input_refcheck.json'), 'w'), indent=1)
print(f"REL refcheck {'ok' if ok else 'DIFFERENT'}", flush=True); sys.exit(0 if ok else 3)
