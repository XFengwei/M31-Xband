"""Export of the F2 whole-map image set to FITS -> products/f2/M31_Xband_v3_F2.*.fits (+ README.txt).
Usage: <CASA python> -I f2export.py   (reads <work>/F2/full; F1 files are only read)
  image        = W_F2.image        (F1 image - F1 residual + E2 image; F1 beam)
  image.pbcor  = W_F2.image.pbcor  (/ PB where PB >= 0.1)
  residual     = W_E2.residual     (single-term residual after the extended clean)
  model        = W_F.model.tt0 + W_E2.model (F1 compact model + extended model, Jy/pixel)
  mask         = W_F2.mask         (F1 mask OR extended mask W_U)
  pb           = W_F.pb.tt0"""
import os, sys, shutil, json, numpy as np
E = sys.argv[-1] if sys.argv[-1].startswith('W_E') else 'W_E2'     # extended-clean set (W_E2b after the island fix)
from casatools import image
from casatasks import exportfits
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v3lib
T = os.path.join(v3lib.SHM, 'F2', 'full') + '/'; R = v3lib.ROOT
O = os.path.join(R, 'products', 'f2'); os.makedirs(O, exist_ok=True); P = 'M31_Xband_v3_F2.'
ia = image()
m = os.path.join(T, 'W_F2.model'); shutil.rmtree(m, ignore_errors=True); shutil.copytree(T + 'W_F.model.tt0', m)
ia.open(T + E + '.model'); e = ia.getchunk(); ia.close(); ia.open(m); a = ia.getchunk(); ia.putchunk((a.astype(np.float64) + e.reshape(a.shape)).astype(np.float32)); ia.close()
out = {}
for src, dst in (('W_F2.image', 'image'), ('W_F2.image.pbcor', 'image.pbcor'), (E + '.residual', 'residual'), ('W_F2.model', 'model'), ('W_F2.mask', 'mask'), ('W_F.pb.tt0', 'pb')):
    f = os.path.join(O, P + dst + '.fits'); exportfits(imagename=T + src, fitsimage=f, overwrite=True, dropdeg=False)
    out[dst] = {'from': src, 'bytes': os.path.getsize(f)}; print(dst, src, os.path.getsize(f), flush=True)
ia.open(m); tot = float(ia.getchunk().sum()); ia.close()
out['model_total_Jy'] = tot
out['extended_set'] = E; json.dump(out, open(os.path.join(R, 'qa', 'F2full', 'F2full_export.json'), 'w'), indent=1); print('F2 export done, model total %.4f Jy' % tot)
