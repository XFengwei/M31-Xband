"""Image scores around one source, with the glossary definitions (imaging_v3/docs/terms.md, agreed 2026-11-12).
Pure numpy (no CASA), so it can be tested; the caller reads the images.

Inputs, all 2-D arrays on the same grid (tt0, not PB-corrected, so the noise is flat):
  I restored image, R residual, K clean mask (> 0.5 = masked), valid = pixels inside the imaged area (PB >= pblimit;
  CASA's pixel mask: CASA keeps values beyond it, which must not be counted), r = distance from the source in arcsec,
  src_px = (x, y) pixel of the source.
Definitions:
  local rms  = 1.4826 MAD of R at r = 120-270", outside the clean mask, inside the imaged area (sigma)
  ring rms   = 1.4826 MAD of R at r = 15-60" (mask pixels included), inside the imaged area; ring ratio = ring rms / local rms
  DR         = peak of I within 3" / local rms
  max |residual| within 4' = largest |R| at r < 240", outside the clean-mask island that contains the source, in sigma
Part 1 scores (e2e.score, 2026-11-10/12) did not apply `valid`; user decision 2026-11-12: kept as computed, this from M1 on."""
import numpy as np


def _mad(v):
    return 1.4826 * np.median(np.abs(v - np.median(v)))


def image_scores(I, R, K, valid, r, src_px):
    from scipy import ndimage as nd
    ok = np.isfinite(R) & (R != 0) & np.asarray(valid, bool)
    lab, _ = nd.label(np.asarray(K) > 0.5)
    lid = lab[int(round(src_px[1])), int(round(src_px[0]))]
    isl = (lab == lid) if lid > 0 else np.zeros(R.shape, bool)
    rms = _mad(R[ok & (r > 120) & (r < 270) & (np.asarray(K) < 0.5)])
    ring = _mad(R[ok & (r > 15) & (r < 60)])
    pk = float(np.nanmax(np.where(np.isfinite(I) & (r < 3), I, -np.inf)))
    w4 = ok & (r < 240) & ~isl
    j = np.unravel_index(np.argmax(np.where(w4, np.abs(R), 0)), R.shape)
    return {'peak_mJy': pk * 1e3, 'rms_uJy': float(rms * 1e6), 'ring_rms_uJy': float(ring * 1e6), 'dr': float(pk / rms),
            'ring_ratio': float(ring / rms), 'max_abs_res_sigma': float(abs(R[j]) / rms), 'max_res_at_arcsec': float(r[j]),
            'n_rms_px': int((ok & (r > 120) & (r < 270) & (np.asarray(K) < 0.5)).sum())}
