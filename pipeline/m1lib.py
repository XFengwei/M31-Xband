"""M1 (data for all 67 pointings): pure helpers, no CASA (tested in tests/test_m1.py)."""


def target_fields(field_names, name2pointing):
    """(pipeline field name, pointing number) for the target fields of one MS, in the MS's field order; calibrators dropped."""
    return [(n, name2pointing[n]) for n in field_names if n in name2pointing]


def row_mismatches(got, expected):
    """got {(eb, pointing): rows} from the split; expected = qa/M1_size.json 'rows' per pointing per EB (pipeline MS).
    Returns sorted (eb, pointing, got, expected) where they differ or the split lacks the pair."""
    out = []
    for p, ebs in expected.items():
        for eb, v in ebs.items():
            g = got.get((eb, int(p)))
            if g != v['rows']:
                out.append((eb, int(p), g, v['rows']))
    return sorted(out, key=lambda x: (x[1], x[0]))


def flag_problems(per_obs, full_obs=(13,), ant_full=None):
    """per_obs {obs: flagged fraction}; ant_full {(obs, antenna): flagged fraction}. Both must be 100 % flagged."""
    out = [f'obs {o} flagged {100 * per_obs[o]:.1f} % (expected 100 %)' for o in full_obs if per_obs.get(o, 0) < 0.9999]
    out += [f'obs {o} {a} flagged {100 * f:.1f} % (expected 100 %)' for (o, a), f in (ant_full or {}).items() if f < 0.9999]
    return out


def avg_problems(before, after, ratio=(0.30, 0.45), wtol=1e-3):
    """M1b time averaging: before/after = [{'obs', 'pointing', 'rows', 'flagged', 'wsum'}] (wsum = sum of WEIGHT over unflagged samples).
    Each (obs, pointing) must survive, keep a row ratio inside `ratio` and conserve its unflagged weight within wtol (relative).
    The row-based flagged fraction is not conserved by averaging and is not tested (a 9 s bin with 1 of 3 good integrations is unflagged)."""
    a = {(r['obs'], r['pointing']): r for r in after}; out = []
    for b in sorted(before, key=lambda r: (r['obs'], r['pointing'])):
        k = (b['obs'], b['pointing']); r = a.get(k)
        if r is None:
            out.append(f'obs {k[0]} pointing {k[1]}: missing after averaging'); continue
        q = r['rows'] / b['rows']
        if not ratio[0] <= q <= ratio[1]:
            out.append(f'obs {k[0]} pointing {k[1]}: row ratio {q:.3f} outside {ratio[0]:.2f}-{ratio[1]:.2f}')
        w = r['wsum'] / b['wsum'] if b['wsum'] else (1.0 if not r['wsum'] else float('inf'))
        if abs(w - 1) > wtol:
            out.append(f"obs {k[0]} pointing {k[1]}: unflagged weight {b['wsum']:.4g} -> {r['wsum']:.4g} (ratio {w:.5f})")
    return out


SCORE_TOL = {'peak_mJy': ('rel', 0.005), 'rms_uJy': ('rel', 0.03), 'ring_ratio': ('abs', 0.05), 'max_abs_res_sigma': ('abs', 1.0)}


def score_problems(s3, s9, tol=None):
    """Image scores from the 3 s and the 9 s data with the same settings; agreement within tol (relative or absolute)."""
    out = []
    for k, (kind, t) in (tol or SCORE_TOL).items():
        if s3.get(k) is None or s9.get(k) is None:
            continue
        d = abs(s9[k] - s3[k]) / abs(s3[k]) if kind == 'rel' else abs(s9[k] - s3[k])
        if d > t:
            out.append(f'{k}: 3 s {s3[k]:.4g}, 9 s {s9[k]:.4g} (diff {d:.3g} > {t})')
    return out
