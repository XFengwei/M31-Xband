"""Release configuration: reads config/m31_xband.toml (science decisions) and sets the route modules' constants from it.
The route modules (m2, m3, m4, mpeel, m4sb, ...) are copies of the research code; this file is the only place where the config meets them.

Phase (environment variable REL_PHASE, set by run.py):
  early  stages I0 .. S2: the chain sources with from = "R0S" only (S20, S17), exactly the M4 run
  late   from S3 (R5) on: all chain sources (adds S5 in r6, S4 in r3). A region listed in m3.INSIDE has its source removed from the field
         model, so S5 / S4 may only enter once their fitted response is added to the model (R5), as in their tests."""
import os, json, hashlib, tomllib
import v3lib

PATH = os.environ.get('REL_CONFIG', os.path.join(v3lib.ROOT, 'config', 'm31_xband.toml'))
C = tomllib.load(open(PATH, 'rb'))
PHASE = os.environ.get('REL_PHASE', 'early'); assert PHASE in ('early', 'late'), PHASE


def chain(phase=None):
    """the chain sources active in this phase: {label: block}"""
    ph = phase or PHASE
    return {k: v for k, v in C['sources']['chain'].items() if ph == 'late' or v['from'] == 'R0S'}


def m4_config():
    """the dict m4.py / m4data.py used to read from pipeline/m4_config.json"""
    src = {v['key']: list(v['position']) for v in C['sources']['chain'].values() if v['from'] == 'R0S'}
    src.update({k: list(v) for k, v in C['sources']['outside'].items()})
    return {'metadata_from_git': ['eb_map.json', 'pointings.json', 'M1_size.json'],
            'flags': {'stripe': [dict(x) for x in C['flags']['stripe']], 'scans': [dict(x) for x in C['flags']['scans']]},
            'sources': src, 'time_average': C['input']['time_average'], 'regions_k': C['regions']['k'], 'ring_arcmin': C['regions']['ring_arcmin']}


def apply(m3, img_dir, srcmodel_tag):
    """set m3's self-cal and source constants (called by m4.py after it has pointed m3 at the run's folders)"""
    S = C['selfcal']; ch = chain()
    m3.REFANT = S['refant']
    m3.SC = {t: tuple(S[t]) for t in ('R1', 'R2', 'R5', 'R5e')}
    m3.POS = {v['key']: tuple(v['position']) for v in ch.values()}
    m3.POS.update({k: tuple(v) for k, v in C['sources']['outside'].items()})
    m3.SRC_R = {v['key']: float(v['model_radius_arcsec']) for v in ch.values() if float(v['model_radius_arcsec']) != 10.0}
    m3.INSIDE = {v['region']: [(p, v['key']) for p in v['pointings']] for v in ch.values()}
    m3.SRC_OF = {v['region']: v['key'] for v in ch.values()}
    r5 = {v['region']: list(v['r5_pointings']) for v in ch.values()}
    m3.TAG_POINTINGS = {'R5': r5, 'R5e': r5}
    m3.MODELS = {v['key']: os.path.join(img_dir, f"{v['region']}_{srcmodel_tag}_src.model.tt{{}}") for v in ch.values()}
    m3.MODELS.update({k: None for k in C['sources']['outside']})


def check_regions(regions):
    """the region names are computed (m4.regions); the config names a region per chain source: check that it holds the source's pointings"""
    assert sorted(regions) == sorted(C['regions']['expected']), f"regions {sorted(regions)} differ from the expected {C['regions']['expected']}"
    for k, v in C['sources']['chain'].items():
        core = regions[v['region']]['core']; miss = [p for p in v['r5_pointings'] if p not in core]
        assert not miss, f"{k}: pointings {miss} are not core pointings of region {v['region']}"


def block_hash(*names):
    """hash of the named top-level config blocks (stage resume: a changed block reruns the stage)"""
    return hashlib.sha256(json.dumps({n: C.get(n) for n in names}, sort_keys=True).encode()).hexdigest()[:16]
