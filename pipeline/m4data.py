"""M4 D1/D2: data of all 67 pointings, end-to-end from the 25 pipeline-calibrated MSs (docs/specs/2026-11-15-m4-e2e-design.md).
Same code as M1 (split, concat, MMS, checks) and M1b (9 s averaging, checks), run with paths under <work>/M4/data and QA in
qa/M4/ (nothing of M1 is read or written). D2 applies the M3 flags from m4_config.json, each with a saved flag version.
Stages: meta | split <eb> | concat | mms (mpicasa) | check | avg (mpicasa) | avgcheck | flags | clean3s
Usage: $PY -I m4data.py <stage> [args]   or   mpicasa -n N casa -c m4data.py mms|avg"""
import os, sys, json, shutil, glob, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) if '__file__' in dir() else os.environ['REL_PIPE'])
import v3lib, m1, m1b, cfg

W4 = os.path.join(v3lib.SHM, 'build') if os.environ.get('REL_BUILD') else os.path.join(v3lib.SHM, 'M4', 'data');   # build_input.py works in <work>/build
QA4 = os.path.join(v3lib.ROOT, 'qa', 'M4'); META = os.path.join(v3lib.ROOT, 'meta')
m1.W = W4; m1.SPL = os.path.join(W4, 'split'); m1.CV = os.path.join(W4, 'all.ms'); m1.MMS = os.path.join(W4, 'm4_3s.mms'); m1.QA = QA4
m1b.MMS3 = m1.MMS; m1b.MMS9 = os.path.join(W4, 'm4_9s.mms'); m1b.W = os.path.join(W4, 'avg')
MMS = m1b.MMS9
m1.FLAG_OBS = list(cfg.C['input']['flag_obs']); m1.FLAG_ANT = [(int(o), str(n)) for o, n in cfg.C['input']['flag_ant']]   # from the config


def meta():
    """metadata derived from the pipeline MS metadata (in git) -> qa/M4"""
    cfg_ = cfg.m4_config(); os.makedirs(QA4, exist_ok=True)
    for n in cfg_['metadata_from_git']:
        shutil.copy(os.path.join(META, n), os.path.join(QA4, n))
    print('M4 meta done:', cfg_['metadata_from_git'], flush=True)


def flags():
    from casatasks import flagdata, flagmanager
    cfg_ = cfg.m4_config()['flags']; fm = {v: int(k) for k, v in m1.jload('M1_fields.json')['field_id_to_pointing'].items()}
    out = {'calls': []}
    for i, (kind, items) in enumerate((('stripe', cfg_['stripe']), ('scans', cfg_['scans']))):
        v = f'before_m4_{kind}'; m1.show('flagmanager', dict(vis=MMS, mode='save', versionname=v)); flagmanager(vis=MMS, mode='save', versionname=v, comment=f'before the M4 {kind} flags')
        for it in items:
            c = dict(vis=MMS, mode='manual', field=str(fm[it['pointing']]), observation=it['observation'], flagbackup=False)
            if 'antenna' in it:
                c.update(antenna=it['antenna'], spw=it['spw'])
            m1.show('flagdata', c); flagdata(**c); out['calls'].append(dict(c, why=it['why']))
        f = str(fm[items[0]['pointing']]); s = flagdata(vis=MMS, mode='summary', field=f)
        out[f'{kind}_pointing_{items[0]["pointing"]}_flagged_after'] = float(s['flagged']) / float(s['total'])
    m1.jsave('M4_flags.json', out); print('M4 flags done:', {k: v for k, v in out.items() if k != 'calls'}, flush=True)


def clean3s():
    """remove the EB splits, the concat MS and the 3 s MMS once the 9 s MMS has passed its check (same procedure as M1 / M1b, user OK 2026-11-12/13)"""
    assert m1.jload('M1_checks.json')['verdict'] == 'ok' and m1.jload('M1b_checks.json')['verdict'] == 'ok', 'checks not ok: nothing removed'
    for p in (m1.SPL, m1.CV, m1.MMS):
        shutil.rmtree(p, ignore_errors=True); print('removed', p, flush=True)
    print('M4 clean3s done', flush=True)


STAGES = {'meta': meta, 'split': m1.split, 'concat': m1.concat, 'mms': m1.mms, 'check': m1.check, 'avg': m1b.avg, 'avgcheck': m1b.check, 'flags': flags, 'clean3s': clean3s}

if __name__ == '__main__':
    a = sys.argv[sys.argv.index(next(x for x in sys.argv if x.endswith('m4data.py'))) + 1:]
    STAGES[a[0]](*a[1:])
