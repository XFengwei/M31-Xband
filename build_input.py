#!/usr/bin/env python3
"""Builds the shared input once: input/m31_9s_data.mms (DATA only, 9 s, all 67 pointings) from the 25 pipeline-calibrated MSs.
Steps (the D1 stage of the M4 run, same code): metadata; per EB a split of the target pointings (CORRECTED, 4-channel average, RR+LL) with
the v3 extra flags; concat; multi-MS; checks; 9 s time average; checks; removal of the intermediate files; copy to input/ with a manifest.
The D2 flags (config [flags]) are NOT in the input: run.py applies them.
Usage: <casa>/bin/python3 build_input.py [--site config/site.toml]        (resumes after a stop; prints "build_input finished" or "STOP")"""
import os, sys, json, glob, time, shutil, hashlib, argparse, tomllib
ROOT = os.path.dirname(os.path.abspath(__file__)); PIPE = os.path.join(ROOT, 'pipeline'); sys.path.insert(0, PIPE)
import runner

EBS = [1, 2, 3, 9, 10, 11, 13, 14, 17, 18, 19, 21, 22, 23, 24, 0, 4, 5, 6, 7, 8, 12, 15, 16, 20]
DONE = r'^M1b? .* done'


def sha_dir(d):
    """sha256 over the files of a sub-MS (sorted names; table.lock left out: CASA rewrites it on every open)"""
    h = hashlib.sha256()
    for r, _, fs in sorted(os.walk(d)):
        for f in sorted(fs):
            if f == 'table.lock':
                continue
            p = os.path.join(r, f); h.update(os.path.relpath(p, d).encode())
            with open(p, 'rb') as fh:
                for blk in iter(lambda: fh.read(1 << 24), b''):
                    h.update(blk)
    return h.hexdigest()


def manifest(mms):
    subs = sorted(glob.glob(os.path.join(mms, 'SUBMSS', '*.ms')))
    return {'subms': {os.path.basename(s): sha_dir(s) for s in subs}, 'n_subms': len(subs)}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--site', default=os.path.join(ROOT, 'config', 'site.toml')); a = ap.parse_args()
    site = tomllib.load(open(a.site, 'rb')); work = site['work']; os.makedirs(work, exist_ok=True)
    R = runner.Runner(ROOT, site['casa'], PIPE, 'input', env={'REL_SITE': os.path.abspath(a.site), 'REL_BUILD': '1', 'REL_WORK': work}, logs=runner.logs_dir(site, ROOT))
    qa = os.path.join(ROOT, 'qa', 'M4'); inp = os.path.join(ROOT, 'input'); out = os.path.join(inp, 'm31_9s_data.mms'); built = os.path.join(work, 'build', 'm4_9s.mms')
    try:
        R.step('meta', 'm4data.py', 'meta')

        def split(eb):
            while runner.free_gb(work) < site.get('min_free_gb', 150):
                time.sleep(60)
            R.step(f'split_eb{eb:02d}', 'm4data.py', 'split', f'eb{eb:02d}')
        R.parallel([lambda e=e: split(e) for e in EBS], workers=5)
        bad = [f for f in glob.glob(os.path.join(qa, 'M1_split', 'eb*.json')) if json.load(open(f))['rows_vs_pipeline'] != 'equal']
        if len(glob.glob(os.path.join(qa, 'M1_split', 'eb*.json'))) != 25 or bad:
            raise runner.Stop(f'splits: rows differ from the pipeline MSs or missing: {bad}')
        R.step('concat', 'm4data.py', 'concat'); R.mpi('mms', 17, DONE, 'm4data.py', 'mms'); R.step('check', 'm4data.py', 'check')
        R.mpi('avg', 17, DONE, 'm4data.py', 'avg'); R.step('avgcheck', 'm4data.py', 'avgcheck'); R.step('clean3s', 'm4data.py', 'clean3s')
        if not R.done('export'):
            R.head('export'); t0 = time.time(); os.makedirs(inp, exist_ok=True)
            assert not os.path.exists(out), f'{out} exists: remove it by hand if a new input is wanted'
            shutil.copytree(built, out + '.part', symlinks=True); os.rename(out + '.part', out)
            meta = os.path.join(inp, 'meta'); os.makedirs(os.path.join(meta, 'M1_split'), exist_ok=True)
            for n in ('eb_map.json', 'pointings.json', 'M1_size.json', 'M1_fields.json', 'M1_checks.json', 'M1b_avg.json', 'M1b_checks.json'):
                shutil.copy(os.path.join(qa, n), os.path.join(meta, n))
            for f in glob.glob(os.path.join(qa, 'M1_split', 'eb*.json')):
                shutil.copy(f, os.path.join(meta, 'M1_split'))
            m = manifest(out); m0 = manifest(built); assert m['subms'] == m0['subms'], 'copy differs from the built MMS'
            m.update(rows=json.load(open(os.path.join(qa, 'M1b_avg.json')))['rows_9s'], fields=67, spws=32, built=time.strftime('%Y-%m-%d %H:%M UTC', time.gmtime()),
                     note='sha256 per sub-MS over its files (sorted, table.lock left out)')
            json.dump(m, open(os.path.join(inp, 'MANIFEST.json'), 'w'), indent=1); R.finish('export', t0, subms=m['n_subms'], rows=m['rows'])
            R.say(f"   export: {m['n_subms']} sub-MSs, {m['rows']} rows -> input/m31_9s_data.mms")
        if site.get('reference_9s'):
            R.step('refcheck', 'refcheck.py', out, site['reference_9s'], show=r'^REL ')
        if os.path.isdir(os.path.join(work, 'build')) and R.done('export'):
            shutil.rmtree(os.path.join(work, 'build')); R.say('   removed the build folder in the work area')
        R.say(f"build_input finished {time.strftime('%Y-%m-%d %H:%M', time.gmtime())}")
    except runner.Stop as e:
        R.say(f'STOP: {e}'); sys.exit(1)


if __name__ == '__main__':
    main()
