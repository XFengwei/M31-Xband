#!/usr/bin/env python3
"""M31 X-band release pipeline: the single driver. From the shared input (input/m31_9s_data.mms) to the delivery folder.

Usage: <casa>/bin/python3 run.py [--config config/m31_xband.toml] [--site config/site.toml] [--from STAGE] [--to STAGE] [--redo STAGE]
Stages, in order:
  input     check the input against its manifest; copy it into the work folder
  flags     the D2 flags of the config
  I0        regions; first image of each region (auto-mask); source list; wide-field responses; first mask
  S0        subtraction of the bright sources outside each pointing's imaged area; peel of S50 (outside the mosaic)
  S1, S2    phase self-cal R1 (per scan) and R2 (30 s), per region, with the fitted response of S20 / S17 in the model
  S3        amplitude + phase self-cal R5 on the pointings of the chain sources (S20, S17, S5, S4), with its gate
  S4        M3.4: full-gain replacement of the chain sources
  S5        mask additions, then the peels of the config, each kept only if accepted
  F1        the joint image of all 67 pointings (2 passes), its QA and the stripe check at the chain sources
  F2        extended clean on F1's residual visibilities
  SB        the four sub-band images (compact clean, then extended clean; common beam), in-band spectral index
  delivery  the delivery folder
Memory: the work folder is normally a RAM disk. Before every stage and large copy the run checks its free space and the machine's available RAM
(site.toml: min_free_gb, min_free_ram_gb) and stops with a message if either is too low. Scratch data are removed as soon as their result is checked
(prediction images after each model check; the peels' work data at the end of S5); each removal is logged as "freed ... GB".
A finished step is never repeated (qa/run/<stage>/<step>.json); a restart resumes at the first unfinished step.
Prints "release run finished" or "STOP ...". Each step's log is in <logs>/<stage>/ (site.toml `logs`, default logs/)."""
import os, sys, re, json, glob, time, shutil, hashlib, argparse, subprocess, tomllib
from concurrent.futures import ThreadPoolExecutor
ROOT = os.path.dirname(os.path.abspath(__file__)); PIPE = os.path.join(ROOT, 'pipeline'); sys.path.insert(0, PIPE)
import runner
from runner import Stop

STAGES = ['input', 'flags', 'I0', 'S0', 'S1', 'S2', 'S3', 'S4', 'S5', 'F1', 'F2', 'SB', 'delivery']
BLOCKS = {'input': ['input'], 'flags': ['flags'], 'I0': ['regions', 'sources'], 'S0': ['sources', 'peels_outside'], 'S1': ['selfcal', 'sources'], 'S2': ['selfcal', 'sources'],
          'S3': ['selfcal', 'sources'], 'S4': ['sources'], 'S5': ['mask', 'peels', 'peels_outside'], 'F1': ['f1'], 'F2': ['f2'], 'SB': ['subbands'], 'delivery': ['delivery']}
LATE = ('S3', 'S4', 'S5', 'F1', 'F2', 'SB', 'delivery')        # stages in which all chain sources are active (cfg.py: phase)
IMAGING = ('F1', 'F2', 'SB', 'delivery')                       # stages that write no visibilities: they can be made again (--redo)
M34 = r'^M[34] .* done'


class Run:
    def __init__(self, cfgfile, sitefile):
        self.cfgfile, self.sitefile = os.path.abspath(cfgfile), os.path.abspath(sitefile)
        self.C = tomllib.load(open(self.cfgfile, 'rb')); self.site = tomllib.load(open(self.sitefile, 'rb'))
        self.work = self.site['work']; self.qa = os.path.join(ROOT, 'qa', 'M4'); self.mms = os.path.join(self.work, 'M4', 'data', 'm4_9s.mms')
        self.logs = runner.logs_dir(self.site, ROOT)
        self.R = None

    # ---------------- helpers ----------------
    def runner(self, stage):
        env = {'REL_SITE': self.sitefile, 'REL_CONFIG': self.cfgfile, 'REL_WORK': self.work, 'REL_PHASE': 'late' if stage in LATE else 'early'}
        self.R = runner.Runner(ROOT, self.site['casa'], PIPE, stage, env=env, logs=self.logs); return self.R

    def m4(self, tag, *args, **kw):
        return self.R.step(tag, 'm4.py', *args, **kw)

    def jq(self, name):
        return json.load(open(os.path.join(self.qa, name)))

    def regions(self):
        return sorted(self.jq('M4_regions.json')['regions'])

    def chain(self, late=True):
        return {k: v for k, v in self.C['sources']['chain'].items() if late or v['from'] == 'R0S'}

    def srcreg(self, late):
        return [v['region'] for v in self.chain(late).values()]

    def block_hash(self, stage):
        return hashlib.sha256(json.dumps({n: self.C.get(n) for n in BLOCKS[stage]}, sort_keys=True).encode()).hexdigest()[:16]

    def space(self, need=None):
        """guard before every stage and every large copy: free space in the work folder, and (the work folder is normally a RAM disk, which shares the
        machine's memory with the running jobs) the memory the machine still has available"""
        need = self.site.get('min_free_gb', 150) if need is None else need; ram = self.site.get('min_free_ram_gb', 64)
        p = self.work
        while not os.path.isdir(p):
            p = os.path.dirname(p)
        f, m = runner.free_gb(p), runner.free_ram_gb()
        if f < need:
            raise Stop(f'work folder has {f:.0f} GB free, {need} GB needed (site.toml: min_free_gb). Free space in {self.work} or on its device, then restart: the run resumes.')
        if m < ram:
            raise Stop(f'the machine has {m:.0f} GB of RAM available, {ram} GB needed (site.toml: min_free_ram_gb). Wait for other jobs or free the RAM disk, then restart: the run resumes.')
        return f, m

    def free(self, path, why):
        """remove a scratch folder of this run (only inside the work folder) and log the space gained"""
        path = os.path.realpath(path); work = os.path.realpath(self.work)
        if not path.startswith(work + os.sep):
            raise Stop(f'free: {path} is not inside the work folder {work}')
        if os.path.isdir(path):
            n = sum(os.path.getsize(os.path.join(d, f)) for d, _, fs in os.walk(path) for f in fs if not os.path.islink(os.path.join(d, f))) / 2**30
            shutil.rmtree(path); self.R.say(f'   freed {n:.1f} GB: {os.path.relpath(path, work)} ({why})')

    def nreg(self, r, tot):
        w = {k: len(v['image']) for k, v in self.jq('M4_regions.json')['regions'].items()}
        return max(6, min(24, round(tot * w[r] / sum(w.values()))))

    def mpi_regions(self, tag, *args):
        """one mpicasa job per region, all in parallel (read-only on the MMS); processes shared in proportion to the imaged pointings"""
        regs = self.regions(); tot = self.site.get('np_region', 12) * len(regs); omp = 3 if runner.free_cores() >= 64 else 2
        self.R.say(f'   {tag}: {len(regs)} regions in parallel, {tot} MPI processes shared by imaged pointings, OMP {omp}')
        self.R.parallel([lambda r=r: self.R.mpi(f'{tag}_{r}', self.nreg(r, tot), M34, 'm4.py', args[0], r, *args[1:], omp=omp) for r in regs])

    def images(self, tag, ref, col='corrected'):
        self.mpi_regions(tag.lower(), 'image', tag, col)
        for r in self.regions():
            self.m4(f'score_{r}_{tag}', 'score', r, tag, ref)

    def imgsrc(self, tag, ref, regs, strips=True):
        """joint images of single regions (after peels)"""
        omp = 3 if runner.free_cores() >= 48 else 2
        self.R.parallel([lambda r=r: self.R.mpi(f'{tag.lower()}_{r}', self.site.get('np_source', 24), r'^M3 r0 .* done', 'm4.py', 'image', r, tag, 'corrected', omp=omp) for r in regs])
        for r in regs:
            self.m4(f'score_{r}_{tag}', 'score', r, tag, ref)
            if strips:
                self.m4(f'stripsin_{r}_{tag}', 'm3', 'strips_in', r, ref, tag)

    def predr(self, r, tag, kind, env=None):
        """model prediction into MODEL_DATA for the region's core fields, one job per sub-MS, 16 in parallel; then the check"""
        t = f'pred_{r}_{tag}_{kind}'
        if not self.R.done(t):
            self.R.head(t, '(per sub-MS, 16 parallel) '); t0 = time.time(); subs = sorted(glob.glob(os.path.join(self.mms, 'SUBMSS', '*.ms')))
            for f in glob.glob(os.path.join(self.R.logs, f'{t}_*.out')):
                os.remove(f)

            def one(s):
                log = os.path.join(self.R.logs, f"{t}_{os.path.basename(s)[:-3]}.out")
                with open(log, 'w') as fh:
                    subprocess.call([self.R.py, '-I', os.path.join(PIPE, 'm4.py'), 'predcore', r, tag, s, kind], stdout=fh, stderr=subprocess.STDOUT, cwd=self.R.logs, env=self.R._env(2, env))
                return any(x.startswith('M3 predictone') for x in open(log, errors='replace'))
            with ThreadPoolExecutor(16) as ex:
                ok = list(ex.map(one, subs))
            if not all(ok) or not subs:
                raise Stop(f'predict {r} {tag} {kind}: {sum(ok)} of {len(subs)} sub-MSs done')
            self.R.finish(t, t0, subms=len(subs))
        self.m4(f'predcheck_{r}_{tag}_{kind}', 'predcheck', r, tag, env=env)
        self.free(os.path.join(self.work, 'M4', 'img', t), 'prediction scratch images; the model is in MODEL_DATA and checked')

    def selfmodel(self, r, tag, lab, col, with_source):
        self.m4(f'fieldmodel_{r}_{tag}', 'm3', 'fieldmodel', r, tag); self.m4(f'fsfield_{r}_{tag}', 'm3', 'fsmodel', r, tag, 'field'); self.predr(r, tag, 'fieldfs')
        if with_source:
            self.m4(f'fitin_{r}_{lab}', 'm3', 'fitin', r, lab, '', col); self.m4(f'modeladd_{r}_{lab}', 'm3', 'modeladd', r, lab)

    def solve(self, tag, regs, *pre):
        """gaincal per region (in parallel), M4's flagged-fraction check, then fixtab"""
        self.R.parallel([lambda r=r: self.m4(f'solve_{r}_{tag}', 'm3', 'solve', r, tag, *pre, show=r'^M3 solve') for r in regs])
        for r in regs:
            d = self.jq(f'M3_solve_{r}_{tag}.json'); pp = d['per_pointing']; fl = min(v['flagged_frac'] for v in pp.values())
            xp = {p: (v['flagged_frac'] - fl) / max(1 - fl, 1e-9) for p, v in pp.items()}; sig = {p: round(x, 2) for p, x in xp.items() if pp[p]['snr_median'] >= 6}
            self.R.say(f"   {r} {tag}: flagged {d['flagged_frac']:.3f}, floor {fl:.3f}; flagged among solutions with data, pointings with signal: {sig}")
            if not all(x < 0.5 for x in sig.values()):
                raise Stop(f'too many {tag} solutions flagged in {r}')

    def fixtab(self, tag, regs):
        for r in regs:
            self.m4(f'fixtab_{r}_{tag}', 'm3', 'fixtab', r, tag)

    def check(self, tag, ref):
        """a round must not raise a core pointing's rms by more than 5 % nor the ring ratio of S20 / S17 by more than 0.1"""
        bad = []
        for r, v in self.jq('M4_regions.json')['regions'].items():
            d = self.jq(f'M3_score_{r}_{tag}.json'); t, f = d[tag], d[ref]
            for p in v['core']:
                a, b = f['rms_core_pointings_uJy'].get(str(p)), t['rms_core_pointings_uJy'].get(str(p))
                if a and b and b > 1.05 * a:
                    bad.append(f'{r} p{p} rms {a:.2f} -> {b:.2f}')
            if t.get('source_scores') and f.get('source_scores') and t['source_scores']['ring_ratio'] > f['source_scores']['ring_ratio'] + 0.1:
                bad.append(f"{r} ring ratio {f['source_scores']['ring_ratio']:.2f} -> {t['source_scores']['ring_ratio']:.2f}")
        self.R.say(f'   check {tag} vs {ref}: {bad or "ok"}')
        if bad:
            raise Stop(f'{tag} worse than {ref}: {bad}')

    def accepted(self, log):
        return any('accepted True' in x for x in open(log, errors='replace'))

    def mpeel(self, kind, mtag, targets):
        """peel solves in parallel (own work folders), then the write-back of each accepted one; a rejected peel stops the run"""
        logs = self.R.parallel([lambda x=x: self.m4(f"mpeel_{x.replace(':', '_')}_{kind}", 'mpeel', 'prep', x.split(':')[0], kind, mtag, x.split(':')[1],
                                                    show=r'(before|after):|^M3 mpeel') for x in targets])
        for x, log in zip(targets, logs):
            if not self.accepted(log):
                raise Stop(f'peel {kind} {x} not accepted (config [peels] expects it)')
            a, p = x.split(':'); self.m4(f'mpeel_wb_{a}_{kind}_p{p}', 'mpeel', 'writeback', a, kind, p)

    def modelsrc(self, tag, regs):
        for r in regs:
            self.m4(f'fieldmodel_{r}_{tag}', 'm3', 'fieldmodel', r, tag); self.m4(f'srcmodel_{r}_{tag}', 'm3', 'srcmodel', r, tag)
            self.m4(f'fsf_{r}_{tag}', 'm3', 'fsmodel', r, tag, 'field'); self.m4(f'fss_{r}_{tag}', 'm3', 'fsmodel', r, tag, 'src')

    # ---------------- stages ----------------
    def st_input(self):
        R = self.R; inp = os.path.join(ROOT, self.C['input']['mms']); man = json.load(open(os.path.join(ROOT, self.C['input']['manifest'])))
        if not R.done('manifest'):
            R.head('manifest'); t0 = time.time(); import build_input
            got = build_input.manifest(inp); bad = [k for k, v in man['subms'].items() if got['subms'].get(k) != v]
            if bad or got['n_subms'] != man['n_subms']:
                raise Stop(f'input differs from its manifest: {bad[:5]}')
            R.finish('manifest', t0, subms=got['n_subms']); R.say(f"   input matches its manifest ({got['n_subms']} sub-MSs, {man['rows']} rows)")
        if not R.done('copy'):
            R.head('copy'); t0 = time.time(); self.space()
            if os.path.exists(self.mms):
                raise Stop(f'{self.mms} exists but the copy step is not marked done: remove the work folder by hand for a fresh run')
            os.makedirs(os.path.dirname(self.mms), exist_ok=True); shutil.rmtree(self.mms + '.part', ignore_errors=True)
            shutil.copytree(inp, self.mms + '.part', symlinks=True); os.rename(self.mms + '.part', self.mms)
            os.makedirs(os.path.join(self.qa, 'M1_split'), exist_ok=True); meta = os.path.join(os.path.dirname(inp), 'meta')
            for f in glob.glob(os.path.join(meta, '*.json')):
                shutil.copy(f, self.qa)
            for f in glob.glob(os.path.join(meta, 'M1_split', '*.json')):
                shutil.copy(f, os.path.join(self.qa, 'M1_split'))
            R.finish('copy', t0)

    def st_flags(self):
        self.R.step('flags', 'm4data.py', 'flags')

    def st_I0(self):
        R = self.R; self.m4('regions', 'regions')
        jobs = [(p, b) for p in range(2, 69) for b in ('b95', 'b115')]

        def wide(pb):
            p, b = pb; log = os.path.join(R.logs, f'wide_p{p}_{b}.out')
            if os.path.exists(log) and any(re.match(r'M2 wide .* done', x) for x in open(log, errors='replace')):
                return True
            with open(log, 'w') as fh:
                subprocess.call([R.py, '-I', os.path.join(PIPE, 'm4.py'), 'wide', str(p), b], stdout=fh, stderr=subprocess.STDOUT, cwd=R.logs, env=R._env(2, None))
            return any(re.match(r'M2 wide .* done', x) for x in open(log, errors='replace'))
        R.head('i0 + wide', '(region images with auto-mask; 134 wide dirty images, 4 in parallel) ')
        with ThreadPoolExecutor(4) as ex:
            fut = ex.map(wide, jobs); self.mpi_regions('i0', 'i0'); nw = sum(fut)
        if nw != len(jobs):
            raise Stop(f'wide images: {nw} of {len(jobs)}')
        self.m4('pbprof', 'pbprof'); self.m4('sources', 'sources', 'I0'); self.m4('widesum', 'widesum'); self.m4('census', 'census'); self.m4('mask_I0', 'mask', 'I0')

    def st_S0(self):
        R = self.R; regs = self.regions(); self.m4('srcmodels', 'srcmodels', 'I0')
        for r in regs:
            self.m4(f'fieldmodel_{r}_I0', 'm3', 'fieldmodel', r, 'I0'); self.m4(f'fsfield_{r}_I0', 'm3', 'fsmodel', r, 'I0', 'field'); self.predr(r, 'I0', 'fieldfs')
        for r in regs:
            log = self.m4(f'npairs_{r}', 'npairs', r, redo=True); n = int(next(x for x in open(log) if x.startswith('REL npairs')).split()[3])
            if n > 0:
                self.m4(f'fit_{r}_before', 'm3', 'fit', r, 'before'); self.m4(f'sub_{r}', 'm3', 'sub', r, '1'); self.m4(f'fit_{r}_after', 'm3', 'fit', r, 'after')
        self.m4('bpeel_allow', 'bpeel_allow'); first = self.C['peels_outside']['B_first']
        logs = R.parallel([lambda x=x: self.m4(f"peelB_prep_p{x.split(':')[0]}", 'peel_b', 'prep', *x.split(':'), omp=2, show=r'^M3 peelB') for x in first])
        for x, log in zip(first, logs):
            p, m = x.split(':')
            if self.accepted(log):
                self.m4(f'peelB_wb_p{p}', 'peel_b', 'writeback', p, m)
            else:
                R.say(f'   p{p} {m} not accepted: S50 stays rank-1 subtracted there')
        self.images('R0S', 'I0', 'data')

    def st_S1(self):
        regs = self.regions(); src = self.srcreg(False)
        for r in regs:
            self.selfmodel(r, 'R0S', 'R0S', 'DATA', r in src)
        self.solve('R1', regs); self.fixtab('R1', regs)
        for r in regs:
            self.m4(f'apply_{r}_R1', 'm3', 'apply', r, 'R1')
        for r in src:
            self.m4(f'respin_{r}_R1', 'm3', 'respin', r, 'R1', 'R0S')
        self.images('R1', 'R0S'); self.check('R1', 'R0S')

    def st_S2(self):
        regs = self.regions(); src = self.srcreg(False)
        for r in regs:
            self.selfmodel(r, 'R1', 'R1', 'CORRECTED_DATA', r in src)
        self.solve('R2', regs, 'R1'); self.fixtab('R2', regs)
        for r in regs:
            self.m4(f'apply_{r}_R2', 'm3', 'apply', r, 'R1', 'R2')
        for r in src:
            self.m4(f'respin_{r}_R2', 'm3', 'respin', r, 'R2', 'R1')
        self.images('R2', 'R1'); self.check('R2', 'R1')

    def r5gate(self, r, tag):
        g = self.C['selfcal']['R5_gate']; d = self.jq(f'M3_solve_{r}_{tag}.json')['per_pointing']; r1 = self.jq(f'M3_solve_{r}_R1.json')['per_pointing']; rec = {}
        for p, v in d.items():
            rec[p] = {'snr_median': v['snr_median'], 'flagged_frac': v['flagged_frac'], 'R1_flagged_frac': r1[p]['flagged_frac'],
                      'ok': bool(v['snr_median'] >= g['min_snr_median'] and v['flagged_frac'] <= r1[p]['flagged_frac'] + g['max_flagged_above_R1'])}
        ok = all(v['ok'] for v in rec.values()); json.dump({'region': r, 'tag': tag, 'gate': g, 'pointings': rec, 'ok': ok}, open(os.path.join(self.qa, f'REL_r5gate_{r}_{tag}.json'), 'w'), indent=1)
        self.R.say(f"   R5 gate {r} {tag}: {'PASS' if ok else 'FAIL'} " + ', '.join(f"p{p} S/N {v['snr_median']:.1f} flagged {v['flagged_frac']:.2f} (R1 {v['R1_flagged_frac']:.2f})" for p, v in rec.items()))
        return ok

    def st_S3(self):
        src = self.srcreg(True); new = [v['region'] for v in self.chain().values() if v['from'] != 'R0S']
        for r in new:                                                      # S5, S4: their source model from the first image (as in their tests)
            self.m4(f'srcmodel_{r}_I0', 'm3', 'srcmodel', r, 'I0')
        for r in src:
            self.selfmodel(r, 'R2', 'R2', 'CORRECTED_DATA', True)
        self.solve('R5', src, 'R1', 'R2'); used = {}
        for r in src:
            used[r] = 'R5'
            if not self.r5gate(r, 'R5'):
                self.solve('R5e', [r], 'R1', 'R2'); used[r] = 'R5e'
                if not self.r5gate(r, 'R5e'):
                    raise Stop(f'R5 and R5e fail the gate in {r}')
        json.dump(used, open(os.path.join(self.qa, 'REL_r5_tags.json'), 'w'), indent=1)
        for r in src:
            t = used[r]; self.fixtab(t, [r]); self.m4(f'apply_{r}_{t}', 'm3', 'apply', r, 'R1', 'R2', t); self.m4(f'respin_{r}_{t}', 'm3', 'respin', r, t, 'R2')
        self.images('R5', 'R2'); self.check('R5', 'R2')

    def st_S4(self):
        e = {'M3_SRCMODEL': 'R5'}
        for r in self.srcreg(True):
            self.m4(f'fieldmodel_{r}_R5', 'm3', 'fieldmodel', r, 'R5', env=e); self.m4(f'srcmodel_{r}_R5', 'm3', 'srcmodel', r, 'R5', env=e)
            self.m4(f'fsfield_{r}_R5', 'm3', 'fsmodel', r, 'R5', 'field', env=e); self.m4(f'fssrc_{r}_R5', 'm3', 'fsmodel', r, 'R5', 'src', env=e)
            self.predr(r, 'R5', 'fieldfs', env=e); self.m4(f'fitin_{r}_M34', 'm3', 'fitin', r, 'M34', '', 'CORRECTED_DATA', env=e)
            self.predr(r, 'R5', 'srcfs', env=e); self.m4(f'pfit_{r}_M34', 'm3', 'pfit', r, 'M34', 'R5', env=e); self.m4(f'replace_{r}_M34', 'm3', 'replace', r, 'M34', 'fullg', env=e)
        self.images('M34', 'R5')

    def st_S5(self):
        R = self.R; P = self.C['peels']; self.m4('maskadd', 'maskadd', 'R5', 'M34'); self.images('M34m', 'M34')
        s1 = [x for x in P if x['step'] == 1]; s2 = [x for x in P if x['step'] == 2]
        self.modelsrc('M34m', sorted({t.split(':')[0] for x in P if x['model'] == 'M34m' for t in x['targets']}))
        for x in s1:
            self.mpeel(x['kind'], x['model'], x['targets'])
        self.imgsrc('MP2', 'M34m', ['s20', 'a'])
        for r in sorted({t.split(':')[0] for x in s1 if x['kind'] == 'P2e' for t in x['targets']}):   # S4's region: its own image and stripe check
            self.imgsrc('MP2e', 'M34m', [r], strips=False); self.m4(f'linecheck_{r}_MP2e', 'linecheck', r, 'MP2e', show=r'^REL|^  ')
        self.modelsrc('MP2', sorted({t.split(':')[0] for x in s2 if x['model'] == 'MP2' for t in x['targets']}))
        for x in s2:
            self.mpeel(x['kind'], x['model'], x['targets'])
        self.imgsrc('MP3', 'MP2', ['s20', 'a'])
        mode = self.C['peels_outside']['B_repeel']; log = self.m4('peelB2_prep', 'peel_b2', 'prep', mode, omp=2, show=r'^p30|^M3')
        if not self.accepted(log):
            raise Stop('S50 re-peel in pointing 30 not accepted (config [peels_outside] expects it)')
        self.m4('peelB2_wb', 'peel_b2', 'writeback', mode); self.imgsrc('MP3q', 'MP3', ['a'])
        for d in ('peelB', 'peelB2', 'mpeel'):                      # the peels' work MSs: every accepted peel is written back into the MMS, its record is in qa/M4
            self.free(os.path.join(self.work, 'M4', d), 'peel work data; the peels are written back')

    def st_F1(self):
        R = self.R; n = self.site.get('np_final', 32)
        for ps in ('1', '2'):
            R.mpi(f'final_{ps}', n, r'^M4 final .* done', 'm4.py', 'final', ps, poll=60)
        self.m4('finalqa', 'finalqa', omp=8); self.m4('linecheck_all_F', 'linecheck', 'all', 'F', omp=8, show=r'^REL|^  ')

    def f2(self, tag, *args, **kw):
        return self.R.step(tag, 'f2full.py', *args, omp=8, show=r'^F2 ', **kw)

    def niter(self, mask):
        o = subprocess.run([self.R.py, '-I', os.path.join(PIPE, 'f2full.py'), 'niter', mask], capture_output=True, text=True, cwd=self.R.logs, env=self.R._env(2, None)).stdout
        return int(next(x for x in o.splitlines() if x.startswith('F2 niter')).split()[3])

    def st_F2(self):
        R = self.R; n = self.site.get('np_final', 32); F = self.C['f2']; sc = F['scales']; g = str(F['gain'])
        self.space(); self.f2('split', 'split'); self.f2('fstate', 'fstate'); self.f2('subtract', 'subtract', 'W', 'W_F', '16')
        R.mpi('resid', n, r'^F2 resid W done', 'f2full.py', 'resid', 'W', 'W_F', poll=20); self.f2('residcheck', 'residcheck', 'W', 'W_F'); self.f2('detect2', 'detect', 'W_R', 'W_R', '2')
        k = self.niter('W_R_ext2'); R.mpi('e1', n, r'^F2 ext1 W W_E1 done', 'f2full.py', 'ext1', 'W', 'W_E1', 'W_F', 'W_R_ext2', sc, '0', k, g, '1.0', '0.0', k // 2, poll=20)
        self.f2('detect3', 'detect', 'W_E1', 'W_E1', '3r'); self.f2('union', 'maskunion', 'W_U', 'W_R_ext2', 'W_E1_ext3r')
        self.f2('dropisland', 'dropisland_radec', 'W_U2', 'W_U', *F['drop_island_at'])
        k = self.niter('W_U2'); R.mpi('e2', n, r'^F2 ext1 W W_E2b done', 'f2full.py', 'ext1', 'W', 'W_E2b', 'W_F', 'W_U2', sc, '0', k, g, '1.0', '0.0', k // 2, poll=20)
        self.f2('detect4', 'detect', 'W_E2b', 'W_E2b', '4br'); self.f2('final', 'final', 'W_E2b', 'W_U2')
        R.step('export', 'f2export.py', 'W_E2b', show=r'F2 export done')

    def st_SB(self):
        R = self.R; n = self.site.get('np_subband', 16); R.step('sb_mkmask', 'm4sb.py', 'mkmask')

        def one(k):
            time.sleep(20 * (k - 1)); R.mpi(f'sb{k}', n, rf'^M4 subband SB{k} .*done', 'm4sb.py', 'clean', k, poll=60)
            R.mpi(f'sbext{k}', n, rf'^M4 subband ext SB{k} done', 'm4sb.py', 'ext', k, poll=60)
        R.parallel([lambda k=k: one(k) for k in (1, 2, 3, 4)])
        R.step('sb_restore', 'm4sb.py', 'restore'); R.step('sb_qa', 'm4sb.py', 'qa'); R.step('sb_alpha', 'm4sb.py', 'alpha')

    def st_delivery(self):
        self.R.step('build', 'm4deliver.py', 'build'); self.R.step('check', 'm4deliver.py', 'check')

    # ---------------- the stage loop ----------------
    def redo(self, stage, last=None):
        """make an imaging stage and all later stages again. Only stages that write no visibilities (F1, F2, SB, delivery): their step markers and
        stage records are removed, the earlier stages stay as they are."""
        os.makedirs(self.logs, exist_ok=True); R = self.runner(stage)
        if stage not in IMAGING:
            R.say(f'STOP: stage {stage} changes the visibilities and cannot be made again in place; only {", ".join(IMAGING)} can. Start a fresh run instead.'); return 1
        for st in STAGES[STAGES.index(stage):]:
            for f in [os.path.join(ROOT, 'qa', 'run', f'{st}.json')]:
                if os.path.exists(f):
                    os.remove(f)
            shutil.rmtree(os.path.join(ROOT, 'qa', 'run', st), ignore_errors=True)
        R.say(f'== redo from stage {stage}: step markers of {", ".join(STAGES[STAGES.index(stage):])} removed'); return self.go(stage, last or STAGES[-1])

    def go(self, first, last):
        os.makedirs(self.logs, exist_ok=True); os.makedirs(os.path.join(ROOT, 'qa', 'run'), exist_ok=True); t00 = time.time()
        for st in STAGES[STAGES.index(first):STAGES.index(last) + 1]:
            rec = os.path.join(ROOT, 'qa', 'run', f'{st}.json'); h = self.block_hash(st); R = self.runner(st)
            old = json.load(open(rec)) if os.path.exists(rec) else None
            if old and old['config_hash'] != h:
                R.say(f"STOP: the config blocks {BLOCKS[st]} changed after stage {st} had started. The data already hold that stage's steps: start a fresh run (new work folder, new qa/ and logs/).")
                return 1
            if old and old.get('ok'):
                R.say(f'== stage {st}: finished before, skipped'); continue
            json.dump({'stage': st, 'config_hash': h, 'blocks': BLOCKS[st], 'ok': False, 'start': time.strftime('%Y-%m-%d %H:%M UTC', time.gmtime())}, open(rec, 'w'), indent=1)
            t0 = time.time()
            try:
                f, m = self.space(); R.say(f"==== stage {st} {time.strftime('%Y-%m-%d %H:%M', time.gmtime())} (work folder {f:.0f} GB free, RAM {m:.0f} GB available)")
                getattr(self, 'st_' + st)()
            except Stop as e:
                R.say(f'STOP in stage {st}: {e}'); return 1
            except Exception as e:                                      # a bug in the driver itself: report it as a stop, keep the traceback in the log
                import traceback; R.say(f'STOP in stage {st}: driver error {type(e).__name__}: {e}'); R.say(traceback.format_exc()); return 1
            d = json.load(open(rec)); d.update(ok=True, wall_h=round((time.time() - t0) / 3600, 2)); json.dump(d, open(rec, 'w'), indent=1)
            R.say(f'==== stage {st} finished in {(time.time() - t0) / 3600:.2f} h')
        self.R.say(f"release run finished {time.strftime('%Y-%m-%d %H:%M', time.gmtime())} (stages {first}..{last}, {(time.time() - t00) / 3600:.1f} h)"); return 0


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--config', default=os.path.join(ROOT, 'config', 'm31_xband.toml')); ap.add_argument('--site', default=os.path.join(ROOT, 'config', 'site.toml'))
    ap.add_argument('--from', dest='first', default=STAGES[0], choices=STAGES); ap.add_argument('--to', dest='last', default=STAGES[-1], choices=STAGES)
    ap.add_argument('--redo', choices=STAGES, help='make this imaging stage and all later ones again (F1, F2, SB, delivery only)')
    a = ap.parse_args(); r = Run(a.config, a.site); sys.exit(r.redo(a.redo, a.last) if a.redo else r.go(a.first, a.last))
