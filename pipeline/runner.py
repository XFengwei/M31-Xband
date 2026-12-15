"""Job runner of the release driver (run.py, build_input.py): starts the CASA jobs, keeps their logs, stops the run on a failure and
remembers finished steps so that a restart resumes.

  step(tag, script, *args)        one CASA-python job; fails on a non-zero exit
  mpi(tag, n, done, script, ...)  one mpicasa job; mpicasa does not exit by itself, so the runner waits for the job's done line (regex
                                  `done`) in its output, then stops the job's process group by PID
  parallel(jobs)                  run callables in threads; the first failure stops the run after the others have ended
A step is done when qa/run/<stage>/<tag>.json exists; done steps are skipped. Steps that change the data are therefore never repeated."""
import os, re, sys, json, time, signal, subprocess, threading
from concurrent.futures import ThreadPoolExecutor


class Stop(Exception):
    pass


def logs_dir(site, root):
    """the log folder: site.toml `logs` (absolute, ~, or relative to the release folder), default <release>/logs. Every CASA job runs inside
    <logs>/<stage>/, so CASA's own casa-<time>.log files land there too and nowhere else."""
    p = os.path.expanduser(site.get('logs', 'logs')); return p if os.path.isabs(p) else os.path.join(root, p)


class Runner:
    def __init__(self, root, casa, pipe, stage, env=None, out=sys.stdout, logs=None):
        self.root, self.casa, self.pipe, self.stage = root, casa, pipe, stage
        self.py = os.path.join(casa, 'bin', 'python3'); self.env = dict(env or {}); self.out = out; self.lock = threading.Lock()
        self.logroot = logs or os.path.join(root, 'logs'); self.logs = os.path.join(self.logroot, stage); self.marks = os.path.join(root, 'qa', 'run', stage)
        os.makedirs(self.logs, exist_ok=True); os.makedirs(self.marks, exist_ok=True)

    # ---- bookkeeping ----
    def say(self, *a):
        with self.lock:
            print(*a, file=self.out, flush=True)
            with open(os.path.join(self.logroot, 'run.log'), 'a') as fh:
                print(*a, file=fh)

    def mark(self, tag):
        return os.path.join(self.marks, tag + '.json')

    def done(self, tag):
        return os.path.exists(self.mark(tag))

    def finish(self, tag, t0, **rec):
        p = self.mark(tag); json.dump(dict(rec, tag=tag, stage=self.stage, start=time.strftime('%Y-%m-%d %H:%M UTC', time.gmtime(t0)),
                                           wall_min=round((time.time() - t0) / 60, 2)), open(p + '.tmp', 'w'), indent=1); os.replace(p + '.tmp', p)

    def head(self, tag, extra=''):
        st = os.statvfs(self.env.get('REL_WORK', '/')) if os.path.isdir(self.env.get('REL_WORK', '')) else None
        free = f", work free {st.f_bavail * st.f_frsize / 2**30:.0f}G" if st else ''
        self.say(f"== {self.stage}/{tag} {extra}{time.strftime('%Y-%m-%d %H:%M', time.gmtime())} (load {open('/proc/loadavg').read().split()[0]}{free})")

    def tail(self, f, show, n=8):
        try:
            L = [x.rstrip()[:700] for x in open(f, errors='replace') if re.search(show, x)]
        except OSError:
            L = []
        for x in L[-n:]:
            self.say('   ' + x)

    def _env(self, omp, extra):
        e = dict(os.environ, **self.env); e['OMP_NUM_THREADS'] = str(omp); e['REL_PIPE'] = self.pipe; e.update(extra or {}); return e

    # ---- jobs ----
    def step(self, tag, script, *args, omp=4, env=None, show=r'^(M[1-4]b?|F2|REL) |^  ', redo=False, ok_codes=(0,)):
        """one CASA-python job: <python> -I pipeline/<script> args; returns the log path"""
        log = os.path.join(self.logs, tag + '.out')
        if self.done(tag) and not redo:
            self.say(f'   {self.stage}/{tag}: done before, skipped'); return log
        self.head(tag); t0 = time.time()
        with open(log, 'w') as fh:
            rc = subprocess.call([self.py, '-I', os.path.join(self.pipe, script), *map(str, args)], stdout=fh, stderr=subprocess.STDOUT,
                                 cwd=self.logs, env=self._env(omp, env))
        self.tail(log, show)
        if rc not in ok_codes:
            self.say(f'STOP at {self.stage}/{tag} (exit {rc})'); self.tail(log, r'.', 6); raise Stop(f'{self.stage}/{tag}')
        self.finish(tag, t0, exit=rc, args=[script, *map(str, args)]); return log

    def mpi(self, tag, n, done, script, *args, omp=2, env=None, poll=30, redo=False, launcher=None):
        """one mpicasa job; `done` = regex of the job's done line. The job's process group is stopped by PID after the done line."""
        log = os.path.join(self.logs, tag + '.out')
        if self.done(tag) and not redo:
            self.say(f'   {self.stage}/{tag}: done before, skipped'); return log
        self.head(tag, f'(mpicasa -n {n}) '); t0 = time.time()
        cmd = launcher or [os.path.join(self.casa, 'bin', 'mpicasa'), '-n', str(n), os.path.join(self.casa, 'bin', 'casa'), '--nogui', '--nologger', '--agg',
                           '--nocrashreport', '--logfile', os.path.join(self.logs, f'casa_{tag}.log'), '-c', os.path.join(self.pipe, script), *map(str, args)]
        with open(log, 'w') as fh:
            p = subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT, cwd=self.logs, env=self._env(omp, env), start_new_session=True)
        found = lambda: any(re.search(done, x) for x in open(log, errors='replace'))
        while p.poll() is None and not found():
            time.sleep(poll)
        time.sleep(min(poll, 10)); ok = found(); self._stop(p)
        if not ok:
            self.say(f'STOP at {self.stage}/{tag} (no done line)'); self.tail(log, r'.', 6); raise Stop(f'{self.stage}/{tag}')
        self.tail(log, done, 3); self.finish(tag, t0, np=n, args=[script, *map(str, args)]); return log

    @staticmethod
    def _stop(p):
        """stop the job's own process group (its PID is the group id: start_new_session)"""
        for sig in (signal.SIGTERM, signal.SIGKILL):
            try:
                os.killpg(p.pid, sig)
            except ProcessLookupError:
                return
            for _ in range(20):
                if p.poll() is not None:
                    break
                time.sleep(0.5)
            time.sleep(1)

    def parallel(self, jobs, workers=None):
        """jobs: callables. All run to their end; a failure in any raises Stop afterwards."""
        jobs = list(jobs)
        if not jobs:
            return []
        with ThreadPoolExecutor(max_workers=workers or len(jobs)) as ex:
            fut = [ex.submit(j) for j in jobs]
        err = [f.exception() for f in fut if f.exception()]
        if err:
            raise Stop('; '.join(str(e) for e in err))
        return [f.result() for f in fut]


def free_gb(path):
    st = os.statvfs(path); return st.f_bavail * st.f_frsize / 2**30


def free_ram_gb():
    """memory the machine can still give out (MemAvailable); a RAM disk's content is already counted as used"""
    for l in open('/proc/meminfo'):
        if l.startswith('MemAvailable'):
            return int(l.split()[1]) / 2**20
    return float('inf')


def free_cores():
    return max(0, (os.cpu_count() or 1) - int(float(open('/proc/loadavg').read().split()[0])))
