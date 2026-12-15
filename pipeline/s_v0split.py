"""Split the calibrators of one EB into RAM for the V0 checks (spec §4): 3c48.ms and j0038.ms from CORRECTED_DATA,
j0038_raw.ms from DATA; native channels, all correlations. The pipeline MS is only read. v3's extra flags for this EB
(flags/v3_extra_flags.txt) are applied to the copies only.  Usage: $PY -I s_v0split.py <eb>"""
import json, os, re, shutil, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v3lib

MIN_FREE_GB = 50


def out_dir(eb):
    return os.path.join(v3lib.SHM, 'V0', eb)


def parse_params(text):
    """"k='v', k2='v2'" -> {'k': 'v', 'k2': 'v2'} (string values only; no eval)."""
    return dict(re.findall(r"(\w+)\s*=\s*'([^']*)'", text))


def extra_flags(eb):
    """flagdata keyword dicts for this EB from flags/v3_extra_flags.txt (decided lines only)."""
    out = []
    for line in open(os.path.join(v3lib.ROOT, 'flags', 'v3_extra_flags.txt')):
        if line.strip() and not line.startswith('#'):
            e, par = [x.strip() for x in line.split('|')[:2]]
            if e == eb:
                out.append(parse_params(par))
    return out


PLAN = (('3c48.ms', '3C48', 'corrected'), ('j0038.ms', 'J0038+4137', 'corrected'), ('j0038_raw.ms', 'J0038+4137', 'data'))


def split_plan(names=None):
    """(name, field, datacolumn) to make; names=None -> all three. Part 2 (M0.3) needs only the two J0038 copies."""
    if names is None:
        return list(PLAN)
    bad = [n for n in names if n not in {p[0] for p in PLAN}]
    if bad:
        raise ValueError(f'unknown split {bad}')
    return [p for p in PLAN if p[0] in names]


def split(eb, names=None):
    from casatasks import split as casa_split, flagdata
    st = os.statvfs(v3lib.SHM)
    if st.f_bavail * st.f_frsize / 1e9 < MIN_FREE_GB:
        raise RuntimeError(f'less than {MIN_FREE_GB} GB free in the work folder')
    info = json.load(open(os.path.join(v3lib.ROOT, 'meta', 'eb_map.json')))[eb]
    ms = os.path.join(v3lib.PIPE_ROOT, info['folder'], info['ms'])
    d = out_dir(eb); os.makedirs(d, exist_ok=True)
    made = {}
    for name, field, col in split_plan(names):
        p = os.path.join(d, name)
        if not os.path.exists(p):
            tmp = p + '.tmp'
            if os.path.exists(tmp):
                shutil.rmtree(tmp)
            casa_split(vis=ms, outputvis=tmp, field=field, datacolumn=col, keepflags=True)
            for fl in extra_flags(eb):
                flagdata(vis=tmp, flagbackup=False, **fl)
            os.rename(tmp, p)
        made[name] = p
    json.dump({'source_ms': ms, 'splits': made, 'extra_flags': extra_flags(eb)}, open(os.path.join(d, 'split.json'), 'w'), indent=1)
    return made


if __name__ == '__main__':
    os.makedirs(v3lib.LOGS, exist_ok=True); os.chdir(v3lib.LOGS)
    print(split(sys.argv[1]))
