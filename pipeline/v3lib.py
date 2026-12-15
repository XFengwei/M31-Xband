"""Shared constants and small helpers for imaging v3 (spec: docs/specs/2026-11-05-imaging-v3-s20-design.md)."""
import json, os

# Release: no absolute path in the code. ROOT is the release folder (this file's parent's parent); everything machine-specific comes
# from config/site.toml (or the file named by the environment variable REL_SITE).
import tomllib
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SITE = tomllib.load(open(os.environ.get('REL_SITE', os.path.join(ROOT, 'config', 'site.toml')), 'rb'))
PIPE_ROOT = SITE['pipeline_ms_root']          # folder that holds the 25 pipeline-calibrated MSs (only build_input.py reads them)
SHM = SITE['work']                            # work folder (RAM disk)
CASA = SITE['casa']; PY = os.path.join(CASA, 'bin', 'python3')
_lp = os.path.expanduser(SITE.get('logs', 'logs')); LOGS = _lp if os.path.isabs(_lp) else os.path.join(ROOT, _lp)   # as runner.logs_dir

# Spec §4, verbatim
THRESH = {'qa_score': 0.66, 'flag_ant_spw': 30, 'flag_target': 20, 'bp_amp_pct': 1, 'bp_phase_deg': 1,
          'delay_jump_ns': 0.5, 'scan_phase_deg': 15, 'scan_amp_pct': 3, 'flux_pct': 3, 'spix_abs': 0.1,
          'e2e_amp_pct': 1, 'e2e_phase_deg': 2}

EB15 = [1, 2, 3, 9, 10, 11, 13, 14, 17, 18, 19, 21, 22, 23, 24]   # concat observation IDs (spec §2)
EB10 = [0, 4, 5, 6, 7, 8, 12, 15, 16, 20]                         # part 2 (M0): the other pointings
EB25 = sorted(EB15 + EB10)
S20_CORE = [60, 68, 59, 56, 67]                                       # concat field IDs (spec §5)
A_CORE = [29, 33]


def _qa(name):
    return os.path.join(ROOT, 'qa', name)


def read_eb(eb):
    p = _qa(f'V0_{eb}.json')
    return json.load(open(p)) if os.path.exists(p) else {}


def write_section(eb, check, data):
    """Replace one check's section in qa/V0_<eb>.json, keep the others; atomic write."""
    d = read_eb(eb); d[check] = data
    p = _qa(f'V0_{eb}.json'); tmp = p + '.tmp'
    with open(tmp, 'w') as fh:
        json.dump(d, fh, indent=1)
    os.replace(tmp, p)
    return p

# Pipeline folders not used by v3, with the reason (recorded in qa/eb_map.json)
EXCLUDE_FOLDERS = {'pipeline.61019.41605324065': 'restore-only duplicate of eb49031717 (no calibration weblog or caltables); '
                                                  'v3 uses pipeline.60977.400439814664. Noted in v1 QA report item m6.'}
