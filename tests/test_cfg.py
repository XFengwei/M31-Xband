"""Config tests: the constants the release sets from config/m31_xband.toml against those of the research code (imaging_v3/pipeline, the M4 run)
and of the S5 / S4 tests. Needs the research tree next to the release folder (../pipeline); skipped if it is not there."""
import os, sys, json, subprocess, unittest
HERE = os.path.dirname(os.path.abspath(__file__)); REL = os.path.dirname(HERE); OLD = os.path.join(os.path.dirname(REL), 'pipeline')
DUMP = ("import sys, json; sys.path.insert(0, sys.argv[1]); import m4, m3, mpeel\n"
        "print('DUMP' + json.dumps({'SC': {k: list(v) for k, v in m3.SC.items()}, 'REFANT': m3.REFANT, 'INSIDE': {k: [list(x) for x in v] for k, v in m3.INSIDE.items() if v},\n"
        " 'SRC_OF': m3.SRC_OF, 'R5': m3.TAG_POINTINGS['R5'], 'POS': {k: list(v) for k, v in m3.POS.items()}, 'SRC_R': m3.SRC_R, 'UVR': mpeel.UVR,\n"
        " 'MODELS': {k: (v and v.split('/')[-1]) for k, v in m3.MODELS.items()}, 'CFG': {k: m4.CFG[k] for k in ('flags', 'sources', 'regions_k', 'ring_arcmin', 'time_average')}}))")


def dump(tree, phase=None, srcmodel=None):
    env = dict(os.environ, REL_PIPE=tree); env.pop('M3_SRCMODEL', None)
    if phase:
        env['REL_PHASE'] = phase
    if srcmodel:
        env['M3_SRCMODEL'] = srcmodel
    o = subprocess.run([sys.executable, '-I', '-c', DUMP, tree], capture_output=True, text=True, env=env, cwd=HERE)
    line = [x for x in o.stdout.splitlines() if x.startswith('DUMP')]
    assert line, o.stderr[-2000:]
    return json.loads(line[0][4:])


@unittest.skipUnless(os.path.isdir(OLD), 'research tree not present')
class T(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.old = dump(OLD); cls.early = dump(os.path.join(REL, 'pipeline'), 'early'); cls.late = dump(os.path.join(REL, 'pipeline'), 'late')

    def test_early_phase_is_the_M4_run(self):
        o, e = self.old, self.early
        for k in ('REFANT', 'INSIDE', 'SRC_OF', 'R5', 'POS', 'SRC_R', 'UVR', 'MODELS'):
            self.assertEqual(e[k], o[k], k)
        for k in ('sources', 'regions_k', 'ring_arcmin', 'time_average'):
            self.assertEqual(e['CFG'][k], o['CFG'][k], k)
        for k in ('stripe', 'scans'):                                 # the old file's 'split' entry is a note, not a setting
            self.assertEqual(e['CFG']['flags'][k], o['CFG']['flags'][k], k)
        for t in ('R1', 'R2', 'R5'):
            self.assertEqual(e['SC'][t], o['SC'][t])

    def test_late_phase_adds_S5_and_S4_as_in_their_tests(self):
        l = self.late
        self.assertEqual(l['INSIDE']['r6'], [[22, 'S5']]); self.assertEqual(l['INSIDE']['r3'], [[35, 'S4']])
        self.assertEqual(l['INSIDE']['s20'], self.old['INSIDE']['s20']); self.assertEqual(l['INSIDE']['a'], self.old['INSIDE']['a'])
        self.assertEqual(l['SRC_OF'], {'s20': 'S20', 'a': 'A', 'r6': 'S5', 'r3': 'S4'})
        self.assertEqual(l['R5'], {'s20': [60, 68, 59], 'a': [29], 'r6': [22], 'r3': [35]})
        self.assertEqual(l['POS']['S5'], [10.184826, 40.812683]); self.assertEqual(l['POS']['S4'], [10.450702, 41.312634])     # s5sc.py, j41sc.py
        self.assertEqual(l['SRC_R'], {'S4': 20.0}); self.assertEqual(l['SC']['R5e'], ['inf', 'ap', 'spw,scan', 'G'])
        self.assertEqual(l['MODELS']['S4'], 'r3_I0_src.model.tt{}'); self.assertEqual(l['MODELS']['S5'], 'r6_I0_src.model.tt{}')

    def test_source_model_tag_follows_M3_SRCMODEL(self):
        d = dump(os.path.join(REL, 'pipeline'), 'late', 'R5')
        self.assertEqual(d['MODELS']['S20'], 's20_R5_src.model.tt{}'); self.assertEqual(d['MODELS']['S4'], 'r3_R5_src.model.tt{}')

    def test_P2e_call_is_the_tested_call(self):
        s = open(os.path.join(REL, 'pipeline', 'mpeel.py')).read()
        self.assertIn("solint='inf' if K in ('P2i', 'P2e') else '60s', combine='spw' if K in ('P2c', 'P2e') else ''", s)
        t = json.load(open(os.path.join(os.path.dirname(REL), 'qa', 'J41sc', 'J41sc_peel_eb_calls.json')))['gaincal_calls'][0]
        self.assertEqual((t['solint'], t['combine'], t['calmode'], t['refant'], t['uvrange'], t['minsnr'], t['minblperant']), ('inf', 'spw', 'ap', self.late['REFANT'], self.late['UVR'], 3, 4))


if __name__ == '__main__':
    unittest.main()
