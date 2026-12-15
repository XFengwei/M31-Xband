"""Driver tests (no CASA jobs): stage order, resume, stop on a changed config block."""
import os, sys, json, shutil, tempfile, unittest
HERE = os.path.dirname(os.path.abspath(__file__)); REL = os.path.dirname(HERE); sys.path.insert(0, REL); sys.path.insert(0, os.path.join(REL, 'pipeline'))
import run, runner


class T(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.mkdtemp(); self.root0 = run.ROOT; run.ROOT = self.d
        self.cfg = os.path.join(self.d, 'c.toml'); shutil.copy(os.path.join(REL, 'config', 'm31_xband.toml'), self.cfg)
        self.site = os.path.join(self.d, 's.toml'); open(self.site, 'w').write(f'casa = "{self.d}"\nwork = "{self.d}/work"\npipeline_ms_root = "x"\nmin_free_gb = 0\nmin_free_ram_gb = 0\n')
        self.calls = []

    def tearDown(self):
        run.ROOT = self.root0

    def make(self, fail=None):
        r = run.Run(self.cfg, self.site); mk = r.runner
        def rn(stage):
            R = mk(stage); R.root = self.d; R.out = open(os.devnull, 'w'); return R
        r.runner = lambda stage: runner.Runner(self.d, self.d, self.d, stage, out=open(os.devnull, 'w')) or None
        orig = r.runner
        def keep(stage):
            r.R = orig(stage); return r.R
        r.runner = keep
        for st in run.STAGES:
            def f(st=st):
                self.calls.append(st)
                if st == fail:
                    raise runner.Stop('boom')
            setattr(r, 'st_' + st, f)
        return r

    def test_all_stages_run_in_order_once(self):
        self.assertEqual(self.make().go('input', 'delivery'), 0); self.assertEqual(self.calls, run.STAGES)
        self.calls.clear(); self.assertEqual(self.make().go('input', 'delivery'), 0); self.assertEqual(self.calls, [])       # finished stages are skipped

    def test_stop_and_resume_at_the_failed_stage(self):
        self.assertEqual(self.make(fail='S2').go('input', 'delivery'), 1); self.assertEqual(self.calls[-1], 'S2')
        self.calls.clear(); self.assertEqual(self.make().go('input', 'delivery'), 0); self.assertEqual(self.calls[0], 'S2')

    def test_changed_config_block_of_a_started_stage_stops(self):
        self.make().go('input', 'S1'); s = open(self.cfg).read().replace('R2 = ["30s"', 'R2 = ["60s"'); open(self.cfg, 'w').write(s)
        self.calls.clear(); self.assertEqual(self.make().go('input', 'delivery'), 1); self.assertNotIn('S2', self.calls)

    def test_from_to(self):
        self.make().go('F1', 'F2'); self.assertEqual(self.calls, ['F1', 'F2'])

    def test_logs_setting_of_the_site_file(self):
        self.assertEqual(run.Run(self.cfg, self.site).runner('S1').logs, os.path.join(self.d, 'logs', 'S1'))     # default: <release>/logs
        open(self.site, 'a').write(f'logs = "{self.d}/own_logs"\n'); r = run.Run(self.cfg, self.site); R = r.runner('S1')
        self.assertEqual(R.logs, os.path.join(self.d, 'own_logs', 'S1')); R.say('x'); self.assertTrue(os.path.exists(os.path.join(self.d, 'own_logs', 'run.log')))

    def test_late_phase_from_S3(self):
        r = run.Run(self.cfg, self.site)
        self.assertEqual(r.runner('S2').env['REL_PHASE'], 'early'); self.assertEqual(r.runner('S3').env['REL_PHASE'], 'late')
        self.assertEqual(r.srcreg(False), ['s20', 'a']); self.assertEqual(sorted(r.srcreg(True)), ['a', 'r3', 'r6', 's20'])


if __name__ == '__main__':
    unittest.main()


class Space(unittest.TestCase):
    """RAM / work-folder guards and the freeing of scratch folders"""
    def setUp(self):
        self.d = tempfile.mkdtemp(); self.cfg = os.path.join(REL, 'config', 'm31_xband.toml'); self.site = os.path.join(self.d, 's.toml')
        os.makedirs(os.path.join(self.d, 'work', 'M4', 'img', 'pred_x')); open(os.path.join(self.d, 'work', 'M4', 'img', 'pred_x', 'f'), 'w').write('x' * 1000)

    def run_(self, extra=''):
        open(self.site, 'w').write(f'casa = "{self.d}"\nwork = "{self.d}/work"\npipeline_ms_root = "x"\n{extra}')
        r = run.Run(self.cfg, self.site); r.R = runner.Runner(self.d, self.d, self.d, 'S1', out=open(os.devnull, 'w')); return r

    def test_space_stops_when_the_work_folder_is_too_full(self):
        with self.assertRaises(runner.Stop) as e:
            self.run_('min_free_gb = 100000000\n').space()
        self.assertIn('work folder', str(e.exception))

    def test_space_stops_when_the_machine_has_too_little_free_ram(self):
        with self.assertRaises(runner.Stop) as e:
            self.run_('min_free_gb = 0\nmin_free_ram_gb = 100000000\n').space()
        self.assertIn('RAM', str(e.exception))

    def test_space_passes_and_reports_both_numbers(self):
        f, m = self.run_('min_free_gb = 0\nmin_free_ram_gb = 0\n').space(); self.assertGreater(f, 0); self.assertGreater(m, 0)

    def test_free_removes_a_scratch_folder_inside_the_work_folder(self):
        r = self.run_(); p = os.path.join(self.d, 'work', 'M4', 'img', 'pred_x'); r.free(p, 'test'); self.assertFalse(os.path.exists(p))

    def test_free_refuses_a_folder_outside_the_work_folder(self):
        r = self.run_(); p = os.path.join(self.d, 'other'); os.makedirs(p)
        with self.assertRaises(runner.Stop):
            r.free(p, 'test')
        self.assertTrue(os.path.isdir(p))


class Redo(T):
    """--redo: imaging stages can be made again (they write no visibilities); self-cal stages cannot"""
    def test_redo_runs_the_stage_and_all_later_ones_again_even_with_a_changed_config_block(self):
        self.assertEqual(self.make().go('input', 'delivery'), 0); self.calls.clear()
        s = open(self.cfg).read().replace('round_niter = 500', 'round_niter = 400'); open(self.cfg, 'w').write(s)
        self.assertEqual(self.make().go('input', 'delivery'), 1)                         # changed block of a started stage: stop
        self.calls.clear(); self.assertEqual(self.make().redo('SB'), 0); self.assertEqual(self.calls, ['SB', 'delivery'])

    def test_redo_removes_the_step_markers_of_the_redone_stages_only(self):
        r = self.make(); self.assertEqual(r.go('input', 'delivery'), 0)
        for st in ('S4', 'SB'):
            os.makedirs(os.path.join(self.d, 'qa', 'run', st), exist_ok=True); open(os.path.join(self.d, 'qa', 'run', st, 'x.json'), 'w').write('{}')
        self.assertEqual(self.make().redo('SB'), 0)
        self.assertTrue(os.path.exists(os.path.join(self.d, 'qa', 'run', 'S4', 'x.json'))); self.assertFalse(os.path.exists(os.path.join(self.d, 'qa', 'run', 'SB', 'x.json')))

    def test_redo_of_a_stage_that_changes_the_visibilities_is_refused(self):
        self.assertEqual(self.make().go('input', 'delivery'), 0); self.calls.clear()
        self.assertEqual(self.make().redo('S4'), 1); self.assertEqual(self.calls, [])
