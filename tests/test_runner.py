"""Runner tests (no CASA jobs). Run: <casa>/bin/python3 -m unittest discover -s tests"""
import os, sys, time, tempfile, unittest, io
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, '..', 'pipeline'))
import runner


class T(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.mkdtemp(); self.pipe = os.path.join(self.d, 'pipe'); os.makedirs(self.pipe)
        casa = os.path.join(self.d, 'casa'); os.makedirs(os.path.join(casa, 'bin')); os.symlink(sys.executable, os.path.join(casa, 'bin', 'python3'))
        self.r = runner.Runner(self.d, casa, self.pipe, 'st', out=io.StringIO())

    def script(self, name, body):
        open(os.path.join(self.pipe, name), 'w').write(body); return name

    def test_step_runs_once_and_is_skipped_on_resume(self):
        s = self.script('a.py', "import sys; open(sys.argv[1], 'a').write('x')\n"); f = os.path.join(self.d, 'count')
        self.r.step('a', s, f); self.r.step('a', s, f)
        self.assertEqual(open(f).read(), 'x'); self.assertTrue(self.r.done('a'))

    def test_failing_step_stops_and_leaves_no_mark(self):
        s = self.script('b.py', "import sys; sys.exit(3)\n")
        with self.assertRaises(runner.Stop):
            self.r.step('b', s)
        self.assertFalse(self.r.done('b'))

    def test_mpi_waits_for_done_line_and_stops_the_group(self):
        pf = os.path.join(self.d, 'child.pid')
        s = self.script('c.py', "import time, subprocess, sys\nc = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(300)'])\n"
                                f"open({pf!r}, 'w').write(str(c.pid))\nprint('JOB x done', flush=True)\ntime.sleep(300)\n")
        t0 = time.time(); self.r.mpi('c', 1, r'^JOB .* done', s, poll=0.5, launcher=[sys.executable, os.path.join(self.pipe, s)])
        self.assertLess(time.time() - t0, 30); self.assertTrue(self.r.done('c'))
        pid = open(pf).read(); time.sleep(1)                      # the job's child (same process group) must be gone too
        alive = os.path.exists(f'/proc/{pid}') and 'Z' not in open(f'/proc/{pid}/stat').read().split()[2]
        self.assertFalse(alive)

    def test_logs_go_to_the_given_folder(self):
        lg = os.path.join(self.d, 'elsewhere', 'mylogs'); r = runner.Runner(self.d, self.d, self.pipe, 'st2', out=io.StringIO(), logs=lg)
        r.say('hello'); self.assertEqual(r.logs, os.path.join(lg, 'st2')); self.assertTrue(os.path.isdir(r.logs))
        self.assertIn('hello', open(os.path.join(lg, 'run.log')).read()); self.assertFalse(os.path.exists(os.path.join(self.d, 'logs', 'st2')))

    def test_logs_default_under_the_root(self):
        self.r.say('x'); self.assertEqual(self.r.logs, os.path.join(self.d, 'logs', 'st')); self.assertTrue(os.path.exists(os.path.join(self.d, 'logs', 'run.log')))

    def test_steps_run_inside_the_logs_folder(self):
        s = self.script('w.py', "import os, sys; open(sys.argv[1], 'w').write(os.getcwd())\n"); f = os.path.join(self.d, 'cwd')
        self.r.step('w', s, f); self.assertEqual(open(f).read(), self.r.logs)

    def test_logs_dir_setting(self):
        self.assertEqual(runner.logs_dir({}, '/r'), '/r/logs')
        self.assertEqual(runner.logs_dir({'logs': 'x/y'}, '/r'), '/r/x/y')
        self.assertEqual(runner.logs_dir({'logs': '/abs/l'}, '/r'), '/abs/l')
        self.assertEqual(runner.logs_dir({'logs': '~/l'}, '/r'), os.path.expanduser('~/l'))

    def test_mpi_without_done_line_stops(self):
        s = self.script('d.py', "print('crash')\n")
        with self.assertRaises(runner.Stop):
            self.r.mpi('d', 1, r'^JOB .* done', s, poll=0.2, launcher=[sys.executable, os.path.join(self.pipe, s)])
        self.assertFalse(self.r.done('d'))

    def test_parallel_reports_a_failure_after_all_ended(self):
        ok = self.script('e.py', "pass\n"); bad = self.script('f.py', "raise SystemExit(2)\n")
        with self.assertRaises(runner.Stop):
            self.r.parallel([lambda: self.r.step('e', ok), lambda: self.r.step('f', bad)])
        self.assertTrue(self.r.done('e'))


if __name__ == '__main__':
    unittest.main()
