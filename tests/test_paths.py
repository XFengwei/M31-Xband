"""No absolute path in the release code or the science config; the code does not name the research run's folders."""
import os, re, glob, unittest
REL = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class T(unittest.TestCase):
    def test_no_absolute_paths(self):
        bad = []
        for f in glob.glob(os.path.join(REL, '*.py')) + glob.glob(os.path.join(REL, 'pipeline', '*.py')) + [os.path.join(REL, 'config', 'm31_xband.toml'), os.path.join(REL, 'config', 'site.example.toml')]:
            for i, line in enumerate(open(f), 1):
                if re.search(r"/nexus|xfw_m31|/home/|/dev/shm/xfw", line) or (f.endswith('.py') and re.search(r"['\"]/dev/shm", line)):
                    bad.append(f'{os.path.relpath(f, REL)}:{i}: {line.strip()[:100]}')
        self.assertEqual(bad, [])

    def test_site_file_is_not_shared(self):
        self.assertIn('config/site.toml', open(os.path.join(REL, '.gitignore')).read())


if __name__ == '__main__':
    unittest.main()
