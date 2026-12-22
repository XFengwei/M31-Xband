"""Check delivery selection without importing or executing catalogue stages."""

from pathlib import Path
import unittest
from unittest.mock import patch

from scripts.m31_pipeline.config import load_pipeline_config

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "config/stage_01_detection.json"


class DeliveryTest(unittest.TestCase):
    def test_repository_default(self):
        with patch.object(Path, "is_file", return_value=False):
            config = load_pipeline_config(CONFIG, project_root=ROOT)
        self.assertEqual(config.data_dir, ROOT.parent / "delivery")
        self.assertEqual(config.results_dir, ROOT / "results/stage_01_detection")

    def test_local_delivery(self):
        with patch.object(Path, "is_file", return_value=True), patch.object(
            Path, "read_text", side_effect=[CONFIG.read_text(), "../images/{version}\n"]
        ):
            config = load_pipeline_config(CONFIG, project_root=ROOT)
        self.assertEqual(config.data_dir, ROOT.parent / "images/v3")
        self.assertEqual(config.results_dir, ROOT / "results/stage_01_detection")
