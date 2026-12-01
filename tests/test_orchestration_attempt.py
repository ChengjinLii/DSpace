"""Regression coverage for failed-run metadata ownership."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from shared.io_layout import subject_layout
from shared.orchestrator import ProductOrchestratorConfig, run_subject_products


class OrchestrationAttemptTests(unittest.TestCase):
    def test_failure_before_checkpoint_preserves_previous_manifest(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            metadata = subject_layout(root).run_metadata
            metadata.mkdir(parents=True)
            manifest = metadata / "repeat_orchestration_manifest.json"
            manifest.write_text(json.dumps({
                "subject_id": "sub01",
                "run_name": "repeat",
                "run_id": "previous",
                "status": "completed",
                "targets": ["validation"],
                "tasks": [{"name": "validation", "status": "passed"}],
            }), encoding="utf-8")

            config = ProductOrchestratorConfig("sub01", root, ("tractography",), run_name="repeat",
                                               select_streamlines=0, execute=True)
            with self.assertRaisesRegex(ValueError, "select_streamlines"):
                run_subject_products(config)

            failed = json.loads(manifest.read_text(encoding="utf-8"))
            self.assertEqual(failed["status"], "failed")
            self.assertNotEqual(failed["run_id"], "previous")
            self.assertIn("tractography", failed["targets"])
            self.assertNotIn("validation", failed["targets"])
            self.assertEqual(failed["tasks"], [])
            archive = Path(failed["previous_run_records"]["orchestration_manifest"])
            previous = json.loads(archive.read_text(encoding="utf-8"))
            self.assertEqual(previous["status"], "completed")
            self.assertEqual(previous["run_id"], "previous")
            self.assertEqual(previous["tasks"], [{"name": "validation", "status": "passed"}])


if __name__ == "__main__":
    unittest.main()
