"""CLI dependency probes use the selected Python environment."""

import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from shared import run_subject_pipeline_cli as cli


class CliPythonEnvironmentTests(unittest.TestCase):
    def test_doctor_inherits_paths_only_for_running_python(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            parent_only = Path(tmp).resolve()
            external_python = str(parent_only / Path(sys.executable).name)
            selections = (
                ([], True),
                (["--python-executable", sys.executable], True),
                (["--python-executable", external_python], False),
                (["--doctor-python-executable", external_python], False),
                (["--python-environment", "other-environment"], False),
            )
            for options, inherits_path in selections:
                with self.subTest(options=options), patch.object(sys, "path", [*sys.path, str(parent_only)]):
                    args = cli.build_parser().parse_args(["--subject-root", tmp, *options])
                    config = cli._environment_config_from_args(args, targets=("microstructure",), output_root=None)
                    if inherits_path:
                        self.assertIn(parent_only, config.python_path_entries)
                    else:
                        self.assertEqual(config.python_path_entries, ())
