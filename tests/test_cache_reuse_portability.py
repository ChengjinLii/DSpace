"""Portable fingerprint checks for subject workspaces moved across operating systems."""

import tempfile
import unittest
from pathlib import Path

from shared.cache_reuse import artifact_map_matches, file_signature, resolve_relocated_file


class PortableCacheReuseTests(unittest.TestCase):
    def test_windows_drive_and_unc_records_relocate_by_tail_and_content(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            inputs = root / "input" / "data.nii.gz"
            outputs = root / "outputs" / "data.nii.gz"
            inputs.parent.mkdir()
            outputs.parent.mkdir()
            inputs.write_bytes(b"first")
            outputs.write_bytes(b"other")
            old_input = r"C:\archive\subject\input\data.nii.gz"
            old_output = r"\\server\share\archive\subject\outputs\data.nii.gz"
            records = {
                old_input: {**file_signature(inputs), "path": old_input},
                old_output: {**file_signature(outputs), "path": old_output},
            }

            self.assertEqual(resolve_relocated_file(old_input, subject_root=root), inputs.resolve())
            self.assertEqual(resolve_relocated_file(old_output, subject_root=root), outputs.resolve())
            self.assertTrue(artifact_map_matches(records, [inputs, outputs], root=root))
            self.assertFalse(artifact_map_matches(records, [inputs, outputs], root=root, allow_relocated=False))

            inputs.write_bytes(b"other")
            self.assertFalse(artifact_map_matches(records, [inputs, outputs], root=root))

    def test_relocation_does_not_rebuild_a_parent_traversal(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "input").mkdir()
            existing = root / "present.nii.gz"
            existing.touch()
            path = r"C:\archive\subject\input\..\present.nii.gz"
            self.assertIsNone(resolve_relocated_file(path, [root], subject_root=root))


if __name__ == "__main__":
    unittest.main()
