"""Keep file-list subjects isolated from neighboring scans throughout a batch."""

import contextlib
import io
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import nibabel as nib
import numpy as np

from scripts import run_batch_pipeline as batch
from shared.cohort_planning import image_size, plan_cohort


class BatchFileInputTests(unittest.TestCase):
    def test_nhdr_reuse_tracks_detached_data_and_metadata(self):
        from shared import input_import
        from shared.convertible_input import prepare_convertible_root

        with TemporaryDirectory() as tmp:
            folder = Path(tmp).resolve()
            header = folder / "scan.nhdr"
            header.write_text(
                "NRRD0005\ntype: short\ndimension: 4\nspace: right-anterior-superior\nsizes: 3 2 2 4\n"
                "space directions: (1,0,0) (0,1,0) (0,0,1) none\nkinds: domain domain domain list\n"
                "encoding: raw\nendian: little\nspace origin: (0,0,0)\nDWMRI_b-value:=1000\n"
                "DWMRI_gradient_0000:=0 0 0\nDWMRI_gradient_0001:=1 0 0\nDWMRI_gradient_0002:=0 1 0\n"
                "DWMRI_gradient_0003:=0 0 1\ndata file: scan.raw\n\n", encoding="ascii",
            )
            raw = folder / "scan.raw"
            source = folder / "scan.json"
            dest = folder / "out" / "input"
            metadata = dest / "dwi.json"

            def prepare():
                prepare_convertible_root(header, "sub", target_root=dest.parent)

            with patch.object(input_import, "_convert_nrrd_to_fsl_python",
                              wraps=input_import._convert_nrrd_to_fsl_python) as convert:
                for value in (1, 2):
                    raw.write_bytes(np.full(48, value, dtype="<i2").tobytes())
                    stamp = 1700000000 + value
                    os.utime(raw, (stamp, stamp))
                    prepare()
                    prepare()
                    self.assertEqual(convert.call_count, value)
                    image = nib.load(dest / "data.nii.gz")
                    np.testing.assert_array_equal(np.asarray(image.dataobj), value)
                source.write_text('{"EchoTime":0.08}')
                prepare()
                self.assertEqual(metadata.read_bytes(), source.read_bytes())
                for path in (metadata, source):
                    mt = path.stat().st_mtime_ns
                    path.write_text('{"EchoTime":0.09}')
                    os.utime(path, ns=(mt, mt))
                    prepare()
                    self.assertEqual(metadata.read_bytes(), source.read_bytes())
                source.write_text("[]")
                with self.assertRaisesRegex(ValueError, "JSON object"):
                    prepare()
                self.assertEqual(json.loads(metadata.read_text()), {"EchoTime": 0.09})
                source.unlink()
                prepare()
                self.assertFalse(metadata.exists())

    def run_batch(self, *args):
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            return batch.main(list(map(str, args)))

    def test_explicit_images_reach_independent_validation_runs(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            folder = root / "HCP Visit 1"
            folder.mkdir()
            generic = np.zeros((3, 3, 3), dtype=np.uint8)
            nib.save(nib.Nifti1Image(generic, np.eye(4)), folder / "nodif_brain_mask.nii.gz")
            images = []
            for i, stem in enumerate(("scan A_dwi", "scan,B_dwi"), 1):
                path = folder / (stem + ".nii.gz")
                shape = (5 + i, 5, 5, 4)
                data = np.full(shape, i, dtype=np.int16)
                nib.save(nib.Nifti1Image(data, np.eye(4)), path)
                mask = np.ones(shape[:3], dtype=np.uint8)
                nib.save(nib.Nifti1Image(mask, np.eye(4)), folder / (stem + "_mask.nii.gz"))
                (folder / (stem + ".bval")).write_text("0 1000 1000 1000\n")
                (folder / (stem + ".bvec")).write_text("0 1 0 0\n0 0 1 0\n0 0 0 1\n")
                images.append(path)
                if i == 1:
                    self.assertEqual(image_size(folder)["shape"], list(shape))

            listing = root / "subjects.txt"
            listing.write_text("\n".join(str(p.relative_to(root)) for p in images), encoding="utf-8-sig")
            subjects, skipped = batch.discover_subjects(root, subject_list=listing)
            self.assertFalse(skipped)
            plan = plan_cohort(subjects, ["--targets", "validation"], available=(4, 16 * 1024**3))
            for image in images:
                header = plan["input_headers"][image.name]
                self.assertEqual(Path(header["source"]), image)
                self.assertEqual(header["shape"], list(nib.load(image).shape))
            manifest = root / "batch.json"
            args = ["--batch-root", root, "--subject-list", listing, "--manifest", manifest,
                    "--jobs", "2", "--targets", "validation", "--no-user-config",
                    "--brain-mask-backend", "provided", "--skip-environment-check"]
            for execute in (False, True):
                rc = self.run_batch(*args, *(["--execute"] if execute else []))
                record = json.loads(manifest.read_text(encoding="utf-8"))
                if rc:
                    self.fail(str([(r["status"], Path(r["stderr_log"]).read_text(encoding="utf-8", errors="replace")[-1800:])
                                   for r in record["results"]]))
                self.assertEqual(record["status"], "completed" if execute else "planned")
                self.assertEqual(len(record["results"]), 2)
                for entry, image in zip(record["subjects"], images):
                    self.assertEqual(Path(entry["source_file"]), image)
                    self.assertEqual(image_size(image)["shape"], list(nib.load(image).shape))
                    dest = root / "batch_outputs" / image.name
                    child = json.loads((dest / "outputs/00_run_metadata/Test1_orchestration_manifest.json").read_text(encoding="utf-8"))
                    states = {task["status"] for task in child["tasks"]}
                    self.assertEqual(states, {"passed"} if execute else {"planned"})
                    staged = dest / "input/data.nii.gz"
                    if execute:
                        np.testing.assert_array_equal(nib.load(staged).dataobj, nib.load(image).dataobj)
                        mask = nib.load(staged.parent / "nodif_brain_mask.nii.gz")
                        np.testing.assert_array_equal(mask.dataobj, np.ones(nib.load(image).shape[:3]))
                    else:
                        self.assertFalse(staged.exists())
            self.assertFalse((folder / "input").exists())

    def test_detached_nrrd_size_needs_only_the_named_header(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            header = root / "Visit 3.NHDR"
            header.write_bytes(b"NRRD0005\ntype: short\ndimension: 4\nsizes: 64 8 9 10\n"
                               b"kinds: list domain domain domain\nencoding: raw\nendian: little\n"
                               b"data file: volume.raw\n\n")
            for path in (header, root):
                result = image_size(path)
                self.assertFalse(result["estimated"])
                self.assertEqual(result["shape"], [8, 9, 10, 64])

    def test_no_runnable_subjects_is_unsuccessful_even_when_retained(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "1").mkdir()
            listing = root / "list.txt"
            listing.write_text("Missing Visit 1\n")
            self.assertEqual(batch._parse_subject_list(listing, root), [root / "Missing Visit 1"])
            manifest = root / "batch.json"
            rc = self.run_batch("--batch-root", root, "--subject-list", listing, "--include-missing",
                                "--execute", "--targets", "validation", "--manifest", manifest)
            self.assertEqual(rc, 1)
            self.assertEqual(json.loads(manifest.read_text())["status"], "empty")

    def test_labeled_paths_and_literal_commas(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            sub = root / "group" / "visit 1"
            sub.mkdir(parents=True)
            literal = root / "label,group" / "visit 1"
            literal.mkdir(parents=True)
            listing = root / "subjects.txt"
            listing.write_text(f"label,group/visit 1\nname,group/visit 1\nname {sub}\nname\tgroup/visit 1\n")
            self.assertEqual(batch._parse_subject_list(listing, root), [literal, sub, sub, sub])

    @unittest.skipUnless(os.name == "nt", "Windows path comparison")
    def test_case_only_file_ids_cannot_share_a_windows_output_folder(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            paths = []
            for group, name in (("A", "Scan.nrrd"), ("B", "scan.nrrd")):
                path = root / group / name
                path.parent.mkdir()
                path.touch()
                paths.append(str(path))
            listing = root / "subjects.txt"
            listing.write_text("\n".join(paths))
            errors = io.StringIO()
            with self.assertRaises(SystemExit), contextlib.redirect_stderr(errors):
                batch.main(["--batch-root", str(root), "--subject-list", str(listing), "--execute"])
            self.assertIn("Duplicate subject ID", errors.getvalue())
            self.assertFalse((root / "batch_outputs").exists())

    def test_child_manifest_cannot_downgrade_failure_or_complete_a_plan(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            output = root / "outputs"
            manifest = output / "00_run_metadata/Test1_orchestration_manifest.json"
            manifest.parent.mkdir(parents=True)
            subject = batch.BatchSubject("sub-01", root, "test", "subject_root")
            command = ["python", "child.py", "--output-root", str(output), "--execute"]
            for status, states, expected in (("failed", ["blocked"], "failed"),
                                             ("cancelled", ["blocked"], "cancelled"),
                                             ("planned", [], "unknown"),
                                             ("completed", ["running", "blocked"], "unknown")):
                with self.subTest(status=status, states=states):
                    manifest.unlink(missing_ok=True)
                    def write_manifest(*args, **kwargs):
                        manifest.write_text(json.dumps(dict(subject_id=subject.subject_id, run_name="Test1",
                                                            status=status, tasks=[dict(status=s) for s in states])))
                        return batch.subprocess.CompletedProcess(command, 0)
                    with patch.object(batch.subprocess, "run", side_effect=write_manifest):
                        result = batch._run_subject(command, subject, root / "logs")
                    self.assertEqual(result.run_status, expected)
