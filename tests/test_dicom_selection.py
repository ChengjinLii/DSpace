"""Directional DICOM selection and publication of matched converter outputs."""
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
import pydicom
from pydicom.dataset import Dataset, FileMetaDataset

from scripts.prepare_inputs import main
from shared.dicom_input import is_dicom_root, scan_series
from shared.input_import import InputImportConfig, prepare_inputs


def instance(path, series, name, *, raw=False, study="1.2.3"):
    ds = Dataset()
    ds.SOPClassUID = pydicom.uid.MRImageStorage
    ds.SOPInstanceUID = pydicom.uid.generate_uid()
    ds.StudyInstanceUID = study
    ds.SeriesInstanceUID = series
    ds.SeriesDescription = name
    ds.Modality = "MR"
    ds.is_little_endian = True
    ds.is_implicit_VR = True
    if not raw:
        ds.file_meta = FileMetaDataset()
        ds.file_meta.TransferSyntaxUID = pydicom.uid.ImplicitVRLittleEndian
    pydicom.dcmwrite(path, ds, write_like_original=raw)


class DicomSelectionTests(unittest.TestCase):
    def test_scan_and_select_an_interleaved_series_by_uid(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "study"
            src.mkdir()
            instance(src / "one.ima", "1.2.3.1", "DWI", raw=True)
            self.assertTrue(is_dicom_root(src))
            instance(src / "two", "1.2.3.2", "T1")
            instance(src / "three", "1.2.3.3", "ADC")
            instance(src / "four", "1.2.3.1", "DWI")
            instance(src / "five", "1.2.3.4", "DWI_PA")
            rows = scan_series(src)
            self.assertEqual(rows[0]["hint"], "diffusion_candidate")
            self.assertEqual(rows[0]["frames"], 2)
            self.assertEqual(rows[-1]["hint"], "map_or_localizer")
            args = ["--source", str(src), "--subject-root", str(root / "out"), "--subject-id", "test",
                    "--backend", "dcm2niix", "--dcm2niix", "/converter"]
            with patch("shared.input_import._run") as run:
                with self.assertRaisesRegex(ValueError, "Multiple DICOM"):
                    main(args)
                run.assert_not_called()

            def convert(command, **kwargs):
                chosen = scan_series(Path(command[-1]))
                self.assertEqual([(r["uid"], r["frames"]) for r in chosen], [("1.2.3.1", 2)])
                self.outputs(Path(command[command.index("-o") + 1]), "data")
                return {"returncode": 0}
            with patch("shared.input_import._run", side_effect=convert), contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(main(args + ["--dicom-series-uid", "1.2.3.1"]), 0)
            receipt = json.loads((root / "out/input/input_import_manifest.json").read_text())
            self.assertEqual(receipt["plan"]["dicom_series"]["series_instance_uid"], "1.2.3.1")
            self.assertEqual(set(receipt["plan"]["dicom_series"]["instances"]), {"one.ima", "four"})

    @staticmethod
    def outputs(folder, stem):
        data = np.full((2, 3, 4, 4), 7, dtype=np.int16)
        nib.save(nib.Nifti1Image(data, np.eye(4)), folder / (stem + ".nii.gz"))
        (folder / (stem + ".bval")).write_text("0 900 900 900")
        (folder / (stem + ".bvec")).write_text("0 0 0\n1 0 0\n0 1 0\n0 0 1\n")

    def test_anatomical_image_and_its_json_cannot_replace_the_dwi(self):
        for metadata in (True, False):
            with self.subTest(metadata=metadata), TemporaryDirectory() as tmp:
                root = Path(tmp)
                folder = root / "source"
                folder.mkdir()
                config = InputImportConfig(folder, root / "sub", "sub", source_kind="dicom",
                                           backend="dcm2niix", dcm2niix_executable=Path("/converter"))
                def convert(command, **kwargs):
                    stage = Path(command[command.index("-o") + 1])
                    nib.save(nib.Nifti1Image(np.zeros((2, 3, 4)), np.eye(4)), stage / "data.nii.gz")
                    (stage / "data.json").write_text('{"SeriesDescription":"T1"}')
                    self.outputs(stage, "dataa")
                    if metadata:
                        (stage / "dataa.json").write_text('{"SeriesDescription":"DWI","EchoTime":0.08}')
                    return {"returncode": 0}
                with patch("shared.input_import._run", side_effect=convert):
                    prepare_inputs(config)
                output = config.subject_root / "input"
                np.testing.assert_equal(np.asarray(nib.load(output/"data.nii.gz").dataobj), 7)
                self.assertEqual(np.loadtxt(output/"bvecs").shape, (3, 4))
                self.assertEqual((output/"dwi.json").exists(), metadata)
                if metadata:
                    self.assertEqual(json.loads((output/"dwi.json").read_text())["SeriesDescription"], "DWI")

    def test_unsuitable_or_incomplete_conversion_preserves_previous_input(self):
        for mode in ("no_gradients", "two_series", "no_direction", "missing_direction", "wrong_count"):
            with self.subTest(mode=mode), TemporaryDirectory() as tmp:
                root = Path(tmp)
                src = root / "study"
                src.mkdir()
                dest = root / "sub/input"
                dest.mkdir(parents=True)
                previous = dest / "data.nii.gz"
                previous.write_bytes(b"previous input")
                cfg = InputImportConfig(src, dest.parent, "sub", source_kind="dicom", backend="dcm2niix",
                                        dcm2niix_executable=Path("/converter"), force=True)
                def convert(command, **kwargs):
                    stage = Path(command[command.index("-o")+1])
                    self.outputs(stage, "data")
                    if mode == "no_gradients":
                        (stage/"data.bval").unlink()
                        (stage/"data.bvec").unlink()
                    elif mode == "two_series":
                        self.outputs(stage, "dataa")
                    elif mode == "wrong_count":
                        (stage/"data.bval").write_text("0 900")
                    elif mode == "no_direction":
                        (stage/"data.bval").write_text("0 0 0 0")
                    else:
                        (stage/"data.bvec").write_text("0 0 0 0\n0 0 1 0\n0 0 0 1")
                    return {"returncode": 0}
                with patch("shared.input_import._run", side_effect=convert), self.assertRaises(ValueError):
                    prepare_inputs(cfg)
                self.assertEqual(previous.read_bytes(), b"previous input")
                self.assertFalse((dest/"input_import_manifest.json").exists())

    def test_mixed_folder_matches_discovery_and_explicit_dicom_file(self):
        from shared.orchestrator import ProductOrchestratorConfig, run_subject_products
        from shared.pipeline import inspect_subject_directory
        from scripts.run_batch_pipeline import discover_subjects

        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            source = root / "mixed"
            source.mkdir()
            file = source / "scan.dcm"
            instance(file, "1.2.3.1", "DWI")
            self.outputs(source, "export")
            listed = root / "subjects.txt"
            listed.write_text(str(file))
            subjects, skipped = discover_subjects(root, subject_list=listed)
            self.assertFalse(skipped)
            self.assertEqual(subjects[0].source_file, file)
            self.assertEqual(inspect_subject_directory(source, "subject")["mode"], "nifti")
            second = source / "second.dcm"
            instance(second, "1.2.3.1", "DWI")
            listed.write_text("\n".join(map(str, (file, second, source))))
            subjects, skipped = discover_subjects(root, subject_list=listed)
            self.assertEqual([(s.mode, s.source_file) for s in subjects], [("dicom", file), ("nifti", None)])
            self.assertEqual([Path(row["path"]) for row in skipped], [second])

            def convert(command, **kwargs):
                self.outputs(Path(command[command.index("-o") + 1]), "data")
                return {"returncode": 0}

            with patch("shared.dicom_input.converter_path", return_value=("dcm2niix", Path("/converter"))), \
                    patch("shared.input_import._run", side_effect=convert) as converter, \
                    patch("shared.orchestrator._run_subject_products_impl") as products:
                for selected, receipt in ((source, "auto_convertible_import.json"), (file, "auto_dicom_import.json")):
                    dest = root / receipt[:-5]
                    run_subject_products(ProductOrchestratorConfig(
                        "subject", selected, ("validation",), execute=True, output_root=dest / "outputs"))
                    self.assertEqual(products.call_args.args[0].subject_root, dest)
                    self.assertTrue((dest / "input" / receipt).is_file())
                self.assertEqual(converter.call_count, 1)
                # An explicit export must not overwrite a previously converted scanner input.
                with self.assertRaisesRegex(FileExistsError, "DICOM import"):
                    run_subject_products(ProductOrchestratorConfig(
                        "subject", source, ("validation",), execute=True, output_root=dest / "outputs"))

                # The inverse case: an export already staged beside the original scanner files.
                run_subject_products(ProductOrchestratorConfig("subject", source, ("validation",), execute=True))
                with self.assertRaisesRegex(FileExistsError, "existing input directory"):
                    run_subject_products(ProductOrchestratorConfig("subject", file, ("validation",), execute=True))
                fresh = root / "new_workspace"
                run_subject_products(ProductOrchestratorConfig(
                    "subject", file, ("validation",), execute=True, output_root=fresh / "outputs"))
                self.assertTrue((fresh / "input/auto_dicom_import.json").is_file())

    def test_verified_workspace_and_legacy_receipt_reuse(self):
        from shared.dicom_input import prepare_dicom_root, RECEIPT

        def convert(command, **kwargs):
            self.outputs(Path(command[command.index("-o") + 1]), "data")
            return {"returncode": 0}

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            source, dest = root / "scanner", root / "workspace"
            source.mkdir()
            file = source / "scan.dcm"
            instance(file, "1.2.3.1", "DWI")
            with patch("shared.dicom_input.converter_path", return_value=("dcm2niix", Path("/converter"))), \
                    patch("shared.input_import._run", side_effect=convert) as converter:
                record = prepare_dicom_root(source, "subject", target_root=dest)
                self.assertEqual(prepare_dicom_root(source, "subject", target_root=dest), record)
            self.assertEqual(converter.call_count, 1)
            self.assertEqual(prepare_dicom_root(dest, "subject"), record)
            self.assertIsNone(prepare_dicom_root(dest, "subject", target_root=root / "elsewhere"))
            original, stat = file.read_bytes(), file.stat()
            modified = original.replace(b"DWI", b"DTI")
            self.assertNotEqual(original, modified)
            file.write_bytes(modified)
            os.utime(file, ns=(stat.st_atime_ns, stat.st_mtime_ns))
            with self.assertRaisesRegex(ValueError, "source changed"):
                prepare_dicom_root(source, "subject", target_root=dest)

            file.write_bytes(original)
            os.utime(file, ns=(stat.st_atime_ns, stat.st_mtime_ns))
            legacy = dict(record)
            del legacy["version"], legacy["source_root"]
            legacy["source_inventory"] = [{k: v for k, v in row.items() if k != "sha256"}
                                          for row in record["source_inventory"]]
            (dest / "input" / RECEIPT).write_text(json.dumps(legacy), encoding="utf-8")
            self.assertEqual(prepare_dicom_root(source, "subject", target_root=dest), legacy)
            other = root / "different"
            source.rename(other)
            with self.assertRaisesRegex(ValueError, "source changed"):
                prepare_dicom_root(other, "subject", target_root=dest)
            self.assertEqual(prepare_dicom_root(dest, "subject"), legacy)
            (dest / "input/bvals").write_text("changed")
            with self.assertRaisesRegex(ValueError, "converted DICOM input changed"):
                prepare_dicom_root(dest, "subject", target_root=root / "elsewhere")

    def test_selected_series_signature_detects_replacement_with_preserved_timestamps(self):
        from shared.input_import import dicom_source_signature
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            path = folder / "scan.dcm"
            instance(path, "1.2.3.1", "DWI")
            series = scan_series(folder)[0]
            def signatures():
                return [dicom_source_signature(folder, selection) for selection in (None, series)]
            before = signatures()
            stat = path.stat()
            payload = path.read_bytes().replace(b"DWI", b"DTI")
            path.write_bytes(payload)
            os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns))
            for old, new in zip(before, signatures()):
                self.assertNotEqual(old["inventory_sha256"], new["inventory_sha256"])

    def test_conflicting_studies_cannot_be_grouped_under_a_shared_series_uid(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp).resolve()
            instance(folder / "one.dcm", "1.2.3.7", "DWI", study="1.2.3.1")
            instance(folder / "two.dcm", "1.2.3.7", "DWI", study="1.2.3.2")
            with self.assertRaisesRegex(ValueError, "multiple studies"):
                scan_series(folder)

    def test_series_changed_after_selection_does_not_replace_previous_inputs(self):
        from shared.input_import import import_dicom_series

        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            folder = root / "source"
            folder.mkdir()
            instance(folder / "one.dcm", "1.2.3.7", "DWI")
            chosen = scan_series(folder)[0]
            cfg = InputImportConfig(folder, root / "out", "s", source_kind="dicom",
                                    backend="dcm2niix", dcm2niix_executable=Path("/converter"), force=True)

            def convert(command, **kwargs):
                self.outputs(Path(command[command.index("-o") + 1]), "data")
                return {"returncode": 0}

            with patch("shared.input_import._run", side_effect=convert) as run:
                import_dicom_series(cfg, chosen)
                target = cfg.subject_root / "input"
                previous = {p.name: p.read_bytes() for p in target.iterdir()}
                instance(folder / "new.dcm", "1.2.3.7", "DWI")
                with self.assertRaisesRegex(ValueError, "rescan"):
                    import_dicom_series(cfg, chosen)
                self.assertEqual(run.call_count, 1)
                self.assertEqual({p.name: p.read_bytes() for p in target.iterdir()}, previous)

                current = scan_series(folder)[0]
                def add_during_conversion(command, **kwargs):
                    instance(folder / "late.dcm", "1.2.3.7", "DWI")
                    return convert(command, **kwargs)
                run.side_effect = add_during_conversion
                with self.assertRaisesRegex(ValueError, "rescan"):
                    import_dicom_series(cfg, current)
                self.assertEqual({p.name: p.read_bytes() for p in target.iterdir()}, previous)

    def test_dicom_reuse_checks_gradient_bytes_and_requested_converter(self):
        from dataclasses import replace
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            folder = root / "source"
            folder.mkdir()
            instance(folder / "one.dcm", "1.2.3.7", "DWI")
            config = InputImportConfig(folder, root / "out", "s", source_kind="dicom", force=True,
                                       backend="dcm2niix", dcm2niix_executable=Path("/converter"))
            def convert(command, **kwargs):
                self.outputs(Path(command[command.index("-o") + 1]), "data")
                return {"returncode": 0}

            with patch("shared.input_import._run", side_effect=convert) as run:
                prepare_inputs(config)
                self.assertTrue(prepare_inputs(config)["reused"])
                path = config.subject_root / "input/bvecs"
                original, stamp = path.read_bytes(), path.stat()
                rows = original.splitlines(keepends=True)
                changed = rows[1] + rows[0] + rows[2]
                self.assertNotEqual(original, changed)
                path.write_bytes(changed)
                os.utime(path, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
                self.assertFalse(prepare_inputs(config).get("reused", False))
                self.assertEqual(path.read_bytes(), original)
                receipt = path.with_name("input_import_manifest.json")
                legacy = json.loads(receipt.read_text(encoding="utf-8"))
                for signature in legacy["output_signatures"].values():
                    if signature is not None:
                        signature.pop("sha256")
                receipt.write_text(json.dumps(legacy), encoding="utf-8")
                self.assertFalse(prepare_inputs(config).get("reused", False))
                self.assertTrue(prepare_inputs(config)["reused"])
                different_converter = replace(config, dcm2niix_executable=Path("/new-converter"))
                self.assertFalse(prepare_inputs(different_converter).get("reused", False))
                self.assertEqual(run.call_count, 4)

    def test_folder_changes_during_whole_study_conversion_are_not_published(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            folder = root / "scanner"
            folder.mkdir()
            instance(folder / "one.dcm", "1.2.3.7", "DWI")
            cfg = InputImportConfig(folder, root / "out", "s", source_kind="dicom",
                                    backend="dcm2niix", dcm2niix_executable=Path("/converter"))
            def convert(command, **kwargs):
                self.outputs(Path(command[command.index("-o") + 1]), "data")
                instance(folder / "two.dcm", "1.2.3.7", "DWI")
                return {"returncode": 0}
            with patch("shared.input_import._run", side_effect=convert), self.assertRaisesRegex(ValueError, "rescan"):
                prepare_inputs(cfg)
            self.assertFalse((cfg.subject_root / "input/data.nii.gz").exists())
            self.assertFalse((cfg.subject_root / "input/input_import_manifest.json").exists())

    def test_selected_series_dry_run_does_not_stage_scanner_files(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            folder = root / "scanner"
            folder.mkdir()
            instance(folder / "one.dcm", "1.2.3.7", "DWI")
            output = root / "out"
            args = ["--source", str(folder), "--subject-root", str(output), "--subject-id", "s",
                    "--dicom-series-uid", "1.2.3.7", "--dcm2niix", "/converter", "--dry-run"]
            with patch("os.link") as link, patch("shutil.copyfile") as copy, contextlib.redirect_stdout(io.StringIO()) as out:
                self.assertEqual(main(args), 0)
            self.assertEqual(json.loads(out.getvalue())["plan"]["dicom_series"]["instances"], ["one.dcm"])
            link.assert_not_called()
            copy.assert_not_called()
            self.assertFalse(output.exists())

    def test_uncompressed_mask_is_published_as_gzip_and_an_old_invalid_copy_is_repaired(self):
        from shared.input_import import _canonical_targets, _output_signatures

        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            folder = root / "scanner"
            folder.mkdir()
            instance(folder / "one.dcm", "1.2.3.7", "DWI")
            mask = root / "mask.nii"
            array = np.arange(24, dtype=np.uint8).reshape(2, 3, 4) % 2
            nib.save(nib.Nifti1Image(array, np.eye(4)), mask)
            original = mask.read_bytes()
            cfg = InputImportConfig(folder, root / "out", "s", source_kind="dicom", force=True,
                                    backend="dcm2niix", dcm2niix_executable=Path("/converter"), mask_path=mask)
            def convert(command, **kwargs):
                self.outputs(Path(command[command.index("-o") + 1]), "data")
                return {"returncode": 0}
            with patch("shared.input_import._run", side_effect=convert):
                receipt = prepare_inputs(cfg)
                targets = _canonical_targets(cfg.subject_root)
                np.testing.assert_array_equal(np.asanyarray(nib.load(targets["mask"]).dataobj), array)
                self.assertTrue(prepare_inputs(cfg)["reused"])
                targets["mask"].write_bytes(original)
                receipt["output_signatures"] = _output_signatures(targets, hash_contents=True)
                targets["manifest"].write_text(json.dumps(receipt), encoding="utf-8")
                self.assertFalse(prepare_inputs(cfg).get("reused", False))
                np.testing.assert_array_equal(np.asanyarray(nib.load(targets["mask"]).dataobj), array)
                self.assertEqual(mask.read_bytes(), original)

    def test_uncompressed_mask_sidecar_and_canonical_mask_override(self):
        from shared.convertible_input import find_convertible_input, prepare_convertible_root

        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            nii = root / "raw"
            nii.mkdir()
            self.outputs(nii, "scan")
            mask = nii / "scan_mask.nii"
            array = np.arange(24, dtype=np.uint8).reshape(2, 3, 4) % 2
            nib.save(nib.Nifti1Image(array, np.eye(4)), mask)
            self.assertEqual(find_convertible_input(nii)[3]["mask_path"], mask)
            normalized = prepare_convertible_root(nii, "s", target_root=root / "first")
            published_mask = normalized / "input/nodif_brain_mask.nii.gz"
            np.testing.assert_array_equal(np.asanyarray(nib.load(published_mask).dataobj), array)
            published_mask.write_bytes(mask.read_bytes())
            prepare_convertible_root(nii, "s", target_root=normalized)
            np.testing.assert_array_equal(np.asanyarray(nib.load(published_mask).dataobj), array)
            stamp = mask.stat()
            array[0, 0, 0] ^= 1
            nib.save(nib.Nifti1Image(array, np.eye(4)), mask)
            self.assertEqual(mask.stat().st_size, stamp.st_size)
            os.utime(mask, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
            prepare_convertible_root(nii, "s", target_root=normalized)
            np.testing.assert_array_equal(np.asanyarray(nib.load(published_mask).dataobj), array)
            override = root / "override.nii"
            nib.save(nib.Nifti1Image(1 - array, np.eye(4)), override)
            fresh = root / "second"
            prepare_inputs(InputImportConfig(normalized, fresh, "s", source_kind="canonical", mask_path=override))
            np.testing.assert_array_equal(np.asanyarray(nib.load(fresh / "input/nodif_brain_mask.nii.gz").dataobj), 1 - array)
