"""Directional DICOM selection and publication of matched converter outputs."""
import contextlib
import io
import json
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
