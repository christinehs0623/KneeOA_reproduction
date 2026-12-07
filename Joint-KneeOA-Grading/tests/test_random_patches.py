import contextlib
import io
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest

import cv2
import h5py
import numpy as np
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian, SecondaryCaptureImageStorage, generate_uid

from patch_experiment import dataset_manifest, register_training_dataset, validate_evaluation_dataset
from random_patch_kl import (
    export, extract_patches, knee_region, patch_width, preprocess, sample_boxes,
)


class RandomPatchSamplingTests(unittest.TestCase):
    def test_uniform_sampling_is_reproducible_bounded_and_not_landmark_snapped(self):
        region = (100, 0, 200, 240)
        boxes = sample_boxes(region, 10, 42, "patient_L")
        np.testing.assert_array_equal(boxes, sample_boxes(region, 10, 42, "patient_L"))
        self.assertFalse(np.array_equal(boxes, sample_boxes(region, 10, 43, "patient_L")))
        self.assertFalse(np.array_equal(boxes, sample_boxes(region, 10, 42, "patient_R")))
        self.assertEqual(len(np.unique(boxes, axis=0)), 41)
        self.assertTrue(np.all(boxes[:, :2] >= region[:2]))
        self.assertTrue(np.all(boxes[:, 2:] <= region[2:]))
        np.testing.assert_array_equal(boxes[:, 2:] - boxes[:, :2], np.full((41, 2), 10))
        # A full image half is used, including regions far above/below landmarks.
        self.assertLess(boxes[:, 1].min(), 30)
        self.assertGreater(boxes[:, 1].max(), 200)

    def test_side_assignment_handles_reversed_images_and_duplicated_source_shapes(self):
        l, r = np.array([[150, 80], [160, 90]]), np.array([[40, 80], [50, 90]])
        self.assertEqual(knee_region((240, 200), l, r, "L"), (100, 0, 200, 240))
        self.assertEqual(knee_region((240, 200), l, r, "R"), (0, 0, 100, 240))
        self.assertEqual(knee_region((240, 200), r, l, "L"), (0, 0, 100, 240))
        self.assertEqual(knee_region((240, 200), l, l, "L"), (100, 0, 200, 240))
        self.assertEqual(knee_region((240, 200), l, l, "R"), (0, 0, 100, 240))
        with self.assertRaises(ValueError):
            knee_region((240, 200), l * 10, r, "L")

    def test_baseline_crop_scale_preprocessing_and_left_flip(self):
        self.assertEqual(patch_width((3560, 4320)), 100)
        self.assertEqual(patch_width((1780, 2160)), 50)
        image = np.arange(120 * 200, dtype=np.uint16).reshape(120, 200)
        processed = preprocess(image)
        lo, hi = np.percentile(image, [5, 99])
        expected = np.clip(image.astype(float), lo, hi) - lo
        expected = expected / expected.max() * 65535
        np.testing.assert_array_equal(processed, expected)
        boxes = sample_boxes((0, 0, 100, 120), 10, 42, "patient_L")
        patches = extract_patches(processed, boxes, True)
        self.assertEqual(patches.shape, (41, 16, 16, 1))
        x0, y0, x1, y1 = boxes[0]
        expected = np.fliplr(cv2.resize(processed[y0:y1, x0:x1], (16, 16), interpolation=cv2.INTER_AREA))
        np.testing.assert_allclose(patches[0, :, :, 0], expected.astype(np.float32))
        # Constant/background patches are retained without any tissue filtering.
        blank = extract_patches(np.zeros_like(processed), boxes, False)
        self.assertEqual(blank.shape[0], 41)
        self.assertEqual(blank.sum(), 0)


class RandomPatchExportTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.reference = self.root / "reference.h5"
        self.shapes = self.root / "shapes.npz"
        self.patients = ["patient_b", "patient_a"]
        self.pixels = np.arange(240 * 200, dtype=np.uint16).reshape(240, 200)
        for pid in self.patients:
            meta = FileMetaDataset()
            meta.TransferSyntaxUID = ExplicitVRLittleEndian
            meta.MediaStorageSOPClassUID = SecondaryCaptureImageStorage
            meta.MediaStorageSOPInstanceUID = generate_uid()
            dicom = FileDataset(str(self.root / f"{pid}.dcm"), {}, file_meta=meta, preamble=b"\0" * 128)
            dicom.SOPClassUID = meta.MediaStorageSOPClassUID
            dicom.SOPInstanceUID = meta.MediaStorageSOPInstanceUID
            dicom.Rows, dicom.Columns = self.pixels.shape
            dicom.SamplesPerPixel = 1
            dicom.PhotometricInterpretation = "MONOCHROME2"
            dicom.BitsAllocated = dicom.BitsStored = 16
            dicom.HighBit = 15
            dicom.PixelRepresentation = 0
            dicom.PixelData = self.pixels.tobytes()
            dicom.save_as(self.root / f"{pid}.dcm", enforce_file_format=True)
        with h5py.File(self.reference, "w") as h:
            h.create_dataset("patient_ids_order", data=np.array(self.patients, dtype=h5py.string_dtype()))
            for pid in self.patients:
                for side in ("L", "R"):
                    g = h.create_group(f"{pid}_{side}")
                    g.create_dataset("kl_grade", data=[2 if side == "L" else 1])
                    g.create_dataset("aux_feature", data=[[0, 1, 2, 3, -999, 1]])
                    g.create_dataset("patches", data=np.ones((41, 16, 16, 1), dtype=np.float32))
                    g.attrs["is_flipped"] = side == "L"
        left = np.array([[[150, 80], [160, 90]]] * 2)
        right = np.array([[[40, 80], [50, 90]]] * 2)
        np.savez(self.shapes, id=self.patients, shapes_L=left, shapes_R=right)

    def tearDown(self):
        self.temp.cleanup()

    def run_export(self, name="random.h5", **kwargs):
        args = dict(reference_h5=self.reference, shapes_npz=self.shapes, image_dir=self.root,
                    seed=42, output=self.root / name, check_data=False, limit_patients=None,
                    preview_dir=None, preview_patients=0)
        args.update(kwargs)
        with contextlib.redirect_stdout(io.StringIO()):
            export(SimpleNamespace(**args))
        return args["output"]

    def test_export_preserves_order_labels_and_actual_pixel_coordinates(self):
        output = self.run_export()
        repeat = self.run_export("repeat.h5")
        self.assertEqual(dataset_manifest(output), dataset_manifest(repeat))
        with h5py.File(output) as h, h5py.File(self.reference) as ref:
            np.testing.assert_array_equal(h["patient_ids_order"][:], ref["patient_ids_order"][:])
            for pid in self.patients:
                for side in ("L", "R"):
                    key = f"{pid}_{side}"
                    for label in ("kl_grade", "aux_feature"):
                        np.testing.assert_array_equal(h[key][label][:], ref[key][label][:])
                    patches = h[key]["patches"][:]
                    self.assertEqual(patches.shape, (41, 16, 16, 1))
                    boxes = h[key]["patch_boxes_xyxy"][:]
                    expected = extract_patches(preprocess(self.pixels), boxes, side == "L")
                    np.testing.assert_array_equal(patches, expected)
        with self.assertRaises(FileExistsError):
            self.run_export()

    def test_subset_sampling_matches_full_export_but_cannot_be_used_for_training(self):
        full = self.run_export()
        subset = self.run_export("subset.h5", limit_patients=1)
        with h5py.File(full) as h, h5py.File(subset) as s:
            np.testing.assert_array_equal(h["patient_b_L/patch_boxes_xyxy"][:], s["patient_b_L/patch_boxes_xyxy"][:])
        with self.assertRaisesRegex(ValueError, "incomplete"):
            dataset_manifest(subset)

    def test_missing_images_fail_before_creating_output(self):
        (self.root / "patient_b.dcm").unlink()
        with self.assertRaisesRegex(ValueError, "Missing DICOMs"):
            self.run_export()
        self.assertFalse((self.root / "random.h5").exists())

    def test_ambiguous_landmarks_use_recorded_opposite_half_fallback(self):
        same = np.array([[[150, 80], [160, 90]]] * 2)
        np.savez(self.shapes, id=self.patients, shapes_L=same, shapes_R=same)
        output = self.run_export()
        with h5py.File(output) as h:
            for pid in self.patients:
                self.assertEqual(h[f"{pid}_L"].attrs["side_assignment"], "oai_convention_fallback")
                self.assertEqual(h[f"{pid}_R"].attrs["side_assignment"], "oai_convention_fallback")
                self.assertTrue(np.all(h[f"{pid}_L/patch_boxes_xyxy"][:, 0] >= 100))
                self.assertTrue(np.all(h[f"{pid}_R/patch_boxes_xyxy"][:, 2] <= 100))

    def test_training_evaluation_provenance_rejects_wrong_seed_and_landmark_models(self):
        output = self.run_export()
        other = self.run_export("other_seed.h5", seed=43)
        models = self.root / "models"
        models.mkdir()
        with self.assertRaisesRegex(ValueError, "no random patch provenance"):
            validate_evaluation_dataset(output, models)
        register_training_dataset(output, models)
        validate_evaluation_dataset(output, models)
        for wrong in (other, self.reference):
            with self.assertRaises(ValueError):
                validate_evaluation_dataset(wrong, models)
            with self.assertRaises(ValueError):
                register_training_dataset(wrong, models)
        old_models = self.root / "old_models"
        old_models.mkdir()
        (old_models / "mean_std_train_patches_fold1.npy").touch()
        with self.assertRaisesRegex(ValueError, "fresh checkpoint"):
            register_training_dataset(output, old_models)


if __name__ == "__main__":
    unittest.main()
