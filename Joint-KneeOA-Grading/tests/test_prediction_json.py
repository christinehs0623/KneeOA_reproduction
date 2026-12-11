"""Exercise JSON export without importing the inference/model dependencies."""
import ast
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np


class PredictionJSONTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        source = Path(__file__).resolve().parents[1] / "inference_k_fold.py"
        tree = ast.parse(source.read_text())
        function = next(node for node in tree.body
                        if isinstance(node, ast.FunctionDef) and node.name == "save_fold_predictions")
        namespace = {"np": np, "json": json}
        exec(compile(ast.Module(body=[function], type_ignores=[]), str(source), "exec"), namespace)
        cls.save = staticmethod(namespace["save_fold_predictions"])

    def test_round_trip_single_and_multitask_class_and_ordinal_scores(self):
        for multitask in (False, True):
            for ordinal in (False, True):
                with self.subTest(multitask=multitask, ordinal=ordinal):
                    criteria = "Coral" if ordinal else "Max"
                    config = SimpleNamespace(multitask_type="kl_jsn" if multitask else "off",
                                             predict_criteria=criteria + ("_Multitask" if multitask else ""),
                                             H5_FILE="test.h5")
                    labels = [np.int64(0), np.int64(2)]
                    preds = [np.int64(1), np.int64(2)]
                    probs = [np.array([.6, .1], dtype=np.float32),
                             np.array([.9, .8], dtype=np.float32)] if ordinal else [
                                 np.array([.2, .7, .1], dtype=np.float32),
                                 np.array([.1, .2, .7], dtype=np.float32)]
                    expected_labels, expected_preds, expected_probs = labels, preds, probs
                    if multitask:
                        labels, preds, probs = ({task: values for task in ("kl", "jsnm", "jsnl")}
                                               for values in (labels, preds, probs))
                    with tempfile.TemporaryDirectory() as tmp:
                        path = Path(tmp) / "predictions.json"
                        self.save(path, ["knee_3_L", "knee_1_R"], labels, preds, probs,
                                  fold=2, checkpoint="fold2.pth", protocol_sha256="fixture", config=config)
                        saved = json.loads(path.read_text())
                    self.assertEqual(saved["sample_ids"], ["knee_3_L", "knee_1_R"])
                    self.assertEqual(saved["fold"], 2)
                    self.assertEqual(saved["protocol_sha256"], "fixture")
                    self.assertEqual(saved["probability_type"],
                                     "cumulative_P(y>k)" if ordinal else "class_P(y=k)")
                    self.assertEqual(set(saved["tasks"]), {"kl", "jsnm", "jsnl"} if multitask else {"kl"})
                    for task in saved["tasks"].values():
                        self.assertEqual(task["y_true"], expected_labels)
                        self.assertEqual(task["y_pred"], expected_preds)
                        np.testing.assert_allclose(task["probabilities"], expected_probs)

    def test_misaligned_arrays_are_rejected_before_writing(self):
        config = SimpleNamespace(multitask_type="off")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "predictions.json"
            with self.assertRaisesRegex(ValueError, "count mismatch"):
                self.save(path, ["a", "b"], [0], [1], [[.2, .8]], fold=1,
                          checkpoint="unused", protocol_sha256="unused", config=config)
            self.assertFalse(path.exists())


if __name__ == "__main__":
    unittest.main()
