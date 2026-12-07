import unittest
import json
import warnings
from unittest.mock import patch

import torch
import tempfile
from pathlib import Path
import numpy as np
import pandas as pd

import quantus_cam_eval as evaluation


class TinyDenseNet(torch.nn.Module):
    """Small RGB classifier with the feature interface used by DenseNet CAM."""
    def __init__(self, **kwargs):
        super().__init__()
        self.features = torch.nn.Sequential()
        self.features.add_module("conv0", torch.nn.Conv2d(3, 4, 3, padding=1))
        self.features.add_module("norm5", torch.nn.BatchNorm2d(4))
        self.classifier = torch.nn.Linear(4, 5)

    def forward(self, x):
        return self.classifier(self.features(x).relu().mean(dim=(2, 3)))


class DenseNetTests(unittest.TestCase):
    def test_exact_image_ids_across_splits_and_duplicate_rejection(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in ("train/0/123L.png", "test/4/1234_R.png", "val/1/123_R.jpg",
                         "test/0/unrelated.png"):
                path = root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.touch()
            images = evaluation._densenet_image_index(root)
            self.assertEqual(set(images), {"123_L", "1234_R", "123_R"})
            (root / "test/0/123_L.png").touch()
            with self.assertRaisesRegex(ValueError, "Multiple DenseNet images for 123_L"):
                evaluation._densenet_image_index(root)

    def test_rgb_preprocessing_normalization_and_gradients(self):
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "knee.png"
            evaluation.Image.fromarray(np.full((300, 250), 64, dtype=np.uint8)).save(path)
            pixels = evaluation._load_densenet_pixels(path)
        self.assertEqual(pixels.shape, (1, 3, 224, 224))
        np.testing.assert_allclose(pixels, 64 / 255)
        base = TinyDenseNet().eval()
        inputs = torch.as_tensor(pixels).requires_grad_()
        model = evaluation.DenseNetWrapper(base, inputs, 0, *evaluation.DENSENET_STATS)
        torch.testing.assert_close(model(inputs), base((inputs - .5) / .5))
        model(inputs).sum().backward()
        self.assertGreater(inputs.grad.abs().sum().item(), 0)

    def test_densenet_cam_failure_releases_hooks(self):
        base = TinyDenseNet().eval()
        pixels = torch.rand(1, 3, 32, 32)
        model = evaluation.DenseNetWrapper(base, pixels, 0, *evaluation.DENSENET_STATS)
        with patch.object(base.classifier, "forward", side_effect=RuntimeError("head failure")):
            with self.assertRaisesRegex(RuntimeError, "head failure"):
                evaluation.densenet_gradcam_explainer(model, pixels, [0], device="cpu")
        self.assertFalse(any(m._forward_hooks for m in base.modules()))


class MetricRankingTests(unittest.TestCase):
    def test_signed_faithfulness_and_metric_directions(self):
        scores = pd.DataFrame({
            "Faithfulness": [-0.9, 0.1, 0.5],
            "Complexity": [0.8, 0.2, 0.5],
            "Randomisation": [0.0, 0.3, 0.9],
            "Robustness": [0.0, 0.2, 0.3],
        })
        ranks = evaluation._rank_metric_scores(scores)
        self.assertEqual(ranks["Faithfulness"].tolist(), [1, 2, 3])
        self.assertEqual(ranks["Complexity"].tolist(), [3, 1, 2])
        self.assertEqual(ranks["Randomisation"].tolist(), [3, 2, 1])
        self.assertEqual(ranks["Robustness"].tolist(), [3, 2, 1])

    def test_missing_scores_plot_below_valid_scores(self):
        scores = pd.DataFrame({
            "Faithfulness": [np.nan, -0.5, 0.5],
            "Robustness": [0.0, np.inf, -np.inf],
            "Randomisation": [np.nan, np.nan, np.nan],
        })
        original = scores.copy()
        ranks = evaluation._rank_metric_scores(scores)
        self.assertTrue(np.isnan(ranks.loc[0, "Faithfulness"]))
        plotted = ranks.fillna(0.0)
        self.assertEqual(plotted["Faithfulness"].tolist(), [0, 1, 2])
        self.assertEqual(plotted["Robustness"].tolist(), [1, 0, 0])
        self.assertEqual(plotted["Randomisation"].tolist(), [0, 0, 0])
        pd.testing.assert_frame_equal(scores, original)

    def test_tied_zero_sensitivity_is_best(self):
        scores = pd.DataFrame({"Robustness": [0.0, 0.0, 0.2]})
        ranks = evaluation._rank_metric_scores(scores)
        self.assertEqual(ranks["Robustness"].tolist(), [2.5, 2.5, 1.0])



class LegacyCompatibilityTests(unittest.TestCase):
    def test_single_class_prediction_is_scalar_and_rejects_multiple_samples(self):
        class Model:
            def shape_input(self, x, shape, channel_first=True):
                return x

            def predict(self, x):
                return np.array([[.1, .9]])

        model = Model()
        self.assertEqual(evaluation._class_prediction(model, np.zeros((1, 16, 16)), np.array([1])), .9)
        model.predict = lambda x: np.zeros((2, 5))
        with self.assertRaises(ValueError):
            evaluation._class_prediction(model, np.zeros((1, 16, 16)), 0)

    def test_perturbation_warning_only_for_unchanged_input(self):
        x = np.zeros((1, 16, 16))
        with warnings.catch_warnings(record=True) as captured:
            warnings.simplefilter("always")
            evaluation._checked_perturbation(lambda arr: arr + 1, x)
        self.assertEqual(captured, [])
        with self.assertWarnsRegex(RuntimeWarning, "left the input unchanged"):
            evaluation._checked_perturbation(lambda arr: arr.copy(), x)

    def test_legacy_evaluation_preserves_white_baseline(self):
        from types import SimpleNamespace

        class Model:
            def shape_input(self, x, shape, channel_first=True):
                return x

            def predict(self, x):
                return np.array([[x.sum(), 0.]])

        calls = []
        def perturb(arr, indices, indexed_axes, **kwargs):
            calls.append(kwargs)
            result = arr.copy()
            result.reshape(-1)[indices] = kwargs["perturb_baseline"]
            return result
        metric = SimpleNamespace(nr_runs=3, subset_size=25, a_axes=(1, 2),
                                 perturb_func=perturb, perturb_func_kwargs={"perturb_baseline": 1.0},
                                 similarity_func=evaluation._safe_pearson)
        x = np.linspace(0, .9, 256).reshape(1, 16, 16)
        score = evaluation.CompatibleFaithfulnessCorrelation.evaluate_instance(metric, Model(), x, 0, x)
        self.assertTrue(np.isfinite(score))
        self.assertEqual(calls, [{"perturb_baseline": 1.0}] * 3)


class EvaluationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        from model import CompleteMILModel_MultiTask_imedslab
        torch.manual_seed(7)
        cls.mil = CompleteMILModel_MultiTask_imedslab(128, {"kl": 5}).eval()
        cls.knee = evaluation.KneeNet(bw=2).eval()

    def test_kl_only_checkpoint_loads_and_preserves_full_bag_predictions(self):
        original = evaluation.CompleteMILModel(128, 5, "attention").eval()
        bag = torch.rand(3, 1, 16, 16)
        candidates = torch.rand(2, 1, 16, 16)
        candidates[0] = bag[1]
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "kl.pth"
            torch.save(original.state_dict(), checkpoint)
            with patch.object(evaluation, "device", torch.device("cpu")):
                loaded = evaluation._load_mil_model(checkpoint)
        self.assertIsInstance(loaded, evaluation.CompleteMILModel)
        wrapper = evaluation.ContextMILWrapper(loaded, bag, 1, .4, .2)
        replaced_bags = []
        for candidate in candidates:
            replaced = bag.clone()
            replaced[1] = candidate
            replaced_bags.append((replaced - .4) / .2)
        torch.testing.assert_close(wrapper(candidates), original(replaced_bags)[0])
        attribution = evaluation.ours_cam_explainer(wrapper, candidates[:1], [0], device="cpu")
        self.assertEqual(attribution.shape, (1, 16, 16))
        self.assertTrue(np.isfinite(attribution).all())

    def test_mil_matches_full_bag_for_original_and_perturbed_patches(self):
        bag = torch.rand(3, 1, 16, 16)
        candidates = torch.rand(2, 1, 16, 16)
        candidates[0] = bag[1]
        model = evaluation.ContextMILWrapper(self.mil, bag, 1, .4, .2)
        full_bags = []
        for x in candidates:
            replaced = bag.clone()
            replaced[1] = x
            full_bags.append((replaced - .4) / .2)
        expected = self.mil(full_bags)[0]["kl"]
        torch.testing.assert_close(model(candidates), expected)
        candidates.requires_grad_()
        model(candidates).sum().backward()
        self.assertGreater(candidates.grad.abs().sum().item(), 0)

    def test_tiulpin_matches_real_pair_and_hooks_fire_once(self):
        pair = torch.rand(2, 1, 128, 128)
        for index in (0, 1):
            model = evaluation.ContextTiulpinWrapper(self.knee, pair, index, .3, .2)
            active = torch.rand(2, 1, 128, 128)
            active[0] = pair[index]
            other = ((pair[1-index:2-index] - .3) / .2).expand(2, -1, -1, -1)
            normal = (active - .3) / .2
            expected = self.knee(normal, other) if index == 0 else self.knee(other, normal)
            calls = []
            hook = self.knee.branch.register_forward_hook(lambda *args: calls.append(1))
            actual = model(active)
            hook.remove()
            self.assertEqual(len(calls), 1)
            torch.testing.assert_close(actual, expected)

    def test_paired_aggregation_excludes_failures_for_every_method(self):
        accum = {"a": {m: [1., 100., np.inf] for m in evaluation.METRIC_NAMES},
                 "b": {m: [2., np.nan, 3.] for m in evaluation.METRIC_NAMES}}
        scores, counts = evaluation._paired_aggregate(accum)
        for m in evaluation.METRIC_NAMES:
            self.assertEqual(scores["a"][m], 1.)
            self.assertEqual(scores["b"][m], 2.)
            self.assertEqual(counts[m], 1)

    def test_callbacks_support_quantus_batches_and_undefined_values(self):
        a = np.arange(256.).reshape(1, -1) / 255
        np.testing.assert_allclose(evaluation._patched_ssim(a, a, batched=True), [1.])
        np.testing.assert_allclose(evaluation._safe_pearson(a, a, batched=True), [1.])
        self.assertTrue(np.isnan(evaluation._safe_pearson(a[0], np.ones(256))))

    def test_missing_assets_and_invalid_stats_fail(self):
        with self.assertRaises(FileNotFoundError):
            evaluation._required_path("models/does-not-exist.pth")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "stats.npy"
            np.save(path, [.5, 0.])
            with self.assertRaises(ValueError):
                evaluation._load_stats(path)
            np.save(path, [.4, .2])
            np.testing.assert_allclose(evaluation._load_stats(path), [.4, .2])

    def test_cam_and_all_quantus_metrics(self):
        bag = torch.rand(3, 1, 16, 16)
        model = evaluation.ContextMILWrapper(self.mil, bag, 0, .4, .2)
        x, y = bag[:1].numpy(), np.array([0])
        a = evaluation.ours_cam_explainer(model, x, y, device="cpu")
        self.assertEqual(a.shape, (1, 16, 16))
        for name, metric in evaluation._build_metrics(16).items():
            with self.subTest(metric=name):
                if name == "Faithfulness":
                    metric.nr_runs = 3
                if name == "Robustness":
                    metric.nr_samples = 2
                score = metric(model=model, x_batch=x, y_batch=y, a_batch=a.copy(),
                               channel_first=True, device="cpu", softmax=True,
                               explain_func=evaluation.ours_cam_explainer,
                               explain_func_kwargs={"device": "cpu"})
                self.assertEqual(np.asarray(score).size, 1)
                self.assertTrue(np.isfinite(score).all(), (name, score))
        self.assertFalse(any(m._forward_hooks for m in self.mil.modules()))

    def test_tiulpin_cam_both_sides(self):
        pair = torch.rand(2, 1, 128, 128)
        for index in (0, 1):
            model = evaluation.ContextTiulpinWrapper(self.knee, pair, index, .3, .2)
            result = evaluation.tiulpin_gradcam_explainer(model, pair[index:index+1], [0], device="cpu")
            self.assertEqual(result.shape, (1, 128, 128))
            self.assertTrue(np.isfinite(result).all())
        self.assertFalse(any(m._forward_hooks for m in self.knee.modules()))

    def test_main_writes_matched_scores_counts_and_plot(self):
        from PIL import Image
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            stats = directory / "stats.npy"
            np.save(stats, [.4, .2])
            checkpoint = directory / "knee.pth"
            torch.save(self.knee.state_dict(), checkpoint)
            dense_checkpoint = directory / "dense.ckpt"
            torch.save(TinyDenseNet().state_dict(), dense_checkpoint)
            image = directory / "knee.png"
            Image.fromarray(np.random.default_rng(7).integers(0, 256, (300, 300), dtype=np.uint8)).save(image)
            args = ["--ours-stats", str(stats), "--oarsi-stats", str(stats),
                    "--tiulpin-stats", str(stats), "--ours-model", str(checkpoint),
                    "--oarsi-model", str(checkpoint), "--tiulpin-model", str(checkpoint),
                    "--densenet-model", str(dense_checkpoint),
                    "--h5-file", str(stats), "--output-dir", str(directory), "--folds", "1",
                    "--max-samples", "1"]
            patches = np.random.default_rng(2).uniform(0, 65535, (1, 16, 16, 1)).astype(np.float32)
            build_metrics = evaluation._build_metrics
            def fast_metrics(*args, **kwargs):
                metrics = build_metrics(*args, **kwargs)
                metrics["Faithfulness"].nr_runs = 3
                metrics["Robustness"].nr_samples = 1
                return metrics
            with patch.object(evaluation, "find_common_samples", return_value=[("0", "L", "0_L"), ("1", "L", "1_L")]), \
                 patch.object(evaluation, "_densenet_image_index", return_value={"1_L": str(image)}), \
                 patch.object(evaluation, "densenet161_model", side_effect=TinyDenseNet), \
                 patch.object(evaluation, "load_our_sample", return_value=(patches, 0)), \
                 patch.object(evaluation, "find_tiulpin_image", return_value=str(image)), \
                 patch.object(evaluation, "_load_mil_model", return_value=self.mil), \
                 patch.object(evaluation, "KneeNet", return_value=self.knee), \
                 patch.object(evaluation, "_build_metrics", side_effect=fast_metrics):
                accum = evaluation.main(args)
            self.assertEqual(list(accum), [1])
            self.assertEqual(len(accum[1]), 4)
            rows = pd.read_csv(directory / "quantus_cam_patch_scores.csv")
            self.assertEqual(len(rows), 20)
            self.assertEqual(rows["sample"].unique().tolist(), ["1_L"])
            self.assertEqual(rows.fold.unique().tolist(), [1])
            self.assertTrue(rows.error.isna().all(), rows.dropna(subset=["error"]).to_string())
            counts = pd.read_csv(directory / "quantus_cam_counts.csv")
            self.assertEqual(counts.matched_sample_evaluations.tolist(), [1, 1, 1, 1])
            self.assertEqual(counts.matched_folds.tolist(), [1, 1, 1, 1])
            self.assertTrue((directory / "quantus_cam_radar.png").is_file())
            self.assertTrue((directory / "quantus_cam_run.json").is_file())

    def test_ensemble_failure_restores_ablation_layer_and_hooks(self):
        from pytorch_grad_cam import AblationCAM
        bag = torch.rand(2, 1, 16, 16)
        model = evaluation.ContextMILWrapper(self.mil, bag, 0, .4, .2)
        original = self.mil.patch_feature_extractor.conv_block3[0]
        def fail(cam, *args, **kwargs):
            self.mil.patch_feature_extractor.conv_block3[0] = torch.nn.Identity()
            original.register_forward_hook(lambda *args: None)
            raise RuntimeError("ablation failure")
        with patch.object(AblationCAM, "get_cam_weights", fail):
            with self.assertRaisesRegex(RuntimeError, "ablation failure"):
                evaluation.ours_cam_explainer(model, bag[:1], [0], device="cpu")
        self.assertIs(self.mil.patch_feature_extractor.conv_block3[0], original)
        self.assertFalse(any(m._forward_hooks for m in self.mil.modules()))


class FoldEvaluationTests(unittest.TestCase):
    def test_summary_only_uses_saved_folds_and_preserves_original_results(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            originals = {}
            for fold in range(1, 6):
                fold_dir = directory / f"fold_{fold}"
                fold_dir.mkdir()
                scores = pd.DataFrame(float(fold - 3), index=evaluation.METHOD_NAMES,
                                      columns=evaluation.METRIC_NAMES)
                path = fold_dir / "quantus_cam_scores.csv"
                scores.to_csv(path)
                originals[path] = path.read_bytes()
            mean_path = directory / "quantus_cam_scores.csv"
            mean_path.write_text("original mean scores\n")
            originals[mean_path] = mean_path.read_bytes()
            with patch.object(evaluation, "_evaluate_fold") as evaluate, \
                 patch.object(evaluation, "_load_mil_model") as load_model, \
                 patch.object(evaluation, "find_common_samples") as find_samples:
                evaluation.main(["--summarize-only", "--output-dir", str(directory)])
                evaluate.assert_not_called()
                load_model.assert_not_called()
                find_samples.assert_not_called()
            summary = pd.read_csv(directory / "quantus_cam_summary.csv")
            self.assertEqual(len(summary), 16)
            np.testing.assert_allclose(summary["mean"], 0.)
            np.testing.assert_allclose(summary["std"], np.sqrt(2.5))
            self.assertTrue((summary.n_folds == 5).all())
            self.assertTrue((summary.std_ddof == 1).all())
            formatted = pd.read_csv(directory / "quantus_cam_scores_mean_std.csv", index_col=0)
            self.assertTrue((formatted == "0.000000 ± 1.581139").all().all())
            for path, content in originals.items():
                self.assertEqual(path.read_bytes(), content)

    def test_summary_does_not_drop_missing_folds_or_invent_single_fold_deviation(self):
        scores = {fold: {method: {metric: float(fold) for metric in evaluation.METRIC_NAMES}
                         for method in evaluation.METHOD_NAMES} for fold in range(1, 6)}
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            method = evaluation.METHOD_NAMES[0]
            scores[5][method]["Faithfulness"] = np.nan
            evaluation._save_fold_summary(scores, directory)
            summary = pd.read_csv(directory / "quantus_cam_summary.csv").set_index(["method", "metric"])
            failed = summary.loc[(method, "Faithfulness")]
            self.assertTrue(np.isnan(failed["mean"]))
            self.assertTrue(np.isnan(failed["std"]))
            self.assertEqual(failed.n_folds, 4)
            self.assertAlmostEqual(summary.loc[(method, "Complexity"), "std"], np.sqrt(2.5))
            evaluation._save_fold_summary({1: scores[1]}, directory)
            single = pd.read_csv(directory / "quantus_cam_summary.csv")
            self.assertTrue(single["std"].isna().all())
            self.assertTrue((single["mean"] == 1.).all())

    def test_summary_only_rejects_missing_fold_before_writing_summary(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            with self.assertRaises(FileNotFoundError):
                evaluation.main(["--summarize-only", "--output-dir", str(directory)])
            self.assertFalse((directory / "quantus_cam_summary.csv").exists())

    def test_no_arguments_selects_all_methods_and_five_folds_with_training_stats(self):
        args = evaluation._parse_args([])
        self.assertEqual(args.folds, [1, 2, 3, 4, 5])
        self.assertEqual(args.ours_model, evaluation.OURS_MODEL_PATTERN)
        self.assertEqual(args.oarsi_model, evaluation.OURS_OARSI_MODEL_PATTERN)
        self.assertEqual(args.tiulpin_model, evaluation.TIULPIN_MODEL_PATTERN)
        self.assertEqual(args.densenet_model, evaluation.DENSENET_MODEL_PATTERN)
        self.assertEqual(args.densenet_data_root, evaluation.DENSENET_DATA_ROOT)
        self.assertEqual(args.ours_stats, evaluation.OURS_STATS_PATH)
        self.assertEqual(args.oarsi_stats, evaluation.OURS_OARSI_STATS_PATH)
        self.assertEqual(args.tiulpin_stats, evaluation.TIULPIN_STATS_PATH)

    def test_equal_fold_average_preserves_signed_scores_and_requires_all_folds(self):
        fold_scores = {
            fold: {method: {metric: float(fold - 3) for metric in evaluation.METRIC_NAMES}
                   for method in evaluation.METHOD_NAMES}
            for fold in range(1, 6)
        }
        averages, counts = evaluation._average_fold_scores(fold_scores)
        for method in evaluation.METHOD_NAMES:
            self.assertEqual(averages[method]["Faithfulness"], 0.)
        self.assertEqual(counts["Faithfulness"], 5)
        fold_scores[5][evaluation.METHOD_NAMES[0]]["Faithfulness"] = np.nan
        averages, counts = evaluation._average_fold_scores(fold_scores)
        self.assertTrue(np.isnan(averages[evaluation.METHOD_NAMES[0]]["Faithfulness"]))
        self.assertEqual(counts["Faithfulness"], 4)
        self.assertEqual(averages[evaluation.METHOD_NAMES[0]]["Robustness"], 0.)

    def test_missing_fold_fails_before_evaluation(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            for fold in range(1, 5):
                (directory / f"best_model_avg_kappa_fold{fold}.pth").touch()
                (directory / f"fold_{fold}_best.pth").touch()
                (directory / f"best_model_fold{fold}.ckpt").touch()
            args = ["--ours-stats", "unused.npy", "--oarsi-stats", "unused.npy",
                    "--tiulpin-stats", "unused.npy", "--ours-model", str(directory),
                    "--oarsi-model", str(directory), "--tiulpin-model", str(directory),
                    "--densenet-model", str(directory)]
            with patch.object(evaluation, "_evaluate_fold") as run_fold:
                with self.assertRaisesRegex(FileNotFoundError, "fold5"):
                    evaluation.main(args)
                run_fold.assert_not_called()

    def test_single_checkpoint_cannot_be_reused_as_five_folds(self):
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "single.pth"
            checkpoint.touch()
            args = ["--ours-stats", "unused.npy", "--oarsi-stats", "unused.npy",
                    "--tiulpin-stats", "unused.npy", "--ours-model", str(checkpoint),
                    "--oarsi-model", str(checkpoint), "--tiulpin-model", str(checkpoint),
                    "--densenet-model", str(checkpoint)]
            with self.assertRaisesRegex(ValueError, "distinct checkpoint"):
                evaluation.main(args)

    def test_five_folds_load_models_and_write_correct_averages(self):
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            folders = [directory / name for name in ("ours_KL", "ours_KL_OARSI", "tiulpin", "densenet")]
            for folder in folders:
                folder.mkdir()
            for fold in range(1, 6):
                torch.manual_seed(fold)
                kl = evaluation.CompleteMILModel(128, 5).eval()
                multitask = evaluation.CompleteMILModel_MultiTask_imedslab(
                    128, {"kl": 5, "jsnm": 4, "jsnl": 4, "osfm": 4,
                          "ostm": 4, "ostl": 4, "osfl": 4}).eval()
                knee = evaluation.KneeNet(bw=32, drop=.2).eval()
                dense = TinyDenseNet().eval()
                for model, head, folder, filename in (
                    (kl, kl.classifier, folders[0], f"best_model_avg_kappa_fold{fold}.pth"),
                    (multitask, multitask.oai_heads.head_0, folders[1], f"best_model_avg_kappa_fold{fold}.pth"),
                    (knee, knee.final[1], folders[2], f"fold_{fold}_best.pth"),
                    (dense, dense.classifier, folders[3], f"best_model_fold{fold}.ckpt"),
                ):
                    with torch.no_grad():
                        head.bias[0] = fold
                    torch.save(model.state_dict(), folder / filename)
                np.save(directory / f"stats_{fold}.npy", [.1 * fold, .2])
            image = directory / "knee.png"
            evaluation.Image.fromarray(
                np.random.default_rng(7).integers(0, 256, (300, 300), dtype=np.uint8)).save(image)
            patches = np.random.default_rng(2).uniform(0, 65535, (2, 16, 16, 1)).astype(np.float32)
            stats = str(directory / "stats_{fold}.npy")
            output = directory / "results"
            args = ["--ours-stats", stats, "--oarsi-stats", stats, "--tiulpin-stats", stats,
                    "--ours-model", str(folders[0]), "--oarsi-model", str(folders[1]),
                    "--tiulpin-model", str(folders[2]), "--densenet-model", str(folders[3]),
                    "--h5-file", str(image),
                    "--output-dir", str(output)]

            def explain(model, inputs, targets, **kwargs):
                return np.ones((len(inputs), *inputs.shape[-2:]))

            def probe_metric(model, x_batch, **kwargs):
                with torch.no_grad():
                    return [model(torch.as_tensor(x_batch)).softmax(dim=1)[0, 0].item()]

            with patch.object(evaluation, "device", torch.device("cpu")), \
                 patch.object(evaluation, "_densenet_image_index", return_value={"1_L": str(image)}), \
                 patch.object(evaluation, "densenet161_model", side_effect=TinyDenseNet), \
                 patch.object(evaluation, "find_common_samples", return_value=[("1", "L", "1_L")]), \
                 patch.object(evaluation, "load_our_sample", return_value=(patches, 0)), \
                 patch.object(evaluation, "find_tiulpin_image", return_value=str(image)), \
                 patch.object(evaluation, "ours_cam_explainer", side_effect=explain), \
                 patch.object(evaluation, "tiulpin_gradcam_explainer", side_effect=explain), \
                 patch.object(evaluation, "densenet_gradcam_explainer", side_effect=explain), \
                 patch.object(evaluation, "_build_metrics", side_effect=lambda **kwargs: {
                     name: probe_metric for name in evaluation.METRIC_NAMES}), \
                 patch.object(evaluation, "_load_mil_model", wraps=evaluation._load_mil_model) as load_model:
                accum = evaluation.main(args)
            self.assertEqual(list(accum), [1, 2, 3, 4, 5])
            self.assertEqual(load_model.call_count, 10)
            self.assertEqual(len({call.args[0] for call in load_model.call_args_list}), 10)
            per_fold = pd.read_csv(output / "quantus_cam_fold_scores.csv")
            averages = pd.read_csv(output / "quantus_cam_scores.csv", index_col=0)
            expected = per_fold.groupby("method")[list(evaluation.METRIC_NAMES)].mean()
            pd.testing.assert_frame_equal(averages.sort_index(), expected.sort_index(), check_names=False)
            summary = pd.read_csv(output / "quantus_cam_summary.csv").set_index(["method", "metric"])
            expected_std = per_fold.groupby("method")[list(evaluation.METRIC_NAMES)].std(ddof=1)
            for method in evaluation.METHOD_NAMES:
                for metric in evaluation.METRIC_NAMES:
                    self.assertAlmostEqual(summary.loc[(method, metric), "mean"], expected.loc[method, metric])
                    self.assertAlmostEqual(summary.loc[(method, metric), "std"], expected_std.loc[method, metric])
            self.assertEqual(len(per_fold), 20)
            self.assertTrue((per_fold.groupby("method").Complexity.nunique() == 5).all())
            rows = pd.read_csv(output / "quantus_cam_patch_scores.csv")
            self.assertEqual(len(rows), 140)
            self.assertTrue(rows.error.isna().all())
            self.assertEqual(rows.groupby("fold").size().tolist(), [28] * 5)
            counts = pd.read_csv(output / "quantus_cam_counts.csv")
            self.assertEqual(counts.matched_folds.tolist(), [5] * 4)
            self.assertEqual(counts.matched_sample_evaluations.tolist(), [5] * 4)
            for fold in range(1, 6):
                fold_dir = output / f"fold_{fold}"
                self.assertTrue((fold_dir / "quantus_cam_scores.csv").is_file())
                self.assertTrue((fold_dir / "quantus_cam_counts.csv").is_file())
                self.assertTrue((fold_dir / "quantus_cam_patch_scores.csv").is_file())
            metadata = json.loads((output / "quantus_cam_run.json").read_text())
            self.assertEqual([f["fold"] for f in metadata["folds"]], [1, 2, 3, 4, 5])
            for fold in metadata["folds"]:
                self.assertAlmostEqual(fold["normalization"][evaluation.METHOD_NAMES[0]]["mean"],
                                       .1 * fold["fold"], places=6)
                self.assertEqual(fold["normalization"][evaluation.METHOD_NAMES[3]]["mean"], [.5] * 3)
                self.assertTrue(fold["checkpoints"][evaluation.METHOD_NAMES[3]].endswith(
                    f"best_model_fold{fold['fold']}.ckpt"))
            self.assertTrue((output / "quantus_cam_radar.png").is_file())


if __name__ == "__main__":
    unittest.main()
