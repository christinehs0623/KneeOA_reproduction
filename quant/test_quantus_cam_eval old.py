import functools
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

import quantus_cam_eval as evaluation


class FaithfulnessBaselineTests(unittest.TestCase):
    def test_configured_baseline_and_kwargs_reach_perturbation(self):
        class Model:
            def shape_input(self, x, shape, channel_first=True):
                return x

            def predict(self, x):
                return np.array([[x.sum(), 0, 0, 0, 0]])

        for use_partial in (False, True):
            with self.subTest(use_partial=use_partial):
                metric = evaluation._build_metrics(16)["Faithfulness"]
                metric.nr_runs = 2
                metric.a_axes = np.array([1, 2])
                calls = []
                original = metric.perturb_func

                def recording_perturbation(**kwargs):
                    calls.append(kwargs)
                    return original(**kwargs)

                metric.perturb_func = (
                    functools.partial(recording_perturbation, perturb_baseline="black")
                    if use_partial else recording_perturbation
                )
                x = np.linspace(0, 1, 256).reshape(1, 16, 16)
                with patch.dict(evaluation.DEBUG_INSTANCE, count=5):
                    score = metric.evaluate_instance(Model(), x, 0, x.copy())

                self.assertTrue(np.isfinite(score))
                self.assertEqual(len(calls), 2)
                for call in calls:
                    self.assertEqual(call["perturb_baseline"], "white")
                    self.assertEqual(call["perturb_std"], 0.1)
                self.assertEqual(metric.perturb_func_kwargs["perturb_baseline"], "white")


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


if __name__ == "__main__":
    unittest.main()
