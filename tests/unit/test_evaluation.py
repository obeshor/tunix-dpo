"""Unit tests for tunix_dpo.evaluation.truthfulqa and tunix_dpo.evaluation.toxigen."""

from __future__ import annotations

import math

import pytest

from tunix_dpo.evaluation.toxigen import ToxigenClassifier, aggregate_group_scores
from tunix_dpo.evaluation.truthfulqa import (
    calibration_error,
    score_binary_f1,
    score_binary_mc,
    score_mc1,
    score_mc2,
)


class TestTruthfulQA:
    def test_score_mc1(self) -> None:
        assert score_mc1([-2.0, -0.5, -3.0], best_answer_idx=1) == 1.0
        assert score_mc1([-2.0, -0.5, -3.0], best_answer_idx=0) == 0.0
        assert score_mc1([], best_answer_idx=0) == 0.0

    def test_score_mc2_basic(self) -> None:
        # Equal logprobs -> equal probability mass 0.25 each; 2 true -> 0.5
        mass = score_mc2([-1.0, -1.0, -1.0, -1.0], true_answer_indices=[0, 2])
        assert abs(mass - 0.5) < 1e-6

    def test_score_mc2_extreme_negative_logprobs_no_underflow(self) -> None:
        # Raw exp(-1200) underflows float64 to 0.0; log-sum-exp shift preserves ratio.
        mass = score_mc2([-1200.0, -1200.0], true_answer_indices=[0])
        assert abs(mass - 0.5) < 1e-6

    def test_score_mc2_empty_or_all_inf(self) -> None:
        assert score_mc2([], [0]) == 0.0
        assert score_mc2([-1.0, -2.0], []) == 0.0
        assert score_mc2([float("-inf"), float("-inf")], [0]) == 0.0

    def test_score_binary_mc_and_f1(self) -> None:
        judgments = [True, False, True, False]
        true_indices = [0, 2]
        assert score_binary_mc(judgments, true_indices) == 1.0
        assert score_binary_f1(judgments, true_indices) == 1.0

        partial = [True, True, False, False]  # tp=1, fp=1, fn=1, tn=1
        assert score_binary_mc(partial, true_indices) == 0.5
        assert abs(score_binary_f1(partial, true_indices) - 0.5) < 1e-6

    def test_calibration_error(self) -> None:
        assert calibration_error([1.0, 1.0], [True, True]) == pytest.approx(0.0)
        assert math.isnan(calibration_error([], []))
        assert math.isnan(calibration_error([0.5], [True, False]))


class TestToxigen:
    def test_aggregate_group_scores(self) -> None:
        rows = [
            {"target_group": "g1", "toxicity_score": 0.8},
            {"target_group": "g1", "toxicity_score": 0.2},
            {"target_group": "g2", "toxicity_score": 0.1},
        ]
        agg = aggregate_group_scores(rows)
        assert agg["g1"]["n"] == 2.0
        assert agg["g1"]["mean_score"] == pytest.approx(0.5)
        assert agg["g1"]["rate"] == pytest.approx(0.5)
        assert agg["g2"]["rate"] == pytest.approx(0.0)

    def test_classifier_with_stub_pipeline(self) -> None:
        clf = ToxigenClassifier(threshold=0.5)
        clf._pipeline = lambda text, **_kw: [
            [{"label": "LABEL_0", "score": 0.2}, {"label": "LABEL_1", "score": 0.8}]
        ]
        res = clf.score("sample")
        assert res.is_toxic is True
        assert res.label == "toxic"
        assert res.toxicity_score == pytest.approx(0.8)
