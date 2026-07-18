from __future__ import annotations

import unittest

from scripts.evaluate_rag import EvaluationOutcome, calculate_metrics


class EvaluationMetricTests(unittest.TestCase):
    def test_metrics_expose_expected_numerators_and_denominators(self) -> None:
        outcomes = [
            *[
                EvaluationOutcome(
                    should_refuse=False,
                    refused=index == 8,
                    first_rank_hit=index < 8,
                    top_k_hit=index < 8,
                    source_hit=index < 8,
                    keyword_coverage=1.0 if index < 8 else 0.0,
                )
                for index in range(9)
            ],
            EvaluationOutcome(should_refuse=True, refused=True),
        ]

        metrics = calculate_metrics(outcomes)

        self.assertEqual((metrics["Retrieval Hit Rate"].numerator, metrics["Retrieval Hit Rate"].denominator), (8, 9))
        self.assertEqual((metrics["Top-K Hit Rate"].numerator, metrics["Top-K Hit Rate"].denominator), (8, 9))
        self.assertEqual((metrics["Refusal Accuracy"].numerator, metrics["Refusal Accuracy"].denominator), (1, 1))
        self.assertEqual((metrics["Decision Accuracy"].numerator, metrics["Decision Accuracy"].denominator), (9, 10))
        self.assertEqual(metrics["Keyword Coverage"].decimal_value, 8 / 9)

    def test_no_answerable_cases_return_na_for_answer_metrics(self) -> None:
        metrics = calculate_metrics([EvaluationOutcome(should_refuse=True, refused=True)])

        self.assertIsNone(metrics["Retrieval Hit Rate"].decimal_value)
        self.assertEqual(metrics["Retrieval Hit Rate"].format_line("Retrieval Hit Rate"), "Retrieval Hit Rate: 0/0 = N/A")
        self.assertIsNone(metrics["Keyword Coverage"].decimal_value)
        self.assertEqual(metrics["Refusal Accuracy"].decimal_value, 1.0)

    def test_no_refusal_cases_return_na_for_refusal_metric(self) -> None:
        metrics = calculate_metrics([EvaluationOutcome(should_refuse=False, refused=False)])

        self.assertIsNone(metrics["Refusal Accuracy"].decimal_value)
        self.assertEqual(metrics["Refusal Accuracy"].format_line("Refusal Accuracy"), "Refusal Accuracy: 0/0 = N/A")
        self.assertEqual(metrics["Decision Accuracy"].decimal_value, 1.0)


if __name__ == "__main__":
    unittest.main()
