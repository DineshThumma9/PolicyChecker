import json
import unittest
from pathlib import Path

from checker import check_answer


class CheckerTests(unittest.TestCase):
    def test_examples(self):
        examples = json.loads(Path(__file__).with_name("examples.json").read_text(encoding="utf-8"))
        for case in examples:
            with self.subTest(case=case["name"]):
                results = check_answer(case["reference"], case["answer"])
                self.assertEqual([result.verdict for result in results], case["expected"])
                for result in results:
                    self.assertTrue(result.reason)
                    if result.verdict in {"supported", "partial"}:
                        self.assertIn(result.evidence, case["reference"])

    def test_number_and_polarity_mismatches_override_overlap(self):
        cases = [
            ("Customers can return items within 30 days.", "Customers can return items within 60 days.", "Numeric/unit mismatch"),
            ("Customers can return items within 30 days.", "Customers can return items within 30 months.", "Numeric/unit mismatch"),
            ("Refunds are issued within 5 business days.", "Refunds are issued within 5 calendar days.", "Numeric/unit mismatch"),
            ("The restocking fee is $5.", "The restocking fee is 5%.", "Numeric/unit mismatch"),
            ("Customers can return items within 30 days.", "Customers can return items.", "Numeric/unit mismatch"),
            ("Customers can return items.", "Customers cannot return items.", "Negation/restriction mismatch"),
            ("Customers are eligible for refunds.", "Customers aren't eligible for refunds.", "Negation/restriction mismatch"),
            ("Customers can return items.", "Customers can never return items.", "Negation/restriction mismatch"),
            ("Customers can return items except sale items.", "Customers can return items.", "Negation/restriction mismatch"),
            ("Customers can return items unless damaged.", "Customers can return items.", "Negation/restriction mismatch"),
            ("Only registered customers can return items.", "Registered customers can return items.", "Negation/restriction mismatch"),
            ("The service is non-refundable.", "The service is refundable.", "Negation/restriction mismatch"),
        ]
        for reference, answer, expected_reason in cases:
            with self.subTest(answer=answer):
                result = check_answer(reference, answer)[0]
                self.assertEqual(result.verdict, "unsupported")
                self.assertEqual(result.evidence, reference)
                self.assertIn(expected_reason, result.reason)


if __name__ == "__main__":
    unittest.main()
