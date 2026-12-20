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

    def test_multi_number_policy_uses_the_relevant_clause(self):
        reference = "Refunds take 30 days and exchanges take 14 days."
        cases = [
            ("Refunds take 30 days.", "supported"),
            ("Exchanges take 14 days.", "supported"),
            ("Refunds take 14 days.", "unsupported"),
            ("Exchanges take 30 days.", "unsupported"),
        ]
        for answer, expected in cases:
            with self.subTest(answer=answer):
                result = check_answer(reference, answer)[0]
                self.assertEqual(result.verdict, expected)
                self.assertEqual(result.evidence, reference)
                if expected == "unsupported":
                    self.assertIn("Numeric/unit mismatch", result.reason)

        longer_reference = reference + " Refunds take 30 days for premium users."
        result = check_answer(longer_reference, "Refunds take 30 days.")[0]
        self.assertEqual(result.verdict, "supported")
        self.assertEqual(result.evidence, reference)

    def test_claim_coverage_and_approximate_matches(self):
        result = check_answer("Customers can return unopened items.", "Customers can return items.")[0]
        self.assertEqual(result.verdict, "partial")
        self.assertIn("100%", result.reason)
        self.assertIn("unopened", result.reason)

        reference = "Refunds are processed using the original payment method."
        result = check_answer(reference, "Refunds are processsed using the original payment method.")[0]
        self.assertEqual(result.verdict, "partial")
        self.assertIn("processsed ~ processed", result.reason)

        result = check_answer("Customers can return items to stores.", "Stores can return items to customers.")[0]
        self.assertEqual(result.verdict, "partial")

    def test_section_context_prevents_cross_platform_number_match(self):
        reference = (
            "Google Play refunds\n"
            "Eligible refunds take 10 business days.\n\n"
            "Web refunds\n"
            "Eligible refunds take 5-7 business days."
        )
        result = check_answer(reference, "Web refunds take 10 business days.")[0]
        self.assertEqual(result.verdict, "unsupported")
        self.assertEqual(result.evidence, "Eligible refunds take 5-7 business days.")
        self.assertIn("Numeric/unit mismatch", result.reason)
        self.assertIn("Policy section: Web refunds", result.reason)

        result = check_answer(reference, "Google Play refunds take 10 business days.")[0]
        self.assertIn(result.verdict, {"supported", "partial"})
        self.assertEqual(result.evidence, "Eligible refunds take 10 business days.")
        self.assertIn("Policy section: Google Play refunds", result.reason)


if __name__ == "__main__":
    unittest.main()
