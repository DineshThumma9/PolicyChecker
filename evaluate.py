"""Measure claim-level classification against manually labeled PDF-derived cases."""

import argparse
import json
from collections import Counter
from pathlib import Path

from checker import check_answer


LABELS = ("supported", "partial", "unsupported")
DATA_DIR = Path(__file__).with_name("evaluation")


def divide(numerator: int | float, denominator: int | float) -> float:
    return numerator / denominator if denominator else 0.0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("lexical", "nli"), default="lexical")
    args = parser.parse_args()
    reference = (DATA_DIR / "reference.txt").read_text(encoding="utf-8")
    cases = json.loads((DATA_DIR / "cases.json").read_text(encoding="utf-8"))
    confusion = {label: Counter() for label in LABELS}
    totals_by_level = Counter()
    correct_by_level = Counter()
    failures = []

    for case in cases:
        results = check_answer(reference, case["claim"], backend=args.backend)
        if len(results) != 1:
            raise ValueError(f"Case {case['id']} must contain exactly one extracted claim, got {len(results)}")
        result = results[0]
        expected = case["expected"]
        level = case["difficulty"]
        confusion[expected][result.verdict] += 1
        totals_by_level[level] += 1
        if result.verdict == expected:
            correct_by_level[level] += 1
        else:
            failures.append((case, result))

    print(f"Backend: {args.backend}")
    print(f"Accuracy: {len(cases) - len(failures)}/{len(cases)} ({divide(len(cases) - len(failures), len(cases)):.1%})")
    print(f"{'Label':<13} {'Precision':>10} {'Recall':>10} {'F1':>10} {'Count':>7}")
    f1_scores = []
    for label in LABELS:
        true_positive = confusion[label][label]
        predicted = sum(row[label] for row in confusion.values())
        actual = sum(confusion[label].values())
        precision = divide(true_positive, predicted)
        recall = divide(true_positive, actual)
        f1 = divide(2 * precision * recall, precision + recall)
        f1_scores.append(f1)
        print(f"{label:<13} {precision:>10.1%} {recall:>10.1%} {f1:>10.1%} {actual:>7}")

    false_supported = sum(confusion[label]["supported"] for label in ("partial", "unsupported"))
    print(f"\nMacro F1: {divide(sum(f1_scores), len(LABELS)):.1%}")
    print(f"False supported verdicts: {false_supported}")
    print("\nConfusion matrix (rows = expected, columns = predicted)")
    print(f"{'':<13}" + "".join(f"{label:>13}" for label in LABELS))
    for label, row in confusion.items():
        print(f"{label:<13}" + "".join(f"{row[predicted]:>13}" for predicted in LABELS))

    print("\nAccuracy by difficulty")
    for level in ("easy", "medium", "hard"):
        correct, total = correct_by_level[level], totals_by_level[level]
        print(f"{level:<8} {correct}/{total} ({divide(correct, total):.1%})")

    print("\nIncorrect verdicts")
    for case, result in failures:
        print(f"{case['id']}: expected {case['expected']}, got {result.verdict}")
        print(f"  Claim: {case['claim']}")
        print(f"  Ground truth: {case['rationale']}")
        print(f"  Checker: {result.reason}")


if __name__ == "__main__":
    main()
