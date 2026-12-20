"""Check answer claims against a reference document using lexical matching."""

import argparse
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass(frozen=True)
class Verdict:
    claim: str
    verdict: str
    evidence: str | None
    reason: str


STOP_WORDS = {"a", "an", "the", "to", "of", "for", "in", "and", "is", "are", "can", "be"}
PARTIAL_THRESHOLD = 0.65
EVIDENCE_THRESHOLD = 0.25
POLARITY_MARKERS = {"not", "no", "never", "except", "unless", "only", "without"}
NUMBER_WITH_UNIT = re.compile(
    r"(?<!\w)(?P<currency>[$€£₹]|\b(?:usd|eur|gbp|inr)\b)?\s*"
    r"(?P<number>[+-]?\d+(?:,\d{3})*(?:\.\d+)?)"
    r"(?:[\s-]*(?P<unit>%|(?:"
    r"(?:(?:business|calendar|working)[\s-]+)?days?|"
    r"seconds?|minutes?|hours?|weeks?|months?|years?|"
    r"percent|dollars?|euros?|pounds?|rupees?|usd|eur|gbp|inr|"
    r"items?|orders?|units?|packages?|credits?|points?|"
    r"kg|grams?|kilograms?|lbs?|ounces?|miles?|kilometers?|km|"
    r"ml|liters?|mb|gb|tb"
    r")\b))?(?!\w)",
    re.IGNORECASE,
)


def sentences(text: str) -> list[str]:
    text = re.sub(r"^\s*(?:[-*•]|\d+[.)])\s+", "", text, flags=re.MULTILINE)
    return [part.strip() for part in re.split(r"(?<=[.!?])\s+|\n+", text) if part.strip()]


def extract_claims(answer: str) -> list[str]:
    claims = []
    for sentence in sentences(answer):
        # Comma-separated conjunctions and semicolons often join separate claims.
        for part in re.split(r";\s*|,\s+(?:and|but)\s+", sentence, flags=re.IGNORECASE):
            if part.strip():
                claims.append(part.strip())
    return claims


def normalize(text: str) -> tuple[str, ...]:
    text = text.casefold().replace("’", "'").strip().rstrip(".!")
    text = text.replace("‑", "-").replace("–", "-")
    text = re.sub(r"\bcan't\b", "can not", text)
    text = re.sub(r"\bwon't\b", "will not", text)
    text = re.sub(r"\b(\w+)n't\b", r"\1 not", text)
    tokens = re.findall(r"\w+(?:[.']\w+)*|[^\w\s]", text)
    equivalents = {"may": ("can",), "cannot": ("can", "not")}
    return tuple(word for token in tokens for word in equivalents.get(token, (token,)))


def content_words(tokens: tuple[str, ...]) -> set[str]:
    return {word for word in tokens if word[0].isalnum()} - STOP_WORDS


def similarity(left: tuple[str, ...], right: tuple[str, ...]) -> float:
    """Jaccard similarity of content words."""
    left_words = content_words(left)
    right_words = content_words(right)
    union = left_words | right_words
    return len(left_words & right_words) / len(union) if union else 0.0


def numeric_anchors(text: str) -> tuple[str, ...]:
    """Preserve numbers and their associated units in document order."""
    anchors = []
    text = text.replace("‑", "-").replace("–", "-")
    for match in NUMBER_WITH_UNIT.finditer(text):
        number = match["number"].replace(",", "")
        if "." in number:
            number = number.rstrip("0").rstrip(".")
        currency = (match["currency"] or "").lower()
        unit = " ".join((match["unit"] or "").lower().replace("-", " ").split())
        unit = unit.removesuffix("s")
        if unit == "percent":
            unit = "%"
        anchors.append(" ".join(part for part in (currency, number, unit) if part))
    return tuple(anchors)


def polarity_anchors(tokens: tuple[str, ...]) -> tuple[str, ...]:
    """Capture explicit negations and restrictions, including non- prefixes."""
    anchors = []
    for index, token in enumerate(tokens):
        if token in POLARITY_MARKERS:
            anchors.append(token)
        elif token == "non" and tokens[index + 1:index + 2] == ("-",):
            anchors.append("non-" + "".join(tokens[index + 2:index + 3]))
    return tuple(anchors)


def mismatch_reason(claim: str, reference: str, claim_tokens: tuple[str, ...],
                    reference_tokens: tuple[str, ...]) -> str | None:
    claim_numbers, reference_numbers = numeric_anchors(claim), numeric_anchors(reference)
    if claim_numbers != reference_numbers:
        return (f"Numeric/unit mismatch: claim has [{', '.join(claim_numbers) or 'none'}], "
                f"policy has [{', '.join(reference_numbers) or 'none'}].")

    claim_polarity = polarity_anchors(claim_tokens)
    reference_polarity = polarity_anchors(reference_tokens)
    if claim_polarity != reference_polarity:
        return (f"Negation/restriction mismatch: claim has [{', '.join(claim_polarity) or 'none'}], "
                f"policy has [{', '.join(reference_polarity) or 'none'}].")
    return None


def check_answer(reference: str, answer: str) -> list[Verdict]:
    """Return a verdict and optional policy excerpt for each extracted claim."""
    evidence = [(sentence, normalize(sentence)) for sentence in sentences(reference)]
    results = []
    for claim in extract_claims(answer):
        tokens = normalize(claim)
        closest = max(
            evidence,
            key=lambda item: (item[1] == tokens, similarity(tokens, item[1])),
            default=None,
        )
        if closest is None:
            results.append(Verdict(claim, "unsupported", None, "The reference contains no policy sentences."))
            continue

        sentence, words = closest
        score = similarity(tokens, words)
        if words != tokens and score < EVIDENCE_THRESHOLD:
            results.append(Verdict(claim, "unsupported", None, "No sufficiently related policy sentence found."))
            continue

        mismatch = mismatch_reason(claim, sentence, tokens, words)
        if mismatch:
            results.append(Verdict(claim, "unsupported", sentence, mismatch))
        elif words == tokens:
            results.append(Verdict(claim, "supported", sentence, "Normalized claim matches the policy sentence."))
        elif score >= PARTIAL_THRESHOLD:
            claim_only = sorted(content_words(tokens) - content_words(words))
            policy_only = sorted(content_words(words) - content_words(tokens))
            reason = (f"High content-word overlap ({score:.0%}), but wording differs. "
                      f"Claim-only words: {', '.join(claim_only) or 'none'}. "
                      f"Policy-only words: {', '.join(policy_only) or 'none'}.")
            results.append(Verdict(claim, "partial", sentence, reason))
        else:
            reason = f"Content-word overlap ({score:.0%}) is below the partial-support threshold."
            results.append(Verdict(claim, "unsupported", sentence, reason))
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, help="Path to the policy text file")
    parser.add_argument("--answer", type=Path, help="Path to the answer text file")
    parser.add_argument("--examples", action="store_true", help="Run the included examples")
    args = parser.parse_args()

    if args.examples and not (args.reference or args.answer):
        examples = json.loads(Path(__file__).with_name("examples.json").read_text(encoding="utf-8"))
        output = {
            case["name"]: [asdict(result) for result in check_answer(case["reference"], case["answer"])]
            for case in examples
        }
    elif args.reference and args.answer and not args.examples:
        output = [asdict(result) for result in check_answer(
            args.reference.read_text(encoding="utf-8"), args.answer.read_text(encoding="utf-8")
        )]
    else:
        parser.error("provide --reference and --answer, or use --examples")

    print(json.dumps(output, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
