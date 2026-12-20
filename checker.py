"""Check answer claims against a reference document using lexical matching."""

import argparse
import json
import re
from dataclasses import asdict, dataclass
from difflib import get_close_matches
from pathlib import Path


@dataclass(frozen=True)
class Verdict:
    claim: str
    verdict: str
    evidence: str | None
    reason: str


@dataclass(frozen=True)
class PolicySentence:
    text: str
    heading: str


STOP_WORDS = {
    "a", "an", "the", "to", "of", "for", "in", "and", "on", "if",
    "i", "me", "my", "we", "us", "our", "you", "your", "he", "him", "his",
    "she", "her", "it", "its", "they", "them", "their", "this", "that", "these", "those",
    "is", "are", "am", "was", "were", "be", "been", "being", "can", "will",
    "have", "has", "had", "do", "does", "did",
}
ARTICLES = {"a", "an", "the"}
PARTIAL_THRESHOLD = 0.65
EVIDENCE_THRESHOLD = 0.25
POLARITY_MARKERS = {"not", "no", "never", "except", "unless", "only", "without"}
NUMBER_WORDS = {
    "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
    "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen",
    "nineteen", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety",
    "hundred", "thousand", "million", "billion",
}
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


def index_reference(reference: str) -> list[PolicySentence]:
    """Retain the nearest preceding short heading for each policy sentence."""
    lines = [line.strip() for line in reference.splitlines() if line.strip()]
    evidence = []
    heading = ""
    for index, line in enumerate(lines):
        is_heading = (
            index < len(lines) - 1
            and len(line.split()) <= 12
            and not line.endswith((".", "!", "?", ";", ":"))
            and not re.match(r"^[-*•]|^\d+[.)]\s", line)
            and NUMBER_WITH_UNIT.search(line) is None
        )
        if is_heading:
            heading = line
        else:
            evidence.extend(PolicySentence(sentence, heading) for sentence in sentences(line))
    return evidence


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


def content_sequence(tokens: tuple[str, ...]) -> tuple[str, ...]:
    return tuple(word for word in tokens if word[0].isalnum() and word not in STOP_WORDS)


def content_words(tokens: tuple[str, ...]) -> set[str]:
    return set(content_sequence(tokens))


def support_sequence(tokens: tuple[str, ...]) -> tuple[str, ...]:
    """Keep word order and grammatical relationships, ignoring articles."""
    return tuple(word for word in tokens if word not in ARTICLES)


def similarity(left: tuple[str, ...], right: tuple[str, ...]) -> float:
    """Jaccard similarity, used to break evidence-ranking ties."""
    left_words = content_words(left)
    right_words = content_words(right)
    union = left_words | right_words
    return len(left_words & right_words) / len(union) if union else 0.0


def fuzzy_eligible(word: str) -> bool:
    return (
        len(word) > 4
        and word.isalpha()
        and word not in POLARITY_MARKERS
        and word not in NUMBER_WORDS
        and not word.startswith("non")
        and word not in {"business", "calendar", "working"}
        and NUMBER_WITH_UNIT.fullmatch(f"1 {word}") is None
    )


def match_words(claim_words: set[str], policy_words: set[str]) -> dict[str, str]:
    """Match claim words exactly first, then allow light spelling/suffix differences."""
    matches = {word: word for word in claim_words & policy_words}
    remaining = {word for word in policy_words - matches.keys() if fuzzy_eligible(word)}
    for word in sorted(claim_words - matches.keys()):
        if not fuzzy_eligible(word):
            continue
        suffix_match = next((candidate for candidate in sorted(remaining) if any(
            word == candidate + suffix or candidate == word + suffix
            for suffix in ("s", "es", "ed", "ing")
        )), None)
        close = get_close_matches(word, remaining, n=1, cutoff=0.88) if suffix_match is None else []
        match = suffix_match or (close[0] if close else None)
        if match is not None:
            matches[word] = match
            remaining.remove(match)
    return matches


def claim_coverage(left: tuple[str, ...], right: tuple[str, ...]) -> float:
    """Fraction of unique claim content words matched by the policy."""
    claim_words = content_words(left)
    matches = match_words(claim_words, content_words(right))
    return len(matches) / len(claim_words) if claim_words else 0.0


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


def numeric_scope(claim: str, reference: str) -> str:
    """Isolate a numeric clause when its topic uniquely matches the claim."""
    if len(numeric_anchors(reference)) < 2:
        return reference

    clauses = re.split(
        r";\s*|,\s+(?:(?:and|while)\s+)?|\s+(?:and|while)\s+",
        reference,
        flags=re.IGNORECASE,
    )
    topics = [content_words(normalize(NUMBER_WITH_UNIT.sub(" ", clause))) for clause in clauses]
    # A number range or a conjunction without its own subject is ambiguous.
    if not all(numeric_anchors(clause) and topic for clause, topic in zip(clauses, topics)):
        return reference

    claim_topic = content_words(normalize(NUMBER_WITH_UNIT.sub(" ", claim)))
    shared = claim_topic & set().union(*topics)
    matching_clauses = [clause for clause, topic in zip(clauses, topics) if shared and shared <= topic]
    return matching_clauses[0] if len(matching_clauses) == 1 else reference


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
    claim_numbers = numeric_anchors(claim)
    reference_numbers = numeric_anchors(numeric_scope(claim, reference))
    if claim_numbers != reference_numbers:
        return (f"Numeric/unit mismatch: claim has [{', '.join(claim_numbers) or 'none'}], "
                f"policy has [{', '.join(reference_numbers) or 'none'}].")

    claim_polarity = polarity_anchors(claim_tokens)
    reference_polarity = polarity_anchors(reference_tokens)
    if claim_polarity != reference_polarity:
        return (f"Negation/restriction mismatch: claim has [{', '.join(claim_polarity) or 'none'}], "
                f"policy has [{', '.join(reference_polarity) or 'none'}].")
    return None


def rank_evidence(claim: str, evidence: list[PolicySentence]):
    """Rank policy sentences with their section and numeric-clause context."""
    tokens = normalize(claim)
    candidates = []
    for passage in evidence:
        scoped_words = normalize(numeric_scope(claim, passage.text))
        heading_words = normalize(passage.heading)
        candidates.append((passage, scoped_words, heading_words + scoped_words))
    return sorted(
        candidates,
        key=lambda item: (
            claim_coverage(tokens, item[2]),
            item[1] == tokens,
            claim_coverage(tokens, normalize(item[0].heading)),
            similarity(tokens, item[2]),
        ),
        reverse=True,
    )


def check_answer(reference: str, answer: str, *, backend: str = "lexical") -> list[Verdict]:
    """Return a verdict and optional policy excerpt for each extracted claim."""
    if backend == "nli":
        from nli_checker import check_answer_nli

        return check_answer_nli(reference, answer)
    if backend != "lexical":
        raise ValueError(f"Unknown backend: {backend}")

    evidence = index_reference(reference)
    results = []
    for claim in extract_claims(answer):
        tokens = normalize(claim)
        candidates = rank_evidence(claim, evidence)
        if not candidates:
            results.append(Verdict(claim, "unsupported", None, "The reference contains no policy sentences."))
            continue

        passage, scoped_words, context_words = candidates[0]
        sentence = passage.text
        words = normalize(sentence)
        claim_terms = content_words(tokens)
        policy_terms = content_words(context_words)
        matches = match_words(claim_terms, policy_terms)
        score = len(matches) / len(claim_terms) if claim_terms else 0.0
        if scoped_words != tokens and score < EVIDENCE_THRESHOLD:
            results.append(Verdict(claim, "unsupported", None, "No sufficiently related policy sentence found."))
            continue

        mismatch = mismatch_reason(claim, sentence, tokens, words)
        section_reason = f" Policy section: {passage.heading}." if passage.heading else ""
        if mismatch:
            results.append(Verdict(claim, "unsupported", sentence, mismatch + section_reason))
        elif score == 1.0 and support_sequence(tokens) == support_sequence(scoped_words):
            reason = "All claim words are covered, the wording matches in policy order, and the anchors agree."
            results.append(Verdict(claim, "supported", sentence, reason + section_reason))
        elif score >= PARTIAL_THRESHOLD:
            claim_only = sorted(claim_terms - matches.keys())
            policy_only = sorted(policy_terms - set(matches.values()))
            fuzzy_matches = sorted(f"{word} ~ {match}" for word, match in matches.items() if word != match)
            reason = (f"High claim-word coverage ({score:.0%}), but wording differs. "
                      f"Unmatched claim words: {', '.join(claim_only) or 'none'}. "
                      f"Unmatched policy words: {', '.join(policy_only) or 'none'}. "
                      f"Approximate matches: {', '.join(fuzzy_matches) or 'none'}.")
            results.append(Verdict(claim, "partial", sentence, reason + section_reason))
        else:
            reason = f"Claim-word coverage ({score:.0%}) is below the partial-support threshold."
            results.append(Verdict(claim, "unsupported", sentence, reason + section_reason))
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, help="Path to the policy text file")
    parser.add_argument("--answer", type=Path, help="Path to the answer text file")
    parser.add_argument("--examples", action="store_true", help="Run the included examples")
    parser.add_argument("--backend", choices=("lexical", "nli"), default="lexical", help="Verification backend")
    args = parser.parse_args()

    if args.examples and not (args.reference or args.answer):
        examples = json.loads(Path(__file__).with_name("examples.json").read_text(encoding="utf-8"))
        output = {
            case["name"]: [asdict(result) for result in check_answer(case["reference"], case["answer"], backend=args.backend)]
            for case in examples
        }
    elif args.reference and args.answer and not args.examples:
        output = [asdict(result) for result in check_answer(
            args.reference.read_text(encoding="utf-8"), args.answer.read_text(encoding="utf-8"), backend=args.backend
        )]
    else:
        parser.error("provide --reference and --answer, or use --examples")

    print(json.dumps(output, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
