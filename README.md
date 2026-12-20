# Policy checker

A small, dependency-free checker for identifying claims in a support answer that can be verified against a reference policy.

## Run

With [uv](https://docs.astral.sh/uv/) and Python 3.11 or later installed, run the bundled examples:

```sh
uv run checker.py --examples
```

To check your own policy and answer, save them as text files:

```sh
uv run checker.py --reference policy.txt --answer answer.txt
```

Run the tests:

```sh
uv run python -m unittest -v
```

You can also import `check_answer(reference, answer)` directly from `checker.py`.

## How it works

1. Separate the policy into sentences, retaining the nearest preceding short section heading as context. Extract claims from the answer using sentence boundaries, semicolons and comma-separated conjunctions.
2. Normalize capitalization, terminal punctuation and a few common wording variants such as `may` and `can`. Preserve word order, negation, numbers and currency symbols.
3. Select the policy sentence and heading that cover the largest fraction of the claim's unique content words. Ignore common pronouns and auxiliaries when scoring. Exact sentence matches, heading coverage and Jaccard similarity break ties. Long general content words can match approximately using common suffixes or `difflib` with a similarity cutoff of 0.88.
4. Compare numeric values, units, explicit negations and restrictions. If a multi-number sentence has distinct numeric clauses, compare the claim's number with the clause covering its topic. For example, a refund claim is checked against the refund deadline even if the same sentence gives a different exchange deadline. Differences in numeric or polarity anchors produce an `unsupported` verdict.
5. If the anchors agree, claim-word coverage is complete, and the wording matches in order (ignoring articles), return `supported`. This preserves word-order and grammatical differences that a word-overlap score would miss. Return `partial` for other claims with at least 65% claim-word coverage and `unsupported` for the rest. If no related excerpt reaches 25% coverage, return `null` for the evidence.

Every verdict includes a reason. Partial means the policy and claim have similar wording, but some wording or details still need to be verified. An unsupported verdict means the checker could not establish support. A related excerpt can help a reviewer understand why a claim was flagged.

## Evaluation

```sh
uv run evaluate.py
```

The evaluation uses the saved OpenAI Help Center article *How do I request a refund for my ChatGPT subscription?* (`OpenAI.pdf`, printed December 20, 2026). `evaluation/reference.txt` is an extracted snapshot of the article, with print headers, navigation and related articles removed and wrapped lines joined. The evaluator runs offline using this text fixture, so PDF-processing software is unnecessary at runtime.

`evaluation/cases.json` contains 24 manually labeled single-claim cases, eight per class, covering direct matches, paraphrases, invented details, contradictions and regional or platform-specific conditions. Each case has a difficulty level, an expected label, a rationale and, where applicable, a source page. A partial ground-truth label means a supported assertion includes an additional unverified detail. An assertion that contradicts the policy or improperly generalizes an entitlement is unsupported.

Measured results for the current checker:

| Expected label | Precision | Recall | F1 |
| --- | ---: | ---: | ---: |
| Supported | 100.0% | 37.5% | 54.5% |
| Partial | 46.2% | 75.0% | 57.1% |
| Unsupported | 50.0% | 50.0% | 50.0% |

Overall accuracy is **54.2% (13/24)** and macro F1 is **53.9%**, up from 45.8% and 46.6% before adding section context and more stop words. Accuracy is 6/6 on easy cases, 4/8 on medium cases and 3/10 on hard cases. There were zero false `supported` verdicts, although the checker only issued three such verdicts. These results are illustrative measurements on a small, manually constructed dataset; they do not establish generalization to other policies.

The section-aware version correctly rejects the Google Play processing estimate when it is applied to web refunds. Correct platform-specific paraphrases still receive partial verdicts because their wording differs from the policy. Another notable error is flagging a faithful receipt paraphrase as unsupported. The evaluation script prints the complete confusion matrix and every incorrect verdict for inspection.

## Limitations

The checker favors conservative matches. For example, a policy saying "Returns are allowed for 30 days" will fail to support "You have a month to send your purchase back." It recognizes digits and common policy units, but does not convert units or interpret written-out numbers. Numeric clause selection relies on distinct shared topic words, so ambiguous or grammatically complex sentences may still be flagged. Its polarity markers catch explicit differences, but cannot reliably determine their grammatical scope. It may also split clauses incorrectly, misidentify a short unpunctuated line as a heading, miss cross-sentence exceptions, or conflate the meanings of `may` and `can`.

I kept the scoring deterministic and dependency-free so each verdict can be traced to matched words, numeric anchors, and polarity markers. A pretrained natural language inference model could improve semantic understanding. I would evaluate it against more paraphrases, negations, numerical changes, conditions and exceptions before relying on its verdicts.
