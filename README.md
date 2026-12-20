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

1. Separate the policy into sentences and extract claims from the answer using sentence boundaries, semicolons and comma-separated conjunctions.
2. Normalize capitalization, terminal punctuation and a few common wording variants such as `may` and `can`. Preserve word order, negation, numbers and currency symbols.
3. Select the policy sentence that matches exactly or has the highest content-word overlap (Jaccard similarity).
4. Compare numeric values, units, explicit negations and restrictions. Differences in these anchors produce an `unsupported` verdict, even when word overlap is high.
5. If the anchors agree, mark matching normalized wording `supported` and nonmatching wording with at least 65% content-word overlap `partial`. Mark the rest `unsupported`. If no excerpt is sufficiently similar (at least 25% overlap), return `null` for the evidence.

Every verdict includes a reason. Partial means the policy and claim have similar wording, but some wording or details still need to be verified. An unsupported verdict means the checker could not establish support. A related excerpt can help a reviewer understand why a claim was flagged.

## Limitations

The checker favors conservative matches. For example, a policy saying "Returns are allowed for 30 days" will fail to support "You have a month to send your purchase back." It recognizes digits and common policy units, but does not convert units or interpret written-out numbers. Its polarity markers catch explicit differences, but cannot reliably determine their grammatical scope. It may also split clauses incorrectly, miss cross-sentence exceptions, or conflate the meanings of `may` and `can`.

The first improvement I would make is a pretrained natural language inference model that tests whether each claim follows from an excerpt. I would evaluate it against more paraphrases, negations, numerical changes, conditions and exceptions before relying on the verdicts.
