"""Optional local NLI verification using a quantized ONNX cross-encoder."""

import platform
import sys
from dataclasses import dataclass
from functools import lru_cache

from checker import (
    PARTIAL_THRESHOLD,
    Verdict,
    claim_coverage,
    content_words,
    extract_claims,
    index_reference,
    mismatch_reason,
    normalize,
    rank_evidence,
)


MODEL_ID = "cross-encoder/nli-deberta-v3-small"
MODEL_REVISION = "fa2804872c3b4bd748f38c0185cc85775361e735"
ENTAILMENT_THRESHOLD = 0.75
CONTRADICTION_THRESHOLD = 0.70
TOP_K = 3


@dataclass(frozen=True)
class NLIScores:
    contradiction: float
    entailment: float
    neutral: float

    def describe(self) -> str:
        return (f"NLI entailment {self.entailment:.0%}, contradiction {self.contradiction:.0%}, "
                f"neutral {self.neutral:.0%}.")


class ONNXModel:
    def __init__(self):
        try:
            import numpy as np
            import onnxruntime as ort
            from huggingface_hub import hf_hub_download
            from huggingface_hub.errors import LocalEntryNotFoundError
            from tokenizers import Padding, Tokenizer, Truncation
        except ImportError as error:
            raise RuntimeError("Install the optional NLI dependencies with `uv sync --extra nli`.") from error

        def artifact(filename: str) -> str:
            # Prefer a cached artifact so subsequent runs can work offline.
            try:
                return hf_hub_download(MODEL_ID, filename, revision=MODEL_REVISION, local_files_only=True)
            except LocalEntryNotFoundError:
                print(f"Downloading NLI artifact: {filename}", file=sys.stderr, flush=True)
                path = hf_hub_download(MODEL_ID, filename, revision=MODEL_REVISION)
                print(f"NLI artifact ready: {filename}", file=sys.stderr, flush=True)
                return path

        machine = platform.machine().lower()
        model_file = "onnx/model_qint8_arm64.onnx" if machine in {"aarch64", "arm64"} else "onnx/model_quint8_avx2.onnx"
        tokenizer = Tokenizer.from_file(artifact("tokenizer.json"))
        tokenizer.padding = Padding(pad_id=0, pad_token="[PAD]")
        tokenizer.truncation = Truncation(max_length=512, strategy="longest_first")
        self.tokenizer = tokenizer.compile()
        self.np = np
        options = ort.SessionOptions()
        options.intra_op_num_threads = 4
        self.session = ort.InferenceSession(artifact(model_file), sess_options=options, providers=["CPUExecutionProvider"])

    def predict(self, pairs: list[tuple[str, str]]) -> list[NLIScores]:
        """Score ordered (policy premise, answer claim) pairs in one CPU batch."""
        encodings = self.tokenizer.encode_batch(pairs)
        inputs = {
            "input_ids": self.np.asarray([item.ids for item in encodings], dtype=self.np.int64),
            "attention_mask": self.np.asarray([item.attention_mask for item in encodings], dtype=self.np.int64),
            "token_type_ids": self.np.asarray([item.type_ids for item in encodings], dtype=self.np.int64),
        }
        feed = {item.name: inputs[item.name] for item in self.session.get_inputs()}
        logits = self.session.run(None, feed)[0]
        # The published model maps IDs 0, 1, 2 to contradiction, entailment, neutral.
        probabilities = self.np.exp(logits - logits.max(axis=1, keepdims=True))
        probabilities /= probabilities.sum(axis=1, keepdims=True)
        return [NLIScores(*map(float, row)) for row in probabilities]


@lru_cache(maxsize=1)
def load_model() -> ONNXModel:
    return ONNXModel()


def check_answer_nli(reference: str, answer: str, *, model=None) -> list[Verdict]:
    """Use NLI on the best retrieved passages, keeping explicit anchor checks."""
    evidence = index_reference(reference)
    results = []
    for claim in extract_claims(answer):
        candidates = rank_evidence(claim, evidence)
        if not candidates:
            results.append(Verdict(claim, "unsupported", None, "The reference contains no policy sentences."))
            continue

        tokens = normalize(claim)
        heading = candidates[0][0].heading
        other_heading_words = set().union(*(
            content_words(normalize(passage.heading)) for passage in evidence if passage.heading != heading
        ))
        distinctive = content_words(normalize(heading)) - other_heading_words
        if heading and distinctive & content_words(tokens):
            # An explicit platform/section term should keep competing deadlines
            # from unrelated sections out of the semantic comparison.
            candidates = [candidate for candidate in candidates if candidate[0].heading == heading]
        candidates = candidates[:TOP_K]

        pairs = [
            (f"{passage.heading}: {passage.text}" if passage.heading else passage.text, claim)
            for passage, _, _ in candidates
        ]
        predictor = model if model is not None else load_model()
        scores = predictor.predict(pairs)
        mismatches = [
            mismatch_reason(claim, passage.text, tokens, normalize(passage.text))
            for passage, _, _ in candidates
        ]

        entailed = [index for index, score in enumerate(scores)
                    if score.entailment >= ENTAILMENT_THRESHOLD and mismatches[index] is None]
        if entailed:
            selected = max(entailed, key=lambda index: scores[index].entailment)
            verdict = "supported"
            reason = "The policy entails the claim and its explicit anchors agree."
        else:
            selected = 0
            score = scores[selected]
            if mismatches[selected]:
                verdict = "unsupported"
                reason = mismatches[selected]
            elif score.contradiction >= CONTRADICTION_THRESHOLD:
                verdict = "unsupported"
                reason = "The NLI model identifies a contradiction with the policy."
            elif claim_coverage(tokens, candidates[selected][2]) >= PARTIAL_THRESHOLD:
                verdict = "partial"
                reason = "Related policy wording was found, but semantic support is inconclusive."
            else:
                verdict = "unsupported"
                reason = "No sufficiently supported claim was found among the retrieved passages."

        passage = candidates[selected][0]
        section = f" Policy section: {passage.heading}." if passage.heading else ""
        reason = f"{reason} {scores[selected].describe()}{section}"
        results.append(Verdict(claim, verdict, passage.text, reason))
    return results
