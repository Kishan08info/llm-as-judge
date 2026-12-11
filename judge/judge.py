"""LLM-as-judge implementations (deterministic, stdlib-only stand-ins).

These are RULE-BASED mock judges: they score answers with explicit,
auditable evidence checks against the corpus — they are NOT LLMs. The
point of this project is the judge *methodology* (rubrics, agreement,
bias, calibration), measured honestly on a small hand-built set.

Pointwise rubric judge (4 rubrics, 0-5 each):
  correctness   5 = every gold fact present, no wrong value
                3 = some gold facts present, no wrong value
                2 = no gold facts present, no wrong value (true but non-responsive)
                0 = a wrong value present, or a yes/no polarity flip
  grounding     5 * fraction of the answer's content tokens found in the corpus
  completeness  5 * fraction of gold facts present
  conciseness   5/4/3/2/1 by answer length vs the gold answer (<=1.5x, <=2.5x,
                <=4x, <=6x, longer)
  overall = (2*correctness + grounding + completeness + conciseness) / 5
  verdict: CORRECT >= 4.0, PARTIAL in (3.0, 4.0), WRONG <= 3.0

Pairwise judge: compares two answers' overall scores; the higher wins.
NEAR_TIE = 0.5: when |score diff| <= 0.5 the judge prefers the answer
presented FIRST — a documented stand-in for the position bias real LLM
judges show on near-ties. The flip rate (winner changes when the order
swaps) is measured, not assumed.

Checklist judge: binary per-fact checks — CORRECT if all facts present
and no wrong value, PARTIAL if some facts and no wrong value, WRONG
otherwise. Shares the fact checks with the pointwise judge, so
pointwise-vs-checklist agreement measures implementation consistency,
not independent validation (stated in the README).

Confidence (for calibration): |overall - 3.5| / 1.5, clamped to [0, 1]
— 0 at the middle of the scale, 1 at the extremes.
"""

import json
import math
import os

from .text import (
    SYNONYMS,
    content_tokens,
    expand_with_synonyms,
    fact_present,
    stem,
    token_match,
    token_set,
    tokenize,
)

NEAR_TIE = 0.5
VERDICT_CORRECT = 4.0
VERDICT_PARTIAL = 3.0


def load_json(path):
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def project_root():
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_data(root=None):
    root = root or project_root()
    docs = load_json(os.path.join(root, "data", "docs.json"))["docs"]
    questions = load_json(os.path.join(root, "data", "questions.json"))["questions"]
    answers = load_json(os.path.join(root, "data", "answers.json"))["answers"]
    return docs, questions, answers


def doc_vocab(docs, use_synonyms):
    """All stemmed content tokens in the corpus (plus synonym closure)."""
    vocab = set()
    for doc in docs:
        vocab.update(content_tokens(doc["text"]))
    if use_synonyms:
        vocab = expand_with_synonyms(vocab)
    return vocab


def _stem_fact(fact):
    return [stem(t) for t in fact]


def _wrong_value_present(question, answer_tokens, use_synonyms):
    for wrong in question.get("wrong_values", []):
        if fact_present(_stem_fact(wrong), answer_tokens, use_synonyms):
            return True
    return False


def _polarity_flipped(question, answer_text):
    gold = question.get("polarity")
    if not gold:
        return False
    first = tokenize(answer_text)
    if not first:
        return False
    return first[0] in ("yes", "no") and first[0] != gold


def score_pointwise(question, answer_text, docs, use_synonyms=False):
    """Score one answer against one question. Returns a rubric dict."""
    vocab = doc_vocab(docs, use_synonyms)
    a_tokens = token_set(answer_text)
    a_content = content_tokens(answer_text)

    facts = [_stem_fact(f) for f in question.get("facts", [])]
    present = [fact_present(f, a_tokens, use_synonyms) for f in facts]
    n_present = sum(present)
    n_facts = len(facts)

    wrong = _wrong_value_present(question, a_tokens, use_synonyms)
    flipped = _polarity_flipped(question, answer_text)

    if wrong or flipped:
        correctness = 0.0
    elif n_facts == 0:
        correctness = 2.0
    elif n_present == n_facts:
        correctness = 5.0
    elif n_present > 0:
        correctness = 3.0
    else:
        correctness = 2.0

    if a_content:
        grounded = sum(
            1 for t in a_content if any(token_match(t, v) for v in vocab)
        )
        grounding = round(5.0 * grounded / len(a_content), 2)
    else:
        grounding = 0.0

    completeness = round(5.0 * n_present / n_facts, 2) if n_facts else 0.0

    gold_words = max(1, len(question["gold_answer"].split()))
    ratio = len(answer_text.split()) / gold_words
    if ratio <= 1.5:
        conciseness = 5.0
    elif ratio <= 2.5:
        conciseness = 4.0
    elif ratio <= 4.0:
        conciseness = 3.0
    elif ratio <= 6.0:
        conciseness = 2.0
    else:
        conciseness = 1.0

    overall = round(
        (2 * correctness + grounding + completeness + conciseness) / 5, 2
    )
    if overall >= VERDICT_CORRECT:
        verdict = "CORRECT"
    elif overall > VERDICT_PARTIAL:
        verdict = "PARTIAL"
    else:
        verdict = "WRONG"

    confidence = round(min(1.0, abs(overall - 3.5) / 1.5), 2)
    return {
        "correctness": correctness,
        "grounding": grounding,
        "completeness": completeness,
        "conciseness": conciseness,
        "overall": overall,
        "verdict": verdict,
        "confidence": confidence,
        "facts_present": n_present,
        "facts_total": n_facts,
        "wrong_value": wrong,
        "polarity_flip": flipped,
    }


def score_checklist(question, answer_text, use_synonyms=False):
    """Binary per-fact verdict. Returns (verdict, facts_present, facts_total)."""
    a_tokens = token_set(answer_text)
    facts = [_stem_fact(f) for f in question.get("facts", [])]
    present = [fact_present(f, a_tokens, use_synonyms) for f in facts]
    n_present = sum(present)
    wrong = _wrong_value_present(question, a_tokens, use_synonyms)
    flipped = _polarity_flipped(question, answer_text)
    if wrong or flipped:
        verdict = "WRONG"
    elif not facts:
        verdict = "PARTIAL"
    elif n_present == len(facts):
        verdict = "CORRECT"
    elif n_present > 0:
        verdict = "PARTIAL"
    else:
        verdict = "WRONG"
    return verdict, n_present, len(facts)


def compare_pairwise(score_a, score_b):
    """Return 'A' or 'B' for two pointwise score dicts.

    The judge always picks a winner, like a real pairwise LLM judge.
    When |diff| <= NEAR_TIE the judge prefers the FIRST-presented
    answer — the documented position-bias stand-in. That means a
    genuine tie (identical scores) is also resolved by presentation
    order, which is exactly what the flip-rate measurement captures.
    """
    diff = score_a["overall"] - score_b["overall"]
    if abs(diff) <= NEAR_TIE:
        return "A"  # first-presented wins the tie / near-tie
    return "A" if diff > 0 else "B"


def cohens_kappa(labels_a, labels_b, categories):
    """Cohen's kappa for two equal-length label lists."""
    assert len(labels_a) == len(labels_b) and labels_a
    n = len(labels_a)
    observed = sum(1 for a, b in zip(labels_a, labels_b) if a == b) / n
    expected = 0.0
    for cat in categories:
        pa = sum(1 for a in labels_a if a == cat) / n
        pb = sum(1 for b in labels_b if b == cat) / n
        expected += pa * pb
    if expected >= 1.0:
        return 1.0 if observed >= 1.0 else 0.0
    return round((observed - expected) / (1 - expected), 3)


def expected_calibration_error(confidences, corrects, n_bins=3):
    """ECE over equal-width confidence bins. Returns (ece, bins)."""
    bins = []
    ece = 0.0
    for i in range(n_bins):
        lo, hi = i / n_bins, (i + 1) / n_bins
        idx = [j for j, c in enumerate(confidences) if lo <= c < hi or (i == n_bins - 1 and c == 1.0)]
        if not idx:
            bins.append({"bin": [round(lo, 2), round(hi, 2)], "n": 0, "mean_conf": None, "accuracy": None})
            continue
        mean_conf = sum(confidences[j] for j in idx) / len(idx)
        acc = sum(1 for j in idx if corrects[j]) / len(idx)
        ece += (len(idx) / len(confidences)) * abs(acc - mean_conf)
        bins.append({"bin": [round(lo, 2), round(hi, 2)], "n": len(idx),
                     "mean_conf": round(mean_conf, 2), "accuracy": round(acc, 2)})
    return round(ece, 3), bins
