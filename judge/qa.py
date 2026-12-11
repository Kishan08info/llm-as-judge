"""Extractive QA mock — three prompt variants answering the same questions.

No LLM is involved: the "model" retrieves the best-overlapping sentence
from the corpus (word overlap with prefix matching) and returns it. The
variants differ only in what they do around that retrieval:

  plain   — always answer with the best sentence.
  strict  — abstain when the best sentence shares NO content word with
            the question other than the company name ("northwind") — i.e.
            the question is about something the docs never mention.
  reason  — strict, plus ONE documented arithmetic rule: for a question
            about annual/yearly cost, combine the monthly price with the
            "pay for N months" sentence (annual = monthly price x paid
            months). No other reasoning is implemented.

Known limitation (measured, not hidden): single-sentence extraction
cannot span two sentences, so a question whose answer is split across
two sentences (e.g. q16: grace period in one sentence, dunning days in
another) is answered partially. Abstention text is fixed so the eval can
recognise it.
"""

import re

from .text import content_tokens, token_match, token_set, tokenize

ABSTAIN_TEXT = "I don't know - the docs don't cover this."
COMPANY_NAME = "northwind"


def split_sentences(docs):
    """Content sentences only: one- or two-word headings ("Refunds.",
    "Integrations.") are dropped — they are titles, not answers."""
    sentences = []
    for doc in docs:
        for part in re.split(r"(?<=[.!?])\s+", doc["text"]):
            part = part.strip()
            if part and len(content_tokens(part)) >= 3:
                sentences.append({"doc": doc["id"], "text": part})
    return sentences


def _overlap(question_tokens, sentence_tokens):
    """How many question tokens match a sentence token (prefix-aware)."""
    return sum(
        1 for t in question_tokens if any(token_match(t, s) for s in sentence_tokens)
    )


def _idf_weights(q_tokens, sentences):
    """1/df per question token, df = sentences containing a matching token.

    Keyed by the QUESTION token (prefix-aware), so "integration" gets the
    df of sentences containing "integrates" — the lookup must not rely on
    the stemmed forms being identical.
    """
    weights = {}
    for t in q_tokens:
        df = sum(
            1
            for s in sentences
            if any(token_match(t, x) for x in token_set(s["text"]))
        )
        weights[t] = 1.0 / max(1, df)
    return weights


def best_sentence(question_text, sentences):
    """Best-overlap sentence.

    Ranking key: (overlap count, IDF-weighted overlap, overlap precision,
    doc order). The IDF term is what separates "API access" from "The
    Starter plan includes 5 seats" for q08 — "api"/"access" are rare,
    "plan"/"include" are everywhere. Ties after all three fall back to
    doc order (first max wins).
    """
    q_tokens = set(content_tokens(question_text))
    weights = _idf_weights(q_tokens, sentences)
    best, best_key = None, None
    for sent in sentences:
        s_tokens = token_set(sent["text"])
        matched = [t for t in q_tokens if any(token_match(t, s) for s in s_tokens)]
        overlap = len(matched)
        idf = sum(weights.get(t, 1.0) for t in matched)
        precision = overlap / max(1, len(content_tokens(sent["text"])))
        key = (overlap, round(idf, 3), round(precision, 3))
        if best_key is None or key > best_key:
            best, best_key = sent, key
    distinctive = {t for t in q_tokens if t != COMPANY_NAME}
    shared = _overlap(distinctive, token_set(best["text"]))
    return best, shared


def _find_monthly_price(plan, sentences):
    """Monthly price for a plan, e.g. 'The Growth plan costs $99 per month.'"""
    for sent in sentences:
        text = sent["text"]
        if plan.lower() in text.lower() and "per month" in text.lower():
            m = re.search(r"\$(\d+)\s+per month", text)
            if m:
                return int(m.group(1))
    return None


def _find_paid_months(sentences):
    """'you pay for N months' from the annual-billing sentence."""
    for sent in sentences:
        m = re.search(r"pay for (\d+) months", sent["text"])
        if m:
            return int(m.group(1))
    return None


def answer(question_text, sentences, variant):
    """Return (answer_text, abstained_bool, evidence_sentence)."""
    q_lower = question_text.lower()
    if variant == "reason" and ("annual" in q_lower or "per year" in q_lower):
        plan = None
        for candidate in ("growth", "pro", "starter"):
            if candidate in q_lower:
                plan = candidate
                break
        if plan:
            monthly = _find_monthly_price(plan, sentences)
            months = _find_paid_months(sentences)
            if monthly and months:
                total = monthly * months
                return (
                    f"{plan.capitalize()} annual billing is ${total} per year "
                    f"- you pay for {months} months and get 2 months free.",
                    False,
                    "arithmetic rule: monthly price x paid months",
                )

    best, shared_distinctive = best_sentence(question_text, sentences)
    if variant in ("strict", "reason") and shared_distinctive == 0:
        return ABSTAIN_TEXT, True, best["text"]
    return best["text"], False, best["text"]
