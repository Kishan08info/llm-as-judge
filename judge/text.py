"""Text utilities shared by the judges and the QA mock.

Tokenisation is deliberately simple and fully deterministic: lowercase,
split on whitespace, strip surrounding punctuation and internal commas
(so "10,000" becomes the token "10000"), keep internal hyphens/dots
("14-day", "99.9"). A light stemmer (trailing s / es / ed / ing) is
applied to alphabetic tokens only, so "offered" matches "offer" and
"includes" matches "include", while numbers stay untouched.
"""

import re
import string

STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "does", "do", "did",
    "what", "how", "many", "much", "when", "where", "which", "who",
    "why", "it", "its", "of", "on", "in", "to", "for", "per", "by",
    "and", "or", "with", "from", "at", "as", "be", "can", "you", "your",
    "i", "me", "my", "we", "our", "there", "here", "this", "that",
    "these", "those", "if", "then", "than", "so", "very", "just",
    "about", "into", "over", "after", "before", "between", "through",
    "during", "under", "again", "once", "an", "have", "has", "had",
    "will", "would", "should", "could", "get", "gets", "go", "goes",
}

# Synonym map: canonical token -> list of equivalent phrases (each a list
# of tokens). Used ONLY by the synonym-aware judge variant and the QA
# retriever, so the base judge's lexical brittleness is measurable.
# "sso" <-> "single sign-on"; "united states" <-> "us";
# "weekday" <-> "monday to friday".
SYNONYMS = {
    # Keys and phrase tokens are STEMMED forms (see stem()): "states" -> "state".
    "sso": [["single", "sign-on"]],
    "united": [["us"]],
    "state": [["us"]],
    "weekday": [["monday", "friday"]],
    "friday": [["weekday"]],
}

_STRIP = string.punctuation.replace("-", "").replace(".", "")


def tokenize(text):
    """Lowercase, split on whitespace, strip punctuation/commas."""
    tokens = []
    for raw in text.lower().split():
        tok = raw.strip(_STRIP)
        tok = tok.replace(",", "")
        tok = tok.strip("$%")
        # Trailing sentence period: strip it, unless the token is a
        # decimal number ("99.9" keeps its dot; "month." becomes "month").
        if tok.endswith(".") and not re.fullmatch(r"\d+\.\d+", tok):
            tok = tok.rstrip(".")
        if tok:
            tokens.append(tok)
    return tokens


def stem(token):
    """Light stemmer for alphabetic tokens only; numbers untouched."""
    if token in _STEM_EXCEPTIONS:
        return _STEM_EXCEPTIONS[token]
    if not token.isalpha() or len(token) <= 3:
        return token
    for suffix in ("ing", "ed", "es"):
        if token.endswith(suffix) and len(token) - len(suffix) >= 3:
            return token[: -len(suffix)]
    if token.endswith("s") and not token.endswith("ss"):
        return token[: -len("s")]
    return token


# Words the naive stemmer would mangle ("united" -> "unit" breaks the
# "united states" <-> "us" synonym; "states" -> "stat" breaks the same
# key). Mapped to their correct stem.
_STEM_EXCEPTIONS = {"united": "united", "states": "state"}


def token_match(a, b):
    """Do two stemmed tokens match?

    Exact equality, or — for alphabetic tokens — one is a prefix of the
    other with the shorter side >= 4 chars ("monthly" matches "month",
    "integration" matches "integrate"), or they share a common prefix of
    >= 5 chars ("respond" matches "response" — neither is a prefix of
    the other, but they share the stem "respon"). Numbers and short
    tokens match exactly only, so "1000" never matches "10000" and "99"
    never matches "99.9".
    """
    if a == b:
        return True
    if not (a.isalpha() and b.isalpha()):
        return False
    if min(len(a), len(b)) >= 4 and (a.startswith(b) or b.startswith(a)):
        return True
    shared = 0
    for x, y in zip(a, b):
        if x != y:
            break
        shared += 1
    return shared >= 5


def content_tokens(text):
    """Stemmed, non-stopword tokens — the 'meaningful' words of a text."""
    return [stem(t) for t in tokenize(text) if stem(t) not in STOPWORDS]


def token_set(text):
    """Stemmed token set (all tokens, stopwords included) for fact checks."""
    return {stem(t) for t in tokenize(text)}


def expand_with_synonyms(tokens):
    """Add synonym-phrase tokens to a token set (for grounding checks)."""
    out = set(tokens)
    for tok in list(tokens):
        for phrase in SYNONYMS.get(tok, []):
            out.update(phrase)
    return out


def fact_present(fact_tokens, answer_tokens, use_synonyms):
    """A fact (list of tokens) is present when every token matches.

    Matching is token_match (exact stem, or alphabetic prefix >= 4 chars).
    With synonyms on, a token also matches when every token of one of its
    synonym phrases is present (e.g. fact token 'sso' matches an answer
    containing 'single' + 'sign-on'; fact tokens 'united'+'states' match
    an answer containing 'us').
    """
    for tok in fact_tokens:
        if any(token_match(tok, a) for a in answer_tokens):
            continue
        if use_synonyms:
            matched = False
            for phrase in SYNONYMS.get(tok, []):
                if all(any(token_match(p, a) for a in answer_tokens) for p in phrase):
                    matched = True
                    break
            if matched:
                continue
        return False
    return True
