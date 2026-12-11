"""Tests for the LLM-as-judge project.

Expectations are the values measured on the committed run (see
results/summary.json); they pin the behaviour so a later change to the
judge or the data shows up as a failure instead of silently moving the
numbers. Tolerances are tight on counts, loose (±0.05) on kappa/ECE.
"""

import json
import os
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from judge.judge import (
    cohens_kappa,
    compare_pairwise,
    load_data,
    score_checklist,
    score_pointwise,
)
from judge.qa import ABSTAIN_TEXT, answer as qa_answer, split_sentences

SUMMARY = json.load(open(os.path.join(ROOT, "results", "summary.json")))


@pytest.fixture(scope="module")
def data():
    return load_data(ROOT)


def test_data_loads(data):
    docs, questions, answers = data
    assert len(docs) == 10
    assert len(questions) == 22
    assert len(answers) == 40
    assert sum(1 for q in questions if q.get("unanswerable")) == 2


def test_gold_facts_are_in_the_corpus(data):
    """Every gold fact token must appear in the docs (or via a synonym)."""
    docs, questions, _ = data
    from judge.text import SYNONYMS, content_tokens, expand_with_synonyms, stem, token_match

    vocab = set()
    for doc in docs:
        vocab.update(content_tokens(doc["text"]))
    vocab = expand_with_synonyms(vocab)
    for q in questions:
        for fact in q.get("facts", []):
            for tok in fact:
                tok = stem(tok)
                assert any(token_match(tok, v) for v in vocab) or any(
                    tok in phrase for phrases in SYNONYMS.values() for phrase in phrases
                ), f"{q['id']} fact token {tok!r} not in corpus"


def test_pointwise_base_accuracy(data):
    docs, questions, answers = data
    q_by_id = {q["id"]: q for q in questions}
    correct = sum(
        1
        for a in answers
        if score_pointwise(q_by_id[a["qid"]], a["text"], docs, use_synonyms=False)["verdict"]
        == a["gold_verdict"]
    )
    assert correct == 38  # the two synonym cases (q03-A, q20-B) are missed


def test_pointwise_synonym_accuracy(data):
    docs, questions, answers = data
    q_by_id = {q["id"]: q for q in questions}
    correct = sum(
        1
        for a in answers
        if score_pointwise(q_by_id[a["qid"]], a["text"], docs, use_synonyms=True)["verdict"]
        == a["gold_verdict"]
    )
    assert correct == 40  # the synonym map fixes both misses


def test_synonym_fixes_exactly_the_two_known_cases(data):
    docs, questions, answers = data
    q_by_id = {q["id"]: q for q in questions}
    fixed = []
    for a in answers:
        base = score_pointwise(q_by_id[a["qid"]], a["text"], docs, use_synonyms=False)
        syn = score_pointwise(q_by_id[a["qid"]], a["text"], docs, use_synonyms=True)
        if base["verdict"] != syn["verdict"]:
            fixed.append((a["qid"], a["variant"]))
    assert fixed == [("q03", "A"), ("q20", "B")]


def test_kappa_values():
    assert abs(SUMMARY["pointwise_base"]["kappa_vs_gold"] - 0.911) < 0.01
    assert SUMMARY["pointwise_synonym"]["kappa_vs_gold"] == 1.0


def test_checklist_matches_pointwise_on_gold(data):
    docs, questions, answers = data
    q_by_id = {q["id"]: q for q in questions}
    for a in answers:
        v, _, _ = score_checklist(q_by_id[a["qid"]], a["text"], use_synonyms=True)
        assert v == a["gold_verdict"]


def test_pairwise_flips_only_on_ties():
    pw = SUMMARY["pairwise"]
    assert pw["decidable_pairs"] == 18
    assert pw["decidable_correct_A_first"] == 18
    assert pw["decidable_correct_B_first"] == 18
    assert pw["tie_pairs"] == 2
    assert pw["flips_total"] == 2
    assert pw["flips_on_ties"] == 2
    assert pw["flips_on_clear_pairs"] == 0


def test_verbosity_ablations():
    v = SUMMARY["verbosity"]
    assert v["n_verbose_pairs"] == 4
    assert v["length_only_fooled"] == 4
    assert v["full_judge_fooled"] == 0
    assert v["no_conciseness_fooled"] == 0


def test_calibration_ece_is_small():
    assert SUMMARY["calibration_pointwise_synonym"]["ece"] < 0.20


def test_qa_variants_ranking():
    stats = SUMMARY["prompt_ranking_gold"]
    assert stats["reason"]["gold_correct"] == 19
    assert stats["strict"]["gold_correct"] == 18
    assert stats["plain"]["gold_correct"] == 16
    assert stats["strict"]["correct_abstentions"] == 2
    assert stats["reason"]["correct_abstentions"] == 2
    assert stats["plain"]["abstentions"] == 0


def test_qa_judge_ranking_matches_gold():
    wins = SUMMARY["prompt_ranking_judge_wins"]
    assert wins["plain_vs_reason"]["wins_reason"] == 3
    assert wins["plain_vs_reason"]["wins_plain"] == 0
    assert wins["plain_vs_strict"]["wins_strict"] == 2
    assert wins["plain_vs_strict"]["wins_plain"] == 0
    assert wins["strict_vs_reason"]["wins_reason"] == 1
    assert wins["strict_vs_reason"]["wins_strict"] == 0


def test_qa_reason_answers_annual_question(data):
    docs, _, _ = data
    sentences = split_sentences(docs)
    text, abstained, _ = qa_answer(
        "What does annual billing cost for the Growth plan?", sentences, "reason"
    )
    assert not abstained
    assert "$990" in text


def test_qa_strict_abstains_on_unanswerable(data):
    docs, _, _ = data
    sentences = split_sentences(docs)
    for q in ("What is the name of Northwind's CEO?",
              "How many employees work at Northwind?"):
        text, abstained, _ = qa_answer(q, sentences, "strict")
        assert abstained and text == ABSTAIN_TEXT


def test_pairwise_tie_break_is_first_presented():
    a = {"overall": 5.0}
    b = {"overall": 5.0}
    assert compare_pairwise(a, b) == "A"
    assert compare_pairwise(b, a) == "A"


def test_reproducibility():
    """A from-scratch re-run reproduces summary.json byte-identically."""
    before = open(os.path.join(ROOT, "results", "summary.json"), "rb").read()
    subprocess.run(
        [sys.executable, os.path.join(ROOT, "run_eval.py")],
        check=True, capture_output=True, cwd=ROOT,
    )
    after = open(os.path.join(ROOT, "results", "summary.json"), "rb").read()
    assert before == after
