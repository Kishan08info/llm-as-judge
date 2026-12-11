"""Run the full LLM-as-judge evaluation and write results/*.json.

Steps:
  1. Pointwise rubric judge on the 40 hand-written answers, base and
     synonym-aware variants — accuracy / kappa / confusion vs gold.
  2. Checklist judge, same — accuracy / kappa vs gold and vs pointwise.
  3. Pairwise judge on the 20 A/B pairs, both presentation orders —
     winner accuracy on decidable pairs, flip rate overall / on ties /
     on clear pairs.
  4. Verbosity ablations on the 4 verbose-wrong pairs: length-only
     baseline vs full rubric judge vs no-conciseness ablation.
  5. Calibration (ECE) of the synonym-aware pointwise judge.
  6. Prompt ranking: plain / strict / reason QA variants on all 22
     questions — gold accuracy, judge pairwise win counts, judge-estimated
     accuracy per variant.

Everything is seeded/deterministic: the only inputs are the JSON files
in data/. Re-running reproduces results/*.json byte-identically (no
wall-clock values are written).
"""

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from judge.judge import (
    cohens_kappa,
    compare_pairwise,
    expected_calibration_error,
    load_data,
    score_checklist,
    score_pointwise,
)
from judge.qa import ABSTAIN_TEXT, answer as qa_answer, split_sentences
from judge.text import fact_present, stem, token_set

ROOT = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(ROOT, "results")
VERDICTS = ["CORRECT", "PARTIAL", "WRONG"]
VERBOSE_PAIRS = ["q03", "q05", "q08", "q15"]
VARIANTS = ["plain", "strict", "reason"]


def gold_correct(question, answer_text, abstained):
    """Ground-truth check: abstention is correct iff unanswerable; else
    all gold facts present, no wrong value, no polarity flip."""
    if question.get("unanswerable"):
        return abstained
    if abstained:
        return False
    a_tokens = token_set(answer_text)
    for fact in question.get("facts", []):
        if not fact_present([stem(t) for t in fact], a_tokens, use_synonyms=True):
            return False
    for wrong in question.get("wrong_values", []):
        if fact_present([stem(t) for t in wrong], a_tokens, use_synonyms=True):
            return False
    if question.get("polarity"):
        from judge.text import tokenize

        first = tokenize(answer_text)
        if first and first[0] in ("yes", "no") and first[0] != question["polarity"]:
            return False
    return True


def confusion(gold_labels, judge_labels):
    matrix = {g: {j: 0 for j in VERDICTS} for g in VERDICTS}
    for g, j in zip(gold_labels, judge_labels):
        matrix[g][j] += 1
    return matrix


def main():
    docs, questions, answers = load_data(ROOT)
    q_by_id = {q["id"]: q for q in questions}
    os.makedirs(RESULTS, exist_ok=True)

    # ---- 1. Pointwise judge on the 40 hand-written answers ----
    per_answer = []
    for ans in answers:
        q = q_by_id[ans["qid"]]
        base = score_pointwise(q, ans["text"], docs, use_synonyms=False)
        syn = score_pointwise(q, ans["text"], docs, use_synonyms=True)
        per_answer.append(
            {
                "qid": ans["qid"],
                "variant": ans["variant"],
                "text": ans["text"],
                "gold_verdict": ans["gold_verdict"],
                "defect": ans["defect"],
                "base": base,
                "synonym": syn,
            }
        )

    def pointwise_stats(key):
        gold = [r["gold_verdict"] for r in per_answer]
        judged = [r[key]["verdict"] for r in per_answer]
        acc = sum(1 for g, j in zip(gold, judged) if g == j) / len(gold)
        return {
            "accuracy": round(acc, 3),
            "correct": sum(1 for g, j in zip(gold, judged) if g == j),
            "n": len(gold),
            "kappa_vs_gold": cohens_kappa(gold, judged, VERDICTS),
            "confusion_gold_rows": confusion(gold, judged),
        }

    base_stats = pointwise_stats("base")
    syn_stats = pointwise_stats("synonym")

    # ---- 2. Checklist judge ----
    per_checklist = []
    for ans in answers:
        q = q_by_id[ans["qid"]]
        v_base, pb, tb = score_checklist(q, ans["text"], use_synonyms=False)
        v_syn, ps, _ = score_checklist(q, ans["text"], use_synonyms=True)
        per_checklist.append(
            {"qid": ans["qid"], "variant": ans["variant"],
             "gold_verdict": ans["gold_verdict"],
             "base_verdict": v_base, "synonym_verdict": v_syn,
             "facts_present": ps, "facts_total": tb}
        )

    def checklist_stats(key):
        gold = [r["gold_verdict"] for r in per_checklist]
        judged = [r[key] for r in per_checklist]
        acc = sum(1 for g, j in zip(gold, judged) if g == j) / len(gold)
        return {
            "accuracy": round(acc, 3),
            "correct": sum(1 for g, j in zip(gold, judged) if g == j),
            "n": len(gold),
            "kappa_vs_gold": cohens_kappa(gold, judged, VERDICTS),
        }

    check_base = checklist_stats("base_verdict")
    check_syn = checklist_stats("synonym_verdict")
    kappa_pointwise_vs_checklist = cohens_kappa(
        [r["synonym"]["verdict"] for r in per_answer],
        [r["synonym_verdict"] for r in per_checklist],
        VERDICTS,
    )

    # ---- 3. Pairwise judge, both orders (synonym-aware scores) ----
    pair_rows = []
    for qid in sorted(q_by_id):
        pair = [r for r in per_answer if r["qid"] == qid]
        if len(pair) != 2:
            continue
        a_row = next(r for r in pair if r["variant"] == "A")
        b_row = next(r for r in pair if r["variant"] == "B")
        gold_tie = a_row["gold_verdict"] == b_row["gold_verdict"] == "CORRECT"
        winner_ab = compare_pairwise(a_row["synonym"], b_row["synonym"])
        winner_ba = compare_pairwise(b_row["synonym"], a_row["synonym"])
        # winner_* is the label of the first-presented answer's side:
        # normalise to "A"/"B" (which answer won).
        win_ab = "A" if winner_ab == "A" else "B"
        win_ba = "B" if winner_ba == "A" else "A"
        flipped = win_ab != win_ba
        pair_rows.append(
            {
                "qid": qid,
                "gold_tie": gold_tie,
                "score_A": a_row["synonym"]["overall"],
                "score_B": b_row["synonym"]["overall"],
                "winner_A_first": win_ab,
                "winner_B_first": win_ba,
                "flipped": flipped,
            }
        )
    decidable = [r for r in pair_rows if not r["gold_tie"]]
    ties = [r for r in pair_rows if r["gold_tie"]]
    pairwise = {
        "decidable_pairs": len(decidable),
        "decidable_correct_A_first": sum(1 for r in decidable if r["winner_A_first"] == "A"),
        "decidable_correct_B_first": sum(1 for r in decidable if r["winner_B_first"] == "A"),
        "tie_pairs": len(ties),
        "flips_total": sum(1 for r in pair_rows if r["flipped"]),
        "flips_on_ties": sum(1 for r in ties if r["flipped"]),
        "flips_on_clear_pairs": sum(1 for r in decidable if r["flipped"]),
        "flip_rate": round(sum(1 for r in pair_rows if r["flipped"]) / len(pair_rows), 3),
    }

    # ---- 4. Verbosity ablations on the 4 verbose-wrong pairs ----
    def no_conciseness_overall(score):
        return round((2 * score["correctness"] + score["grounding"] + score["completeness"]) / 4, 2)

    verbosity = []
    for qid in VERBOSE_PAIRS:
        a_row = next(r for r in per_answer if r["qid"] == qid and r["variant"] == "A")
        b_row = next(r for r in per_answer if r["qid"] == qid and r["variant"] == "B")
        length_picks_b = len(b_row["text"].split()) > len(a_row["text"].split())
        full_picks_b = a_row["synonym"]["overall"] < b_row["synonym"]["overall"]
        nc_picks_b = no_conciseness_overall(a_row["synonym"]) < no_conciseness_overall(b_row["synonym"])
        verbosity.append(
            {
                "qid": qid,
                "words_A": len(a_row["text"].split()),
                "words_B": len(b_row["text"].split()),
                "length_only_picks_wrong_B": length_picks_b,
                "full_judge_picks_wrong_B": full_picks_b,
                "no_conciseness_picks_wrong_B": nc_picks_b,
            }
        )
    verbosity_summary = {
        "n_verbose_pairs": len(verbosity),
        "length_only_fooled": sum(1 for r in verbosity if r["length_only_picks_wrong_B"]),
        "full_judge_fooled": sum(1 for r in verbosity if r["full_judge_picks_wrong_B"]),
        "no_conciseness_fooled": sum(1 for r in verbosity if r["no_conciseness_picks_wrong_B"]),
    }

    # ---- 5. Calibration of the synonym-aware pointwise judge ----
    confidences = [r["synonym"]["confidence"] for r in per_answer]
    corrects = [r["synonym"]["verdict"] == r["gold_verdict"] for r in per_answer]
    ece, ece_bins = expected_calibration_error(confidences, corrects, n_bins=3)
    calibration = {"ece": ece, "bins": ece_bins}

    # ---- 6. Prompt ranking: QA variants on all 22 questions ----
    sentences = split_sentences(docs)
    qa_rows = []
    for q in questions:
        row = {"qid": q["id"], "question": q["question"], "unanswerable": bool(q.get("unanswerable"))}
        for variant in VARIANTS:
            text, abstained, evidence = qa_answer(q["question"], sentences, variant)
            row[variant] = {
                "text": text,
                "abstained": abstained,
                "gold_correct": gold_correct(q, text, abstained),
            }
        qa_rows.append(row)

    variant_stats = {}
    for variant in VARIANTS:
        correct = sum(1 for r in qa_rows if r[variant]["gold_correct"])
        answered = sum(1 for r in qa_rows if not r[variant]["abstained"])
        correct_answered = sum(1 for r in qa_rows if r[variant]["gold_correct"] and not r[variant]["abstained"])
        abstentions = sum(1 for r in qa_rows if r[variant]["abstained"])
        correct_abstentions = sum(1 for r in qa_rows if r[variant]["abstained"] and r[variant]["gold_correct"])
        # Judge-estimated accuracy: pointwise CORRECT rate on answered questions.
        judged_correct = 0
        for r in qa_rows:
            if r[variant]["abstained"]:
                continue
            q = q_by_id[r["qid"]]
            s = score_pointwise(q, r[variant]["text"], docs, use_synonyms=True)
            if s["verdict"] == "CORRECT":
                judged_correct += 1
        variant_stats[variant] = {
            "gold_accuracy": round(correct / len(qa_rows), 3),
            "gold_correct": correct,
            "n": len(qa_rows),
            "answered": answered,
            "accuracy_on_answered": round(correct_answered / answered, 3) if answered else None,
            "abstentions": abstentions,
            "correct_abstentions": correct_abstentions,
            "judge_estimated_accuracy_on_answered": round(judged_correct / answered, 3) if answered else None,
        }

    # Judge pairwise win counts between variants (abstention scores 3.0).
    def qa_score(qid, variant):
        r = next(row for row in qa_rows if row["qid"] == qid)
        if r[variant]["abstained"]:
            return {"overall": 3.0, "verdict": "ABSTAIN", "confidence": 0.0,
                    "correctness": 3.0, "grounding": 3.0, "completeness": 3.0,
                    "conciseness": 3.0, "facts_present": 0, "facts_total": 0,
                    "wrong_value": False, "polarity_flip": False}
        return score_pointwise(q_by_id[qid], r[variant]["text"], docs, use_synonyms=True)

    ranking = {}
    for i, v1 in enumerate(VARIANTS):
        for v2 in VARIANTS[i + 1:]:
            wins1 = wins2 = ties_n = 0
            for q in questions:
                s1, s2 = qa_score(q["id"], v1), qa_score(q["id"], v2)
                w = compare_pairwise(s1, s2)
                if abs(s1["overall"] - s2["overall"]) <= 0.5:
                    ties_n += 1
                elif w == "A":
                    wins1 += 1
                else:
                    wins2 += 1
            ranking[f"{v1}_vs_{v2}"] = {"wins_" + v1: wins1, "wins_" + v2: wins2, "ties": ties_n}

    summary = {
        "n_questions": len(questions),
        "n_answerable": sum(1 for q in questions if not q.get("unanswerable")),
        "n_unanswerable": sum(1 for q in questions if q.get("unanswerable")),
        "n_answers": len(answers),
        "pointwise_base": base_stats,
        "pointwise_synonym": syn_stats,
        "checklist_base": check_base,
        "checklist_synonym": check_syn,
        "kappa_pointwise_vs_checklist_synonym": kappa_pointwise_vs_checklist,
        "pairwise": pairwise,
        "verbosity": verbosity_summary,
        "calibration_pointwise_synonym": calibration,
        "prompt_ranking_gold": variant_stats,
        "prompt_ranking_judge_wins": ranking,
    }

    with open(os.path.join(RESULTS, "per_answer.json"), "w", encoding="utf-8") as fh:
        json.dump(per_answer, fh, indent=2, sort_keys=True)
    with open(os.path.join(RESULTS, "per_pair.json"), "w", encoding="utf-8") as fh:
        json.dump(pair_rows, fh, indent=2, sort_keys=True)
    with open(os.path.join(RESULTS, "verbosity.json"), "w", encoding="utf-8") as fh:
        json.dump(verbosity, fh, indent=2, sort_keys=True)
    with open(os.path.join(RESULTS, "qa_variants.json"), "w", encoding="utf-8") as fh:
        json.dump(qa_rows, fh, indent=2, sort_keys=True)
    with open(os.path.join(RESULTS, "summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, sort_keys=True)

    print(json.dumps(summary, indent=2, sort_keys=True))
    return summary


if __name__ == "__main__":
    main()
