# LLM-as-Judge — Rubric-Based Answer Judging, Validated Against Human Labels

**SYNTHETIC DATA — portfolio skill demo, not work experience.** All docs,
questions, and answers are hand-written about the fictional company
"Northwind Analytics". No real LLM is called anywhere: the judges are
deterministic, rule-based stand-ins, and the "human labels" are gold
verdicts assigned by construction when the answers were written. The
skill this demonstrates is the judge *methodology* — rubrics, agreement,
bias measurement, calibration — not production LLM-judge experience.

## The question

Every RAG/agent project in this portfolio (projects 3, 17, 19, 24, 32)
measures answers somehow — but who measures the measurer? An LLM-as-judge
is only useful if you can show it agrees with human labels, doesn't
favour the first or the longest answer, and knows when it is unsure.
This project builds three judges and validates each one against 40
hand-labelled answers, then uses the best judge to rank three prompt
variants of a QA system.

Picked from the Dec 11, 2026 job pools: EXL's Applied AI Engineer posting
lists "LLM-as-judge" explicitly in its eval stack (with recall@k, NDCG,
faithfulness, Ragas/DeepEval); FICO's Applied AI Engineer owns "system
prompts, tool descriptions, and evaluation prompts" plus regression
suites; Lumbra's Applied AI Engineer spends 25% of the role on
"evals/graders/regression suites". No earlier project covered the judge
itself — project 17 measures answers with deterministic metrics, project
24 uses a rule-based judge as one component of trajectory scoring, and
neither validates the judge.

## What is built

```
data/
  docs.json        10 short docs about fictional Northwind Analytics
  questions.json   22 questions (20 answerable + 2 unanswerable) with gold
                   facts, wrong values, and yes/no polarity
  answers.json     40 hand-written candidate answers (2 per answerable
                   question) with gold verdicts CORRECT / PARTIAL / WRONG
judge/
  text.py          tokenizer, light stemmer, synonym map, token matching
  judge.py         pointwise rubric judge, pairwise judge, checklist
                   judge, Cohen's kappa, ECE calibration
  qa.py            extractive QA mock: plain / strict / reason variants
run_eval.py        runs the whole evaluation, writes results/*.json
tests/             16 pytest checks (incl. byte-identical re-run)
```

### The judges

**Pointwise rubric judge** — four 0–5 rubrics per answer:
- *correctness*: 5 = every gold fact present, no wrong value; 3 = some
  facts; 2 = no facts but nothing false (true, non-responsive); 0 = a
  wrong value present or a yes/no polarity flip.
- *grounding*: share of the answer's content words found in the corpus.
- *completeness*: share of gold facts present.
- *conciseness*: answer length vs the gold answer (5 at ≤1.5×, down to 1
  past 6×).
- overall = (2·correctness + grounding + completeness + conciseness) / 5;
  verdict CORRECT ≥ 4.0, PARTIAL in (3.0, 4.0), WRONG ≤ 3.0.

**Pairwise judge** — compares two answers' overall scores; the higher
wins. When |score diff| ≤ 0.5 (a near-tie) it prefers the answer
presented FIRST — a documented stand-in for the position bias real LLM
judges show on near-ties. The flip rate is measured, not assumed.

**Checklist judge** — binary per-fact checks (CORRECT if all facts
present and no wrong value, PARTIAL if some, WRONG otherwise). It shares
the fact checks with the pointwise judge, so their agreement measures
implementation consistency, not independent validation.

**Synonym-aware variant** — the base judge matches tokens literally;
the `+synonyms` variant adds a small map (SSO ↔ "single sign-on",
"united states" ↔ "us", "weekday" ↔ "monday to friday"). The difference
between the two variants is itself a measured result.

## Results (all from real runs — `python run_eval.py`, re-run verified byte-identical)

### Agreement with gold labels (40 answers)

| Judge | Accuracy | Cohen's κ |
|---|---|---|
| Pointwise, base | 38/40 (0.95) | 0.911 |
| Pointwise, +synonyms | **40/40 (1.00)** | **1.000** |
| Checklist, base | 38/40 (0.95) | 0.911 |
| Checklist, +synonyms | **40/40 (1.00)** | **1.000** |

The synonym map fixes exactly the two base-judge misses, and nothing
else: q03-A ("No — single sign-on is only available on the Pro plan")
and q20-B ("Data residency is US only") are both correct answers the
literal judge marks PARTIAL because it cannot see that "single sign-on"
is SSO or that "US" is the United States. That is the lexical-brittleness
failure mode, measured: κ 0.911 → 1.000 from a 5-entry synonym map.
The two genuinely partial answers (q12-B lists 2 of 3 integrations,
q16-B omits the day-7 dunning email) are judged PARTIAL by every
variant. Pointwise-vs-checklist κ = 1.000 — the two judges agree
everywhere, as expected since they share the fact checks.

### Position bias (pairwise, 20 pairs, both orders)

| | |
|---|---|
| Decidable pairs (one answer clearly better) | 18/18 correct, in **both** orders |
| Genuine ties (both answers correct) | 2 (q18, q20) |
| Flip rate overall | **0.10 (2/20)** |
| Flips on ties | 2/2 — the judge resolves a tie by presentation order |
| Flips on clear pairs | **0/18** |

q18 is an exact tie (5.0 vs 5.0); q20 is a near-tie (5.0 vs 4.75,
inside the 0.5 band). The judge is unbiased whenever the answers are
separable and biased exactly where they are not — which is the honest
version of the LLM position-bias finding, on a deterministic stand-in.

### Verbosity bias (4 verbose-but-wrong answers)

| Judge | Fooled (picks the long wrong answer) |
|---|---|
| Length-only baseline (pick the longer answer) | **4/4** |
| Full rubric judge | **0/4** |
| No-conciseness ablation (rubric minus conciseness) | **0/4** |

Dropping the conciseness rubric changes nothing — correctness and
completeness already defeat verbosity on this set. Length is only a
signal when nothing else is measured, which is the point: a judge that
scores content cannot be fooled by padding, and the ablation proves
which rubric does the work.

### Calibration (synonym-aware pointwise judge)

Expected calibration error **0.093**. Binned: low confidence (n=2, mean
confidence 0.25) accuracy 1.00; mid (n=1, 0.60) 1.00; high (n=37, 0.95)
1.00. The judge is right in every bin — and least confident exactly on
the two partial answers, where it should hedge. With 40/40 verdicts
correct, this ECE measures underconfidence on partial answers, not
overconfidence on wrong ones; on a bigger set the same bins would show
whether that holds.

### Application: ranking three prompt variants with the judge

An extractive QA mock answers the same 22 questions three ways:
**plain** (always answer the best-overlap sentence), **strict** (abstain
when the best sentence shares no content word with the question),
**reason** (strict + one documented arithmetic rule: annual cost =
monthly price × paid months).

| Variant | Gold accuracy | Judge-estimated accuracy |
|---|---|---|
| plain | 16/22 (0.727) | 0.727 |
| strict | 18/22 (0.818) | 0.800 |
| reason | **19/22 (0.864)** | **0.850** |

Judge pairwise win counts: reason beats plain 3–0, strict beats plain
2–0, reason beats strict 1–0 — **the judge's ranking matches the gold
ranking exactly**. The ranking rests on 3 decidable questions (the other
19 are ties: the variants answer identically); that thin margin is
reported, not hidden. The judge's accuracy estimate matches gold on
answered questions for all three variants (0.727 / 0.800 / 0.850).

Where plain fails, and why (all four are retrieval/reasoning limits,
not judging limits): q03 retrieves the seats sentence instead of the SSO
sentence (word overlap can't tell "Starter plan" from "SSO"); q09
retrieves the refund-*window* sentence instead of the refund-*timing*
sentence (both share only the word "refund"); q16's answer is split
across two sentences and single-sentence extraction returns only the
first; q17 needs arithmetic ($99 × 10 = $990) that extractive QA cannot
do — the reason variant's arithmetic rule is what fixes it.

## How to run

```bash
python run_eval.py            # writes results/*.json
python -m pytest tests/ -q    # 16 checks, incl. byte-identical re-run
```

Stdlib only (pytest for tests). Re-running `run_eval.py` reproduces
`results/summary.json` byte-identically — no wall-clock values are
written.

## Known limitations (stated, not hidden)

- The judges are deterministic rule-based stand-ins, not LLMs: the
  numbers validate the *method* (rubrics, bias measurement, calibration)
  on a controlled set, not a production LLM judge.
- 40 answers / 22 questions is a small eval set, hand-built by the same
  person who wrote the judge — κ = 1.000 for the synonym variant is
  expected on a set this controlled, not a claim about real-world
  agreement. The value is in the failure modes found (synonym
  brittleness, position bias on ties, retrieval limits), each measured
  with an ablation or a second presentation order.
- Gold labels are assigned by construction (the defect was planted when
  the answer was written), not by independent annotators.
- The QA mock is single-sentence extractive: it cannot synthesise
  across sentences (q16) or do arithmetic without the hand-coded rule
  (q17).
- The checklist and pointwise judges share fact checks, so their κ =
  1.000 agreement is consistency, not independent validation.
