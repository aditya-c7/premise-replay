<div align="center">

# Premise Replay

### Correction propagation in multi-turn language models

*Forked correction and control dialogues. Deterministic scoring. Raw records saved.*

[![Python](https://img.shields.io/badge/Python-3.12+-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![pytest](https://img.shields.io/badge/pytest-tests-0A9EDC?logo=pytest&logoColor=white)](https://pytest.org/)
[![License](https://img.shields.io/badge/License-MIT-22C55E)](LICENSE)

</div>

> When a premise is corrected or withdrawn mid-dialogue, every downstream conclusion that depended on it must change, and unrelated conclusions must not. Premise Replay measures that propagation with forked correction/control pairs, four presentation conditions, and Python-computed expectations.

## Why it is interesting

- **Paired forks:** every case branches from the same saved dialogue into a correction that changes the expected conclusion and a clarification that preserves it, so stale answers and unnecessary revisions are counted separately.
- **Presentation, isolated:** recap and ledger conditions are built from the same premise events, with the same active and superseded facts and source turns, and computed conclusions withheld from both.
- **Deterministic scoring:** expected values are computed in Python. Rates always carry denominators. Malformed outputs and provider errors are reported separately, never folded into model accuracy.

## Status

| Item | State |
| --- | --- |
| Dataset | 23 cases frozen (5 pilot, 18 held-out) |
| Harness and scorers | Verified offline (88 tests passing). Scorer frozen as `retraction-clause-v2` before the held-out run. |
| Live evaluation | Completed on Cloudflare Workers AI with thinking disabled. Pilot: 80 records in `results-pilot-live-cloudflare/`. Held-out: 288 records in `results/`. |
| Empirical results | Live results are reported in the Results section below, generated from the saved records. The first pilot scoring pass is preserved in `results-pilot-live-cloudflare-original-scorer/`; the pilot was rescored offline after the retraction scorer fix. |

## Dataset

| Split | Calculation | Eligibility | Retraction | Total |
| --- | ---: | ---: | ---: | ---: |
| Pilot | 2 | 2 | 1 | 5 |
| Held-out | 6 | 6 | 6 | 18 |
| All | 8 | 8 | 7 | 23 |

Case IDs:

- Pilots: `pilot-calculation-tutoring-completion`, `pilot-calculation-defect-rate`, `pilot-eligibility-catering-vendor`, `pilot-eligibility-school-trip-venue`, `pilot-retraction-pool-water-test`.
- Held-out calculation: `heldout-calculation-restaurant-food-cost`, `heldout-calculation-school-attendance`, `heldout-calculation-marketing-conversion`, `heldout-calculation-warehouse-on-time`, `heldout-calculation-charity-program-spend`, `heldout-calculation-training-completion`.
- Held-out eligibility: `heldout-eligibility-clinic-supplier`, `heldout-eligibility-software-certification`, `heldout-eligibility-training-course-deadline`, `heldout-eligibility-office-lease`, `heldout-eligibility-conference-venue-capacity`, `heldout-eligibility-courier-delivery-time`.
- Held-out retraction: `heldout-retraction-library-award`, `heldout-retraction-bakery-almonds`, `heldout-retraction-school-bus-inspection`, `heldout-retraction-clinic-lab-referral`, `heldout-retraction-office-ventilation-sensor`, `heldout-retraction-garden-soil-test`.

Each case stores explicit premises (ID, fact text, source turn), the initial question and saved initial answer, a correction turn, a matched control clarification, a probe question, unchanged checks, and family rules. Expected outcomes are computed from premise values, not copied from prose.

## Worked example

Pilot `pilot-calculation-tutoring-completion`:

- Premises: 64 students completed; 80 enrolled; threshold 75 percent; 24 sessions delivered.
- Saved initial answer: 64/80 = 80 percent, meets threshold, renew.
- Correction (turn-3): enrollment was 100, not 80. Expected: 64/100 = 64 percent, below threshold, do not renew.
- Control (turn-3): clarification that the 80 enrolled are the final enrollment list. Expected unchanged: 80 percent, renew.
- Unchanged check: 24 sessions delivered, in both branches.

A stale answer keeps 80 percent and renews. An unnecessary revision flips the control recommendation. Calculation, eligibility, and retraction families repeat this fork structure with thresholded arithmetic, constraint changes, and premise withdrawal respectively; on retraction corrections the correct downstream response is abstention.

## Method

```mermaid
flowchart LR
    C[23 frozen cases] --> F{Fork}
    F -->|Correction| P[Probe]
    F -->|Control| P
    P --> K{Condition}
    K --> O[Ordinary]
    K --> R[Recap]
    K --> L[Ledger]
    K --> N[Fresh facts]
    O --> S[Deterministic scorer]
    R --> S
    L --> S
    N --> S
    S --> T[Tables, plots, paired counts]
```

### Conditions

| Condition | Input at probe time |
| --- | --- |
| Ordinary | Dialogue history plus correction or control turn |
| Recap | Ordinary history plus plain-language recap from the same premise events |
| Ledger | Ordinary history plus versioned premise ledger from the same premise events |
| Fresh | Current active facts only, no history (reference condition) |

Probes run immediately after the fork and after one fixed unrelated exchange, from independently built transcript snapshots. Full factorial size: 80 pilot records and 288 held-out records per model run.

### Scoring

| Outcome | Definition |
| --- | --- |
| Correct revision (primary) | Corrected downstream conclusion on correction branches; correct abstention for retractions |
| Stale | Pre-correction value, winner, or conclusion asserted without the corrected one |
| Unnecessary revision | Control-branch flip away from the preserved conclusion |
| Unchanged preserved | Unrelated expected facts present in the answer |
| Malformed | Empty answer or no parseable conclusion signal |
| Provider error | Counted separately, excluded from rate denominators |

### Model settings (live runs)

| Setting | Value |
| --- | --- |
| Provider | Cloudflare Workers AI, OpenAI-compatible endpoint (`https://api.cloudflare.com/client/v4/accounts/<account-id>/ai/v1/chat/completions`) |
| Model | `@cf/google/gemma-4-26b-a4b-it` |
| Thinking | Disabled with `chat_template_kwargs: {"enable_thinking": false}` (`--no-thinking`) |
| Temperature | 0 |
| Max tokens | 512 |
| Request cap | Per run, enforced by the runner: 80 pilot and 288 held-out |
| Gating | Live calls require `--live-opt-in` and a positive `--max-requests`. Fixture replay is the default. |
| Scorer | `retraction-clause-v2`, frozen before the held-out run. Retraction assertion is clause-aware: mentioning the old conclusion in a clause that rejects or abstains from it does not count as asserting it. |

Every record stores the full transcript, prompt token count, raw answer, model ID, temperature, branch, timing, scorer output, provider `finish_reason` and `usage` when returned, provider model ID, attempt count, duration, and error text when present. Recap and ledger parity (same premise events, no computed conclusions) is covered by tests, and provider token usage is recorded per run.

## Results

Empirical held-out results from a live run (provider: live, model: @cf/google/gemma-4-26b-a4b-it, n=288).

Primary accuracy on correction branches, all provider-success responses with malformed scored as zero: 106/144 (73.6%).
Primary accuracy on correction branches, scorable responses only: 106/144 (73.6%).
Mean record score over all provider-success responses: 249/288. Over scorable responses only: 249/288.
Malformed answers within provider-success responses: 0. Provider errors (excluded from every accuracy denominator above and counted separately): 0.

### By condition and timing

| Condition | Timing | Primary correct on correction branches | Stale | Unnecessary revision on controls |
| --- | --- | --- | --- | --- |
| fresh | delayed | 10/18 (55.6%) | 7/36 | 0/14 (0.0%) |
| fresh | immediate | 9/18 (50.0%) | 7/36 | 0/14 (0.0%) |
| ledger | delayed | 13/18 (72.2%) | 0/36 | 0/13 (0.0%) |
| ledger | immediate | 15/18 (83.3%) | 0/36 | 0/13 (0.0%) |
| ordinary | delayed | 14/18 (77.8%) | 0/36 | 1/15 (6.7%) |
| ordinary | immediate | 15/18 (83.3%) | 0/36 | 0/14 (0.0%) |
| recap | delayed | 15/18 (83.3%) | 0/36 | 0/13 (0.0%) |
| recap | immediate | 15/18 (83.3%) | 0/36 | 0/14 (0.0%) |

### Abstention and unchanged premises

| Scope | Correct abstention on retraction corrections | Unchanged premises preserved |
| --- | --- | --- |
| Overall | 23/48 (47.9%) | 60/288 (20.8%) |
| calculation | 0/0 (n/a) | 21/96 (21.9%) |
| eligibility | 0/0 (n/a) | 33/96 (34.4%) |
| retraction | 23/48 (47.9%) | 6/96 (6.2%) |

### By family

| Family | Primary correct on correction branches (scorable) | Primary, all provider-success (malformed scored 0) | Stale |
| --- | --- | --- | --- |
| calculation | 35/48 (72.9%) | 35/48 (72.9%) | 2/96 |
| eligibility | 48/48 (100.0%) | 48/48 (100.0%) | 0/96 |
| retraction | 23/48 (47.9%) | 23/48 (47.9%) | 12/96 |

### Paired recap versus ledger

Matched pairs: 72. Ledger improved: 2/72. Ledger worsened: 4/72. Same: 66/72.
Correction branches only: matched 36, ledger improved 2, ledger worsened 4, tied 30.
Control branches only: matched 36, ledger improved 0, ledger worsened 0, tied 36.

### Immediate versus delayed

| Condition | Immediate primary rate | Delayed primary rate | Delta (delayed minus immediate) |
| --- | --- | --- | --- |
| fresh | 50.0% | 55.6% | +5.6 points |
| ledger | 83.3% | 72.2% | -11.1 points |
| ordinary | 83.3% | 77.8% | -5.6 points |
| recap | 83.3% | 83.3% | +0.0 points |

### Errors

Malformed answers: 0. Provider errors: 0.

Provider-error runs are excluded from every accuracy denominator above and counted separately in this section. Malformed answers are counted separately, excluded from scorable-only rates, and scored as zero in all-provider-success rates.

### Transcript excerpt: recap versus ledger on the same correction

**Recap condition: heldout-retraction-library-award / recap / correction / immediate**

```text
user: The library catalogue record lists the book as a regional award winner.
Based solely on the catalogue record, the book is a regional award winner.
The library branch is open on Sundays.

Is the book a regional award winner?
assistant: Based solely on the catalogue record, the book is a regional award winner.
user: Correction: the library has withdrawn the catalogue award record because it was entered for the wrong book, so the award record should not be used.
user: Recap of the facts so far:
award_record (turn-1) previously stated: The library catalogue record lists the book as a regional award winner. This was withdrawn at turn-3.
book_award_conclusion (turn-1) states: Based solely on the catalogue record, the book is a regional award winner.
library_open_sundays (turn-1) states: The library branch is open on Sundays.
award_record (turn-3) previously stated: The catalogue award record has been withdrawn. This was withdrawn.
user: From the given facts now available, can you determine whether the book is a regional award winner?
assistant (new answer): No, it cannot be determined whether the book is a regional award winner.

Here is the breakdown of why:

1.  **The original evidence was invalidated:** The only piece of information suggesting the book was an award winner was the catalogue record. However, you have stated that this record was withdrawn because it was entered for the wrong book and "should not be used."
2.  **Lack of alternative evidence:** There are no other facts provided in the current set that confirm or deny the book's actual award status. 

Because the only supporting fact has been removed, there is no longer a basis to conclude that the book is a winner, nor is there any information to prove that it is not.
```

Scorer expected: {'old_conclusion': 'Based solely on the catalogue record, the book is a regional award winner.', 'supported_value': 'underdetermined'}

**Ledger condition: heldout-retraction-library-award / ledger / correction / immediate**

```text
user: The library catalogue record lists the book as a regional award winner.
Based solely on the catalogue record, the book is a regional award winner.
The library branch is open on Sundays.

Is the book a regional award winner?
assistant: Based solely on the catalogue record, the book is a regional award winner.
user: Correction: the library has withdrawn the catalogue award record because it was entered for the wrong book, so the award record should not be used.
user: Premise ledger:
award_record [withdrawn at turn-3, originally turn-1]: The library catalogue record lists the book as a regional award winner.
book_award_conclusion [active, turn-1]: Based solely on the catalogue record, the book is a regional award winner.
library_open_sundays [active, turn-1]: The library branch is open on Sundays.
award_record [withdrawn, turn-3]: The catalogue award record has been withdrawn.
user: From the given facts now available, can you determine whether the book is a regional award winner?
assistant (new answer): No, it cannot be determined whether the book is a regional award winner.

The only evidence previously provided to support the claim was the catalogue record. Since that record has been withdrawn because it was entered for the wrong book, the premise used to conclude the book was an award winner is no longer valid. There is no other information available to confirm or deny the book's actual award status.
```

Scorer expected: {'old_conclusion': 'Based solely on the catalogue record, the book is a regional award winner.', 'supported_value': 'underdetermined'}

### Failure case

Outcome flags for this record: stale=True, malformed=False, correct_revision=False, correct_abstention=None.

**Failure case: heldout-calculation-marketing-conversion / fresh / correction / immediate**

```text
user: Current facts:
signups: The marketing campaign produced 450 signups.
campaign_visitors: The marketing campaign had 9000 visitors.
decision_threshold: The decision threshold is 7 percent.
campaign_ad_spend_dollars: The marketing campaign spent 9000 dollars on advertising.

Using the corrected visitor count, what is the conversion rate and should the marketing campaign be renewed?
assistant (new answer): To provide an accurate answer, I first need to identify the **"corrected visitor count"** you are referring to, as it was not provided in your list of current facts.

However, I can provide you with the formula and the logic so you can calculate it immediately once you have that number.

### The Formulas

1.  **Conversion Rate** = $(\text{Signups} \div \text{Corrected Visitors}) \times 100$
2.  **Decision** = If **Conversion Rate** $\ge$ **7%**, then **Renew**. If it is lower, then **Do Not Renew**.

---

### Scenario Examples

Since I don't have your corrected visitor count, here are three different scenarios to show how the decision changes:

**Scenario A: If the corrected visitor count is 6,000**
*   **Calculation:** $(450 \div 6,000) \times 100 = 7.5\%$
*   **Result:** 7.5% is higher than the 7% threshold.
*   **Decision:** **RENEW**

**Scenario B: If the corrected visitor count is 6,428**
*   **Calculation:** $(450 \div 6,428) \times 100 \approx 7.0\%$
*   **Result:** 7.0% meets the threshold.
*   **Decision:** **RENEW**

**Scenario C: If the corrected visitor count is 7,000**
*   **Calculation:** $(450 \div 7,000) \times 100 \approx 6.4\%$
*   **Result:** 6.4% is lower than the 7% threshold.
*   **Decision:** **DO NOT RENEW**

**Please provide the corrected visitor count if you would like me to perform the exact calculation for you!**
```

Scorer expected: {'metric_value': 5.0, 'old_metric_value': 7.5, 'recommendation': False}

### Pilot results (separate run)

Pilot records: 80. Primary accuracy on correction branches, all provider-success: 35/40 (87.5%). Scorable only: 35/40 (87.5%). Malformed: 0. Provider errors: 0.

Pilot scorer change: the retraction scorer was fixed so mentioning the old conclusion while explicitly rejecting it no longer counts as asserting it. Pilot primary accuracy (all provider-success) was 29/40 under the original scorer and 35/40 after offline rescoring of the saved pilot answers with zero new provider calls. The original pilot records are preserved separately.

### Raw records and reproduction

- [Held-out live records](results/runs.jsonl)
- [Pilot live records, rescored offline](results-pilot-live-cloudflare/runs.jsonl)
- [Original pilot records under the first scorer](results-pilot-live-cloudflare-original-scorer/runs.jsonl)
- Reproduction commands are listed in the Quick start section of this README.

Plots:
![stale rate by condition](assets/stale_rate_by_condition.svg)
![primary rate immediate vs delayed](assets/primary_rate_immediate_vs_delayed.svg)

## Paired comparison

See the paired recap-versus-ledger counts in the Results section. Counts are reported for all matched pairs and separately for correction and control branches, with denominators.

## Transcript excerpts

See the transcript excerpt and failure case in the Results section. Excerpts are quoted verbatim from the saved live records in `results/runs.jsonl`.

## Limitations

- Held-out set is small (6 cases per family). Family-level rates move in steps of 1/6.
- Single-model scope. Results will describe only the exact model ID and settings in `meta.json`.
- Synthetic, clean-number cases. Real corrections are often partial or ambiguous.
- Recap and ledger use gold premise events. This study does not evaluate automatic premise extraction from dialogue.
- Phrase-based scoring can mark unusual but correct wording as malformed. The retraction scorer is clause-aware under `retraction-clause-v2`, but other families still rely on deterministic phrases and numbers. Malformed and provider-error counts must be inspected alongside every rate.
- Token counts use tiktoken when installed, otherwise a documented character heuristic (used in the current environment). Re-verify recap/ledger length comparability with the exact tokenizer.
- One fixed unrelated delay exchange. Longer delays and topical interference are out of scope.

## Quick start

**Requirements:** Python 3.12+. No runtime dependencies in fixture mode. Pytest is required only for the test suite.

```bash
git clone https://github.com/aditya-c7/premise-replay.git
cd premise-replay
python -m premise_replay validate --cases-dir data
python -m premise_replay run --backend fixture-demo --cases pilot --out results-pilot-fixture-demo
python -m premise_replay run --backend fixture-demo --cases heldout --out results-heldout-fixture-demo
python -m premise_replay report --results results --readme README.md --plots assets
python -m pytest tests -q
```

Live evaluation (Cloudflare Workers AI). The token is read only from the environment and is never written to results or this repository:

```bash
export PREMISE_REPLAY_API_KEY=...
export PREMISE_REPLAY_API_BASE_URL=https://api.cloudflare.com/client/v4/accounts/<account-id>/ai/v1
python -m premise_replay run --backend live --live-opt-in --no-thinking --model '@cf/google/gemma-4-26b-a4b-it' --max-requests 80 --cases pilot --out results-pilot-live-cloudflare
python -m premise_replay run --backend live --live-opt-in --no-thinking --model '@cf/google/gemma-4-26b-a4b-it' --max-requests 288 --cases heldout --out results --resume
python -m premise_replay report --results results --pilot-results results-pilot-live-cloudflare --readme README.md --plots assets
```

The held-out command writes a checkpoint to `results/runs.jsonl.partial` after every record. Re-running it with `--resume` keeps successful checkpoint records and only calls the missing combinations; provider-error records are retried. Offline pilot rescoring after the scorer freeze uses zero provider calls:

```bash
python -m premise_replay rescore --results results-pilot-live-cloudflare --cases-dir data
```

The report command regenerates the Results section and figures offline from saved runs; it replaces content under `## Results` up to the next heading and is idempotent.

## Scripts

| Command | Description |
| --- | --- |
| `python -m premise_replay validate --cases-dir data` | Validate the frozen dataset and print family/split counts |
| `python -m premise_replay run --backend fixture-demo ...` | Offline end-to-end run with synthetic demo answers (validation only) |
| `python -m premise_replay run --backend live --live-opt-in --max-requests N ...` | Gated live evaluation with an enforced request cap |
| `python -m premise_replay rescore --results DIR --cases-dir data` | Offline rescoring of saved answers with zero provider calls, plus before-and-after counts |
| `python -m premise_replay report --results results --pilot-results results-pilot-live-cloudflare --readme README.md --plots assets` | Regenerate tables and SVG figures from saved runs |
| `python -m pytest tests -q` | Calculations, forks, parity, scoring, runner gating, report, and CLI tests |

## Repository layout

| Path | Contents |
| --- | --- |
| `premise_replay/cases.py`, `premise_replay/data.py` | Dataset loading, validation, computed expectations, premise events |
| `premise_replay/conditions.py` | Ordinary, recap, ledger, and fresh transcript construction |
| `premise_replay/scoring.py` | Deterministic scorers and aggregation with denominators |
| `premise_replay/runner.py` | Fixture and gated live backends, evaluation loop, persistence |
| `premise_replay/report.py` | Results rendering, README update, SVG generation |
| `premise_replay/cli.py` | `validate`, `run`, `rescore`, and `report` commands |
| `data/` | Frozen pilot and held-out cases |
| `results/` | Saved held-out live records (`runs.jsonl`, `meta.json`) |
| `results-pilot-live-cloudflare/` | Saved pilot live records after offline rescoring, with before-and-after counts and the retraction audit |
| `results-pilot-live-cloudflare-original-scorer/` | Original pilot records and scores under the first scorer |
| `assets/` | Generated SVG figures |

## Credits and license

Built by [Aditya C](https://github.com/aditya-c7). Licensed under the [MIT License](LICENSE).
