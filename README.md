<div align="center">

# Premise Replay

### Correction propagation in multi-turn language models

*Forked correction and control dialogues. Deterministic scoring. Raw records saved.*

[![Python](https://img.shields.io/badge/Python-3.12+-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![pytest](https://img.shields.io/badge/pytest-tests-0A9EDC?logo=pytest&logoColor=white)](https://pytest.org/)
[![License](https://img.shields.io/badge/License-MIT-22C55E)](LICENSE)

</div>

When a fact changes mid-conversation, does the model update the decision that depends on it?

Each case forks a dialogue into a correction branch (conclusion changes) and a control branch (unchanged), probed in four presentations, immediately and after an unrelated exchange. Expectations are computed in Python.

## Results

**Gemma 4 scored 106/144 correction probes (73.6%) under the frozen scorer.**

Held-out evaluation: one model (`@cf/google/gemma-4-26b-a4b-it`), 18 cases, 288 responses, 0 malformed, 0 provider errors.

### One replay

Shared correction: 800 students were enrolled at the school on the attendance count day, not 720 students.

Expected answer: 85.5% and do not renew.

| Condition | Verbatim excerpt | Frozen scorer |
| --- | --- | --- |
| ordinary | 85.5% ... Decision: The program should not be renewed | Correct |
| recap | rate of 85.5% is below the decision threshold of 90%, the attendance incentive program should not be renewed | Correct |
| ledger | 85.5% ... Recommendation: No, the attendance incentive program should not be renewed | Incorrect |
| fresh (reference) | of 85.5% is lower than the decision threshold of 90%, the attendance incentive program should not be renewed | Correct |

All four recommend against renewal; the frozen scorer labels ledger incorrect. Raw replies: [recap line 22](results/runs.jsonl#L22), [ledger line 26](results/runs.jsonl#L26).

### Results by condition

Primary correct, correction branches:

| Condition | Primary correct |
| --- | --- |
| ordinary | 29/36 (80.6%) |
| recap | 30/36 (83.3%) |
| ledger | 28/36 (77.8%) |
| fresh (reference) | 19/36 (52.8%) |

Paired recap versus ledger, correction branches: 2 improved, 4 worsened, 30 tied (36 pairs).

Post-hoc manual audit: all 12 replies in the 6 discordant correction pairs are manually correct; 6 frozen labels are false negatives. Frozen scores are unchanged.

![Horizontal bar chart of primary accuracy by case type: eligibility 48/48 (100.0%), calculation 35/48 (72.9%), retraction 23/48 (47.9%).](assets/results_by_case_type.svg)

Raw records: [Held-out records](results/runs.jsonl); [Pilot records](results-pilot-live/runs.jsonl); [Original pilot records](results-pilot-live-original-scorer/runs.jsonl).

Offline reproduction:

```bash
python -m premise_replay report --results results --pilot-results results-pilot-live --readme README.md --plots assets
```

<details>
<summary>Full tables, transcripts, settings, pilot history, and live commands</summary>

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

#### Post-hoc audit of discordant correction pairs

Manual verdicts were assigned from the raw replies after the frozen run. Disagreement below means a frozen label differs from the manual verdict.

| Case | Timing | Recap frozen | Recap manual | Ledger frozen | Ledger manual |
| --- | --- | --- | --- | --- | --- |
| heldout-calculation-school-attendance | delayed | Correct | correct | Incorrect | correct |
| heldout-retraction-bakery-almonds | delayed | Correct | correct | Incorrect | correct |
| heldout-retraction-clinic-lab-referral | delayed | Incorrect | correct | Correct | correct |
| heldout-retraction-clinic-lab-referral | immediate | Correct | correct | Incorrect | correct |
| heldout-retraction-library-award | delayed | Correct | correct | Incorrect | correct |
| heldout-retraction-library-award | immediate | Incorrect | correct | Correct | correct |

- Five retraction disagreements: a premise-mention clause was counted as asserting the old conclusion although adjacent clauses withdraw it or state there is no basis to conclude.
- One calculation disagreement: the label Recommendation triggered a positive parse although the reply says the program should not be renewed.

#### Settings and live commands

Model: `@cf/google/gemma-4-26b-a4b-it`. Temperature: 0. Max tokens: 512. Thinking disabled: True. Scorer: retraction-clause-v2.

```bash
export PREMISE_REPLAY_API_KEY=...
export PREMISE_REPLAY_API_BASE_URL=<api-base-url>
python -m premise_replay run --backend live --live-opt-in --no-thinking --model '@cf/google/gemma-4-26b-a4b-it' --max-requests 288 --cases heldout --out results --resume
```

Case IDs in this run: `heldout-calculation-charity-program-spend`, `heldout-calculation-marketing-conversion`, `heldout-calculation-restaurant-food-cost`, `heldout-calculation-school-attendance`, `heldout-calculation-training-completion`, `heldout-calculation-warehouse-on-time`, `heldout-eligibility-clinic-supplier`, `heldout-eligibility-conference-venue-capacity`, `heldout-eligibility-courier-delivery-time`, `heldout-eligibility-office-lease`, `heldout-eligibility-software-certification`, `heldout-eligibility-training-course-deadline`, `heldout-retraction-bakery-almonds`, `heldout-retraction-clinic-lab-referral`, `heldout-retraction-garden-soil-test`, `heldout-retraction-library-award`, `heldout-retraction-office-ventilation-sensor`, `heldout-retraction-school-bus-inspection`.

#### Extra plots

![stale rate by condition](assets/stale_rate_by_condition.svg)

![primary rate immediate vs delayed](assets/primary_rate_immediate_vs_delayed.svg)

</details>

## License

MIT. Built by [Aditya C](https://github.com/aditya-c7).
