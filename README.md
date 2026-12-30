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
| Harness and scorers | Verified offline (80 tests passing) |
| Live evaluation | Blocked: OpenRouter returned HTTP 402 (insufficient credits) on the pilot attempt. No completions recorded. Add credits to the key account and re-run the commands under Reproduction. |
| Empirical results | Pending a funded live run. Fixture-demo records in `results/` validate the pipeline only and are not model results. |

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

### Model settings (intended live run)

| Setting | Value |
| --- | --- |
| Provider | OpenRouter (`https://openrouter.ai/api/v1/chat/completions`) |
| Model | `openai/gpt-4o-mini` |
| Temperature | 0 |
| Max tokens | 512 |
| Request cap | 380 (80 pilot + 288 held-out + buffer), enforced by the runner |
| Gating | Live calls require `--live-opt-in` and a positive `--max-requests`. Fixture replay is the default. |

Every record stores the full transcript, prompt token count, raw answer, model ID, temperature, branch, timing, scorer output, and error text when present. Recap and ledger parity (same premise events, no computed conclusions) is covered by tests, and actual token counts are recorded per run.

## Results

Empirical results: pending. No verified live run is recorded in this repository yet.

Blocked live attempt: pilot split, `openai/gpt-4o-mini`, 80 requested records, 80 provider errors (HTTP 402, insufficient credits; account never purchased credits), 0 completions. No model behavior can be inferred from a billing rejection, and the error records were removed from the repository.

Harness validation (not model results): the fixture-demo backend completed 80/80 pilot and 288/288 held-out records with 0 provider errors and 0 malformed outputs. The saved records currently in `results/` are fixture-demo data so that report generation and figures can be verified offline; the generator suppresses empirical tables for fixture providers, as shown above.

![stale rate by condition](assets/stale_rate_by_condition.svg)

![primary rate immediate vs delayed](assets/primary_rate_immediate_vs_delayed.svg)

The figures above render from the saved fixture-demo records. Regenerate them after a funded live run before drawing model conclusions.

## Paired comparison

Pending with the live run. The report generator computes recap-versus-ledger improved, worsened, and same counts on matched (case, branch, timing) pairs with denominators; no paired claim is made until live records exist.

## Transcript excerpts

None quoted yet: no live completions exist. After a funded run, excerpts will be selected by scorer outcome (for example ledger correct with ordinary stale on the same case, or immediate correct with delayed stale) and quoted verbatim from `results/runs.jsonl`.

## Limitations

- Held-out set is small (6 cases per family). Family-level rates move in steps of 1/6.
- Single-model scope. Results will describe only the exact model ID and settings in `meta.json`.
- Synthetic, clean-number cases. Real corrections are often partial or ambiguous.
- Recap and ledger use gold premise events. This study does not evaluate automatic premise extraction from dialogue.
- Phrase-based scoring can mark unusual but correct wording as malformed. Malformed and provider-error counts must be inspected alongside every rate.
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

Live evaluation (requires credits on the OpenRouter account):

```bash
export OPENROUTER_API_KEY=...
export PREMISE_REPLAY_API_BASE_URL=https://openrouter.ai/api/v1
python -m premise_replay run --backend live --live-opt-in --model openai/gpt-4o-mini --max-requests 380 --cases pilot --out results-pilot-live
python -m premise_replay run --backend live --live-opt-in --model openai/gpt-4o-mini --max-requests 380 --cases heldout --out results
python -m premise_replay report --results results --readme README.md --plots assets
```

The API key is read only from the environment (`PREMISE_REPLAY_API_KEY`, `OPENAI_API_KEY`, or `OPENROUTER_API_KEY`) and is never written to results or this repository. The report command regenerates the Results section and figures offline from saved runs; it replaces content under `## Results` up to the next heading and is idempotent.

## Scripts

| Command | Description |
| --- | --- |
| `python -m premise_replay validate --cases-dir data` | Validate the frozen dataset and print family/split counts |
| `python -m premise_replay run --backend fixture-demo ...` | Offline end-to-end run with synthetic demo answers (validation only) |
| `python -m premise_replay run --backend live --live-opt-in --max-requests N ...` | Gated live evaluation with an enforced request cap |
| `python -m premise_replay report --results results --readme README.md --plots assets` | Regenerate tables and SVG figures from saved runs |
| `python -m pytest tests -q` | Calculations, forks, parity, scoring, runner gating, report, and CLI tests |

## Repository layout

| Path | Contents |
| --- | --- |
| `premise_replay/cases.py`, `premise_replay/data.py` | Dataset loading, validation, computed expectations, premise events |
| `premise_replay/conditions.py` | Ordinary, recap, ledger, and fresh transcript construction |
| `premise_replay/scoring.py` | Deterministic scorers and aggregation with denominators |
| `premise_replay/runner.py` | Fixture and gated live backends, evaluation loop, persistence |
| `premise_replay/report.py` | Results rendering, README update, SVG generation |
| `premise_replay/cli.py` | `validate`, `run`, and `report` commands |
| `data/` | Frozen pilot and held-out cases |
| `results/` | Saved scored records (`runs.jsonl`, `meta.json`) |
| `assets/` | Generated SVG figures |

## Credits and license

Built by [Aditya C](https://github.com/aditya-c7). Licensed under the [MIT License](LICENSE).
