# CMPSC 448 · A Multi-Agent AI Data Science Team

**Repository design baseline | Kevin Coulter | December 3, 2026**

This document specifies the intended build and experiment. The benchmark below is a proposed implementation specification. Reference answers, actual spending, and experimental results must come from running the project.

## 1. Objective

Build a Python application that accepts a CSV, a plain-English question, and an optional data dictionary. Return a concise answer, the numerical evidence behind it, and assumptions that affect its interpretation. Demonstrate the application through a notebook that uses the same controller as batch evaluation.

**Research question.** Given the same model, data, tools, and resource ceilings, does an analyst–programmer–reviewer team produce more accurate, better-supported answers than a single agent that can check its own work? Which questions account for any difference, and how much additional runtime and API usage does collaboration require?

Use two comparisons. Team versus single agent measures the complete workflow. The team's provisional versus final answer captures changes during review. The second comparison describes observed corrections and regressions. It cannot isolate the causal effect of a reviewer from the benefit of another attempt. A tie or a baseline win is an informative result.

## 2. Data and reproducibility

Use the full nycflights13 flights table. It covers 336,776 flight records from JFK, LGA, and EWR in 2013, with 19 fields in the package table. One row represents a flight record. Carrier, flight number, route, and aircraft ID may each repeat legitimately.

1. Fetch the CSV once and record URL, retrieval date, byte count, SHA-256 digest, and source revision if available. Keep the raw bytes immutable. On subsequent runs compare the local hash with the manifest.
2. Inspect raw columns. If the mirror supplies an export row index, record and exclude that field from the analytical view. Verify row count, airports, year, data types, and missing counts. Compare with published checks of 8,255 missing departure times and 9,430 missing arrival delays. Verify these locally before using them as evidence.
3. Preserve early arrivals, missing values, and repeated identifiers. Apply eligibility filters per question. Record every transformation used to create the shared dataframe.
4. Give both systems the same short dictionary, dimensions, column types, missing counts, and deterministic sample. Document HHMM/HMM local clock encoding, signed delay in minutes, air time in minutes, distance in miles, and the inclusive 15-minute delayed-arrival threshold. Explain the difference between scheduled and actual fields. The table omits explicit cancellation and diversion indicators.
5. Keep private references, expected counts, known failure examples, and other runs outside the agents' environment. Supply only the dictionary and question-specific definitions needed for fair interpretation.

[Full CSV](https://vincentarelbundock.github.io/Rdatasets/csv/nycflights13/flights.csv) · [Field dictionary](https://nycflights13.tidyverse.org/reference/flights.html) · [Preparation code](https://github.com/tidyverse/nycflights13/blob/main/data-raw/flights.R) · [BTS definition](https://www.transtats.bts.gov/OT_delay/ot_delaycause1.asp)

## 3. System architecture

Use a small Python controller, one shared Claude client, two shared tools, and separate role histories. Start each question, condition, and repetition with fresh state. The controller owns routing, validation, spending, and persistence. Each model role decides how to analyze the data available to it.

| Role and stage | Information visible | Output and decision |
|---|---|---|
| Analyst | Question, profile, dictionary, tools | Define the observation unit, eligible population, columns, grouping, calculation, assumptions, missing-value rule, and expected evidence. |
| Programmer | Shared inputs and analyst plan | Implement and execute pandas code. Return the code, actual output, provisional answer, units, and supporting table. Flag any data observation that contradicts the plan. |
| Reviewer before disclosure | Only original question, dictionary, profile, and tools | Commit an independent expectation and a specific check that could falsify the answer. Save this event before revealing team work. |
| Reviewer after disclosure | Independent expectation, plan, code, output, provisional answer | Execute a targeted verification. Approve, request a specific change, or identify an unresolved limitation. Cite the relevant tool output. |
| Correction and final check | Issue and relevant prior evidence | Send a definition issue to the analyst and implementation issue to the programmer. Rerun revised code. Reviewer checks the correction. |

Allow one substantive correction cycle per question. A contradiction discovered by the programmer may trigger it early. If disagreement persists, surface the unresolved issue with the last executed candidate. Execution errors may be retried within the common limits. Stop on approval, unresolved ambiguity, budget exhaustion, or terminal failure. Retain provisional and final candidates separately even when they agree.

**Baseline.** Give one persistent conversation permission to inspect, plan, execute, check, and revise. Use identical initial inputs, model settings, answer contract, tools, total token ceiling, and Python-call limit. Record its first executed answer and its final answer. The baseline can allocate its effort across these activities without specialist handoffs.

**Course grounding.** Chapter 13 slides 13–16 motivate action, observation, and revision through ReAct. Slides 48–53 provide examples of handoffs and multi-agent review. Chapter 14 slides 3–20 and 22–30 motivate scoped memory, reusable skills, and an explicit execution harness. Chapter 12 slides 12–18 inform the retrieval decision. The dictionary fits in context and pandas can operate on the full table, so a retrieval index is outside the initial scope.

## 4. Shared tool and logging contracts

- **Inspect dataset.** Return schema, missing counts, bounded samples, or a requested column summary. Document available operations, output shape, and errors identically in both conditions.
- **Execute Python.** Provide a fresh dataframe from the frozen CSV and pandas. Return execution ID, exit status, bounded stdout, errors, and duration. Rerun complete snippets so reproducibility does not depend on hidden notebook state.
- **Worker isolation.** Execute generated code in a disposable isolated worker with only the dataset mounted read-only, no credentials or network, a timeout, memory limits, and capped output. Keep the API client, logs, and references on the controller side. A plain subprocess is insufficient for filesystem isolation.
- **Answer record.** Store human-readable conclusion, structured answer fields, keyed evidence rows, units, assumptions, execution IDs, and completion status. Distinguish unsupported or unresolved answers from approvals. Never present unexecuted values as verified.
- **Run manifest.** Store question ID and text, data hash, model ID/settings, prompt and code revisions, condition, repetition, limits, timestamps, and status. Append events for visible messages, handoffs, tool calls, outputs, verdicts, API usage, and estimated charges. Exclude credentials.
- **Recovery.** Persist each completed step. Identify jobs by configuration, question, condition, and repetition. Skip completed jobs on resume. Keep retries under distinct attempt IDs, attach errors and known charges, and prevent duplicate attempts from being counted as independent results.

## 5. Benchmark specification

Use two development questions to improve the harness. Freeze the scoring prompts and references before scored inference. Keep near-duplicate pilot and scored questions apart. Proposed pilots are the number of distinct destinations in the file and the median individual flight speed among records with observed distance and positive air time. The latter tests eligibility and unit conversion. Exercise revision paths with offline fixtures even if both pilots succeed immediately.

The following 12 scored tasks define the initial benchmark. Include the requested evidence and units in the agent-facing question. Validate feasibility and wording during reference preparation.

| ID | Question | Required evidence |
|---|---|---|
| 01 | How many flight records originated at each NYC airport? | Three counts and total |
| 02 | Which calendar month had the most scheduled flight records? | Monthly counts and all tied winners |
| 03 | Which origin–destination routes tie for the greatest recorded distance? | Maximum miles, distinct route pairs, eligible count |
| 04 | Which carrier served the most distinct destinations from JFK? | Distinct destination counts by carrier and all tied winners |
| 05 | How many distinct observed aircraft IDs appear at all three origins? | Distinct aircraft serving exactly one, two, and three origins |
| 06 | Among carriers with at least 1,000 recorded arrival delays, which had the lowest mean signed arrival delay? | Eligible carriers, observation counts, and means in minutes |
| 07 | Among flights with recorded arrival delay, what percentage arrived at least 15 minutes late at each origin? | Late count, observed count, and percentage per airport |
| 08 | How many flights have a recorded departure time but unknown arrival delay? | Two-by-two table of departure-time and arrival-delay availability |
| 09 | Among flights departing at least 15 minutes late with known arrival delay, what percentage arrived early? | Eligible count, count with negative arrival delay, percentage |
| 10 | Which scheduled departure hour had the most flight records? Treat midnight as hour zero. | Hourly counts and all tied peaks |
| 11 | At EWR, how much does flight-weighted mean arrival delay differ from the equally weighted mean of daily means? Use observed delays and scheduled dates. | Both means, eligible flights and days, flight-weighted minus day-weighted difference |
| 12 | Which origin had the largest increase in delayed-arrival rate from Q1 to Q3? Use scheduled quarter and recorded arrival delays. | Quarterly numerators, denominators, rates, and Q3 minus Q1 percentage points per origin |

Keep an unscored ambiguity example for the demo: “How many flights were canceled?” A responsible answer identifies the missing status field and explicitly labels any proxy. Avoid assigning exact cancellation counts from missing arrival delays.

**Reference preparation.** Write independent reference calculations offline. Store keyed tables and unrounded values. Verify the difficult cases with SQL, a second method, or a hand-worked fixture. For Q07 confirm threshold equality and that airport denominator totals equal the global observed count. For Q11 verify on a two-day fixture with unequal flight volumes. Freeze exact-count, rounding, tie, and eligibility rules. Keep the key inaccessible during inference.

## 6. Evaluation and interpretation

1. Score requested conclusion and evidence separately. Compare keyed table values independent of row order. Require exact integer counts and all tied winners. Rank on unrounded values. For a question requesting two decimals, accept rounding to the specified precision and set the numerical tolerance before execution. Preserve mismatches for inspection.
2. Run each question through both systems. Alternate condition order across questions. Measure elapsed inference time from the first model request through finalization, including tool execution and retries. Exclude reference scoring. A complete pass has 12 pairs and 24 runs.
3. Report correct counts over all assigned questions. A missing answer fails that dimension. Distinguish analytical errors, exhausted runs, and infrastructure failures. Predefine the treatment of transient API failures and disclose replacements. Avoid silently dropping difficult cases.
4. Tabulate both correct, team only, baseline only, and neither for both dimensions. Compare provisional and final outcomes, including wrong-to-right and right-to-wrong transitions. Check evidence changes even when the named winner stays the same.
5. Record input/output tokens, tool calls, runtime, and dollar cost by condition. Trace one meaningful difference to its logged decision. If running repeats, report variability by question and retain 12 as the count of distinct questions. Limit generalizations to this dataset, model, and workflow.

## 7. Budget

Start with Claude Haiku 4.5 for all roles and the baseline. Confirm availability, actual model ID, and pricing during the pilot. Planning rates are $1 per million input tokens and $5 per million output tokens. Keep the CSV on disk. Send short tool outputs and relevant handoffs. Calculate cost from all provider-reported usage, including repeated context and retries. [Anthropic pricing](https://platform.claude.com/docs/en/about-claude/pricing)

Reserve $2.00 of the $9.83 balance for debugging and the live demo. The pilot and benchmark allocation is $7.83. A pair includes all calls for both systems on one question.

| Estimated cost per pair | Two pilots + one scored pass | Two pilots + three scored passes |
|---|---:|---:|
| $0.04 | $0.56 | $1.52 |
| $0.10 | $1.40 | $3.80 |
| $0.20 | $2.80 | $7.60 |

Pilot first. For example, 50,000 input and 10,000 output tokens across both conditions cost about $0.10 at planning rates. Choose equal per-condition limits from measured pilot usage and record them before scored runs. Before a request, check remaining funds against the request's input and maximum allowed output. Update the ledger after each response. Run one complete paired pass before starting repeats. Start an additional pass only if its projected cost fits the remaining allocation. Additional credit is a separate decision.

## 8. Repository and implementation order

| Proposed path | Responsibility |
|---|---|
| Design.md and README.md | Design decisions here. Put verified installation and run commands in README. |
| src/data_team/ | Common model client, role prompts, controller, tools, worker, budget ledger, event records, and command entry point |
| data/ | Download script, source manifest, shared dictionary, cached immutable data |
| benchmark/ | Pilot and scored prompts, private reference scripts, frozen answers, and evaluator |
| runs/ | Per-attempt manifests, events, outputs, scores, and aggregate results |
| notebooks/demo.ipynb | Live run and clearly labeled saved replay using the common controller |
| report/ | Report source, generated figures and tables, submission PDF |

1. **Data and answer key.** Freeze the input, produce the profile, write reference calculations, and test the scorer with a correct result, reordered evidence, wrong denominator, and incomplete evidence.
2. **Offline vertical slice.** Build the shared tools and baseline controller. Use scripted responses to exercise success, error, timeout, exhausted budget, and interrupted-run recovery without API charges.
3. **Team workflow.** Implement distinct role contexts and disclosure ordering. Exercise approval, analyst correction, programmer correction, and unresolved branches. Inspect reviewer inputs to verify independence.
4. **Paid pilot and freeze.** Run the two pairs, inspect actual traces, fix general harness issues, and document changes. Freeze model, prompts, budgets, scoring rules, dataset, and evaluator revisions.
5. **Scored runs.** Complete the first pass, validate coverage, then decide on complete repeats. Generate report tables from saved records. Keep original attempts and provisional answers.
6. **Rehearsal and submission.** Run Q07 through the notebook. Display the question, eligibility rule, programmer table, reviewer's check, final verdict, and reference comparison. A confirmed correct answer is a valid demonstration. Keep a genuine saved trace available for API delays.

## 9. Deliverables and acceptance criteria

The assignment calls for an in-person TA demo during December 4 recitation and a PDF by 11:59 p.m. December 4, 2026. Include the team leader and member names as applicable. The optional presentation is a separate grading component.

Organize the report around problem and motivation, concrete system design, evaluation including dataset/baseline/metrics/results, and lessons learned. Include a workflow figure, paired results table, and one traced case explaining a measured outcome. Describe changes made during the pilot and the actual costs and limitations of the final configuration.

The implementation is ready when a fresh CSV and question can run through the normal entry point, every supporting value is traceable to executed output, the reviewer commits its check before disclosure, both systems have frozen comparable limits, every scored question has a documented paired outcome, and the report's tables regenerate from saved runs. Record deviations from this design with the reason and affected runs.
