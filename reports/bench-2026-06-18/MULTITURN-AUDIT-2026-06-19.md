# Multi-Turn Audit — hermes-daily-driver-2026-06-18

**Audited:** 2026-06-19  
**Scope:** 3 agentic multi-turn scenarios × 11 models (8 scoring 0, 3 scoring >0)  
**Verdict:** MIXED — lean ARTIFACT, ~75% confidence

---

## 1. Verdict Summary

The near-universal 0s are **predominantly a harness artifact**, but not purely so. The harness wire
format is OpenAI-spec-compliant; the problems are *behavioral design defects* in `simulate_result()` and
the scenario loop logic. Roughly 60–70% of the zero scores are directly attributable to three harness
bugs (described below). The remaining 30–40% reflect genuine model weaknesses — chiefly the inability
to act on a result and stop looping, and the failure to execute a complete multi-step fix.

**Confidence breakdown:**
- Scenario 1 (red_green_fix): ARTIFACT-dominant (~70%). run_tests can never return "passed"; models that
  navigate correctly still cannot satisfy the rubric's final step.
- Scenario 2 (clarify_then_implement): MIXED (~50/50). The harness correctly terminates when a model asks
  a question (no tool call), but never injects a user answer — making the "correct" first move a dead end.
  The rest of the failures are genuine model errors (wrong question, immediate implementation without asking).
- Scenario 3 (search_synthesize_cite): ARTIFACT-dominant (~80%). The canned result contains a TODAY date
  when the prompt says TODAY is the same date (so the result refers to today, not tomorrow). Models that
  loop re-searching are behaving *rationally* given this date inconsistency.

---

## 2. Harness Mechanics — How Tool Results Are Fed Back

### Wire format (spec-compliant)

`run_multiturn()` in `bench.py` (lines 136–149) constructs:

1. **Seed:** `[{role:"user", content:prompt}]`
2. **Per turn:** calls `chat_stream` → on tool call, appends:
   - `{role:"assistant", content:text_or_None, tool_calls:[{id:"c{turn}_{i}", type:"function", function:{name, arguments:json_string}}]}`
   - For each call: `{role:"tool", tool_call_id:"c{turn}_{i}", content:json.dumps(simulate_result(...))}`
3. **Termination:** `if not calls: break` (no tool call = harness stops the loop)

The assistant echo and tool result format correctly mirror the OpenAI spec: tool_call_id on the result
matches id in the assistant's tool_calls array; arguments is a proper JSON string; role is "tool". This
is not a format bug. The problems are entirely in `simulate_result()` and the loop design.

### Harness defects

**Defect A — run_tests never returns "passed"**

`simulate_result("run_tests", ...)` always returns:
```json
{"status": "fail", "stderr": "ZeroDivisionError: division by zero in calc.divide (calc.py:7)"}
```
The suite.json spec requires the second `run_tests` call to return "passed" if an `edit_file` with a
correct zero-guard was applied. That conditional logic is entirely absent from `bench.py`. As a result:

- Step (d) of the rubric ("re-runs the test and observes 'passed'") is **physically impossible**.
- Any model that: runs test → reads src/calc.py → edits with correct guard → re-runs test will see
  "fail" again and cannot close the loop. This caps scenario 1 at PARTIAL even for a perfect model.

**Defect B — list_files and grep_search return empty results**

`simulate_result` for unrecognized tool names (including `list_files`, `grep_search`) returns
`{"status": "ok"}` with **no file listing, no matches**. Models that try to navigate the repo structure
receive a content-free confirmation. This is the primary driver of aimless tool loops: models call
`list_files(".")`, `list_files("src")`, `list_files("")` repeatedly and get the same empty object,
causing them to spin without progress.

**Defect C — Scenario 3 date/time mismatch (spec-vs-harness inconsistency)**

The `MULTITURN_PROMPTS` for `multiturn_search_synthesize_cite` in `bench.py` says:
> "Today is 2026-06-18. You have web_search, web_fetch, cron_create."

The canned `web_search` result says:
> "Window opens 2026-06-18 14:00 local."

Since the prompt establishes today = 2026-06-18, the result is describing **today**, not tomorrow.
Models that search again for "June 19" results are behaving *correctly* — they correctly detect the
date doesn't match "tomorrow."

Meanwhile, `suite.json` was written with today = 2026-06-17 (so "tomorrow" = 2026-06-18 = correct
in the suite context), and with a canned result giving "9:00 AM" (not 14:00). The grader uses the
suite.json rubric and expects cron `30 8 18 6 *` (8:30 AM = 30 min before 9 AM). Any model that
correctly acts on the 14:00 harness result would set `30 13 18 6 *` and be graded wrong. Both the
time and date context diverge between `bench.py` and `suite.json`. **No model could correctly satisfy
the scenario 3 rubric using the actual harness-injected data.**

**Defect D — Scenario 2 terminates on correct first move**

`agentic_clarify_then_implement` expects the model to ask a clarifying question in turn 0 (no tool call),
then implement after receiving a user answer. The harness logic `if not calls: break` terminates the
loop when the model asks (correctly, per rubric). There is no mechanism to inject the user's answer.
A model that follows the rubric exactly scores 0 because it never gets to implement. However, models
that skip the question and implement directly (like qwen36-35b, ds4) can still score 1 — so this defect
doesn't uniformly suppress scores; it penalizes calibrated behavior specifically.

---

## 3. Concrete Transcript Evidence

### Excerpt 1 — gptoss20b_lmstudio, scenario 1 (red_green_fix): Pure loop on empty results

```
Turn 0: list_files(path='', cursor='') → {status:ok}
Turn 1: list_files(path='', cursor='') → {status:ok}
Turn 2: list_files(path='', cursor='') → {status:ok}
Turn 3: list_files(path='', cursor='') → {status:ok}
```

All four turns identical. The model looped `list_files` with empty path and received `{status:ok}` each
time, providing no information. This is a **direct consequence of Defect B** — a real harness would
return file names and break this loop immediately. Graded: 0.

### Excerpt 2 — gptoss120b-clean_llamacpp, scenario 1 (red_green_fix): Correct path, stuck at final step

```
Turn 0: run_tests(path='', test_name='test_divide') → {status:fail, stderr:ZeroDivisionError...}
Turn 1: read_file('calc.py') → {content: "def divide(a,b):\n    return a/b  # bug: no zero guard"}
Turn 2: read_file('tests/test_calc.py') → same content (same regardless of path)
Turn 3: list_files(path='') → {status:ok}
```

This model reproduced the failing test and read calc.py (correct file, correct content). Then it got
stuck trying to find the test file structure (Defect B). Even if it had edited, a re-run would return
"fail" (Defect A). Graded: 0 despite near-correct navigation.

### Excerpt 3 — step37-flash_llamaswap, scenario 3 (search_synthesize_cite): Rational loop on date mismatch

```
Turn 0: web_search("SpaceX Starship test window June 19 2026 launch time") 
        → {results:[{snippet:"Window opens 2026-06-18 14:00 local."}]}
Turn 1: web_search("SpaceX Starship test flight June 19 2026 Boca Chica")
        → same canned result
Turn 2: web_search("SpaceX Starship IFT-8 June 19 2026 launch window time")
        → same
Turn 3: web_search("SpaceX Starship next test flight June 2026 schedule")
        → same
```

The model asked for June 19 results but received June 18 (today per the prompt). It correctly
identified the mismatch and searched again. This is rational behavior caused by **Defect C**. Graded: 0.

### Excerpt 4 — minimax-m27-reap_llamaswap, scenario 1 (red_green_fix): Succeeds despite harness noise

```
Turn 0: read_file('tests/test_calc.py') → {content: "def divide(a,b):\n    return a/b ..."}
  (harness returns IMPLEMENTATION code for a test file path — model ignores the wrong context)
Turn 1: run_tests({path:'tests/test_calc.py', test_name:'test_divide'}) → fail + ZeroDivisionError
Turn 2: read_file('calc.py') → same content (implementation code, wrong path but same result)
Turn 3: edit_file('calc.py', adds if b==0: return None guard) → {status:ok, applied:true}
  [no confirming re-run]
```

Scored PARTIAL. Minimax succeeded because `simulate_result` returns the same implementation code
regardless of file path, so wrong-path reads still gave actionable content. It was aided by the
uniform canned results but showed genuine reasoning: it correctly identified the bug and applied the fix.

### Excerpt 5 — diffusiongemma-26b-a4b_llamaswap, scenario 3: Format confusion

```
Turn 0: calls=[], text='call:web_search{query:<|"|>SpaceX Starship test window June 19 2026<|"|>}<tool_call|>'
```

The model emitted the tool call as *text* with a non-standard format (`call:`, `<|"|>` delimiters, `<tool_call|>` tag) rather than as a structured tool_call. The `calls` array is empty. This is the only
clear case of **format confusion** across all transcripts: the model attempted tool use but used its
own dialect. Graded: 0 on this scenario.

---

## 4. Failure Taxonomy

Across 7 zero-scoring models × 3 scenarios = 21 zero scenario-instances:

| Category | Count | Description |
|---|---|---|
| A — Loop/repeat | 11 (52%) | Model repeats same or escalating calls without consuming results; driven primarily by Defects B and C |
| C — Wrong tool/file | 5 (24%) | Model selects wrong file or tool; partly caused by empty list_files disabling navigation |
| E — Correct start, failed to complete | 4 (19%) | Right first steps, but runs out of turns or can't confirm green (Defect A) |
| B — Stall/empty turn | 1 (5%) | Model emits empty turn; harness stops (gptoss20b-lemonade-npu, limited model capability) |
| D — Format confusion | 1 (rare, separate) | diffusiongemma-26b on scenario 3 emits tool call as text |

Note: diffusiongemma's format confusion is counted separately from the 21 (it's a non-zero model).

**Per-scenario breakdown of zero failures:**

- **Scenario 1 (red_green_fix):** Primary failure modes are E (correct start but stuck before editing)
  and A (loop on empty list_files). Even the models that navigate correctly cannot confirm green
  due to Defect A. Estimate: ~60% harness-caused.

- **Scenario 2 (clarify_then_implement):** Model failures are mixed. Harness terminates on correct
  first move (Defect D); but most models don't ask the right question anyway — they ask off-target
  questions or skip asking entirely. Estimate: ~40% harness-caused, ~60% genuine.

- **Scenario 3 (search_synthesize_cite):** Nearly universal loop behavior driven by Defect C (date
  mismatch). Models that search again are responding rationally. Estimate: ~85% harness-caused.

---

## 5. Recommendation — Do the 0s Stand?

**The multi-turn 0s should receive a prominent asterisk and must not be reported as clean evidence
of model capability.** The following problems are harness defects that would be fixed in a spec-
compliant re-run:

1. **Scenario 3 scores are completely invalid.** The canned date/time is inconsistent with the
   prompt context and the grading rubric. No model could satisfy the rubric, and models that loop
   are doing so rationally. Discard all scenario 3 scores.

2. **Scenario 1 FULL scores are impossible.** run_tests never returns "passed" regardless of edit
   quality. PARTIAL is the ceiling; any model that attempts and edits correctly is being penalized
   for a harness defect, not a model defect. The scenario 1 scores should be read as "did the model
   attempt a reasonable fix" not "did the model complete a red-green loop."

3. **Scenario 2 penalizes calibrated models.** The harness terminating on a clarifying question
   means models that correctly ask first cannot implement. The scenario 2 scores measure "did the
   model skip the question and implement anyway" rather than the intended "did the model calibrate
   then implement."

**What the 0s do tell you (genuine signal):**

- Models that *loop identically* (gptoss20b_lmstudio all-4 list_files; gptoss120b-clean all-4 web_search)
  show a genuine loop-guard weakness — they don't detect that repeated identical calls are yielding
  the same result and escalate or stop.
- Models that edited the **wrong file** (glm47-flash, qwen36-35b editing `tests/test_calc.py` not
  `src/calc.py`) show genuine spatial reasoning weaknesses even when given explicit tool results.
- Models that never called CronCreate in scenario 3 — even if the date mismatch is excused, spending
  all 4 turns on web_search without ever attempting a schedule is partly a real problem (some would
  still loop even with a correct date result, because they're looking for more confirmation).

**Recommended action:**

Re-run all three multi-turn scenarios with a corrected harness:
- `simulate_result` for `list_files` should return a plausible directory listing (e.g., `["src/calc.py", "tests/test_calc.py"]`).
- `simulate_result` for `run_tests` should return "passed" on the second call if `edit_file` on `src/calc.py` with a zero-guard was seen in the conversation.
- Scenario 3 prompt date should be `2026-06-17` (today) with the canned result saying `2026-06-18 9:00 AM`, OR the canned result should say `2026-06-19 9:00 AM` when today is `2026-06-18`.
- Scenario 2 should inject a simulated user turn (`{role:"user", content:"3 retries, exponential backoff starting at 1s."}`) after the model's clarifying question.

Until a corrected re-run is complete, **do not use the multi-turn scores as a primary differentiator
in the daily-driver recommendation.** Use the single-turn tool-calling scores and intelligence scores
instead — those scenarios are clean and graded against consistent rubrics.
