---
name: experiment-report-writing
description: How to write (or rewrite) an experiment report for this project so that a newcomer can follow it: one self-contained unit per test, steps before results, the meaning of every number, reasoning against predictions, source-code pointers for every part, checked figures. Use whenever writing or revising a report.html under experiments/ or any page that presents measurements.
---

# Writing experiment reports

These rules come from the user's feedback on the E0–E9 reports (2026-10-13/14). The user found the old reports "super-confusing": "I completely do not understand what each figure represents, what they are measuring, what is the logic from the experiment results to the conclusion." The worked example that follows every rule below is `experiments/observability-exploration/h100x4/E1-bulk-store-completion/e1_analyze.py` (it generates `report.html`). Read it before writing a new report.

## Reader

Write for a first-year graduate student who is new to GPU communication and reads English as a second language.

- Use short sentences, with one idea per sentence.
- Define every term at its first use, with a concrete example. Put the terms in a background section with a figure.
- Do not use metaphors ("window is open", "lit/dark", "barriers couple ranks") or compressed lists of abstract nouns ("per message, per chunk, per rank").
- Do not use labels that point at another document ("problem P2", "challenge C2", "the note claimed"). State the claim itself.
- Name hardware the way the reader sees it, for example "GPU 4" (host numbering), not "rank 0" or "device 0", unless the role matters. If it does, give both.
- Use the hardware's real names, and say which data-movement mechanism a result covers. A GPU moves bytes to another GPU in three different ways:
  - **thread stores or loads** (`st`/`ld`/`red`, issued by every thread);
  - the SM's **TMA unit** (`cp.async.bulk`, one thread starts it and a unit inside the SM carries it out; PTX calls it the "async proxy");
  - **copy engines** (DMA engines outside the SMs, used by `cudaMemcpy`).
  Never call the TMA unit a "copy engine". A result about one mechanism (completion meaning, rate per SM, where it blocks) does not carry over to the others unless it was measured for them.

## Structure

An experiment is usually several separate tests. Treat each test as its own unit.

1. **Title and one-sentence summary.**
2. **"How to read this report" box.** Say how many separate tests there are, and give a table with one row per test: the question and a short answer.
3. **Background.** Define the terms and draw one figure of the mechanism. State the question in terms of that figure (for example, "does the wait return at point A or at point B?"). Say why it matters for the research.
4. **Setup shared by all tests.** Give the hardware, which program launches what, how time is measured and converted, where the results are written, and the date. Add a source-code box.
5. **One section per test**, always with these parts in this order:
   - **Question.** Use the section title.
   - **Source code box.** See the rules below.
   - **Steps.** A numbered list of exactly what is launched, in what order, how many repeats, and what is dropped as warm-up. Add a diagram when there is a sequence or a timeline.
   - **What one number means.** Give a sentence of the form '"144 ns" means: from X until Y, 144 ns passed (median of N repeats).' Give a formula for every derived number, such as a rate, an offset or a gap.
   - **Results.** Show a table with units in the headers, and figures.
   - **Reasoning.** Give numbered steps from the numbers to the claim. Where possible, write down what each competing explanation would predict, draw the predictions, and compare them with the measurement. Say whether a small difference is noise, using the spread (p50 vs p99) or the repeats.
   - **Conclusion.** One green "finding" box that uses only this test's numbers.
   - **Limits.** One orange box covering what the test cannot show, anomalies it cannot explain, and planned follow-ups.
6. **Putting the tests together.** This is the only place where results from different tests meet. Every number is repeated with the name of the test it comes from, for example "(Test 4: 50.6 GB/s)".
7. **What this means for the system studied (DeepEP).** Add a source-code box with pointers into the system's own code.
8. **Changes from the earlier version.** Use this box when revising: list every claim that was wrong or imprecise and what replaced it.

## Hard rules

- **Write for a reader who will never open the code.** On 2026-10-19 the user rejected a report whose steps said "compare all 13 recorded settings" and "counter after − counter before" and whose setup named `run.pt` and `nvlink.json`: "what the fucking is the recorded settings?", "are you sure this is for human to read?". The report must let the reader understand and judge what was done without the code. So: no file names, variable names or program flags in the prose (they belong only in the source-code boxes and a short "data and code" section at the end); every step is a full sentence describing a physical action (what was run, read, counted, compared); every measured quantity is explained in words where it is first used; formulas are written as sentences.
- **Each test states its observations and its analysis separately.** Use the parts: Why this test / What we did / What we saw / What this tells us / What it cannot tell. "What we saw" is a list of concrete observations as sentences with numbers ("On every GPU the bytes sent match the expected value to within 0.01 %"), computed from the data, not just a table. "What this tells us" reasons from those observations.

- **No number from one test inside another test's section.** Example of what not to do: the old E1 compared the fence time with "the ping-pong round trip" before the ping-pong was explained.
- **Steps before results.** A list of configuration values is not a method. The method says what runs, in what order, what is recorded, and how each reported number is computed from the recorded data.
- **Check that the logic is valid, not only that the numbers are right.**
  - Is a bound used in the right direction? A software ping-pong is an *upper* bound on the hardware round trip, so it cannot prove that something "is shorter than a round trip".
  - Does a comparison really separate the hypotheses? "A is faster than B" says nothing if B is slow for an unrelated reason. The system fence was just as slow for local data.
  - Is a negative result one-directional? Seeing a race proves the race exists. Not seeing one proves nothing.
- **Verify every fact against the code and the data before writing it**: sizes, repeat counts, which GPU, which instruction, which buffer size. Read the run driver and the kernel. The old E1 said "1 KB to 64 KB" and "64 MB buffer", but the code used 16 B and 256 MB.
- **Report anomalies honestly.** If a row contradicts the explanation (as `wait_group.read` did in E1, Test 2), say so and say that it is unexplained.
- **Do not claim more than the data shows.** Separate what was measured from what is inferred, and say which is which.
- **Only the analysis script generates the report.** Never hand-edit `report.html`; regenerate it from `eN_analyze.py` (or the experiment's analysis script).

## Source-code pointers

Every part of the report must point to the code that implements it.

- Use `report.src(path, pattern, label)` from `experiments/observability-exploration/h100x4/common/report.py`. It finds the line containing `pattern` when the report is built and returns `<code>repo/relative/path:LINE</code>`. It raises an error if the pattern is gone, so a stale pointer breaks the build instead of pointing at the wrong line. Choose patterns that are unique and stable, for example a function signature or a distinctive statement.
- Use `report.source_box([(what, where), ...])` to render a "Source code for this part" card. Put one card in the setup section, one at the top of each test section, and one in the "what this means for the system" section.
- For each test, point to: the kernel or function that runs the test; the exact lines where timing starts and stops or the measured quantity is recorded; the host wrapper or launch; the loop in the driver that sets the parameters; and the analysis code that turns raw data into the table or figure.
- For claims about the studied system, point into its source, for example `deep_ep/include/deep_ep/impls/ep/dispatch.cuh` or `comm/barrier.cuh`.
- Never write literal line numbers in prose. They go stale. Use `src()`.

## Figures

- **One question per figure.** The caption says what is plotted (axes, units, what one point is) and what to look at. It must not introduce new claims.
- **Keep axis labels short.** Put the full definition in the "what one number means" text.
- **Label lines directly or place the legend inside the axes.** Make sure legends do not overlap axis labels.
- **Hand-drawn SVGs use the classes in `report.CSS`** (`box`, `box-acc`, `ln-acc`, `small`, `head`, and so on). Do not put both `class` and `style` on the same element: the rasteriser rejects duplicate attributes.
- **Rasterise and look at every figure before delivering.** Run `python common/render_check.py <scratch_dir> <report.html>`, then open each PNG and check for text overflowing boxes, labels overlapping lines, cut-off titles and legends on top of axis labels. Fix and re-check.
- **Use a prediction figure when the argument is "the shape tells us which explanation is right".** It is often the clearest way to show the logic.

## Process when rewriting an existing report

1. Read the old report, the analysis script, the run driver and the kernel or patch. Read the raw results file.
2. List the separate tests the experiment actually ran. The driver's loops usually show them.
3. For every claim in the old report, check it against the data and the code. Note whether it holds, is wrong, or is imprecise.
4. Rewrite the analysis script following the structure above. Keep the computations that are correct, and fix or remove the wrong ones.
5. Regenerate, run `render_check.py`, look at every PNG, and fix problems.
6. Write the "Changes from the earlier version" box.
7. Do not run GPU jobs while only rewriting a report. If a claim needs a new measurement, put it under "Limits / follow-up" and tell the user.

## Publishing

The experiment reports are supporting files of the experiments artifact, published from `experiments/observability-exploration/h100x4/index.html`; the URL is in memory. If a report's headline answer changes, update the matching row in `make_index.py`. Regenerate the index and republish with the changed reports listed in `files`.
