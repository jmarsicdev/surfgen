## Notes

- **Sample_23 is the example surface.** Its parameter values are shown to every model in the prompt, and models
  that test do so against it. It scores highest for every model. Use the "without the example" column for comparisons.
- **Models may test or not.** The prompt allows up to five test runs on the example. GPT-6.2 Sol's Code A used none.
- **GPT-6.2 Sol's Code C fails at stage 2 on every surface.** It writes stage 1, then stops with an error in its
  own autocorrelation code (`RuntimeError: input and output rank must be > 0`). It was submitted without a test
  run. It is reported as a failure, not rerun; its stage 1 scores are valid.
- **Gemini 4 Neon's Code C session was ended by Google's API after one test run.** Its second reply was stopped
  with finish reason `RECITATION` and returned no text. Code C is the program it had already submitted, which had
  run correctly on the example; the model never declared it final. This follows the standing rule that the last
  submitted program is used when a session ends without FINAL. One fresh attempt was also run and is reported
  separately as C2.
- **A cut-off attempt is excluded.** Gemini 4 Neon's first Code A attempt wrote the word FINAL and retracted it in the
  same reply; the harness at that time ended the session there. The rule was corrected (FINAL counts only as the
  last line of a reply) and the attempt was rerun. The excluded attempt cost about $0.86 and is kept locally as
  `runs/20261204-122844_codegen_gemini_gemini-4-neon_high_A-invalid-cut-off-by-harness`.
- **No model fallback.** A request stopped by a provider's safety filter is recorded as refused, not rerouted.
- **Parameter code is unvalidated.** Targets and scores both come from `surfgen.params`. Programs and outputs are
  saved, so scores can be recomputed when validated code is swapped in. The example values in the prompt would
  change with it.
- **Sample_26 is identical to Sample_13** in the supplied data: that scan had no form to remove.
