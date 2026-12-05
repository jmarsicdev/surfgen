## Summary of findings

Eleven programs were written (three per model, plus one retry for Gemini and one repair for GPT-6.2 Sol) and each
was run on seven surfaces three times: 462 stage outputs, of which 441 were valid. The 21 failures are all stage 2
of GPT-6.2 Sol's original Code C.
Every program passed the stage 1 check. "Matched" means within 10% of the target.

**1. The three models perform alike.** Stage 2 means are 22.6 (Opus 5.5), 21.8 (GPT-6.2 Sol, two working
programs) and 21.3 (Gemini 4 Neon, Codes A, B and C) of 28. The spread between programs from one model is as large as the spread
between models: Opus's three programs range from 20.9 to 23.8. With its repaired Code C (23.7) in place of the
failed one, GPT-6.2 Sol's mean would be 22.5.

**2. Stage 1 and stage 2 behave as designed.** Stage 1, given height and functional/volume only, matches about
16–18 parameters on every surface: essentially those two families and little else. Stage 2 adds four to eight
more.

**3. Parameters fall into groups by how often they are matched.**

| Group | Parameters | Surfaces matched, of 7, across the nine working programs |
| --- | --- | --- |
| Matched by every program | Sa, Sq, Sp, Sv, Sz, Sk, Smr2, Vmc, Vvc, Vvv, S10z | 6–7 |
| Matched by most, model-dependent | Ssk, Sku, Spk, Svk, Smr1, Vmp, Sal, Str, Std, Sdq | 3–7 |
| Rarely matched | Sdr, Spd, Sha, Spc, Sda | 0–7, typically 2–5 |
| Almost never matched | Sdv, Shv | 0–4, typically 1 |

All ten programs attempt the feature family, each with its own segmentation code. Hill and dale volume remain
out of reach: typical errors are 13–62% (Sdv) and 10–37% (Shv).

**4. Each model has a characteristic profile.**

| | Opus 5.5 | GPT-6.2 Sol | Gemini 4 Neon |
| --- | --- | --- | --- |
| Sal matched (of 7) | 7, 7, 7 | 7, 5 | 5, 4, 3, 3 |
| Sdq matched | 6, 7, 6 | 7, 7 | 4, 5, 4, 5 |
| Sdr matched | 4, 3, 3 | 6, 6 | 0, 3, 1, 4 |
| Stage 2 follows stage 1 | lowest; near zero on some runs | middle | highest |
| Tests before submitting | 2, 5, 2 | 0, 0, 0 | 5, 5, 1 (cut off), 5 |
| Cost per program | $1.62–4.78 | $0.18–0.21 | $1.03–6.82 |

Opus is most reliable on spatial parameters, GPT on slopes, and Gemini keeps stage 2 closest to stage 1.

**5. Testing is neither necessary nor sufficient.** GPT-6.2 Sol never tested: two of its programs score with the
best, one fails outright. Opus's most-tested program (B, five tests) is its weakest.

**6. Surfaces differ in difficulty.** Mean stage 2 score across the nine working programs:

| Surface | Stage 2 mean | Median PSD difference |
| --- | --- | --- |
| Sample_23, ground (example) | 25.3 | 0.34 |
| Sample_22, cold rolled | 23.6 | 0.30 |
| Sample_15, SLA alumina | 23.4 | 0.45 |
| Sample_19, DLP polymer | 21.1 | 0.38 |
| Sample26b, back of iPhone | 20.9 | 0.46 |
| Sample_25, LPBF Inconel | 19.7 | 0.97 |
| Sample_26, SLA polymer | 19.6 | 0.55 |

The LPBF surface, with discrete spatter, has both a low score and by far the worst spectral match.

**7. Run-to-run variation is small but not negligible.** For one program on one surface the three runs differ by a
median of 2 parameters, and by as much as 12.

**8. Perfect scores occur.** 28 of 28 was reached by Opus Code C on Sample_15 (twice; a surface the model never
saw) and by Gemini Code C on Sample_23 (once; the example).

## Visual review

Comparison sheets are in `montages/`: one per surface and stage, with the measured scan beside run 1 of every
program on a common colour scale, and all spectra overlaid. Likeness was judged by eye, not scored.

| Surface | What the measured scan shows | What the programs produce at stage 2 |
| --- | --- | --- |
| Sample_23, ground | Straight lay with a few deep scratches | The closest likeness of the set. Every program produces lay in the right direction with dark scratches. Opus B and GPT A are grainier than the scan. |
| Sample_22, cold rolled | Fine vertical grain with scattered small pits | Opus and GPT programs are plausible: pits on a fine texture. Gemini A and C2 are too smooth and lose the grain. |
| Sample_15, SLA alumina | Fine speckle with small bright particles | Blotchy patches, often elongated sideways. Too much mid-wavelength content; no particles. |
| Sample_19, DLP polymer | A regular pixel grid | Isotropic noise from every program. The spectral peak of the grid is missing from every spectrum. |
| Sample_25, LPBF Inconel | Diagonal weld tracks with round spatter particles | Tracks are reproduced. Spatter appears as elongated streaks along the tracks. Opus C makes round particles and loses the tracks; GPT C-fixed keeps the tracks and adds small roundish particles, the closest result. |
| Sample_26, SLA polymer | A periodic pattern of bumps in columns | Random blobs. No program finds the periodicity; this is the lowest-scoring surface. |
| Sample26b, back of iPhone | Closed dimples separated by bright ridges | Random texture with no cells. Gemini A imposes a lay direction the scan does not have. |

Three observations:

- **Stage 1 is isotropic by construction.** Without the spatial family there is no direction, so stage 1 of the
  ground surface is a pitted random texture. The lay appears only at stage 2.
- **Likeness tracks the kind of surface, not the score.** Surfaces that are random fields with a direction
  (ground, cold rolled) are reproduced well. Surfaces defined by discrete or periodic features (spatter, pixel
  grid, bump array, dimples) are not, although 18–25 of their parameters match.
- **The score and the picture can disagree.** On Sample_19, Gemini C2 matches 25 of 28 and looks least like the
  scan. On Sample_26, Opus B matches 12 and has the closest spectrum (PSD difference 0.09).

## Notes

- **Sample_23 is the example surface.** Its parameter values are shown to every model in the prompt, and models
  that test do so against it. It scores highest for every model. Use the "without the example" column for comparisons.
- **Models may test or not.** The prompt allows up to five test runs on the example.
- **GPT-6.2 Sol's Code C fails at stage 2 on every surface.** It writes stage 1, then stops with an error in its
  own autocorrelation code (`RuntimeError: input and output rank must be > 0`). It was submitted without a test
  run. It is reported as a failure; its stage 1 scores are valid.
- **GPT-6.2 Sol was then allowed to repair Code C (C-fixed).** Its original session was replayed, it was shown the
  error output as a test run would have returned it, and it could revise with the four remaining test runs. It
  used all four and declared a final program. C-fixed is valid on all 42 outputs, passes the stage 1 check and
  scores 23.7 at stage 2, level with the best program of the set (Opus Code C, 23.8). It is the only program to
  produce both weld tracks and roundish particles on the LPBF surface. Because it received feedback the other
  programs did not, it is listed separately and is not in the model mean. The repair cost about $0.97.
- **Gemini 4 Neon's Code C session was ended by Google's API after one test run.** Its second reply was stopped
  with finish reason `RECITATION` and returned no text. Code C is the program it had already submitted, which had
  run correctly on the example; the model never declared it final. This follows the standing rule that the last
  submitted program is used when a session ends without FINAL. One fresh attempt was also run and is reported
  separately as C2. Code C counts as Gemini's third program; C2 is shown for reference and is not in the model
  mean. Where a table gives four values for Gemini they are in the order A, B, C, C2.
- **A cut-off attempt is excluded.** Gemini 4 Neon's first Code A attempt wrote the word FINAL and retracted it in the
  same reply; the harness at that time ended the session there. The rule was corrected (FINAL counts only as the
  last line of a reply) and the attempt was rerun. The excluded attempt cost about $0.86 and is kept locally as
  `runs/20261204-122844_codegen_gemini_gemini-4-neon_high_A-invalid-cut-off-by-harness`.
- **Programs ran one at a time**, so timings are comparable. Opus Code C uses about 390 s on every surface.
- **No model fallback.** A request stopped by a provider's safety filter is recorded as refused, not rerouted.
- **Parameter code is unvalidated.** Targets and scores both come from `surfgen.params`. Programs and outputs are
  saved, so scores can be recomputed when validated code is swapped in. The example values in the prompt would
  change with it. Two partial checks exist. Str agrees with the Mx values in the catalog to within about 10% on 12
  of 14 scans. Against the open-source Surfalize library (0.19.2) on 11 scans: the height family is identical;
  Vmp, Vmc, Vvc, Vvv and Smr2 agree within 2%; Sk, Spk, Svk, Smr1 and Sal typically within 1–5%; Sdq is 5–13%
  lower here and Sdr 5–21% lower; Std differs by convention; Spd, Spc and S10z disagree; Surfalize has no Sda,
  Sha, Sdv or Shv and returns no Str on the three most directional scans. So stage 1's sixteen parameters are
  independently confirmed, the slope parameters need a decision on the gradient scheme, and the feature family
  remains unvalidated.
- **Sample_26 is identical to Sample_13** in the supplied data: that scan had no form to remove.
