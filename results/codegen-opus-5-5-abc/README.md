# Code A, B and C: three programs from Claude Opus 5.5, 2026-11-24

Three programs written by the same model under the same prompt, each in its own fresh session, to
see how much one draft differs from another. Pilot on a claude.ai subscription.

## Design

| Item | Value |
| --- | --- |
| Model | `claude-opus-5-5`, medium effort |
| Prompt | `prompt.txt`. Differs from the first baseline in two sentences: each run should give a different surface, and stage 2 is the stage 1 height map modified, recognisably the same surface |
| Programs | A, B, C, written independently |
| Surfaces | 7, at each scan's own size and sampling interval |
| Runs | 3 per surface per program; 126 of 126 outputs valid |
| Example surface | Sample_23, shown to the model and also scored |

## Overall

| | Code A | Code B | Code C |
| --- | --- | --- | --- |
| Stage 2, parameters within 10% of 28 (range) | 17–25 | 11–23 | 19–24 |
| Stage 2 average | 20.8 | 18.7 | 20.6 |
| Stage 1 average | 16.9 | 15.2 | 17.0 |
| Lay direction right on the directional surfaces | Yes | Yes | Yes |
| Stage 2 follows stage 1 (correlation) | 0.47–0.91 | 0.32–0.90 | 0.43–0.92 |
| Tunes for feature parameters | Peak density, curvature | No | Peak density, curvature |
| Turns to write | 6 | 4 | 4 |
| Cost to write, standard API prices | $2.56 | $0.81 | $1.55 |
| Program length | 338 lines | 178 lines | 301 lines |
| Time per surface | 36–84 s | 3–7 s | about 500 s |

## Stage 2 by surface

Parameters within 10%, out of 28, for the three runs.

| Surface | Code A | Code B | Code C |
| --- | --- | --- | --- |
| Sample_23, ground (example) | 24, 24, 24 | 21, 21, 22 | 21, 22, 22 |
| Sample_21, ground | 19, 19, 18 | 14, 13, 11 | 20, 20, 19 |
| Sample_22, cold rolled | 23, 25, 23 | 21, 21, 21 | 21, 21, 21 |
| Sample_25, LPBF | 23, 19, 21 | 14, 17, 14 | 19, 19, 22 |
| Sample_15, SLA alumina | 23, 22, 22 | 20, 20, 19 | 20, 19, 19 |
| Sample_19, DLP | 18, 18, 17 | 21, 21, 21 | 22, 22, 24 |
| Sample_26, SLA polymer | 18, 20, 17 | 18, 19, 23 | 19, 20, 20 |

## Which metrics matched

Surfaces within 10% at stage 2, out of 7, using the mean error over the three runs.

| Family | Metric | A | B | C |
| --- | --- | --- | --- | --- |
| Height | Sa, Sq, Sp, Sz | 7 | 7 | 7 |
| | Sv | 7 | 6 | 7 |
| | Ssk | 6 | 5 | 7 |
| | Sku | 6 | 5 | 6 |
| Functional | Sk, Svk, Smr2, Vmc, Vvc, Vvv | 7 | 6–7 | 7 |
| | Spk | 6 | 3 | 7 |
| | Smr1 | 5 | 4 | 7 |
| | Vmp | 6 | 5 | 7 |
| Spatial | Sal | 5 | 7 | 7 |
| | Str | 2 | 7 | 4 |
| | Std | 5 | 6 | 5 |
| Hybrid | Sdq | 3 | 5 | 4 |
| | Sdr | 2 | 4 | 1 |
| Feature | S10z | 5 | 5 | 4 |
| | Spd | 5 | 0 | 1 |
| | Sha | 5 | 0 | 1 |
| | Spc | 1 | 1 | 2 |
| | Sda | 0 | 2 | 1 |
| | Shv | 1 | 0 | 0 |
| | Sdv | 0 | 0 | 0 |

Median relative error across the seven surfaces at stage 2:

| Metric | A | B | C |
| --- | --- | --- | --- |
| Sal | 4% | 2% | 1% |
| Str | 14% | 1% | 10% |
| Sdq | 11% | 5% | 8% |
| Sdr | 21% | 9% | 18% |
| Spd | 5% | 37% | 19% |
| Spc | 26% | 45% | 20% |
| Sha | 5% | 60% | 16% |
| Sda | 33% | 35% | 34% |
| Shv | 18% | 47% | 19% |
| Sdv | 27% | 103% | 51% |

- **Matched by every program:** Sa, Sq, Sp, Sz, and the core of the material ratio curve.
- **Matched only by a program that tuned for it:** Str and slopes (B), peak density and hill area (A).
- **Matched by none:** dale volume, hill volume, peak curvature; dale area on at most two surfaces.

## How the programs differ

All three fit a height distribution to the stage 1 values, assign it by rank to a filtered random
field, and reuse that field for stage 2.

| | Stage 2 texture | Tuned against |
| --- | --- | --- |
| A | Directional and non-directional components blended | Sal, Str, Sdq, Spd, Spc |
| B | One directional component | Sal, Str, Sdq |
| C | Directional and a finer non-directional component blended | Sal, Str, Std, Sdq, Spd, Spc; runs to its time limit |

Notes:

- B's height fit breaks down on the two surfaces with extreme outliers (Sample_21, Sample_25),
  where it matches 3–4 of 9 functional parameters.
- C matches every height and functional metric within 2% on every surface, bar kurtosis on one.
- On Sample_25, C is the only program whose stage 2 shows compact bright features on the tracks,
  resembling spatter; its PSD on that surface is the worst of the three (difference 1.2).
- Stage 1 was checked not to depend on the stage 2 values for B with `codegen isolation`.

## Figures

Measured scan, stage 1, stage 2 and PSD, run 1.

| | Sample_23, ground | Sample_21, ground | Sample_25, LPBF |
| --- | --- | --- | --- |
| A | [figure](A/figures/Sample_23.png) | [figure](A/figures/Sample_21.png) | [figure](A/figures/Sample_25.png) |
| B | [figure](B/figures/Sample_23.png) | [figure](B/figures/Sample_21.png) | [figure](B/figures/Sample_25.png) |
| C | [figure](C/figures/Sample_23.png) | [figure](C/figures/Sample_21.png) | [figure](C/figures/Sample_25.png) |

**Sample_25 (LPBF, spatter), Code A, B, C**

![A](A/figures/Sample_25.png)
![B](B/figures/Sample_25.png)
![C](C/figures/Sample_25.png)

## Limits

- Subscription client, not the API; one model.
- 18 of C's 21 runs were executed six at a time. C stops by the clock, so those runs had slightly
  less computing than the three run alone.
- The parameter code is not validated against softgauges or commercial software.
- Sample_23's values were shown to the model. Sample_26 is identical to Sample_13.

## Files

Each of `A/`, `B/`, `C/` holds `program.py`, `parameters.csv` (every target, generated value and
error), `summary.json` (per-run scores including the stage 1 to stage 2 correlation) and `figures/`.
