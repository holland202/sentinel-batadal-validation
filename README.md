> **ARCHIVED 2026-12-12 — merged into [holland202/sentinel-hai-validation](https://github.com/holland202/sentinel-hai-validation)
> under [`batadal-validation/`](https://github.com/holland202/sentinel-hai-validation/tree/main/batadal-validation),
> with the full commit history of this repository.** Both repositories test the same SENTINEL detector.
> Everything here stays readable at its last commit; new work happens there.

# SENTINEL x BATADAL — Public Benchmark Validation
*Vincit Omnia Veritas — Truth Conquers All.*

![Evaluation pipeline: clean data calibrates the threshold, test data is scored, and the result is placed on BATADAL's 0-1 scale](docs/pipeline.svg)

A minimal reference implementation of SENTINEL's detection method — two-window
Jensen-Shannon divergence on per-channel sensor histograms — scored against the
public BATADAL water-distribution attack benchmark (Taormina et al. 2018).
156 lines, NumPy only, no cloud, no configuration.

**Not** the proprietary SENTINEL v12: this is a faithful reference
implementation plus evaluation harness. `class Detector` is the seam where the
production detector drops in. Thresholds auto-calibrate from clean data
(99.5th percentile) — no proprietary constants anywhere.

## Headline result, on BATADAL's own metric

The competition does not rank on F1. Per the official rules (§3.3–3.4):

    S = γ·S_TTD + (1−γ)·S_CM,  γ = 0.5
    S_TTD = 1 − mean(TTD_i / Δt_i)      time-to-detection
    S_CM  = (TPR + TNR) / 2             balanced accuracy, not F1

| Profile | S_TTD | TPR | TNR | S_CM | **S** | F1 | Episodes |
|---|---:|---:|---:|---:|---:|---:|---:|
| Conservative (w=100,b=12) | 0.216 | 0.209 | 0.875 | 0.542 | **0.379** | 0.251 | 2/7 |
| Balanced (w=60,b=16) | 0.314 | 0.152 | 0.947 | 0.550 | **0.432** | 0.225 | 4/7 |
| Aggressive (w=30,b=16) | 0.202 | 0.012 | 0.987 | 0.500 | **0.351** | 0.023 | 3/7 |

**S = 0.432 at best. That is below every published BATADAL entry** — the
lowest-ranked, Aghashahi, scored 0.534; the winner, Housh & Ohar, 0.970. An
`S_CM` of 0.550 is barely above the 0.500 a naive always-safe predictor earns.

Read this repository as a reproducible baseline, not as a working detector.
Reproduce it with `python3 batadal_score.py ./batadal`.

**The best profile changes with the metric.** F1 ranks Conservative highest;
S ranks Balanced highest and demotes Conservative. Shipping on the F1 headline
would have shipped the wrong configuration. That is the argument for scoring
against the benchmark's own rule rather than a convenient one.

**Time-to-detection is the strongest dimension.** When it fires, it is fast —
12 h into a 31 h attack, 21 h into 65 h, 25 h into 100 h. It detects 4 of 7 and
misses attacks 4, 6 and 7 outright.

## Detection results (test set: 2,089 records, 7 attacks)

![SENTINEL x BATADAL results](sentinel_results.png)

*Left panel y-axis is **tick recall** (attack ticks flagged / total attack ticks); the axis label reads "episode recall" and is wrong — it will be corrected when the figure is regenerated. Episode counts are in the table below.*

| Profile | samples/bin | Episodes | Tick recall | Precision | F1 |
|---|---|---|---|---|---|
| Conservative (w=100,b=12) | 8.33 | 2/7 | 20.9% | 31.5% | 0.251 |
| Balanced (w=60,b=16) | 3.75 | 4/7 | 15.2% | 42.8% | 0.225 |
| Aggressive (w=30,b=16) | 1.88 | 3/7 | 1.2% | 19.2% | 0.023 |

**Definitions.** *Episodes* = attack episodes with at least one flagged tick
(of 7). *Tick recall* = TP/(TP+FN) over labeled attack ticks. These measure
different things, so a profile can detect more episodes at lower tick recall.

The histogram under-sampling failure mode is real and reproduced on external
labeled data: at 1.88 samples/bin, recall collapses to ~1%.

![A two-window detector fires at the onset of an attack and goes silent once both windows sit inside it](docs/two-window.svg)

**Tick recall understates any two-window detector by construction.** Once a
sustained attack is older than 2W ticks, both windows sit inside the attacked
regime, the distributions match again, and the score returns to the noise
floor. The detector sees transitions, not states — so tick recall counts as
misses the ticks it is mathematically unable to alarm on. Measured on
synthetic runs in `math_audit.py`: 48.8% tick recall against 30/30 episode
detection, same detector, same data. This explains the metric but does not
rescue the ranking — S = 0.432 is measured on BATADAL's own rule and is still
below the field.

## Attribution results (vs published per-attack ground truth)

| Config | Exact target in top-5 | Attack-area in top-5 |
|---|---|---|
| Point (w=30,b=12) | 4/7 | 5/7 |
| Area (w=48,b=16) | 3/7 | **7/7** |

Two honest operating points: the wide window localizes every attack to a
physically-relevant channel; the tight window pins the exact sensor more often.
Attacks 9/12 replay L_T2 to SCADA, so coupled-channel localization is the
correct outcome there. Caveats: reference detector (a baseline the tuned v12
should beat); exact-sensor localization at hourly granularity is inherently
limited — published literature reports the same constraint.

## Verification

| What | Command | Expected |
|---|---|---|
| Self-tests, no data needed | `python3 test_smoke.py` | 11/11, exit 0 |
| Prove the suite can fail | `python3 test_smoke.py --sabotage` | 0/2, exit 1 |
| Mathematical audit | `python3 math_audit.py` | 16 properties, 3 flaws |
| Official score | `python3 batadal_score.py ./batadal` | S = 0.432 (Balanced) |

`math_audit.py` checks the divergence against the theorems it must satisfy.
All six hold, including that √JSD obeys the triangle inequality
(Endres & Schindelin 2003) — zero violations in 20,000 random triples. The
three "flaws" it reports are documented structural limits, not regressions;
they are described in `REPRODUCED.md`.

Reproduced identically on x86_64/glibc/Python 3.12 and aarch64/Termux/Python
3.14, to four decimal places.

**Data integrity.** `load()` reports every unparseable cell and every
`ATT_FLAG = -999` row rather than silently coercing it to zero. On the test
data that count is zero, so the numbers above are not corrupted by it. Note
`dataset04.csv` carries 3,958 unlabeled (`-999`) rows that older code scored as
confirmed-normal; see `REPRODUCED.md`.

## Second experiment: vera_batadal.py (certificate-based, NOT scored on S)

A different method on the same data: ridge dynamics plus a split-conformal
certificate, flagging attacks as certificate breaches. Predictions were
registered before the first run; two of four failed and are kept.

    P0 anti-vacuity  PASS  attack breach 54.5% vs clean 30.3%
    P1 coverage      FAIL  0.697 vs nominal 0.90 (kept)
    P2 separation    FAIL  1.8x vs registered 3x (kept)
    P3 tick F1       0.437 vs this repo's 0.251

**That F1 is not comparable to the table above, and does not rank this method
against anything.** This repository argues that F1 is the wrong metric for
BATADAL; that argument applies here too. vera_batadal.py has never been scored
on S, has no episode-level detection, and has no TTD. Until it runs through
`batadal_score.py` it is an experiment, not a result on the benchmark.

The P1 failure is the more interesting number: coverage collapsed because the
clean calibration year genuinely differs from the test year. The certificate
did not break - it reported drift.

## Reproduce

    pip install -r requirements.txt --break-system-packages
    bash fetch_batadal.sh
    python3 sentinel_batadal.py ./batadal
    python3 batadal_score.py ./batadal

`fetch_batadal.sh` verifies that every file it downloads actually carries an
`ATT_FLAG` column and exits non-zero if not — the test set published on
batadal.net is the original unlabeled competition release.

Data © its authors, not redistributed here. `attacks.csv` transcribes the
organisers' published attack tables for scoring; cite Taormina et al. 2018,
*J. Water Resour. Plann. Manage.* 144(8), and the competition rules
(Taormina, Galelli, Tippenhauer, Ostfeld, Salomons, 9 Sep 2016,
<http://www.batadal.net>).

## Reproduced it, or got different numbers?

Open an issue with your Python and NumPy versions, platform, the five numbers,
the `data integrity` line, and your `batadal_score.py` output. Mismatches are
more useful than matches and get logged in `REPRODUCED.md`.

## License
MIT — free for anyone to use, including commercially. The only condition is
that the copyright notice stays with the code. See LICENSE.

**Chad Edward Holland** (@holland202) · Sovereign Evolution · Oklahoma, USA

### VERA on the official S metric

`vera_score.py` scores the VERA experiment on BATADAL's ranking metric
S = 0.5*S_TTD + 0.5*S_CLF, importing the scoring functions from
`batadal_score.py` so the S here is the same S that produced 0.432
elsewhere in this repo. Neither `batadal_score.py` nor `vera_batadal.py`
is modified.

**The reference point is 0.75, not F1.** Taormina et al. (2018) note that
S is deliberately biased toward attack identification: an always-safe
detector scores S = 0.25, and an always-under-attack detector scores
S = 0.75. Both reproduce exactly here, which is what the anti-vacuity
gate checks. Six of the seven competition entries cleared 0.75; the
seventh (Aghashahi et al., S = 0.534) did not.

Results at **alpha = 0.01**, the 99% certificate level `vera_batadal.py`
committed to before any of this work, warm-up 1 tick:

| arm | one-step predictor | S | vs naive 0.75 |
|---|---|---|---|
| ridge (VERA) | x_{t+1} = A x_t + b | **0.796** | +0.046 |
| static | x_{t+1} = train mean | 0.745 | below |
| persistence | x_{t+1} = x_t | 0.735 | below |
| SENTINEL (this repo) | JSD sliding window | 0.432 | below |

The controls are shown at their *best* S across the whole alpha sweep,
which is the conservative comparison; at the matched alpha = 0.01 the
gaps are larger (+0.182 over persistence, +0.140 over static). Both
controls share VERA's split-conformal wrapper exactly and differ only in
the one-step predictor, so the gap is attributable to the ridge dynamics
rather than to the conformal layer.

**What is not claimed.** Sweeping alpha over the test set and taking the
maximum gives S = 0.803 at alpha = 0.05. That number is a post-hoc
selection on labelled test data. The seven competition entries submitted
a single detection report without ever seeing the labels, so no rank
comparison against them is made here, in either direction. 0.796 is
reported as the headline because alpha = 0.01 was fixed in advance.

Registered predictions are in the file header, written before the first
run. Verdicts:

- **P0** anti-vacuity — PASS. All-zeros scores S_TTD 0.000, S_CLF 0.500.
- **P1** ridge beats persistence by >= 0.02 S at *every* alpha —
  **REFUTED, kept.** It fails at alpha = 0.001 by -0.016. The
  registration was worded too strictly; the wording is the defect, not
  the model. Left as written rather than rewritten to pass.
- **P2** argmax_alpha S != argmax_alpha F1 — PASS. Over the sweep, S
  peaks at alpha = 0.05 and F1 at alpha = 0.02. The certificate level
  tuned for F1 is not the one that maximises the official score. This is
  an observation about the metrics, not a tuning result.
- **P3** S beats a circular-shift null (B = 999) — p = 0.0020, but weak
  in two ways: the null mean is 0.695 and the null maximum, 0.806,
  exceeds the observed value; and the test was run at the post-hoc
  alpha = 0.05 rather than the pre-committed 0.01.
- **P4** unrun, left open: drift-aware / non-exchangeable weighted
  conformal to repair the 0.697 coverage failure in `vera_batadal.py`.

Reproduce:

```
bash fetch_batadal.sh
python3 vera_score.py ./batadal
```

Device-verified on a Galaxy S25 Ultra (aarch64, Python 3.14), reproducing
a container run digit-for-digit including the shift-null p-value.

### Drift-aware conformal: what repairing coverage costs

`vera_batadal.py` registered clean-test coverage in [0.88, 0.92] at the
90% certificate, measured 0.697, and the refutation was kept. The
diagnosis on record was drift between the clean calibration year and the
test year. `vera_drift.py` tests that diagnosis; `vera_aci_clip.py`
corrects a defect found in doing so. Neither `vera_batadal.py`,
`vera_score.py` nor `batadal_score.py` is modified.

**The drift diagnosis is confirmed, not merely asserted.** Holding out
the last 20% of the clean calibration year, the same pipeline gives
coverage 0.907 there and 0.697 on the test year. The conformal layer is
sound; the years differ. That is what the anti-vacuity control is for —
it could have shown the pipeline was simply broken, and it did not.

**Re-weighting cannot cross the year boundary.** Age-weighted
non-exchangeable conformal (Barber et al. 2023, rho = 0.999) gives 0.675,
slightly *worse* than unweighted. Every calibration point still precedes
the test set, so the shift is between years, not within one.

**Adaptive conformal repairs coverage, and it costs detection.** Online
updating of the certificate level (Gibbs & Candes 2021) uses only whether
the observed next state fell inside its own interval — no attack labels —
so it is legitimate here. With the controller state correctly clipped it
lands coverage at 0.905, inside the band.

| method | clean-test coverage | S at alpha = 0.01 |
|---|---|---|
| fixed quantile | 0.697 | 0.796 |
| age-weighted | 0.675 | — |
| adaptive (clipped) | 0.905 | 0.749 |

Coverage and detection are in tension on this data, and the exchange rate
is **-0.047 S** for a coverage repair of +0.208.

**A defect of ours, recorded rather than patched away.** `vera_drift.py`
registered P2 (adaptive lands coverage in [0.88, 0.92]) and measured
0.929 — refuted. The cause was in our harness, not the method: the ACI
state variable was left unclipped while the quantile lookup clipped, so
the controller integrated a windup term the threshold never saw, reaching
alpha_t = -0.4740. `vera_aci_clip.py` registers that suspect in advance
and confirms it (P7). The consequence is stated plainly: **P2 was never a
test of adaptive conformal**, and the -0.246 cost that `vera_drift.py`
reported for P3 was mostly our bug. The corrected cost is -0.047, about a
fifth as large. Both files are left as written; P2 stands refuted as
measured and P7 records why.

**Also closed:** `vera_score.py`'s P3 ran its shift null at a post-hoc
alpha. Re-run at the pre-committed alpha = 0.01, the null gives p = 0.0010
with null maximum 0.790, below the observed 0.796 — a cleaner rejection
than the original, which had a null maximum above its observed value.

Open doors, unrun and deliberate: whether a smaller step size reaches the
band without clipping at all (windup or step-size), and whether the
exchange rate is specific to BATADAL's drift or general to split
conformal on ICS telemetry — answerable only on a second benchmark.

Reproduce:

```
python3 vera_drift.py ./batadal
python3 vera_aci_clip.py ./batadal
```

Device-verified on a Galaxy S25 Ultra (aarch64, Python 3.14), both
reproducing container runs digit-for-digit.
