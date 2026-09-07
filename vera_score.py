#!/usr/bin/env python3
"""
vera_score.py -- score VERA on the OFFICIAL BATADAL metric S, with controls.

    python3 vera_score.py ./batadal

WHY THIS EXISTS
vera_batadal.py reports F1 0.437. This repo's own README argues F1 is the
wrong metric for BATADAL: the competition ranks on S = 0.5*S_TTD + 0.5*S_CM,
and the published table already shows F1 and S pick different best configs.
So the 0.437 is an orphan number. This script closes that gap and adds the
one thing VERA never had: a matched-budget control.

Neither vera_batadal.py nor batadal_score.py is modified. The scoring
functions ttd_score/cm_score are IMPORTED from batadal_score, not
reimplemented, so the S computed here is the same S that produced the
published 0.432.

ALIGNMENT (the thing that silently corrupts this if wrong)
VERA's residual r[i] scores the transition into tick i+1, so r has length
len(y)-1. ttd_score/cm_score index pred absolutely against full y. Therefore
pred_full = [0] + pred, length len(y). Tick 0 cannot alarm -> warm >= 1.

WARM-UP IS NOT MATCHED AND THIS MATTERS
sentinel's published configs use warm = 2*w (200/120/60 ticks). VERA needs
only 1. Warm-up ticks are excluded from the confusion matrix and cannot
raise an alarm, so a longer warm-up hides early false positives. VERA is
therefore reported at BOTH warm=1 (its natural value) and warm=200 (matched
to the Conservative config) so the comparison to 0.432 is apples-to-apples.

===========================================================================
REGISTERED PREDICTIONS -- written before the first run of this file
===========================================================================
P0  ANTI-VACUITY. The instrument can return null: an all-zeros predictor
    must score exactly S_TTD = 0.000 and S_CM = 0.500. If it does not, the
    scoring harness is being misused and every verdict below is VOID.

P1  MATCHED-BUDGET CONTROL. Ridge dynamics beat a zero-parameter
    persistence model (x_{t+1} = x_t) wrapped in the IDENTICAL split
    conformal layer, by at least 0.02 absolute S at the same alpha.
    If FALSE: the learned dynamics contribute nothing and "VERA" is the
    conformal wrapper, not the model. This is the prediction most likely
    to kill the line, which is why it is run first.

P2  METRIC DISAGREEMENT. argmax_alpha S != argmax_alpha F1. The certificate
    level tuned for F1 is not the one that maximises the official score.

P3  SIGNAL. Ridge S at its best alpha beats a circular-shift null
    (B = 999 distinct shifts, labels rolled against fixed residuals) at
    p <= 0.05.

P4  UNRUN, left open deliberately. Drift-aware / non-exchangeable weighted
    conformal recovers clean-test coverage into [0.88, 0.92], repairing the
    P1 failure of vera_batadal.py (0.697). Not attempted here.
===========================================================================
"""
import sys
import numpy as np

import sentinel_batadal as sb
from batadal_score import ttd_score, cm_score

GAMMA = 0.5
ALPHAS = [0.20, 0.10, 0.05, 0.02, 0.01, 0.005, 0.002, 0.001]
B_SHIFT = 999
SEED = 0


def load(path):
    import csv
    with open(path) as f:
        r = csv.reader(f)
        hdr = [h.strip() for h in next(r)]
        rows = [row for row in r if row]
    i_flag = hdr.index("ATT_FLAG")
    sens = [i for i, h in enumerate(hdr) if h not in ("DATETIME", "ATT_FLAG")]
    X = np.array([[float(row[i]) for i in sens] for row in rows])
    y = np.array([int(float(row[i_flag])) for row in rows])
    return X, y


def score_of(y, pred_full, warm):
    sttd, rows = ttd_score(y, pred_full, warm)
    scm, cm = cm_score(y, pred_full, warm)
    return GAMMA * sttd + (1 - GAMMA) * scm, sttd, scm, cm, rows


def f1_of(y, pred_full, warm):
    m = np.arange(len(y)) >= warm
    tp = int(((pred_full == 1) & (y == 1) & m).sum())
    fp = int(((pred_full == 1) & (y == 0) & m).sum())
    fn = int(((pred_full == 0) & (y == 1) & m).sum())
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return 2 * p * r / (p + r) if p + r else 0.0


def main(d="./batadal"):
    Xtr_all, ytr = load(f"{d}/dataset03.csv")
    Xte, yte = load(f"{d}/test_dataset.csv")
    assert ytr.max() == 0, "dataset03 must be clean"

    # H1 harness gate: our loader must agree with sentinel's on the labels,
    # otherwise we are scoring against a different ground truth than 0.432 was.
    _, _, yt_sb = sb.load(f"{d}/test_dataset.csv", {})
    assert np.array_equal(np.asarray(yt_sb).astype(int), yte), \
        "H1 FAIL: label vectors disagree between loaders"
    print(f"H1 label agreement with sentinel_batadal.load: PASS "
          f"({len(yte)} ticks, {int(yte.sum())} attack, "
          f"{len(sb.episodes(yte))} episodes)")

    mu, sd = Xtr_all.mean(0), Xtr_all.std(0)
    sd[sd < 1e-9] = 1.0
    z = lambda X: (X - mu) / sd
    Ztr, Zte = z(Xtr_all), z(Xte)

    n = len(Ztr); cut = int(0.6 * n)
    Zf, Zc = Ztr[:cut], Ztr[cut:]

    # ---- arms: identical conformal wrapper, different one-step predictors ----
    lam = 1.0
    Xf, Yf = Zf[:-1], Zf[1:]
    Xa = np.hstack([Xf, np.ones((len(Xf), 1))])
    W = np.linalg.solve(Xa.T @ Xa + lam * np.eye(Xa.shape[1]), Xa.T @ Yf)

    def r_ridge(Z):
        A = np.hstack([Z[:-1], np.ones((len(Z) - 1, 1))])
        return np.sqrt(np.mean((A @ W - Z[1:]) ** 2, axis=1))

    def r_persist(Z):                      # x_{t+1} = x_t, zero parameters
        return np.sqrt(np.mean((Z[:-1] - Z[1:]) ** 2, axis=1))

    def r_static(Z):                       # x_{t+1} = train mean (= 0 in z-space)
        return np.sqrt(np.mean(Z[1:] ** 2, axis=1))

    arms = {"ridge": r_ridge, "persistence": r_persist, "static": r_static}

    # H2 harness gate: ridge arm must reproduce vera_batadal.py exactly.
    rc_r, rt_r = r_ridge(Zc), r_ridge(Zte)
    k99 = int(np.ceil((len(rc_r) + 1) * 0.99)) - 1
    q99 = np.sort(rc_r)[min(k99, len(rc_r) - 1)]
    f1_vera = f1_of(yte, np.r_[0, (rt_r > q99).astype(int)], 1)
    print(f"H2 reproduce vera_batadal.py: q99={q99:.4f} (expect 0.8052), "
          f"F1={f1_vera:.3f} (expect 0.437) -> "
          f"{'PASS' if abs(q99-0.8052)<5e-4 and abs(f1_vera-0.437)<5e-4 else 'FAIL'}")

    # ---- P0 anti-vacuity -----------------------------------------------------
    zeros = np.zeros(len(yte), dtype=int)
    ones = np.ones(len(yte), dtype=int)
    S0, st0, sc0, _, _ = score_of(yte, zeros, 1)
    S1, st1, sc1, _, _ = score_of(yte, ones, 1)
    p0 = abs(st0 - 0.0) < 1e-12 and abs(sc0 - 0.5) < 1e-12
    print(f"\nP0 anti-vacuity: all-zeros S_TTD={st0:.3f} S_CM={sc0:.3f} "
          f"S={S0:.3f} -> {'PASS' if p0 else 'FAIL'}")
    print(f"   trivial ceiling, all-ones: S_TTD={st1:.3f} S_CM={sc1:.3f} "
          f"S={S1:.3f}")
    if not p0:
        print("   -> harness misused. ALL VERDICTS VOID.")
        return 1

    # ---- alpha sweep, all arms, both warm-ups --------------------------------
    results = {}
    for warm in (1, 200):
        print(f"\n{'='*72}\nwarm-up {warm} tick(s)"
              f"{'   [matched to Conservative w=100]' if warm == 200 else ''}"
              f"\n{'arm':<13}{'alpha':>7}{'S_TTD':>8}{'TPR':>8}{'TNR':>8}"
              f"{'S_CM':>8}{'S':>8}{'F1':>8}  det")
        for arm, fn in arms.items():
            rc, rt = fn(Zc), fn(Zte)
            srt = np.sort(rc)
            for a in ALPHAS:
                k = int(np.ceil((len(rc) + 1) * (1 - a))) - 1
                q = srt[min(k, len(rc) - 1)]
                pred = np.r_[0, (rt > q).astype(int)]
                S, sttd, scm, cm, rows = score_of(yte, pred, warm)
                f1 = f1_of(yte, pred, warm)
                nd = sum(1 for r in rows if r[5])
                results[(warm, arm, a)] = (S, f1, sttd, scm, pred)
                print(f"{arm:<13}{a:>7.3f}{sttd:>8.3f}{cm['tpr']:>8.3f}"
                      f"{cm['tnr']:>8.3f}{scm:>8.3f}{S:>8.3f}{f1:>8.3f}  {nd}/7")

    # ---- P1 matched-budget control ------------------------------------------
    print(f"\n{'='*72}\nREGISTERED VERDICTS\n{'='*72}")
    best_r_a = max(ALPHAS, key=lambda a: results[(1, "ridge", a)][0])
    gaps = {a: results[(1, "ridge", a)][0] - results[(1, "persistence", a)][0]
            for a in ALPHAS}
    p1 = all(g >= 0.02 for g in gaps.values())
    p1_best = gaps[best_r_a]
    print(f"P1 ridge beats persistence by >=0.02 S at every alpha: {p1}")
    print(f"   per-alpha S gap (ridge - persistence): "
          + ", ".join(f"{a:g}:{g:+.3f}" for a, g in gaps.items()))
    print(f"   at ridge's best alpha={best_r_a:g}: gap {p1_best:+.3f}")
    if not p1:
        print("   -> REFUTED. Learned dynamics do not carry the result.")

    # ---- P2 metric disagreement ---------------------------------------------
    a_S = max(ALPHAS, key=lambda a: results[(1, "ridge", a)][0])
    a_F = max(ALPHAS, key=lambda a: results[(1, "ridge", a)][1])
    p2 = a_S != a_F
    print(f"\nP2 argmax_alpha S != argmax_alpha F1: {p2}  "
          f"(S at alpha={a_S:g} -> {results[(1,'ridge',a_S)][0]:.3f}; "
          f"F1 at alpha={a_F:g} -> {results[(1,'ridge',a_F)][1]:.3f})")

    # ---- P3 circular-shift null ---------------------------------------------
    rng = np.random.default_rng(SEED)
    pred_best = results[(1, "ridge", a_S)][4]
    S_obs = results[(1, "ridge", a_S)][0]
    shifts = rng.permutation(np.arange(1, len(yte)))[:B_SHIFT]
    null = np.empty(len(shifts))
    for i, s in enumerate(shifts):
        null[i] = score_of(np.roll(yte, int(s)), pred_best, 1)[0]
    pval = (1 + int((null >= S_obs).sum())) / (len(null) + 1)
    p3 = pval <= 0.05
    print(f"\nP3 S beats circular-shift null (B={len(shifts)}): {p3}  "
          f"p={pval:.4f}")
    print(f"   observed S={S_obs:.3f}  null mean={null.mean():.3f} "
          f"sd={null.std():.3f}  null max={null.max():.3f}")

    print(f"\nP4 drift-aware weighted conformal recovers coverage: NOT RUN "
          f"(open door)")
    print(f"\nreference: sentinel published best S = 0.432; "
          f"leaderboard 0.970 (Housh & Ohar) ... 0.534 (Aghashahi)")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else "./batadal"))
