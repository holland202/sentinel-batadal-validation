#!/usr/bin/env python3
"""
vera_drift.py -- P4 from vera_score.py: does drift-aware conformal repair
the coverage failure, and at what cost?

    python3 vera_drift.py ./batadal

THE FAILURE BEING ATTACKED
vera_batadal.py registered P1: clean-test coverage in [0.88, 0.92] at the
90% certificate. It measured 0.697 and the prediction was REFUTED and
kept. The diagnosis on record is drift between the clean calibration year
(dataset03) and the test year. This file tests that diagnosis by trying
two standard repairs and registering, in advance, what each should do.

Neither vera_batadal.py, vera_score.py nor batadal_score.py is modified.
Ridge dynamics, standardisation and the 60/40 split are reproduced
verbatim from vera_batadal.py; only the conformal layer changes.

THE TWO REPAIRS
(A) Weighted non-exchangeable conformal (Barber, Candes, Ramdas, Tibshirani
    2023). Calibration residuals keep their fixed set but are weighted by
    age, w_i proportional to rho^(n-i), so late-year clean data counts for
    more than early-year clean data. This can only help if the drift is
    already visible WITHIN the clean year. Every calibration point still
    predates the test set.

(B) Adaptive conformal inference (Gibbs and Candes 2021). The certificate
    level is updated online, alpha_{t+1} = alpha_t + gamma*(alpha - err_t),
    where err_t is 1 if the residual breached the current threshold. This
    uses only whether the observed x_{t+1} fell inside its own interval --
    an observable quantity, not an attack label -- so it is legitimate in
    the unsupervised setting.

WHY (B) SHOULD BE EXPECTED TO HURT DETECTION
ACI drives MARGINAL coverage to 1-alpha over the whole stream. 19.5% of
test ticks are attacks, and attacks are exactly the ticks that breach. So
forcing 90% marginal coverage must widen the threshold until most attack
breaches are absorbed. Repairing coverage and detecting attacks are in
tension here, and the point of this file is to measure the exchange rate.

===========================================================================
REGISTERED PREDICTIONS -- written before the first run of this file
===========================================================================
P0  ANTI-VACUITY. The instrument can return null AND can reproduce the
    known failure: (a) on a held-out CLEAN slice of the calibration year,
    the plain fixed-quantile method must give coverage within [0.88, 0.92]
    -- if it fails there, the pipeline is broken and not merely drifted;
    (b) the plain method on the test set must reproduce 0.697.
    If either misses, everything below is VOID.

P1  WEIGHTED conformal does NOT repair coverage: it stays below 0.88.
    Rationale: all calibration data precedes the test year, so re-weighting
    within the clean year cannot cross the shift. If this is FALSE, the
    drift is intra-year and the 0.697 diagnosis on record is wrong.

P2  ADAPTIVE conformal DOES repair coverage into [0.88, 0.92].

P3  ADAPTIVE conformal COSTS detection: its S falls below the 0.796 that
    vera_score.py measured for fixed-quantile ridge at alpha = 0.01.
    Coverage and detection trade against each other on this data.

P5  The circular-shift null (B = 999) still rejects at the PRE-COMMITTED
    alpha = 0.01, p <= 0.05. vera_score.py ran P3 at the post-hoc
    alpha = 0.05; this closes that caveat.

P6  UNRUN, left open. Whether the coverage/detection exchange rate is a
    property of BATADAL's drift or of split conformal on ICS telemetry in
    general -- answerable only on a second benchmark (HAI).
===========================================================================
"""
import csv
import sys
import numpy as np

import sentinel_batadal as sb
from batadal_score import ttd_score, cm_score

GAMMA_S = 0.5
ALPHA_PRE = 0.01          # pre-committed certificate level
ALPHA_COV = 0.10          # level at which coverage was registered (90%)
RHO = 0.999               # age-decay for weighted conformal
GAMMA_ACI = 0.01          # ACI step size
B_SHIFT = 999
SEED = 0


def load(path):
    with open(path) as f:
        r = csv.reader(f)
        hdr = [h.strip() for h in next(r)]
        rows = [row for row in r if row]
    i_flag = hdr.index("ATT_FLAG")
    sens = [i for i, h in enumerate(hdr) if h not in ("DATETIME", "ATT_FLAG")]
    X = np.array([[float(row[i]) for i in sens] for row in rows])
    y = np.array([int(float(row[i_flag])) for row in rows])
    return X, y


def qhat(res, alpha):
    k = int(np.ceil((len(res) + 1) * (1 - alpha))) - 1
    return np.sort(res)[min(k, len(res) - 1)]


def wqhat(res, w, alpha):
    """Weighted quantile: smallest r with cumulative normalised weight >= 1-alpha."""
    o = np.argsort(res)
    r, ww = res[o], w[o]
    c = np.cumsum(ww) / ww.sum()
    i = int(np.searchsorted(c, 1 - alpha))
    return r[min(i, len(r) - 1)]


def score_of(y, pred_full, warm=1):
    sttd, _ = ttd_score(y, pred_full, warm)
    scm, _ = cm_score(y, pred_full, warm)
    return GAMMA_S * sttd + (1 - GAMMA_S) * scm


def main(d="./batadal"):
    Xtr_all, ytr = load(f"{d}/dataset03.csv")
    Xte, yte = load(f"{d}/test_dataset.csv")
    assert ytr.max() == 0, "dataset03 must be clean"

    mu, sd = Xtr_all.mean(0), Xtr_all.std(0)
    sd[sd < 1e-9] = 1.0
    zf = lambda X: (X - mu) / sd
    Ztr, Zte = zf(Xtr_all), zf(Xte)

    n = len(Ztr); cut = int(0.6 * n)
    Zfit, Zcal = Ztr[:cut], Ztr[cut:]

    lam = 1.0
    Xf, Yf = Zfit[:-1], Zfit[1:]
    Xa = np.hstack([Xf, np.ones((len(Xf), 1))])
    W = np.linalg.solve(Xa.T @ Xa + lam * np.eye(Xa.shape[1]), Xa.T @ Yf)

    def resid(Z):
        A = np.hstack([Z[:-1], np.ones((len(Z) - 1, 1))])
        return np.sqrt(np.mean((A @ W - Z[1:]) ** 2, axis=1))

    rc_all = resid(Zcal)
    rt = resid(Zte)
    flag = yte[1:]

    # hold out the last 20% of the clean calibration year as a clean test
    hc = int(0.8 * len(rc_all))
    rc, rc_hold = rc_all[:hc], rc_all[hc:]

    print(f"calibration n={len(rc)}  clean holdout n={len(rc_hold)}  "
          f"test n={len(rt)}  attack ticks {int(flag.sum())}")

    # ---- P0 anti-vacuity ----------------------------------------------------
    q_cov = qhat(rc, ALPHA_COV)
    cov_hold = float((rc_hold <= q_cov).mean())
    q_cov_full = qhat(rc_all, ALPHA_COV)
    cov_test_plain = float((rt[flag == 0] <= q_cov_full).mean())
    p0a = 0.88 <= cov_hold <= 0.92
    p0b = abs(cov_test_plain - 0.697) < 5e-3
    print(f"\nP0a clean-holdout coverage in [0.88,0.92]: {p0a}  ({cov_hold:.3f})")
    print(f"P0b reproduces the registered 0.697 on test: {p0b}  "
          f"({cov_test_plain:.3f})")
    if not (p0a and p0b):
        print("   -> VOID. Pipeline does not reproduce the known state.")
        return 1

    # ---- P1 weighted non-exchangeable ---------------------------------------
    age = np.arange(len(rc_all))[::-1]
    w = RHO ** age
    q_w = wqhat(rc_all, w, ALPHA_COV)
    cov_w = float((rt[flag == 0] <= q_w).mean())
    p1 = cov_w < 0.88
    print(f"\nP1 weighted conformal does NOT reach 0.88: {p1}  "
          f"(coverage {cov_w:.3f}, rho={RHO}, effective n="
          f"{w.sum()**2/(w**2).sum():.0f})")

    # ---- P2/P3 adaptive conformal -------------------------------------------
    srt = np.sort(rc_all)
    def q_at(a):
        a = min(max(a, 1e-4), 0.999)
        k = int(np.ceil((len(srt) + 1) * (1 - a))) - 1
        return srt[min(max(k, 0), len(srt) - 1)]

    a_t, alphas_seen, breach = ALPHA_COV, [], np.zeros(len(rt), dtype=int)
    for i, r in enumerate(rt):
        q = q_at(a_t)
        err = 1 if r > q else 0
        breach[i] = err
        alphas_seen.append(a_t)
        a_t = a_t + GAMMA_ACI * (ALPHA_COV - err)
    alphas_seen = np.array(alphas_seen)
    cov_aci = float((breach[flag == 0] == 0).mean())
    p2 = 0.88 <= cov_aci <= 0.92
    print(f"\nP2 adaptive conformal repairs coverage into [0.88,0.92]: {p2}  "
          f"({cov_aci:.3f})")
    print(f"   alpha_t drifted {ALPHA_COV:.3f} -> {alphas_seen[-1]:.4f} "
          f"(min {alphas_seen.min():.4f}, max {alphas_seen.max():.4f})")

    # detection: run ACI at the pre-committed level and score it
    a_t, breach_pre = ALPHA_PRE, np.zeros(len(rt), dtype=int)
    for i, r in enumerate(rt):
        q = q_at(a_t)
        breach_pre[i] = 1 if r > q else 0
        a_t = a_t + GAMMA_ACI * (ALPHA_PRE - breach_pre[i])
    S_aci = score_of(yte, np.r_[0, breach_pre])

    q_fix = qhat(rc_all, ALPHA_PRE)
    pred_fix = np.r_[0, (rt > q_fix).astype(int)]
    S_fix = score_of(yte, pred_fix)
    p3 = S_aci < S_fix
    print(f"\nP3 adaptive costs detection (S below fixed-quantile): {p3}")
    print(f"   fixed alpha={ALPHA_PRE}: S={S_fix:.3f}   "
          f"adaptive: S={S_aci:.3f}   delta={S_aci-S_fix:+.3f}")

    # ---- P5 shift null at the pre-committed alpha ---------------------------
    rng = np.random.default_rng(SEED)
    shifts = rng.permutation(np.arange(1, len(yte)))[:B_SHIFT]
    null = np.array([score_of(np.roll(yte, int(s)), pred_fix) for s in shifts])
    pval = (1 + int((null >= S_fix).sum())) / (len(null) + 1)
    p5 = pval <= 0.05
    print(f"\nP5 shift null at pre-committed alpha={ALPHA_PRE}: {p5}  "
          f"p={pval:.4f}")
    print(f"   observed S={S_fix:.3f}  null mean={null.mean():.3f} "
          f"sd={null.std():.3f}  null max={null.max():.3f}")

    print("\nP6 exchange rate is BATADAL-specific or general: NOT RUN "
          "(needs HAI)")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else "./batadal"))
