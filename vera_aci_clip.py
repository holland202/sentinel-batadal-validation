#!/usr/bin/env python3
"""
vera_aci_clip.py -- P7: is P2's overshoot a defect in my harness or in ACI?

    python3 vera_aci_clip.py ./batadal

WHAT THIS IS NOT
This is not a fix to vera_drift.py. That file registered P2 (adaptive
conformal lands coverage in [0.88,0.92]), measured 0.929, and the
refutation stays there as written. Editing it until it passed would be
goalpost-moving. This is a SEPARATE registration answering a separate
question, and it names its suspect in advance.

THE SUSPECT
In vera_drift.py the ACI state alpha_t is unclipped while the quantile
lookup clips to [1e-4, 0.999]. Measured: alpha_t reached -0.4740. A
negative state means the lookup silently pins to the extreme quantile
while the state keeps integrating, so the controller carries a windup
term the threshold never sees. Standard implementations (Gibbs & Candes
2021) clip the state itself.

===========================================================================
REGISTERED PREDICTIONS -- written before the first run of this file
===========================================================================
P0  ANTI-VACUITY. Reproduce vera_drift.py's unclipped result exactly:
    coverage 0.929 and alpha_t minimum -0.4740. If the unclipped arm does
    not reproduce, this harness differs from the verified one and
    everything below is VOID.

P7  CLIPPING THE STATE REPAIRS THE OVERSHOOT: clipped-ACI coverage lands
    in [0.88, 0.92].
    If TRUE  -> P2's refutation was caused by my defect, and that is what
                gets written down: the method was never tested.
    If FALSE -> ACI genuinely overcorrects on this drifted ICS stream, and
                P2's refutation stands on its own merits. This is the more
                interesting outcome.

P8  THE EXCHANGE RATE SURVIVES EITHER WAY: clipped-ACI at the
    pre-committed alpha=0.01 still scores S below the fixed-quantile
    0.796. The coverage/detection tension in vera_drift.py's P3 is not an
    artifact of the windup.

P9  UNRUN, left open. Whether a smaller step size gamma reaches the band
    without clipping at all -- i.e. whether this is windup or step-size.
===========================================================================
"""
import csv, sys
import numpy as np
from batadal_score import ttd_score, cm_score

ALPHA_PRE, ALPHA_COV, GAMMA_ACI = 0.01, 0.10, 0.01


def load(path):
    with open(path) as f:
        r = csv.reader(f); hdr = [h.strip() for h in next(r)]
        rows = [row for row in r if row]
    i = hdr.index("ATT_FLAG")
    s = [j for j, h in enumerate(hdr) if h not in ("DATETIME", "ATT_FLAG")]
    return (np.array([[float(row[j]) for j in s] for row in rows]),
            np.array([int(float(row[i])) for row in rows]))


def main(d="./batadal"):
    Xtr, _ = load(f"{d}/dataset03.csv"); Xte, yte = load(f"{d}/test_dataset.csv")
    mu, sd = Xtr.mean(0), Xtr.std(0); sd[sd < 1e-9] = 1.0
    Ztr, Zte = (Xtr - mu) / sd, (Xte - mu) / sd
    cut = int(0.6 * len(Ztr)); Zfit, Zcal = Ztr[:cut], Ztr[cut:]
    A = np.hstack([Zfit[:-1], np.ones((len(Zfit) - 1, 1))])
    W = np.linalg.solve(A.T @ A + np.eye(A.shape[1]), A.T @ Zfit[1:])
    res = lambda Z: np.sqrt(np.mean(
        (np.hstack([Z[:-1], np.ones((len(Z) - 1, 1))]) @ W - Z[1:]) ** 2, axis=1))
    rc, rt, flag = res(Zcal), res(Zte), yte[1:]
    srt = np.sort(rc)

    def q_at(a):
        a = min(max(a, 1e-4), 0.999)
        k = int(np.ceil((len(srt) + 1) * (1 - a))) - 1
        return srt[min(max(k, 0), len(srt) - 1)]

    def aci(target, clip):
        a, br, lo = target, np.zeros(len(rt), dtype=int), target
        for i, r in enumerate(rt):
            br[i] = 1 if r > q_at(a) else 0
            a = a + GAMMA_ACI * (target - br[i])
            if clip:
                a = min(max(a, 0.0), 1.0)
            lo = min(lo, a)
        return br, lo

    def S_of(pred):
        return 0.5 * ttd_score(yte, pred, 1)[0] + 0.5 * cm_score(yte, pred, 1)[0]

    br_u, lo_u = aci(ALPHA_COV, False)
    cov_u = float((br_u[flag == 0] == 0).mean())
    p0 = abs(cov_u - 0.929) < 5e-4 and abs(lo_u - (-0.4740)) < 5e-4
    print(f"P0 reproduces unclipped vera_drift.py: {p0}  "
          f"(coverage {cov_u:.3f} vs 0.929, alpha_t min {lo_u:.4f} vs -0.4740)")
    if not p0:
        print("   -> VOID."); return 1

    br_c, lo_c = aci(ALPHA_COV, True)
    cov_c = float((br_c[flag == 0] == 0).mean())
    p7 = 0.88 <= cov_c <= 0.92
    print(f"\nP7 clipped state lands coverage in [0.88,0.92]: {p7}  "
          f"({cov_c:.3f}, alpha_t min {lo_c:.4f})")
    print(f"   unclipped {cov_u:.3f} -> clipped {cov_c:.3f}  "
          f"(delta {cov_c-cov_u:+.3f})")

    br_pre, _ = aci(ALPHA_PRE, True)
    S_aci = S_of(np.r_[0, br_pre])
    k = int(np.ceil((len(srt) + 1) * (1 - ALPHA_PRE))) - 1
    S_fix = S_of(np.r_[0, (rt > srt[min(k, len(srt) - 1)]).astype(int)])
    p8 = S_aci < S_fix
    print(f"\nP8 exchange rate survives clipping: {p8}")
    print(f"   fixed S={S_fix:.3f}   clipped-adaptive S={S_aci:.3f}   "
          f"delta={S_aci-S_fix:+.3f}")
    print(f"\nP9 windup vs step-size (gamma sweep): NOT RUN (open door)")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else "./batadal"))
