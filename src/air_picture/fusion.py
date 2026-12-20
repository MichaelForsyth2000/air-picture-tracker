"""Track-to-track fusion: combine the air pictures of several radars.

Each edge radar runs its own tracker and reports tracks (position and
covariance) in a shared east/north frame. The cloud:

1. associates tracks across radars: Mahalanobis distance between two
   tracks, using the sum of their covariances, gated at 99%, then the
   Hungarian algorithm (same idea as step 5, but tracks instead of plots);
2. fuses each matched pair.

Why covariance intersection? Two radars tracking the same aircraft make
CORRELATED errors: both filters assumed the same kind of manoeuvres, and
the aircraft's real manoeuvre pushes both the same way. Naive fusion
treats them as independent, so its covariance shrinks too much: the
system becomes overconfident. Covariance intersection (Julier and
Uhlmann, 1997) gives a covariance that is guaranteed not to be too small
whatever the correlation, at the cost of being a bit conservative. The
NEES check in scripts/run_fusion.py measures exactly that.
"""
import numpy as np
from scipy.optimize import linear_sum_assignment, minimize_scalar

GATE_CHI2_99 = 9.21


def naive_fusion(xa, Pa, xb, Pb):
    """Information-filter fusion assuming independent errors (overconfident if they aren't)."""
    Ia, Ib = np.linalg.inv(Pa), np.linalg.inv(Pb)
    P = np.linalg.inv(Ia + Ib)
    return P @ (Ia @ xa + Ib @ xb), P


def covariance_intersection(xa, Pa, xb, Pb):
    """Covariance intersection with the weight w that minimises the fused covariance's trace."""
    Ia, Ib = np.linalg.inv(Pa), np.linalg.inv(Pb)

    def fused(w):
        P = np.linalg.inv(w * Ia + (1 - w) * Ib)
        return P @ (w * Ia @ xa + (1 - w) * Ib @ xb), P

    w = minimize_scalar(lambda w: np.trace(fused(w)[1]), bounds=(0.0, 1.0), method="bounded").x
    return fused(w)


def fuse_pictures(pictures, method="ci"):
    """Fuse several radars' tracks into one picture.

    pictures: one list per radar of (x, P) with x = [east, north] (m) and P its 2x2 covariance.
    Returns a list of (x, P, n_radars).
    """
    rule = covariance_intersection if method == "ci" else naive_fusion
    fused = [(np.asarray(x, float), np.asarray(P, float), 1) for x, P in (pictures[0] if pictures else [])]
    for picture in pictures[1:]:
        incoming = [(np.asarray(x, float), np.asarray(P, float)) for x, P in picture]
        cost = np.full((len(fused), len(incoming)), np.inf)
        for i, (xa, Pa, _) in enumerate(fused):
            for j, (xb, Pb) in enumerate(incoming):
                d = xa - xb
                d2 = float(d @ np.linalg.solve(Pa + Pb, d))
                if d2 < GATE_CHI2_99:
                    cost[i, j] = d2
        used = set()
        if fused and incoming:
            rows, cols = linear_sum_assignment(np.where(np.isfinite(cost), cost, 1e9))
            for i, j in zip(rows, cols):
                if np.isfinite(cost[i, j]):
                    x, P = rule(fused[i][0], fused[i][1], *incoming[j])
                    fused[i] = (x, P, fused[i][2] + 1)
                    used.add(j)
        fused += [(x, P, 1) for j, (x, P) in enumerate(incoming) if j not in used]
    return fused