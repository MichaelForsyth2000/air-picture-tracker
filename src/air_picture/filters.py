"""Single-target tracking filters written from scratch: CV, CA and IMM.

State for CV and the IMM models: [x, y, vx, vy] (east, north, m and m/s).
State for CA: [x, y, vx, vy, ax, ay].

Radar measurements are range and bearing. They are converted to x/y with a
matching covariance ("converted measurement" Kalman filter), so every filter
here stays linear and exact.
"""
import numpy as np

STANDARD_RATE_RAD_S = np.radians(3.0)   # a "rate one" turn, 360 deg in 2 minutes


# ---------- measurement model ----------

def polar_to_cartesian(r, b, sigma_r, sigma_b):
    """Range/bearing (bearing clockwise from north) to x/y with covariance."""
    z = np.array([r * np.sin(b), r * np.cos(b)])
    J = np.array([[np.sin(b), r * np.cos(b)],
                  [np.cos(b), -r * np.sin(b)]])
    R = J @ np.diag([sigma_r ** 2, sigma_b ** 2]) @ J.T
    return z, R


# ---------- motion models ----------

def cv_matrices(dt, q):
    """Constant velocity with white-noise acceleration of spectral density q."""
    F = np.eye(4)
    F[0, 2] = F[1, 3] = dt
    q1 = np.array([[dt ** 3 / 3, dt ** 2 / 2], [dt ** 2 / 2, dt]]) * q
    Q = np.zeros((4, 4))
    Q[np.ix_([0, 2], [0, 2])] = q1
    Q[np.ix_([1, 3], [1, 3])] = q1
    return F, Q


def ct_matrices(dt, q, omega):
    """Coordinated turn at a known turn rate omega (rad/s, + = anticlockwise)."""
    s, c = np.sin(omega * dt), np.cos(omega * dt)
    F = np.array([
        [1, 0, s / omega, -(1 - c) / omega],
        [0, 1, (1 - c) / omega, s / omega],
        [0, 0, c, -s],
        [0, 0, s, c],
    ])
    _, Q = cv_matrices(dt, q)
    return F, Q


def ca_matrices(dt, q):
    """Constant acceleration with white-noise jerk of spectral density q."""
    f1 = np.array([[1, dt, dt ** 2 / 2], [0, 1, dt], [0, 0, 1]])
    q1 = q * np.array([
        [dt ** 5 / 20, dt ** 4 / 8, dt ** 3 / 6],
        [dt ** 4 / 8, dt ** 3 / 3, dt ** 2 / 2],
        [dt ** 3 / 6, dt ** 2 / 2, dt],
    ])
    F, Q = np.zeros((6, 6)), np.zeros((6, 6))
    for idx in ([0, 2, 4], [1, 3, 5]):
        F[np.ix_(idx, idx)] = f1
        Q[np.ix_(idx, idx)] = q1
    return F, Q


# ---------- filters ----------

class KalmanFilter:
    """Linear Kalman filter for one motion model."""

    def __init__(self, matrices, n_states, **params):
        self.matrices = matrices
        self.params = params
        self.n = n_states
        self.H = np.zeros((2, n_states))
        self.H[0, 0] = self.H[1, 1] = 1.0
        self.x = None
        self.P = None

    def init(self, z1, R1, z2, R2, dt):
        """Two-point start: position from the 2nd detection, velocity from the difference."""
        self.x = np.zeros(self.n)
        self.x[:2] = z2
        self.x[2:4] = (z2 - z1) / dt
        self.P = np.eye(self.n) * 1e4
        self.P[:2, :2] = R2
        self.P[2:4, 2:4] = (R1 + R2) / dt ** 2
        if self.n == 6:
            self.P[4:, 4:] = np.eye(2) * 25.0      # +-5 m/s2 prior on acceleration

    def predict(self, dt):
        F, Q = self.matrices(dt, **self.params)
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + Q

    def update(self, z, R):
        """Update with x/y measurement z; returns NIS and the likelihood."""
        y = z - self.H @ self.x
        S = self.H @ self.P @ self.H.T + R
        S_inv = np.linalg.inv(S)
        K = self.P @ self.H.T @ S_inv
        self.x = self.x + K @ y
        I_KH = np.eye(self.n) - K @ self.H
        self.P = I_KH @ self.P @ I_KH.T + K @ R @ K.T      # Joseph form, stays symmetric
        nis = float(y @ S_inv @ y)
        likelihood = np.exp(-0.5 * nis) / (2 * np.pi * np.sqrt(np.linalg.det(S)))
        return nis, likelihood

    def position(self):
        return self.x[:2].copy(), self.P[:2, :2].copy()

    def predict_ahead(self, h):
        """Position mean and covariance h seconds ahead, without changing the filter."""
        F, Q = self.matrices(h, **self.params)
        x = F @ self.x
        P = F @ self.P @ F.T + Q
        return x[:2], P[:2, :2]


class IMM:
    """Interacting Multiple Model filter: straight flight plus standard-rate turns.

    Models: CV, coordinated turn left (+3 deg/s), coordinated turn right (-3 deg/s).
    p_stay is the probability of staying in the same model between scans.
    """

    def __init__(self, q=0.5, omega=STANDARD_RATE_RAD_S, p_stay=0.95):
        self.models = [
            KalmanFilter(cv_matrices, 4, q=q),
            KalmanFilter(ct_matrices, 4, q=q, omega=omega),
            KalmanFilter(ct_matrices, 4, q=q, omega=-omega),
        ]
        m = len(self.models)
        self.PI = np.full((m, m), (1 - p_stay) / (m - 1))
        np.fill_diagonal(self.PI, p_stay)
        self.mu = np.array([0.8, 0.1, 0.1])

    def init(self, z1, R1, z2, R2, dt):
        for f in self.models:
            f.init(z1, R1, z2, R2, dt)

    def predict(self, dt):
        # Mixing: each model starts from a blend of all models' estimates
        c = self.PI.T @ self.mu
        w = (self.PI * self.mu[:, None]) / c[None, :]          # w[i, j] = P(was i | now j)
        xs = [f.x for f in self.models]
        Ps = [f.P for f in self.models]
        for j, f in enumerate(self.models):
            x0 = sum(w[i, j] * xs[i] for i in range(len(xs)))
            P0 = sum(w[i, j] * (Ps[i] + np.outer(xs[i] - x0, xs[i] - x0)) for i in range(len(xs)))
            f.x, f.P = x0, P0
            f.predict(dt)
        self.c = c

    def update(self, z, R):
        nis, lik = zip(*(f.update(z, R) for f in self.models))
        mu = self.c * np.array(lik)
        self.mu = mu / mu.sum() if mu.sum() > 0 else self.c
        return float(np.dot(self.mu, nis)), float(mu.sum())

    def _combine(self, xs, Ps):
        x = sum(m * xi for m, xi in zip(self.mu, xs))
        P = sum(m * (Pi + np.outer(xi - x, xi - x)) for m, xi, Pi in zip(self.mu, xs, Ps))
        return x, P

    def position(self):
        return self._combine([f.x[:2] for f in self.models], [f.P[:2, :2] for f in self.models])

    def predict_ahead(self, h):
        """Each model predicts alone (no switching ahead), weighted by current probabilities."""
        preds = [f.predict_ahead(h) for f in self.models]
        return self._combine([p[0] for p in preds], [p[1] for p in preds])


def make_filter(name, q=None):
    """'cv', 'ca' or 'imm', with an optional process-noise level q."""
    if name == "cv":
        return KalmanFilter(cv_matrices, 4, q=0.5 if q is None else q)
    if name == "ca":
        return KalmanFilter(ca_matrices, 6, q=0.05 if q is None else q)
    if name == "imm":
        return IMM(q=0.5 if q is None else q)
    raise ValueError(name)
