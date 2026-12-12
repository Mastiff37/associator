"""Synthetic vehicle motion with a shared stochastic model for truth and KF.

An isolated oracle-assignment reference, not a feature for the associator.
State order is [px, py, vx, vy, ax, ay] while reports still contain J for
[x, y, vx, vy]. The model adds smooth, temporally correlated acceleration
without handing the KF the realized maneuvers or initial states.
"""
from dataclasses import dataclass

import numpy as np
from scipy.linalg import expm
from scipy.stats import chi2


@dataclass(frozen=True)
class Motion:
    tau: float = 8.0
    acceleration_sigma: float = .00035

    def transition(self, dt):
        """Exact discrete F,Q from a continuous correlated-acceleration prior."""
        if dt < 0:
            raise ValueError("timestamps must be nondecreasing")
        a = np.array([[0., 1., 0.], [0., 0., 1.], [0., 0., -1/self.tau]])
        s = np.diag([0., 0., 2 * self.acceleration_sigma**2 / self.tau])
        e = expm(dt * np.block([[a, s], [np.zeros_like(a), -a.T]]))
        f = e[:3, :3]
        q = e[:3, 3:] @ f.T
        return np.kron(f, np.eye(2)), np.kron((q + q.T)/2, np.eye(2))

    def prior(self):
        return np.diag(np.repeat([.35**2, .013**2, self.acceleration_sigma**2], 2))


def scenario(seed, motion=Motion(), count=3, horizon=90):
    """Yield asynchronous noisy raw tuples and per-track truth (scoring only)."""
    rng = np.random.default_rng(seed)
    sources = []
    for _ in range(rng.integers(3, 7)):
        rows = rng.integers(1, 4)
        j = rng.normal(size=(rows, 4))
        j[:, 2:] *= rng.uniform(0, 8, size=(rows, 1))
        r = np.diag(rng.uniform(.003, .009, rows)**2)
        sources.append((j, r))
    for _ in range(count):
        t = np.cumsum(rng.exponential(1.3, 160))
        t = t[t < horizon]
        x = rng.multivariate_normal(np.zeros(6), motion.prior())
        last = 0.
        track = []
        for now in t:
            f, q = motion.transition(now-last)
            x = f @ x + rng.multivariate_normal(np.zeros(6), q)
            j, r = sources[rng.integers(len(sources))]
            z = j @ x[:4] + rng.multivariate_normal(np.zeros(len(j)), r)
            track.append((now, z, j, r, x.copy()))
            last = now
        yield track


def oracle_filter(track, motion=Motion(), q_multiplier=1.):
    """Filter without access to the sampled state, reporting calibration later."""
    x = np.zeros(6)
    p = motion.prior()
    last = 0.
    for now, z, j, r, _ in track:
        f, q = motion.transition(now-last)
        x, p = f @ x, f @ p @ f.T + q_multiplier * q
        h = np.pad(j, ((0, 0), (0, 2)))
        v = z - h @ x
        s = h @ p @ h.T + r
        k = np.linalg.solve(s, h @ p).T
        nis = float(v @ np.linalg.solve(s, v)) / len(z)
        x = x + k @ v
        a = np.eye(6) - k @ h
        p = a @ p @ a.T + k @ r @ k.T
        last = now
        yield x.copy(), p.copy(), nis


def audit(seeds=range(543000, 543032)):
    motion = Motion()
    multipliers = (1., .1, 10.)
    stats = {q: [] for q in multipliers}
    for seed in seeds:
        for track in scenario(seed, motion, 1+seed%3):
            for q in multipliers:
                for i, (x, p, nis) in enumerate(oracle_filter(track, motion, q)):
                    if i < 8:
                        continue
                    dx = (x - track[i][-1])[:2]
                    stats[q].append((nis, dx @ dx,
                                     dx @ np.linalg.solve(p[:2, :2], dx)))
    result = {}
    for q, values in stats.items():
        nis, error, position_nees = np.asarray(values).T
        result[q] = dict(n=len(values), nis_per_row=float(nis.mean()),
                         rms_position=float(np.sqrt(error.mean())),
                         position_95_coverage=float((position_nees <= chi2.ppf(.95, 2)).mean()))
    return result


if __name__ == '__main__':
    import json
    print(json.dumps(audit(), indent=2))
