"""Independent source clocks with paired thinned captures, for fresh-scene experiments."""
import numpy as np
import torch

from core import Report, pack
from maneuver import GRID, motion_and_views

PD = .90
OFFER_HZ = 1.31
RETAIN = .28
SPAN = 50.


def stream(seed, *key):
    return np.random.default_rng(np.random.SeedSequence([seed, *key]))


def gap(rng, durations):
    duration = rng.uniform(*durations)
    start = rng.uniform(3., SPAN-duration-3.)
    return start, start+duration


def active_seconds(a, b):
    overlap = max(0., min(a[1], b[1])-max(a[0], b[0]))
    return SPAN-(a[1]-a[0])-(b[1]-b[0])+overlap


def _capture(seed, clean, erased, match_endpoints, rich_only, gaussian_clutter=False, measurement_sd=.004):
    if not np.isfinite(measurement_sd) or measurement_sd<=0:raise ValueError("measurement_sd must be finite and positive")
    _, states, choices = motion_and_views(seed)
    n = states.shape[1]
    rng = stream(seed, 1)
    k = int(rng.integers(2, min(4, len(choices))+1))
    ops = choices[rng.choice(len(choices), k, replace=False)]*rng.choice([-1, 1], (k, 1))
    names = rng.choice(12, n, replace=False)
    target_gaps = [gap(stream(seed, 2, c), (1.5, 3.5)) for c in range(n)]
    source_gaps = [(0.,0.) for _ in range(k)] if rich_only else [gap(stream(seed, 3, v), (4., 7.)) for v in range(k)]
    offer_hz = 1.17 if rich_only else OFFER_HZ
    offered = np.zeros((k, n), int)
    eligible = offered.copy()
    active = np.empty((k, n))
    events = []
    clocks = []
    for v, j in enumerate(ops):
        clock = stream(seed, 4, v)
        times = np.arange(clock.uniform(0, 1/offer_hz), SPAN, 1/offer_hz)
        ticks = np.rint((times+clock.uniform(-.09, .09, len(times)))/.25).astype(int)
        ticks = ticks[(ticks >= 0) & (ticks < 200)]
        clocks.append(ticks)
        a, b = source_gaps[v]
        for c, (d, e) in enumerate(target_gaps):
            t = GRID[ticks]
            usable = ticks[~(((t >= a) & (t < b)) | ((t >= d) & (t < e)))]
            offered[v, c], eligible[v, c] = len(ticks), len(usable)
            active[v, c] = active_seconds((a,b), (d,e))
            detected = usable[stream(seed, 5, v, c).random(len(usable)) < PD]
            z = states[detected, c, :4]@j+stream(seed, 6, v, c).normal(0, measurement_sd, len(detected))
            shared = np.ones(len(detected),bool) if rich_only else stream(seed, 7, v, c).random(len(detected)) < RETAIN
            events.extend((Report(GRID[tick], np.array([val]), j[None]), c, v, low)
                          for tick, val, low in zip(detected, z, shared))
    clutter = stream(seed, 8)
    for _ in range(int(clutter.integers(4, 13) if n else clutter.integers(50, 141))):
        v = int(clutter.integers(k))
        a, b = source_gaps[v]
        time = clutter.choice(GRID[(GRID < SPAN) & ((GRID < a) | (GRID >= b))])
        z=clutter.normal(size=1) if gaussian_clutter else clutter.uniform(-1.25, 1.25, 1)
        events.append((Report(time, z, ops[v,None]), -1, v, True))
    stream(seed, 9).shuffle(events)
    src = np.array([v[1] for v in events])
    view = np.array([v[2] for v in events])
    low = np.array([v[3] for v in events])
    # pack() measures t relative to the first report and the model uses the
    # observed span. Keep one anonymous report at each boundary when needed.
    if match_endpoints:
        times = np.array([event[0].time for event in events])
        endpoint_rng = stream(seed, 11)
        for endpoint in (times.min(), times.max()):
            pool = np.flatnonzero(times==endpoint)
            if not low[pool].any():
                low[endpoint_rng.choice(pool)] = True
    y = np.full(len(src), 12)
    real = src >= 0
    if n:
        y[real] = names[src[real]]
    h = y.copy()
    if n and not clean:
        corrupt = stream(seed, 10)
        protected = [corrupt.choice(np.flatnonzero((src==c) & low)) for c in range(n) if np.any((src==c) & low)]
        n_low, n_all = round(.10*(low & real).sum()), round(.10*real.sum())
        shared = corrupt.choice(np.setdiff1d(np.flatnonzero(low & real), protected), n_low, replace=False)
        added = corrupt.choice(np.flatnonzero(~low & real), n_all-n_low, replace=False)
        h[np.r_[shared, added]] = 12
        if n > 1 and not erased:
            for i in np.r_[shared[:n_low//2], added[:n_all//2-n_low//2]]:
                h[i] = corrupt.choice(names[names!=y[i]])
    def select(ix):
        reports = [events[i][0] for i in ix]
        info = dict(view=view[ix], operators=ops, master_indices=ix, active=active, offered=offered,
                    eligible=eligible, source_gaps=[] if rich_only else source_gaps, target_gaps=target_gaps, clocks=clocks, offer_hz=offer_hz, pd=PD)
        return reports, pack(reports), torch.from_numpy(h[ix]), torch.from_numpy(y[ix]), src[ix], states, [np.full(1,measurement_sd) for i in ix], info
    if rich_only:
        return select(np.arange(len(y)))
    return select(np.flatnonzero(low)), select(np.arange(len(y)))


def independent_scene(seed, clean=False, erased=False, *, gaussian_clutter=False, measurement_sd=.004):
    """Rich capture with independent sensor clocks and target visibility gaps only."""
    return _capture(seed,clean,erased,False,True,gaussian_clutter,measurement_sd)


def capture(seed, clean=False, erased=False, *, match_endpoints=True):
    """Archived paired blackout protocol for reproducing earlier experiments."""
    return _capture(seed,clean,erased,match_endpoints,False)


# Each invocation owns a new random namespace; domains, batches and counts occupy
# disjoint integer intervals. Stored seeds reproduce paired scenes directly.
def draw(root, domain, batch, count):
    if not (0 <= domain < 16 and 0 <= batch < 2**20 and count <= 4096 and 0 <= root < 2**32):
        raise ValueError('Out of stream range')
    base = ((root*16+domain)*2**20+batch)*2**18
    offsets = stream(root, domain, batch).choice(2**16, count, replace=False)
    return [int(base+4*int(offset)+i%4) for i, offset in enumerate(offsets)]
