"""Disjoint root registry and 0-6 car scene/bank builders for cold-start association.

Guarantees mathematically disjoint seed streams across train, dev, held-out test,
and plot banks via `raw_operator/sensor_scene.py:draw()`, whose bit layout is:

    base = ((root * 16 + domain) * 2**20 + batch) * 2**18
    seed_i = base + 4 * offset_i + (i % 4),   offset_i in [0, 2**16)

Every distinct `(root, domain, batch)` triple occupies a disjoint 2**18-wide seed
block and is bijectively recoverable via `decode_draw_seed(seed)`.
"""
from __future__ import annotations

from collections.abc import Iterable, Sequence
import math
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
for _path in (str(ROOT / "raw_operator"), str(ROOT / "cold_start")):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from core import Report, pack
from maneuver import MOTION, VehicleMotion
from sensor_scene import draw
from threeway_scene import scene

if __package__:
    from .markov_scene import MARKOV_EVAL_MOTION, markov_scene
else:
    from markov_scene import MARKOV_EVAL_MOTION, markov_scene


# ---------------------------------------------------------------------------
# Disjoint Root Allocation Map (PROJECT.md)
# ---------------------------------------------------------------------------

# Historical / archived training roots (registered to prevent accidental reuse)
LEGACY_TRAIN_PHASE1_ROOT = 77001
LEGACY_TRAIN_PHASE1B_ROOT = 88001

# Preserved 0-3 car threeway_scene roots
DEV_THREEWAY_ROOT = 77002
TEST_THREEWAY_FIXED_ROOT = 77003
TEST_THREEWAY_VARYJ_ROOT = 77004

# Preserved 0-3 car markov5 roots
DEV_MARKOV03_ROOT = 88002
TEST_MARKOV03_FIXED_ROOT = 88003
TEST_MARKOV03_VARYJ_ROOT = 88004

# New 0-6 car Phase 1C roots
TRAIN_PHASE1C_ROOT = 99001
DEV_MARKOV06_ROOT = 99002
TEST_MARKOV06_FIXED_ROOT = 99003
TEST_MARKOV06_VARYJ_ROOT = 99004
PLOT_MARKOV06_ROOT = 99005

# New Phase 2 Refiner roots
TRAIN_PHASE2_ROOT = 110001
DEV_PHASE2_ROOT = 110002

# Training domains (used under 99001, 110001, and allocated branch roots)
REGIME_DOMAINS: dict[str, int] = {
    "threeway_fixed": 1,
    "markov_fixed": 2,
    "markov_varyj": 3,
    "threeway_varyj": 4,
}

_REGIME_ALIASES: dict[str, str] = {
    "threeway_fixed": "threeway_fixed",
    "threeway": "threeway_fixed",
    "threeway_varyj": "threeway_varyj",
    "threeway_varying_j": "threeway_varyj",
    "markov_fixed": "markov_fixed",
    "markov5_fixed": "markov_fixed",
    "markov": "markov_fixed",
    "markov_varyj": "markov_varyj",
    "markov5_varyj": "markov_varyj",
    "markov_varying_j": "markov_varyj",
    "markov5_varying_j": "markov_varyj",
}

EVAL_DOMAIN = 7
DEV_MARKOV06_FIXED_DOMAIN = 7
DEV_MARKOV06_VARYJ_DOMAIN = 8
DEV_PHASE2_THREEWAY_DOMAIN = 7
DEV_PHASE2_MARKOV06_FIXED_DOMAIN = 8
DEV_PHASE2_MARKOV06_VARYJ_DOMAIN = 9
PLOT_DOMAIN = 10

DEFAULT_ACCUM_STRIDE = 32  # Supports accum up to 32 and step_idx up to 32,767 (batch < 2**20)

FROZEN_TEST_ROOTS: frozenset[int] = frozenset({
    TEST_THREEWAY_FIXED_ROOT,   # 77003
    TEST_THREEWAY_VARYJ_ROOT,   # 77004
    TEST_MARKOV03_FIXED_ROOT,   # 88003
    TEST_MARKOV03_VARYJ_ROOT,   # 88004
    TEST_MARKOV06_FIXED_ROOT,   # 99003
    TEST_MARKOV06_VARYJ_ROOT,   # 99004
})

DEV_ROOTS: frozenset[int] = frozenset({
    DEV_THREEWAY_ROOT,          # 77002
    DEV_MARKOV03_ROOT,          # 88002
    DEV_MARKOV06_ROOT,          # 99002
    DEV_PHASE2_ROOT,            # 110002
})

TRAIN_ROOTS: frozenset[int] = frozenset({
    TRAIN_PHASE1C_ROOT,         # 99001
    TRAIN_PHASE2_ROOT,          # 110001
})

LEGACY_TRAIN_ROOTS: frozenset[int] = frozenset({
    LEGACY_TRAIN_PHASE1_ROOT,   # 77001
    LEGACY_TRAIN_PHASE1B_ROOT,  # 88001
})

PLOT_ROOTS: frozenset[int] = frozenset({
    PLOT_MARKOV06_ROOT,         # 99005
})

EVAL_AND_PLOT_ROOTS: frozenset[int] = FROZEN_TEST_ROOTS | DEV_ROOTS | PLOT_ROOTS

ROOT_REGISTRY: dict[int, dict[str, object]] = {
    LEGACY_TRAIN_PHASE1_ROOT: {
        "name": "LEGACY_TRAIN_PHASE1_ROOT",
        "role": "legacy_train",
        "domains": (1,),
        "car_range": (0, 3),
        "frozen": True,
    },
    DEV_THREEWAY_ROOT: {
        "name": "DEV_THREEWAY_ROOT",
        "role": "dev",
        "domains": (EVAL_DOMAIN,),
        "car_range": (0, 3),
        "frozen": False,
    },
    TEST_THREEWAY_FIXED_ROOT: {
        "name": "TEST_THREEWAY_FIXED_ROOT",
        "role": "test",
        "domains": (EVAL_DOMAIN,),
        "car_range": (0, 3),
        "frozen": True,
    },
    TEST_THREEWAY_VARYJ_ROOT: {
        "name": "TEST_THREEWAY_VARYJ_ROOT",
        "role": "test",
        "domains": (EVAL_DOMAIN,),
        "car_range": (0, 3),
        "frozen": True,
    },
    LEGACY_TRAIN_PHASE1B_ROOT: {
        "name": "LEGACY_TRAIN_PHASE1B_ROOT",
        "role": "legacy_train",
        "domains": (1,),
        "car_range": (0, 3),
        "frozen": True,
    },
    DEV_MARKOV03_ROOT: {
        "name": "DEV_MARKOV03_ROOT",
        "role": "dev",
        "domains": (EVAL_DOMAIN,),
        "car_range": (0, 3),
        "frozen": False,
    },
    TEST_MARKOV03_FIXED_ROOT: {
        "name": "TEST_MARKOV03_FIXED_ROOT",
        "role": "test",
        "domains": (EVAL_DOMAIN,),
        "car_range": (0, 3),
        "frozen": True,
    },
    TEST_MARKOV03_VARYJ_ROOT: {
        "name": "TEST_MARKOV03_VARYJ_ROOT",
        "role": "test",
        "domains": (EVAL_DOMAIN,),
        "car_range": (0, 3),
        "frozen": True,
    },
    TRAIN_PHASE1C_ROOT: {
        "name": "TRAIN_PHASE1C_ROOT",
        "role": "train",
        "domains": (1, 2, 3, 4),
        "car_range": (0, 6),
        "frozen": False,
    },
    DEV_MARKOV06_ROOT: {
        "name": "DEV_MARKOV06_ROOT",
        "role": "dev",
        "domains": (DEV_MARKOV06_FIXED_DOMAIN, DEV_MARKOV06_VARYJ_DOMAIN),
        "car_range": (0, 6),
        "frozen": False,
    },
    TEST_MARKOV06_FIXED_ROOT: {
        "name": "TEST_MARKOV06_FIXED_ROOT",
        "role": "test",
        "domains": (EVAL_DOMAIN,),
        "car_range": (0, 6),
        "frozen": True,
    },
    TEST_MARKOV06_VARYJ_ROOT: {
        "name": "TEST_MARKOV06_VARYJ_ROOT",
        "role": "test",
        "domains": (EVAL_DOMAIN,),
        "car_range": (0, 6),
        "frozen": True,
    },
    PLOT_MARKOV06_ROOT: {
        "name": "PLOT_MARKOV06_ROOT",
        "role": "plot",
        "domains": (PLOT_DOMAIN,),
        "car_range": (0, 6),
        "frozen": False,
    },
    TRAIN_PHASE2_ROOT: {
        "name": "TRAIN_PHASE2_ROOT",
        "role": "train",
        "domains": (1, 2, 3, 4),
        "car_range": (0, 6),
        "frozen": False,
    },
    DEV_PHASE2_ROOT: {
        "name": "DEV_PHASE2_ROOT",
        "role": "dev",
        "domains": (
            DEV_PHASE2_THREEWAY_DOMAIN,
            DEV_PHASE2_MARKOV06_FIXED_DOMAIN,
            DEV_PHASE2_MARKOV06_VARYJ_DOMAIN,
        ),
        "car_range": (0, 6),
        "frozen": False,
    },
}

RESERVED_ROOTS: frozenset[int] = frozenset(ROOT_REGISTRY.keys())


# ---------------------------------------------------------------------------
# Seed Decoding, Branch Allocation & Disjointness Validators
# ---------------------------------------------------------------------------

def decode_draw_seed(seed: int) -> tuple[int, int, int, int]:
    """Inverse of `sensor_scene.draw()`: returns `(root, domain, batch, mod4)`."""
    if isinstance(seed, bool):
        raise ValueError(f"Seed must be an int, got bool {seed!r}")
    s = int(seed)
    if s < 0:
        raise ValueError(f"Seed must be non-negative, got {s}")
    block = s >> 18
    batch = block & ((1 << 20) - 1)
    domain = (block >> 20) & 0xF
    root = block >> 24
    return root, domain, batch, s & 3


def allocate_branch_root(
    base_root: int,
    branch_idx: int,
    *,
    used_roots: Iterable[int] = (),
) -> int:
    """Allocate a fresh disjoint branch root (`base_root + 10 * branch_idx`) for ablations.

    Examples:
      allocate_branch_root(99001, 1)  -> 99011
      allocate_branch_root(99001, 2)  -> 99021
      allocate_branch_root(110001, 1) -> 110011
    """
    if isinstance(base_root, bool) or isinstance(branch_idx, bool):
        raise ValueError("base_root and branch_idx must be integers, not bool")
    base_i = int(base_root)
    idx_i = int(branch_idx)
    if base_i in EVAL_AND_PLOT_ROOTS:
        raise ValueError(f"Cannot allocate branch root off reserved eval/dev/plot root {base_i}")
    if idx_i < 1:
        raise ValueError(f"branch_idx must be >= 1, got {idx_i}")
    candidate = base_i + 10 * idx_i
    if not (0 <= candidate < 2**32):
        raise ValueError(f"Allocated branch root {candidate} out of valid range [0, 2**32)")
    used_set = {int(r) for r in used_roots}
    if candidate in RESERVED_ROOTS:
        raise ValueError(f"Allocated branch root {candidate} collides with RESERVED_ROOTS")
    if candidate in used_set:
        raise ValueError(f"Allocated branch root {candidate} collides with used_roots")
    return candidate


def validate_disjoint_root_specs(
    specs: Iterable[tuple[int, int] | tuple[int, int, int]] | None = None,
) -> None:
    """Validate global root-registry invariants and optional `(root, domain[, batch])` specs.

    Checks both exact duplicates and prefix overlaps where a full `(root, domain)`
    reservation overlaps any specific `(root, domain, batch)` entry.
    """
    for root in RESERVED_ROOTS:
        if not (0 <= root < 2**32):
            raise ValueError(f"Registered root {root} out of range [0, 2**32)")
    if not (TRAIN_ROOTS | LEGACY_TRAIN_ROOTS).isdisjoint(EVAL_AND_PLOT_ROOTS):
        overlap = (TRAIN_ROOTS | LEGACY_TRAIN_ROOTS) & EVAL_AND_PLOT_ROOTS
        raise ValueError(f"Train roots overlap eval/plot roots: {sorted(overlap)}")
    if not FROZEN_TEST_ROOTS.isdisjoint(DEV_ROOTS | PLOT_ROOTS):
        overlap = FROZEN_TEST_ROOTS & (DEV_ROOTS | PLOT_ROOTS)
        raise ValueError(f"Frozen test roots overlap dev/plot roots: {sorted(overlap)}")
    if not DEV_ROOTS.isdisjoint(PLOT_ROOTS):
        overlap = DEV_ROOTS & PLOT_ROOTS
        raise ValueError(f"Dev roots overlap plot roots: {sorted(overlap)}")

    if specs is None:
        return

    full_domains: set[tuple[int, int]] = set()
    domain_batches: dict[tuple[int, int], set[int]] = {}
    for spec in specs:
        if not isinstance(spec, tuple) or len(spec) not in (2, 3):
            raise ValueError(f"Expected 2-tuple (root, domain) or 3-tuple (root, domain, batch), got {spec!r}")
        root_i, domain_i = int(spec[0]), int(spec[1])
        if not (0 <= root_i < 2**32):
            raise ValueError(f"Root out of range [0, 2**32) in spec {spec!r}")
        if not (0 <= domain_i < 16):
            raise ValueError(f"Domain out of range [0, 16) in spec {spec!r}")
        rd = (root_i, domain_i)
        if len(spec) == 2:
            if rd in full_domains or rd in domain_batches:
                raise ValueError(f"Conflicting root/domain reservation {spec!r}")
            full_domains.add(rd)
        else:
            batch_i = int(spec[2])
            if not (0 <= batch_i < 2**20):
                raise ValueError(f"Batch out of range [0, 2**20) in spec {spec!r}")
            if rd in full_domains:
                raise ValueError(f"Spec {spec!r} collides with full (root, domain) reservation {rd!r}")
            batches = domain_batches.setdefault(rd, set())
            if batch_i in batches:
                raise ValueError(f"Duplicate (root, domain, batch) spec {spec!r}")
            batches.add(batch_i)


def assert_disjoint_seeds(*seed_groups: Iterable[int], check_blocks: bool = True) -> None:
    """Assert pairwise empty seed intersection (and `(root, domain, batch)` block intersection)."""
    seed_sets: list[set[int]] = []
    block_sets: list[set[tuple[int, int, int]]] = []
    for grp in seed_groups:
        s_set = {int(s) for s in grp}
        seed_sets.append(s_set)
        if check_blocks:
            block_sets.append({decode_draw_seed(s)[:3] for s in s_set})

    n_groups = len(seed_sets)
    for i in range(n_groups):
        for j in range(i + 1, n_groups):
            seed_overlap = seed_sets[i] & seed_sets[j]
            if seed_overlap:
                sample = sorted(seed_overlap)[:5]
                raise ValueError(
                    f"Seed groups {i} and {j} share {len(seed_overlap)} seed(s), e.g. {sample}"
                )
            if check_blocks:
                blk_overlap = block_sets[i] & block_sets[j]
                if blk_overlap:
                    sample_blk = sorted(blk_overlap)[:5]
                    raise ValueError(
                        f"Seed groups {i} and {j} share {len(blk_overlap)} (root, domain, batch) "
                        f"block(s), e.g. {sample_blk}"
                    )


def normalize_regime(regime: str) -> str:
    """Normalize a regime name/alias to one of `REGIME_DOMAINS` keys."""
    if not isinstance(regime, str):
        raise ValueError(f"regime must be a str, got {type(regime).__name__}")
    key = regime.strip().lower()
    if key not in _REGIME_ALIASES:
        raise ValueError(f"Unknown regime {regime!r}; expected one of {sorted(REGIME_DOMAINS)}")
    return _REGIME_ALIASES[key]


# ---------------------------------------------------------------------------
# Scene & Evaluation Bank Builders
# ---------------------------------------------------------------------------

def varying_j_scene(seed: int, drift_rad: float = 0.35, sd: float = 0.004):
    """Perturb each sensor's J smoothly over time (rotating angle + drifting velocity weights).

    Byte-for-byte compatible with `cold_start/eval_and_plot.py:37-66` for frozen root 77004.
    """
    reports, _, h, y, src, states, sigmas, info = scene(seed, 0.15, measurement_sd=sd)
    rng = np.random.default_rng(seed + 99911)
    views = info["view"]
    k = len(info["operators"])
    omegas = rng.uniform(-drift_rad, drift_rad, size=k) / 50.0
    v_drifts = rng.normal(0, 0.25, size=(k, 2)) / 50.0
    new_reports = []
    for i, r in enumerate(reports):
        v = int(views[i])
        t = float(r.time)
        ang = omegas[v] * (t - 25.0)
        c, s = math.cos(ang), math.sin(ang)
        rot = np.array([[c, -s], [s, c]])
        j = r.J.copy()
        j[:, :2] = j[:, :2] @ rot.T
        j[:, 2:] = j[:, 2:] + v_drifts[v][None, :] * (t - 25.0)
        tick = int(round(t / 0.25))
        if src[i] >= 0:
            z = j @ states[tick, src[i], :4] + rng.normal(0.0, sd, size=r.z.shape)
        else:
            if info["clutter_kind"][i] == "near" and info["clutter_kind"] is not None and states.shape[1] > 0:
                car = int(rng.integers(states.shape[1]))
                z = j @ states[tick, car, :4] + rng.normal(0.0, 0.018, size=r.z.shape)
            else:
                z = rng.normal(0.0, 1.0, size=r.z.shape)
        new_reports.append(Report(t, z, j))
    return new_reports, pack(new_reports), h, y, src, states, sigmas, info


def build_threeway_bank(
    root: int,
    count: int,
    varying_j: bool = False,
    domain: int = EVAL_DOMAIN,
    batch: int = 0,
    *,
    sd: float = 0.004,
    drift_rad: float = 0.35,
) -> list[tuple[int, tuple, VehicleMotion]]:
    """Build a threeway_scene (0-3 car) bank of `(seed, data_8tuple, MOTION)`."""
    if count < 0:
        raise ValueError(f"count must be >= 0, got {count}")
    bank: list[tuple[int, tuple, VehicleMotion]] = []
    for seed in draw(root, domain, batch, count):
        d = varying_j_scene(seed, drift_rad=drift_rad, sd=sd) if varying_j else scene(seed, 0.15, measurement_sd=sd)
        bank.append((seed, d, MOTION))
    return bank


def build_markov_bank(
    root: int,
    count: int,
    varying_j: bool = False,
    max_cars: int = 3,
    domain: int = EVAL_DOMAIN,
    batch: int = 0,
    n_cars_cycle: Sequence[int] | None = None,
    *,
    sd: float = 0.004,
    drift_rad: float = 0.35,
) -> list[tuple[int, tuple, VehicleMotion]]:
    """Build a markov5 bank of `(seed, data_8tuple, MARKOV_EVAL_MOTION)`.

    Backward compatibility:
      - When `max_cars == 3` and `n_cars_cycle is None`, passes `n_cars=None` to
        `markov_scene()` so `seed % 4` determines car count (exact parity with
        preserved roots `88002`/`88003`/`88004`).
      - When `max_cars == 6` (or any `max_cars != 3`) and `n_cars_cycle is None`,
        explicitly cycles `n_cars = i % (max_cars + 1)` (i.e. `i % 7` for `max_cars=6`).
      - When `n_cars_cycle` is provided, explicitly cycles `int(n_cars_cycle[i % len(n_cars_cycle)])`.
    """
    if count < 0:
        raise ValueError(f"count must be >= 0, got {count}")
    if max_cars < 0 or max_cars > 12:
        raise ValueError(f"max_cars must be in [0, 12], got {max_cars}")
    cycle: tuple[int, ...] | None = None
    if n_cars_cycle is not None:
        cycle = tuple(int(c) for c in n_cars_cycle)
        if not cycle or any(c < 0 or c > 12 for c in cycle):
            raise ValueError(f"n_cars_cycle must be non-empty with values in [0, 12], got {cycle}")

    bank: list[tuple[int, tuple, VehicleMotion]] = []
    for i, seed in enumerate(draw(root, domain, batch, count)):
        if cycle is not None:
            nc: int | None = cycle[i % len(cycle)]
        elif max_cars == 3:
            nc = None  # Exact backward compatibility with 88002/88003/88004 (seed % 4)
        else:
            nc = i % (max_cars + 1)
        d = markov_scene(seed, n_cars=nc, measurement_sd=sd, varying_j=varying_j, drift_rad=drift_rad)
        bank.append((seed, d, MARKOV_EVAL_MOTION))
    return bank


def sample_training_scene(
    root: int,
    step_idx: int,
    accum_idx: int,
    regime: str,
    n_cars: int,
    *,
    accum_stride: int = DEFAULT_ACCUM_STRIDE,
    sd: float = 0.004,
    drift_rad: float = 0.35,
) -> tuple[int, tuple, VehicleMotion]:
    """Generate one brand-new on-the-fly training scene with strictly unique `(root, domain, batch)`.

    Guarantees:
      - Rejects any dev, frozen-test, or plot root (prevents train/eval leakage).
      - Maps each regime to a disjoint domain (`1..4`).
      - Maps `(step_idx, accum_idx) -> batch = step_idx * accum_stride + accum_idx`
        injectively and monotonically (`step_idx >= 0`, `0 <= accum_idx < accum_stride`,
        `batch < 2**20`).
      - Zero repeats across all `(step_idx, accum_idx, regime)` combinations.
    """
    if isinstance(root, bool):
        raise ValueError(f"root must be an integer, got bool {root!r}")
    root_i = int(root)
    if not (0 <= root_i < 2**32):
        raise ValueError(f"root out of range [0, 2**32): {root_i}")
    if root_i in EVAL_AND_PLOT_ROOTS:
        raise ValueError(f"Refusing to sample training scene from reserved eval/plot root {root_i}")

    canon = normalize_regime(regime)
    domain = REGIME_DOMAINS[canon]

    step_i, accum_i, stride_i = int(step_idx), int(accum_idx), int(accum_stride)
    if stride_i <= 0:
        raise ValueError(f"accum_stride must be > 0, got {stride_i}")
    if step_i < 0:
        raise ValueError(f"step_idx must be >= 0, got {step_i}")
    if not (0 <= accum_i < stride_i):
        raise ValueError(f"accum_idx must be in [0, {stride_i}), got {accum_i}")

    batch = step_i * stride_i + accum_i
    if batch >= 2**20:
        raise ValueError(f"batch={batch} exceeds draw() limit 2**20")

    nc = int(n_cars)
    if canon in ("threeway_fixed", "threeway_varyj"):
        if nc not in (0, 1, 2, 3):
            raise ValueError(f"threeway regime {canon!r} only supports n_cars in 0..3, got {nc}")
        seed = draw(root_i, domain, batch, 4)[nc]  # Guarantees seed % 4 == nc
        d = (
            varying_j_scene(seed, drift_rad=drift_rad, sd=sd)
            if canon == "threeway_varyj"
            else scene(seed, 0.15, measurement_sd=sd)
        )
        return seed, d, MOTION

    if not (0 <= nc <= 12):
        raise ValueError(f"markov regime {canon!r} requires n_cars in 0..12, got {nc}")
    seed = draw(root_i, domain, batch, 1)[0]
    d = markov_scene(
        seed,
        n_cars=nc,
        measurement_sd=sd,
        varying_j=(canon == "markov_varyj"),
        drift_rad=drift_rad,
    )
    return seed, d, MARKOV_EVAL_MOTION


validate_disjoint_root_specs()
