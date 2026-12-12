"""Second-rung fixtures: more mistakes of the same kind, no topology changes."""
import numpy as np

from repair_curriculum import case

VALIDATION = range(513000, 513096)
INDEPENDENT = range(514000, 514096)
SPARSE_REPLAY_VALIDATION = range(515000, 515096)
SPARSE_REPLAY_INDEPENDENT = range(516000, 516096)
# Separate held-out banks for a matched-stream preservation follow-up.
CLUTTER_INDEPENDENT = range(518000, 518096)
CLUTTER_SPARSE_INDEPENDENT = range(519000, 519096)
CONTEXT_INDEPENDENT = range(520000, 520096)
CONTEXT_SPARSE_INDEPENDENT = range(521000, 521096)
PREDICTION_INDEPENDENT = range(522000, 522096)
PREDICTION_SPARSE_INDEPENDENT = range(523000, 523096)
ISOLATED_PREDICTION_INDEPENDENT = range(524000, 524096)
ISOLATED_PREDICTION_SPARSE_INDEPENDENT = range(525000, 525096)
CONTRAST_INDEPENDENT = range(526000, 526096)
CONTRAST_SPARSE_INDEPENDENT = range(527000, 527096)
TRUST_INDEPENDENT = range(528000, 528096)
TRUST_SPARSE_INDEPENDENT = range(529000, 529096)


def moderate_case(seed, k=8):
    """Corrupt 5–12 observations; preserve candidate slots.

    Ground truth is used only to generate training/test corruption, never
    returned in network inputs. Keep zero-count scenes as all clutter.
    Active true slots have at least 16 observations in this simulator, so
    changing at most 12 cannot remove a slot. This is still repair, not birth.
    """
    reports, raw, old, target, k = case(seed, k, raw=True, regime='clean')
    labels = target.numpy()
    active = np.unique(labels)
    if len(active) > 1:
        rng = np.random.default_rng(seed + 173099)
        for idx in rng.choice(len(labels), rng.integers(5, 13), replace=False):
            old[idx] = int(rng.choice(active[active != labels[idx]]))
    return reports, raw, old, target, k


def training_case(step, k=8, *, stream=631000):
    """Fresh online data with 30% replay of the original sparse regime."""
    seed = stream + step
    replay = (step // 4) % 10
    if replay < 3:
        return case(seed, k, raw=True, regime=(None, 'cascade', 'clean')[replay])
    return moderate_case(seed, k)
