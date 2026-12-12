"""Load the released baseline and run a two-pass synthetic inference smoke test on CPU."""
from pathlib import Path
import sys
import time
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "raw_operator"))
from scored_iteration import ScoredPass
from kalman import apply
from maneuver import MOTION
from scored_iteration import roll
from threeway_scene import scene, clutter_shift


def main():
    torch.set_num_threads(1)
    checkpoint = torch.load(ROOT / "baseline.pt", map_location="cpu", weights_only=True)
    model = ScoredPass(**checkpoint["config"]).eval()
    model.load_state_dict(checkpoint["model"])
    seed = 987328041328375422107
    reports, raw, initial, _, _, _, sigmas, _ = scene(seed, .15)
    # No simulator identities, counts, correct labels, or paths enter roll.
    packet = (reports, raw, initial, None, None, None, sigmas,
              {"clutter_shift": clutter_shift(reports)})
    start = time.perf_counter()
    with torch.inference_mode():
        partitions, evidence, outputs = roll(model, packet, 2)
    elapsed = time.perf_counter() - start
    assert len(evidence) == len(partitions) == 3 and len(outputs) == 2
    for labels, scores in zip(partitions, evidence):
        assert labels.shape == (len(reports),) and np.all(np.isfinite(scores.current))
        total = scores.totals(labels)
        assert total["assigned"] + total["unassigned"] == len(reports)
        assert total["scorable"] + total["unscorable"] == total["assigned"]
        print(total)
    _, _, _, rts = apply(reports, sigmas, partitions[-1], return_rts=True, motion=MOTION)
    assert np.isfinite(rts[partitions[-1] >= 0]).all()
    print(f"{len(reports)} reports, two hard passes and three score evaluations in {elapsed:.3f} s")


if __name__ == "__main__":
    main()
