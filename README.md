# Minimal civilian vehicle association handoff

This is the same frozen 15% three-way association baseline, with inference weights only (no optimizer, training state, plots or historical results). The detailed report is a separate attachment. Its full-bundle training and audit commands are not included here.

Extract the ZIP and run from inside the extracted directory with Python 3.12 and the versions in requirements.txt:

```sh
python -m pip install -r requirements.txt
python quickcheck.py
```

The check loads baseline.pt, generates one repeatable civilian three-car scene, runs both learned association passes and applies the RTS smoother to the final memberships. Expected: 714 reports, 607/590/579 assigned in the initial/first/final partitions. This is seeded repair: it requires provisional memberships and per-measurement uncertainties; it does not initialize tracks from raw measurements. The entry point for integration is raw_operator/scored_iteration.py (ScoredPass, roll). The scene and independent score examples are wired up in quickcheck.py. No sensor ID or truth is passed to inference. baseline.pt contains config, model tensors, and the original training step. This archive is for inference and source inspection, not exact optimizer resume.
