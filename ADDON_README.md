# Train and audit add-on for the minimal handoff

Keep the existing vehicle_association_minimal folder from vehicle_association_transfer.txt.
Run the three addon text scripts from its parent directory, with addon code first.
Install any missing packages from requirements_training.txt. Run python make_audit_checkpoint.py
inside vehicle_association_minimal to wrap the existing baseline.pt for the original audit CLI.
The wrapper does not duplicate weights in transit. It does not restore the old optimizer.
The two fixture files are weights-only controls; the training code initializes a new optimizer from
these weights, and new output directories save normal resumable optimizer checkpoints.

From inside vehicle_association_minimal:

    python -m unittest discover -s raw_operator -p 'test_*.py'
    python raw_operator/audit_threeway.py runs/eval15 --fraction .15 --count 4 --checkpoint raw_operator/threeway15_run/resume.pt
    python raw_operator/plot_stage10.py raw_operator/threeway15_run/resume.pt runs/eval15/turn.png --plot-root 224492405
    python raw_operator/batch_anchor.py --variant threeway15 --out runs/new15

The last command starts a fresh training run; do not use it just to smoke-test.
Use a new output directory and preserve the baseline. The historical mixed-noise checkpoint and
optimizer states are deliberately not included.
