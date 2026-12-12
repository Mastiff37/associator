from pathlib import Path
import torch

root = Path(__file__).resolve().parent
base = torch.load(root / "baseline.pt", map_location="cpu", weights_only=True)
metadata = {'root': 138303320, 'fraction': 0.15, 'threeway': True, 'arm': 'scored', 'report_presence': True, 'contrast': True, 'recurrent': True, 'phase': 'complete', 'step': 500}
assert base["source_step"] == metadata["step"]
out = root / "raw_operator/threeway15_run/resume.pt"
out.parent.mkdir(parents=True, exist_ok=True)
with out.open("xb") as stream:
    torch.save(dict(metadata, model=base["model"]), stream)
print(out.name, "ready for the original audit and plot commands")
