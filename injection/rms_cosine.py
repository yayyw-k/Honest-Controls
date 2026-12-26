"""Size (RMS ratio) and direction (cosine) of the injected code after the adapter's input projection (Table 31).

The values were stored when each injection was designed (ea4_original.py, ea5_original.py, x2.py, x3b.py, y3.py).
This module only collects them per seed. `python -m injection.rms_cosine` prints them.
"""
import csv
import json
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))
from paths import RESULTS  # noqa: E402

SEEDS = (42, 123, 312, 2026, 3407)
FIRST = {"aligned01": "F/bart_aligned_dose/designs/rho0.01_seed{}", "aligned03": "F/bart_aligned_dose/designs/rho0.03_seed{}", "aligned10": "F/bart_aligned_dose/designs/rho0.1_seed{}",
         "aligned30": "F/bart_aligned30/designs/seed{}", "random30": "F/bart_random30/designs/rho0.3_seed{}"}      # seeds 42 and 123
LATER = {"aligned01": "F/bart_routes/aligned01/designs/rho0.01_seed{}", "aligned03": "F/bart_routes/aligned03/designs/rho0.03_seed{}", "aligned10": "F/bart_routes/aligned10/designs/rho0.1_seed{}",
         "aligned30": "F/bart_routes/aligned30/designs/seed{}", "random30": "F/bart_routes/unaligned30/designs/rho0.3_seed{}"}  # seeds 312, 2026, 3407


def _js(path):
    return json.loads((RESULTS / path).read_text())


def bart_delivery(kind, split="test"):
    """Per-seed RMS ratio and cosine. The 30% aligned designs did not store the projected ratio; it is 1 by construction."""
    ratio, cosine = [], []
    for s in SEEDS:
        d = _js((FIRST if s in (42, 123) else LATER)[kind].format(s) + "/design.json")
        ratio.append(d["amplitude"] * d["alignment"][split].get("projected_to_key_rms_ratio", 1.0))
        cosine.append(d["alignment"][split]["projection_cosine"])
    return ratio, cosine, LATER[kind].format("*") + "/design.json"


def flan_delivery(rho, scaled, split="test"):
    """Per-seed RMS ratio and cosine; `scaled` multiplies by the input scale (about 12) of that seed."""
    scale = {s: v["s"] for s, v in _js("F/flan_schedule/scale.json").items()}
    with (RESULTS / "F/flan_routes/results.csv").open(newline="") as f:
        for r in csv.DictReader(f):
            scale.setdefault(r["seed"], float(r["scale_value"]))
    ratio, cosine = [], []
    for s in SEEDS:
        base = ("F/flan_schedule" if s in (42, 123, 312) else "F/flan_routes") + f"/designs/aligned_seed{s}/"
        ratio.append(_js(base + f"dose{rho}.json")["scaled_projected_to_key_rms_ratio"][split] * (scale[str(s)] if scaled else 1))
        cosine.append(_js(base + "design.json")["alignment"][split]["projection_cosine"])
    return ratio, cosine, f"F/flan_*/designs/aligned_seed*/dose{rho}.json"


if __name__ == "__main__":
    for k in FIRST:
        r, c, _ = bart_delivery(k)
        print("BART", k, [round(x, 3) for x in r], [round(x, 4) for x in c])
    for rho in ("0.1", "0.3"):
        for scaled in (False, True):
            r, c, _ = flan_delivery(rho, scaled)
            print("Flan-T5", rho, "scaled" if scaled else "unscaled", [round(x, 4) for x in r], [round(x, 4) for x in c])
