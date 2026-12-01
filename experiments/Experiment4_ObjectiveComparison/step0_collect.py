"""Experiment 4, step 0 (first in every session): gather what earlier sessions produced.

- Every completed run in attached Experiment 4 outputs of the same mode (an earlier session's notebook output) is
  copied (small files only); an unfinished run's student folder is copied so that step 1 resumes it.
- B0 seed 0 = Experiment 3's uniform-teacher student (Run C, row C1), if no earlier session brought it: its per-scene
  confusion matrices, row and training record are copied from the attached Experiment 3 full output into runs/B0_s0/
  (keys renamed C1 -> B0).
So the latest session's output always holds every finished run, and the report (step 3) reads only this output.

Usage: python experiments/Experiment4_ObjectiveComparison/step0_collect.py --mode smoke|full
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from appearance_pt.runlog import section
from xattn import mark_mode, run_mode
from xdiag import find_runs
from xobj import OUT, carry_forward, completed, run_name, write_json


def find_exp3(inputs: Path, explicit: Path | None = None) -> Path:
    cands = [Path(explicit)] if explicit else find_runs(inputs, "Experiment3_DistillationDiagnostics")
    for d in cands:  # an explicitly given folder (the CPU tests) is taken in any mode
        if (explicit or run_mode(d) == "full") and (d / "runC" / "confmats.npz").exists() and (d / "runC" / "summary.json").exists():
            return d
    raise SystemExit("!! Experiment 3's full Run C output is not attached (the pilot_03_probes notebook output, where "
                     "exp3_c_uniform_teacher ran with RUN = \"full\"): B0 seed 0 comes from it")


def import_b0(exp3: Path, out: Path) -> dict:
    """runs/B0_s0/ from Experiment 3's Run C (C1 = Experiment 2's step 3 with the uniform target, seed 0)."""
    dest = out / "runs" / run_name("B0", 0)
    z = np.load(exp3 / "runC" / "confmats.npz")
    cms = {k.replace("C1#", "B0#"): z[k] for k in z.files if k.startswith("C1#")}
    assert cms, "Experiment 3's confmats.npz has no C1 matrices"
    (dest / "evaluation").mkdir(parents=True, exist_ok=True)
    np.savez_compressed(dest / "evaluation" / "confmats.npz", scenes=z["scenes"], **cms)
    s = json.loads((exp3 / "runC" / "summary.json").read_text())
    log = {k: v for k, v in s["training"].items() if k != "curve"}
    write_json(dest / "train_log.json", dict(log, arm="B0", seed=0, source=str(exp3 / "runC")))
    write_json(dest / "checks.json", dict(source="Experiment 3 Run C", training=s["checks"]["training"]))
    write_json(dest / "evaluation" / "summary.json", dict(
        arm="B0", seed=0, mode="full", source=str(exp3 / "runC"), row=dict(s["rows"]["C1"], name="B0: uniform-teacher student (Experiment 3, C1)"),
        probe=s["probes"]["C1"], val_scenes=s["val_scenes"], image_free=s["checks"]["image_free"], git=s["git"]))
    return dict(source=str(exp3), matrices=sorted(cms), top1=s["rows"]["C1"]["top1"])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("smoke", "full"), required=True)
    ap.add_argument("--input", type=Path, default=Path("/kaggle/input"))
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--exp3", type=Path)
    args = ap.parse_args()
    mark_mode(args.out, args.mode)
    section("Step 0: earlier results")
    copied = carry_forward(args.input, args.out, args.mode)  # first: a later session no longer has Experiment 3 attached
    b0 = None
    if not completed(args.out / "runs" / run_name("B0", 0)):
        b0 = import_b0(find_exp3(args.input, args.exp3), args.out)
    runs = sorted(p.name for p in (args.out / "runs").glob("*_s*"))
    done = [r for r in runs if completed(args.out / "runs" / r)]
    print(f"  B0 seed 0 from Experiment 3: {json.dumps(b0) if b0 else 'already present'}")
    print(f"  copied from attached Experiment 4 outputs: {json.dumps(copied) if copied else 'nothing'}")
    print(f"SUMMARY step 0: runs with results: {done}; unfinished: {sorted(set(runs) - set(done))}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
