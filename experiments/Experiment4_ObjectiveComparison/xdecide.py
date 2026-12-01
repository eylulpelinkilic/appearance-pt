"""Experiment 4: the decision rules of config.json applied to the evaluated runs (rules 2-5), without plotting code so
that the CPU tests can check them."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from xdiag import class_iou, stack_config
from xobj import completed
from xprobe import diff_of, row_of

NEW_ARMS = ("L", "CL", "MG", "K")
PAIRS = (("L", "B0", "H1"), ("CL", "L", "H2"), ("MG", "L", "H2"), ("MG", "CL", "H2 (loss on hidden points only)"), ("K", "L", "H3"))
SUCCESS_SHARE = 0.31


def load_runs(out: Path) -> dict:
    """{(arm, seed): {summary, cms, train_log, checks}} for every evaluated run in <out>/runs."""
    runs = {}
    for rdir in sorted((out / "runs").glob("*_s*")) if (out / "runs").exists() else []:
        if not completed(rdir):
            continue
        s = json.loads((rdir / "evaluation" / "summary.json").read_text())
        z = np.load(rdir / "evaluation" / "confmats.npz")
        read = lambda f: json.loads((rdir / f).read_text()) if (rdir / f).exists() else {}  # noqa: E731
        runs[(s["arm"], int(s["seed"]))] = dict(summary=s, scenes=[str(x) for x in z["scenes"]],
                                                cms={kk: stack_config(z, s["arm"], kk) for kk in (1, 3)},
                                                train_log=read("train_log.json"), checks=read("checks.json"))
    return runs


def fill_watched(runs: dict, classes: list[str]) -> None:
    """Runs copied from Experiment 3 (B0 seed 0) carry no per-class IoU: computed here from their confusion matrices,
    with the class names another run recorded from the toolbox."""
    names = next((r["summary"]["class_names"] for r in runs.values() if r["summary"].get("class_names")), None)
    if names is None:
        return
    for r in runs.values():
        if r["summary"].get("watched_classes") is None:
            iou = class_iou(r["cms"][1])
            r["summary"]["watched_classes"] = {c: (None if np.isnan(iou[names.index(c)]) else float(iou[names.index(c)]))
                                               for c in classes if c in names}


def aligned(runs: dict, key, scenes: list[str]) -> dict:
    r = runs[key]
    sel = [r["scenes"].index(s) for s in scenes]
    return {kk: r["cms"][kk][:, sel] for kk in (1, 3)}


def compare(runs: dict, x: str, y: str) -> dict:
    """Rule 3 for X vs Y: per-seed paired differences, seed spreads, and the verdict."""
    per_seed = {}
    for seed in (0, 1):
        if (x, seed) in runs and (y, seed) in runs:
            scenes = [s for s in runs[(x, seed)]["scenes"] if s in set(runs[(y, seed)]["scenes"])]
            a, b = aligned(runs, (x, seed), scenes), aligned(runs, (y, seed), scenes)
            ra, rb = row_of(a[1], a[3]), row_of(b[1], b[3])
            per_seed[seed] = dict(top1=diff_of(a, b, ra, rb, 1), top3=diff_of(a, b, ra, rb, 3))
    spread = {}
    for arm in (x, y):
        if (arm, 0) in runs and (arm, 1) in runs:
            spread[arm] = abs(runs[(arm, 0)]["summary"]["row"]["top1"] - runs[(arm, 1)]["summary"]["row"]["top1"])
    out = dict(x=x, y=y, per_seed=per_seed, seed_spread=spread)
    if len(per_seed) < 2 or len(spread) < 2:
        out.update(verdict="not resolved", text=f"not resolved: {x} − {y} has {len(per_seed)} of 2 seeds")
        return out
    d = [per_seed[s]["top1"] for s in (0, 1)]
    mean = float(np.mean([v["diff"] for v in d]))
    bar = max(spread.values())
    if all(v["lo"] > 0 for v in d) and mean > bar:
        out.update(verdict="better", text=f"{x} is better than {y}: {mean:+.2f} mIoU (seed spread up to {bar:.2f})")
    elif all(v["hi"] < 0 for v in d) and -mean > bar:
        out.update(verdict="worse", text=f"{y} is better than {x}: {mean:+.2f} mIoU (seed spread up to {bar:.2f})")
    else:
        out.update(verdict="none", text=f"no evidence of a difference between {x} and {y} ({mean:+.2f} mIoU)")
    out["mean_top1"] = mean
    return out


def decide(runs: dict) -> dict:
    seed0 = {a: runs[(a, 0)]["summary"]["row"]["top1"] for a in NEW_ARMS if (a, 0) in runs}
    round1 = len(seed0) == len(NEW_ARMS) and ("B0", 0) in runs
    advance = sorted(seed0, key=lambda a: -seed0[a])[:2] if round1 else []
    final = round1 and all((a, 1) in runs for a in advance + ["B0"])
    pairs = {f"{x} - {y}": dict(compare(runs, x, y), hypothesis=h) for x, y, h in PAIRS}
    hyp = {}
    for h, keys in (("H1", ["L - B0"]), ("H2", ["CL - L", "MG - L"]), ("H3", ["K - L"])):
        verdicts = [pairs[k]["verdict"] for k in keys]
        hyp[h] = ("supported" if "better" in verdicts else "not resolved" if "not resolved" in verdicts and "worse" not in verdicts
                  else "not supported")
    success = [a for a in NEW_ARMS if all((a, s) in runs and runs[(a, s)]["summary"]["row"]["recovered_top1"] > SUCCESS_SHARE for s in (0, 1))]
    status = "final" if final else ("round 1 complete" if round1 else "round 1 incomplete")
    missing = ([f"{a} seed 0" for a in NEW_ARMS if (a, 0) not in runs] if not round1
               else [f"{a} seed 1" for a in advance + ["B0"] if (a, 1) not in runs])
    return dict(status=status, missing=missing, seed0_top1=seed0, advance=advance, pairs=pairs, hypotheses=hyp, success=success)
