"""Experiment 4, step 1: train one arm with one seed (--arm, --seed).

Experiment 2's student, Experiment 2's budget and trainer (step3_student.Trainer: crops of 200,000 vertices around
target points, all 108M parameters, AdamW lr 1e-4 / head 1e-3, warm-up and cosine decay, fp16, clipping, 24,000 steps),
on Experiment 2's step-1 store with the uniform camera average as target (Experiment 3 Run C's target). Only the arm's
head, loss and masking differ (config.json "arms"; the differences from B0 are checked against "planned_differences").
Seed = the trainer's seed (crop order, head initialisation); seed 0 is Experiment 2's and 3's.

Checks: only the planned differences from B0; the first update changes an encoder parameter; for masked arms, whether
sonata.pth carries a trained mask token, the masked share of grid points and of target points; for K, the first loss
against ln(targets in the crop) (a uniform start); targets per crop. Checkpoints every 30 min; resumes from
runs/<ARM>_s<SEED>/student/checkpoint.pt (copied by step 0 from an earlier session).
Outputs: <out>/runs/<ARM>_s<SEED>/ (student/student.pth without the mask token, student/checkpoint.pt, train_log.json,
checks.json).

Usage: python experiments/Experiment4_ObjectiveComparison/step1_train.py --mode smoke|full --arm L --seed 0
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

from appearance_pt.envinfo import collect
from appearance_pt.scannetpp_store import find_scenes
from appearance_pt.runlog import section
from encoders import attention_backend
from step3_student import encoder_changes, save_atomic
from stepC1_uniform_student import uniform_targets
from xattn import Clock, ObservationStore, mark_mode, peak_gpu_gb
from xdiag import EXP2_CONFIG, find_exp2, load_config
from xobj import CONFIG, OUT, ObjectiveTrainer, arm_diff, completed, encoder_state, load_student_model, run_name, summarise_curve, write_json


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("smoke", "full"), required=True)
    ap.add_argument("--arm", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--config", type=Path, default=CONFIG)
    ap.add_argument("--exp2-config", type=Path, default=EXP2_CONFIG)
    ap.add_argument("--input", type=Path, default=Path("/kaggle/input"))
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--exp2", type=Path)
    ap.add_argument("--any-exp2", action="store_true", help="tests only")
    ap.add_argument("--points-cache", type=Path, default=Path("/tmp/exp4_points"))
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    full_cfg = load_config(args.config, args.mode)
    run, arm = full_cfg["run"], full_cfg["arms"][args.arm]
    cfg2 = json.loads(args.exp2_config.read_text())
    if not cfg2["student_choice"].get("recorded_from_smoke"):
        print("!! Experiment 2's config.json has no recorded student_choice")
        return 3
    if args.mode == "full" and args.arm == "B0" and args.seed == 0:
        print("!! B0 seed 0 is Experiment 3's uniform-teacher student (step 0 copies it); nothing to train")
        return 3
    steps = cfg2["student_choice"]["steps"] if args.mode == "full" else run["steps"]
    trainable, crop_points = cfg2["student_choice"]["trainable"], cfg2["student_choice"]["crop_points"]
    scfg = dict(cfg2["shared"]["student"], seed=args.seed)
    dev = args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu"
    mark_mode(args.out, args.mode)
    name = run_name(args.arm, args.seed)
    rdir = args.out / "runs" / name
    sdir = rdir / "student"
    if completed(rdir) or ((sdir / "student.pth").exists() and (rdir / "train_log.json").exists()):
        print(f"{name}: already trained in this output; nothing to do")
        return 0
    sdir.mkdir(parents=True, exist_ok=True)
    record = collect()
    diff, planned = arm_diff(full_cfg, args.arm), sorted(full_cfg["planned_differences"].get(args.arm, []))
    print(f"git {json.dumps(record['git'])}\nmode {args.mode}: {name}, {steps} steps; arm {json.dumps(arm)}")
    if diff != planned:
        print(f"!! {name}: differs from B0 in {diff}, planned {planned}; not training")
        return 1

    section(f"1. Targets (uniform camera average) and the {args.arm} student")
    exp2 = find_exp2(args.input, args.exp2, args.any_exp2)
    obs = json.loads((exp2 / "observations" / "summary.json").read_text())
    store = ObservationStore(exp2 / "observations", obs["scenes"])
    targets = uniform_targets(store, dev)
    n_targets = len(store)
    del store
    model, transform, facts = load_student_model(arm, dev)
    archives = {s: p[0] for s, p in find_scenes(args.input)["core"].items()}
    print(f"  {n_targets:,} targets in {len(targets)} scenes; mask token: {facts['mask_token']}")

    section(f"2. Training: {trainable}, crops of {crop_points:,}, {steps} steps, seed {args.seed}")
    checks = dict(arm=args.arm, seed=args.seed, arm_diff=diff, planned_differences=planned, only_planned_differences=True,
                  mask_token=facts["mask_token"])
    with attention_backend("sdpa"):
        tr = ObjectiveTrainer(model, transform, targets, args.points_cache, scfg, trainable, crop_points, steps, dev, archives,
                              arm=arm, mask_cfg=run["mask"], contrastive=run["contrastive"])
        ckpt, resumed = sdir / "checkpoint.pt", None
        if ckpt.exists():
            st = torch.load(ckpt, weights_only=False)
            if st.get("run") == name and st.get("steps") == steps:
                tr.load_state(st)
                resumed = dict(path=str(ckpt), step=tr.step_no)
                print(f"  resumed at step {tr.step_no}")
        if tr.step_no == 0:
            checks["first_update"] = encoder_changes(tr)
            first = tr.curve[0]
            if arm["loss"] == "infonce":
                checks["contrastive_start"] = dict(loss=first["loss"], ln_targets=math.log(first["loss_points"]),
                                                   ratio=round(first["loss"] / math.log(first["loss_points"]), 4))
        clock, t0 = Clock(scfg["checkpoint_minutes"] * 60), time.time()
        while tr.step_no < steps:
            rec = tr.step()
            if rec["step"] % 50 == 0 or rec["step"] == steps:
                recent = tr.curve[-50:]
                print(f"  step {rec['step']}/{steps}: loss {np.mean([r['loss'] for r in recent]):.4f}, "
                      f"{np.median([r['seconds'] for r in recent]):.2f} s/step, peak GPU {peak_gpu_gb()} GB", flush=True)
            if clock.due():
                save_atomic(dict(tr.state(), run=name, arm=args.arm, seed=args.seed, steps=steps), ckpt)
        save_atomic(dict(tr.state(), run=name, arm=args.arm, seed=args.seed, steps=steps), ckpt)
        hours = (time.time() - t0) / 3600
    torch.save(dict(state_dict=encoder_state(tr.model), encoder="sonata", arm=args.arm, seed=args.seed, steps=steps,
                    git=record["git"]), sdir / "student.pth")
    curve = tr.curve
    stats = summarise_curve(curve)
    log = dict(arm=args.arm, seed=args.seed, mode=args.mode, git=record["git"], arm_settings=arm, trainable=trainable,
               trainable_parameters=int(sum(p.numel() for p in tr.model.parameters() if p.requires_grad)), crop_points=crop_points,
               steps=steps, resumed_from=resumed, skipped_crops=tr.skipped, seconds_per_step=float(np.median([r["seconds"] for r in curve])),
               session_hours=round(hours, 3), peak_gpu_gb=peak_gpu_gb(), targets=n_targets, mask=run["mask"] if arm["mask"] else None,
               contrastive=run["contrastive"] if arm["loss"] == "infonce" else None, **stats,
               curve=[dict(step=r["step"], loss=r["loss"]) for r in curve])
    write_json(rdir / "train_log.json", log)
    write_json(rdir / "checks.json", checks)

    section(f"SUMMARY step 1, {name} (paste this block back)")
    print(f"differences from B0: {diff} (planned {planned}); mask token: {facts['mask_token']}")
    if "first_update" in checks:
        print(f"first update: {json.dumps(checks['first_update'])}")
    if "contrastive_start" in checks:
        print(f"contrastive start: {json.dumps(checks['contrastive_start'])}")
    print(f"targets per crop {json.dumps(stats['targets_per_crop'])}; loss points {json.dumps(stats['loss_points'])}")
    if arm["mask"]:
        print(f"masked share: grid points {json.dumps(stats['masked_grid_share'])}, target points {json.dumps(stats['masked_target_share'])}")
    print(f"{trainable} ({log['trainable_parameters']:,} parameters), {steps} steps, {log['seconds_per_step']:.3f} s/step, loss "
          f"{log['loss_first_50']:.4f} -> {log['loss_last_50']:.4f}, {log['session_hours']} h, peak GPU {log['peak_gpu_gb']} GB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
