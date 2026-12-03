"""Experiment 4, step 2: evaluate one trained arm (--arm, --seed) on the pilot's terms.

The student is frozen and its head discarded. f(p) (the pilot's upcast feature) at the pilot's labelled sample of the
train scenes, linear probes with the pilot's recipe (Experiment 3's xprobe: learning rate chosen per run by the recipe's
rule, then the probe seeds), every val vertex, the official metric, Experiment 2's image-free check. Compared by
paired bootstrap over the val scenes with frozen Sonata (the pilot's row) and with B0 of the same seed when its
results are in this output. Image-free: this step imports no image code (checked).
Outputs: <out>/runs/<ARM>_s<SEED>/evaluation/ (summary.json, confmats.npz, probes.pt).

Usage: python experiments/Experiment4_ObjectiveComparison/step2_evaluate.py --mode smoke|full --arm L --seed 0
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch

from appearance_pt.envinfo import collect
from appearance_pt.runlog import section
from appearance_pt.scannetpp_store import find_scenes
from encoders import attention_backend
from official import OfficialGT
from step4_evaluate import image_free_check
from xattn import peak_gpu_gb, train_scenes, val_scenes
from xdiag import class_iou, find_pilot, load_config, make_transform, sha256_state, stack_config
from xobj import CONFIG, MASK_TOKEN, OUT, build_eval_student, completed, run_name, write_json
from xprobe import diff_of, evaluate_val, fit_configs, flat, row_of, train_features


def pilot_rows(pilot: Path, scenes: list[str]) -> dict:
    """{S, S+: {1, 3}} from the pilot's step-5 confusion matrices, restricted to `scenes` in order."""
    z = np.load(pilot / "confmats.npz")
    sel = [[str(s) for s in z["scenes"]].index(s) for s in scenes]
    return {c: {kk: stack_config(z, c, kk, sel) for kk in (1, 3)} for c in ("S", "S+")}


def run_cms(rdir: Path, arm: str, scenes: list[str]) -> dict | None:
    """{1, 3} confusion matrices of a completed run, restricted to `scenes` in order (None if absent)."""
    if not completed(rdir):
        return None
    z = np.load(rdir / "evaluation" / "confmats.npz")
    have = [str(s) for s in z["scenes"]]
    if not set(scenes) <= set(have):
        return None
    sel = [have.index(s) for s in scenes]
    return {kk: stack_config(z, arm, kk, sel) for kk in (1, 3)}


def main() -> int:
    before = set(sys.modules)
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("smoke", "full"), required=True)
    ap.add_argument("--arm", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--config", type=Path, default=CONFIG)
    ap.add_argument("--input", type=Path, default=Path("/kaggle/input"))
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--pilot", type=Path)
    ap.add_argument("--features", type=Path, default=Path("/tmp/exp4_features"))
    ap.add_argument("--tmp", type=Path, default=Path("/tmp/exp4_eval"))
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    cfg = load_config(args.config, args.mode)
    run, pcfg = cfg["run"], cfg["run"]["probe"]
    dev = args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu"
    name = run_name(args.arm, args.seed)
    rdir = args.out / "runs" / name
    if completed(rdir):
        print(f"{name}: already evaluated in this output; nothing to do")
        return 0
    record, t0 = collect(), time.time()

    section(f"1. The trained {name} student, frozen")
    saved = torch.load(rdir / "student" / "student.pth", weights_only=False, map_location="cpu")
    ck = torch.load(rdir / "student" / "checkpoint.pt", weights_only=False, map_location="cpu")
    if ck.get("step") != ck.get("steps"):
        print(f"!! {name}: the checkpoint is at step {ck.get('step')} of {ck.get('steps')}; training has not finished")
        return 1
    enc_hash = sha256_state(saved["state_dict"])
    same = enc_hash == sha256_state({k: v for k, v in ck["model"].items() if k != MASK_TOKEN})
    if not same:
        print(f"!! {name}: student.pth and checkpoint.pt hold different encoders")
        return 1
    model, transform = build_eval_student(saved["state_dict"], dev), make_transform("sonata")
    pilot = find_pilot(args.input, args.pilot)
    archives = {s: p[0] for s, p in find_scenes(args.input)["core"].items()}
    tscenes, vscenes = train_scenes(archives, run["probe_train_scenes"]), val_scenes(archives, run["val_scenes"])
    enc = {"student": (model, transform, None)}
    print(f"  encoder sha256 {enc_hash[:16]}...; {len(tscenes)} train, {len(vscenes)} val scenes")

    with attention_backend("sdpa"):
        section("2. Training features f(p) at the pilot's labelled sample")
        if args.features.exists():
            shutil.rmtree(args.features)
        feat_info = train_features(enc, archives, tscenes, pcfg["points_per_scene"], args.features, dev, args.workers)

        section("3. Probes with the pilot's recipe")
        folded, probe_info = fit_configs(args.features, {args.arm: ("student_f",)}, pcfg, dev)
        (rdir / "evaluation").mkdir(parents=True, exist_ok=True)
        torch.save(dict(probes=folded, info=probe_info, recipe=pcfg, git=record["git"]), rdir / "evaluation" / "probes.pt")
        print(f"  learning rate {probe_info[args.arm]['lr']}")

        section("4. All val vertices")
        meta_dir = archives[vscenes[0]].parent.parent / "meta" / "metadata"
        gt_source = OfficialGT({s: archives[s] for s in vscenes}, meta_dir, args.tmp / "gt")
        cms, _, val_rows = evaluate_val(enc, folded, archives, vscenes, gt_source, dev, args.workers)
        free = image_free_check(model, transform, archives, vscenes[0], dev, args.tmp, before)
        shutil.rmtree(args.features, ignore_errors=True)

    section("5. Row and comparisons")
    flat_cms = flat(cms)
    mine = {kk: stack_config(flat_cms, args.arm, kk) for kk in (1, 3)}
    row = row_of(mine[1], mine[3])
    ref = pilot_rows(pilot, vscenes)
    rs, rp = row_of(ref["S"][1], ref["S"][3]), row_of(ref["S+"][1], ref["S+"][3])
    gain1, gain3 = rp["top1"] - rs["top1"], rp["top3"] - rs["top3"]
    row.update(name=f"{args.arm}, seed {args.seed}", lr=probe_info[args.arm]["lr"],
               recovered_top1=(row["top1"] - rs["top1"]) / gain1, recovered_top3=(row["top3"] - rs["top3"]) / gain3,
               vs_frozen_sonata_top1=diff_of(mine, ref["S"], row, rs, 1), vs_frozen_sonata_top3=diff_of(mine, ref["S"], row, rs, 3))
    vs_b0 = None
    if args.arm != "B0":
        b0 = run_cms(args.out / "runs" / run_name("B0", args.seed), "B0", vscenes)
        if b0 is not None:
            rb = row_of(b0[1], b0[3])
            vs_b0 = dict(top1=diff_of(mine, b0, row, rb, 1), top3=diff_of(mine, b0, row, rb, 3), b0_top1=rb["top1"])
    names = gt_source.class_names
    ious = class_iou(mine[1])
    watched = {c: (None if np.isnan(ious[names.index(c)]) else float(ious[names.index(c)]))
               for c in cfg["shared"]["small_classes"] + cfg["shared"]["geometric_classes"] if c in names}
    np.savez_compressed(rdir / "evaluation" / "confmats.npz", scenes=np.array(vscenes), **flat_cms)
    summary = dict(arm=args.arm, seed=args.seed, mode=args.mode, git=record["git"], row=row,
                   reference=dict(S=rs, S_plus=rp, gain_top1=gain1, gain_top3=gain3), vs_b0=vs_b0, probe=probe_info[args.arm],
                   class_iou=[None if np.isnan(v) else float(v) for v in ious], class_names=list(names), watched_classes=watched,
                   image_free=free, encoder_sha256=enc_hash, val_scenes=vscenes, per_scene=val_rows, train_features=feat_info,
                   minutes=round((time.time() - t0) / 60, 2), peak_gpu_gb=peak_gpu_gb())
    write_json(rdir / "evaluation" / "summary.json", summary)

    section(f"SUMMARY step 2, {name} (paste this block back)")
    vs = row["vs_frozen_sonata_top1"]
    print(f"  {name}: top-1 {row['top1']:.4f} ± {row['top1_std']:.4f}  top-3 {row['top3']:.4f}  recovered "
          f"{row['recovered_top1']:+.3f} / {row['recovered_top3']:+.3f}  vs frozen Sonata {vs['diff']:+.2f} [{vs['lo']:+.2f}, {vs['hi']:+.2f}]  "
          f"lr {row['lr']}")
    if vs_b0:
        d = vs_b0["top1"]
        print(f"  {name} - B0 (seed {args.seed}): top-1 {d['diff']:+.4f} [{d['lo']:+.2f}, {d['hi']:+.2f}] P {d['p_le_0']}; "
              f"top-3 {vs_b0['top3']['diff']:+.4f} [{vs_b0['top3']['lo']:+.2f}, {vs_b0['top3']['hi']:+.2f}]")
    print(f"  watched classes (IoU %): {json.dumps({k: (round(v, 1) if v is not None else None) for k, v in watched.items()})}")
    print(f"image-free {free['ok']}; {summary['minutes']} min, peak GPU {summary['peak_gpu_gb']} GB")
    return 0 if free["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
