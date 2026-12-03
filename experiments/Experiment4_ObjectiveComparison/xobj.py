"""Experiment 4 (which loss carries image information into a point-only encoder?): the pieces its steps share.

- Configuration (config.json here) and the run layout: <out>/runs/<ARM>_s<SEED>/ holds one training run's small
  files (train_log.json, checks.json, evaluation/summary.json, evaluation/confmats.npz) and, for runs trained in this
  session, student/ (checkpoint.pt, student.pth).
- The arms (config.json "arms"): Experiment 2's student trainer (step3_student.Trainer: crop sampler, optimiser,
  schedule, fp16, clipping) with an arm's head, loss and masking. B0 runs the Trainer unchanged.
- Sonata with a mask token for the masked arms: the released sonata.pth is loaded non-strictly into a model built
  with mask_token=True, and whether the checkpoint held a trained token is recorded.
- Block masking on the grid coordinates with Sonata's and Concerto's schedule (Pointcept models/sonata/
  sonata_v1m1_base.py generate_mask; configs/concerto/pretrain-concerto-v1m1-1-large-base.py).
"""

from __future__ import annotations

import json
import shutil
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from encoders import ENCODERS, PACKAGES, checkpoint, load_encoder, make_transform, seed_everything
from scenes import KEYS
from stages import Stages
from step3_student import Trainer, encode_train, load_sonata
from xattn import PredictionHead, lr_factor, run_mode, walk_dirs

HERE = Path(__file__).resolve().parent
CONFIG = HERE / "config.json"
OUT = Path("/kaggle/working/Experiment4_ObjectiveComparison")
ARM_KEYS = ("loss", "head", "center", "mask", "loss_points")
MASK_TOKEN = "embedding.mask_token"


def run_name(arm: str, seed: int) -> str:
    return f"{arm}_s{seed}"


def arm_diff(cfg: dict, arm: str) -> list[str]:
    """The arm settings that differ from B0's."""
    a, b = cfg["arms"][arm], cfg["arms"]["B0"]
    return sorted(k for k in ARM_KEYS if a[k] != b[k])


# ---- model ---------------------------------------------------------------------------------------------------------

def load_student_model(arm: dict, device: str):
    """(model, transform, facts). Unmasked arms: Experiment 2's load_sonata, unchanged. Masked arms: the same
    sonata.pth in a model with a mask token (zero-initialised, as Sonata's Embedding does, if the file has none)."""
    if not arm["mask"]:
        model, transform = load_sonata(device)
        return model, transform, dict(mask_token=None)
    family, filename = ENCODERS["sonata"]
    ckpt = checkpoint(family, filename, custom_config=dict(enable_flash=False, mask_token=True))
    torch.manual_seed(0)
    model = PACKAGES[family].model.PointTransformerV3(**ckpt["config"])
    missing, unexpected = model.load_state_dict(ckpt["state_dict"], strict=False)
    assert not unexpected and set(missing) <= {MASK_TOKEN}, (missing, unexpected)
    token = "zero-initialised (not in sonata.pth)" if MASK_TOKEN in missing else "trained, from sonata.pth"
    return model.to(device).eval(), make_transform("sonata"), dict(mask_token=token)


def encoder_state(model) -> dict:
    """The state dict without the mask token (the encoder that is evaluated; build_eval_student loads it)."""
    return {k: v for k, v in model.state_dict().items() if k != MASK_TOKEN}


def build_eval_student(state: dict, device: str):
    """The frozen student for evaluation: Experiment 3's build_student (the released Sonata, every encoder weight
    loaded), except that the saved state has no mask token. The released sonata.pth carries one (the plain model has
    embedding.mask_token; found in the first smoke run, 2026-12-03), which then stays sonata.pth's. It is unused here:
    Sonata's Embedding reads it only when the point dict has a "mask" key, which evaluation never adds."""
    model, _ = load_encoder("sonata", seed=0)
    missing, unexpected = model.load_state_dict(state, strict=False)
    assert set(missing) <= {MASK_TOKEN} and not unexpected, (missing, unexpected)
    return model.requires_grad_(False).to(device).eval()


# ---- masking -------------------------------------------------------------------------------------------------------

def mask_schedule(step: int, steps: int, m: dict) -> tuple[float, float]:
    """(cell size in metres, masked share of cells): linear from start to base over the first warmup_ratio of the
    steps, then constant (Sonata's CosineScheduler with final_value = base_value)."""
    warm = max(int(steps * m["warmup_ratio"]), 1)
    a = min(step / warm, 1.0)
    return m["size_start"] + a * (m["size_base"] - m["size_start"]), m["ratio_start"] + a * (m["ratio_base"] - m["ratio_start"])


def block_mask(coord: torch.Tensor, size: float, ratio: float, generator: torch.Generator) -> torch.Tensor:
    """Sonata's generate_mask for one crop: grid cells of `size` metres, int(cells * ratio) of them masked."""
    cell = torch.div(coord - coord.min(0).values, size, rounding_mode="floor").long()
    _, inverse = torch.unique(cell, dim=0, return_inverse=True)
    n = int(inverse.max()) + 1
    chosen = torch.randperm(n, generator=generator)[: int(n * ratio)].to(coord.device)
    return torch.isin(inverse, chosen)


def encode_masked(model, transform, crop: dict, seed: int, device: str, mask: tuple[float, float] | None):
    """encode_train with Sonata's mask key on the grid points; returns (Stages, grid mask or None)."""
    if mask is None:
        return encode_train(model, transform, crop, seed, device), None
    seed_everything(seed)
    point = transform({key: crop[key].copy() for key in KEYS})
    g = torch.Generator().manual_seed(seed)
    grid_mask = block_mask(point["coord"].float(), mask[0], mask[1], g)
    point["mask"] = grid_mask
    point = {k: v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v for k, v in point.items()}
    with torch.autocast("cuda", dtype=torch.float16, enabled=device != "cpu"):
        out = model(point)
    return Stages.from_point(out, torch.float16 if device != "cpu" else torch.float32), grid_mask.to(device)


# ---- heads and losses ----------------------------------------------------------------------------------------------

class PairHead(torch.nn.Module):
    """K: linear projections of the student feature and of the target into a shared space."""

    def __init__(self, width: int, target_dim: int, dim: int):
        super().__init__()
        self.q = torch.nn.Linear(width, dim)
        self.k = torch.nn.Linear(target_dim, dim)

    def forward(self, f: torch.Tensor) -> torch.Tensor:
        return self.q(f.float())


class LinearHead(torch.nn.Module):
    """L, CL, MG: one linear layer from f(p) to the target space (Concerto's patch_proj)."""

    def __init__(self, width: int, target_dim: int):
        super().__init__()
        self.lin = torch.nn.Linear(width, target_dim)

    def forward(self, f: torch.Tensor) -> torch.Tensor:
        return self.lin(f.float())


def make_head(arm: dict, width: int, target_dim: int, contrastive: dict) -> torch.nn.Module:
    if arm["head"] == "mlp":
        return PredictionHead(width, target_dim)
    if arm["loss"] == "infonce":
        return PairHead(width, target_dim, contrastive["proj_dim"])
    return LinearHead(width, target_dim)


def centered_cosine_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """mean of 1 - cos after subtracting each vector's own channel mean (Concerto's enc2d_cos_shift)."""
    p, t = pred.float(), target.float()
    p, t = p - p.mean(-1, keepdim=True), t - t.mean(-1, keepdim=True)
    return (1 - F.cosine_similarity(p, t, dim=-1)).mean()


def info_nce(q: torch.Tensor, k: torch.Tensor, temperature: float) -> torch.Tensor:
    """Symmetric InfoNCE: each point's projected feature against its own projected target, the crop's other
    targets as negatives (and the converse)."""
    q, k = F.normalize(q.float(), dim=-1), F.normalize(k.float(), dim=-1)
    logits = q @ k.T / temperature
    labels = torch.arange(len(q), device=q.device)
    return 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))


def arm_loss(arm: dict, head, f: torch.Tensor, target: torch.Tensor, contrastive: dict) -> torch.Tensor:
    if arm["loss"] == "infonce":
        return info_nce(head(f), head.k(target.float()), contrastive["temperature"])
    pred = head(f)
    if arm["center"]:
        return centered_cosine_loss(pred, target)
    return (1 - F.cosine_similarity(pred.float(), target.float(), dim=-1)).mean()


# ---- trainer -------------------------------------------------------------------------------------------------------

class ObjectiveTrainer(Trainer):
    """Experiment 2's Trainer with an arm's head, loss and masking. B0: the parent's step, unchanged."""

    def __init__(self, *args, arm: dict, mask_cfg: dict, contrastive: dict, **kwargs):
        super().__init__(*args, **kwargs)
        self.arm, self.mask_cfg, self.contrastive = arm, mask_cfg, contrastive
        # B0 = Experiment 2's step with the uniform target: the parent's step() runs unchanged
        self.is_b0 = arm["head"] == "mlp" and arm["loss"] == "cosine" and not arm["center"] and not arm["mask"]
        if arm["head"] != "mlp":  # replace the parent's MLP head (and the optimiser that holds it)
            width = self.head.net[1].in_features
            target_dim = self.head.net[3].out_features
            torch.manual_seed(self.cfg["seed"])
            self.head = make_head(arm, width, target_dim, contrastive).to(self.device)
            enc = [p for p in self.model.parameters() if p.requires_grad]
            self.opt = torch.optim.AdamW([dict(params=enc, lr=self.cfg["lr"]), dict(params=self.head.parameters(), lr=self.cfg["head_lr"])],
                                         weight_decay=self.cfg["weight_decay"])

    def step(self) -> dict:
        if self.is_b0:
            return super().step()
        if self.current["used"] >= self.cfg["crops_per_scene"]:
            self._load_next()
        self.current["used"] += 1
        crop, local, target = self._crop()
        for _ in range(len(self.scenes)):
            if len(local) >= self.cfg["min_targets"]:
                break
            self.skipped += 1
            self._load_next()
            crop, local, target = self._crop()
        assert len(local), "no scene has a crop with targets"
        for g, base in zip(self.opt.param_groups, self.base_lr):
            g["lr"] = base * lr_factor(self.step_no, self.steps, self.cfg["warmup"])
        t0 = time.perf_counter()
        mask = mask_schedule(self.step_no, self.steps, self.mask_cfg) if self.arm["mask"] else None
        stages, grid_mask = encode_masked(self.model, self.transform, crop, int(self.rng.integers(2**31)), self.device, mask)
        f = stages.gather(local)
        target = target.to(self.device)
        masked = grid_mask[stages.inverse[local.to(stages.inverse.device)].to(self.device)] if grid_mask is not None else None
        if self.arm["loss_points"] == "masked":
            f, target = f[masked], target[masked]
        if len(f) >= 2:
            loss = arm_loss(self.arm, self.head, f, target, self.contrastive)
        else:  # no masked target in this crop: a zero loss that still touches every parameter
            loss = sum(p.sum() * 0 for p in self.head.parameters())
        self.opt.zero_grad(set_to_none=True)
        self.scaler.scale(loss).backward()
        self.scaler.unscale_(self.opt)
        enc_params = [p for p in self.model.parameters() if p.requires_grad]
        grads = [p.grad.norm() for p in enc_params if p.grad is not None]
        enc_grad = float(torch.norm(torch.stack(grads))) if grads else 0.0
        torch.nn.utils.clip_grad_norm_(enc_params + list(self.head.parameters()), self.cfg["grad_clip"])
        self.scaler.step(self.opt)
        self.scaler.update()
        if self.device != "cpu":
            torch.cuda.synchronize()
        self.step_no += 1
        rec = dict(step=self.step_no, loss=float(loss.detach()), targets=int(len(local)), loss_points=int(len(f)),
                   crop_vertices=len(crop["coord"]), encoder_grad_norm=enc_grad, seconds=round(time.perf_counter() - t0, 3))
        if grid_mask is not None:
            rec.update(mask_size=round(mask[0], 4), mask_ratio=round(mask[1], 4), masked_grid_share=round(float(grid_mask.float().mean()), 4),
                       masked_target_share=round(float(masked.float().mean()), 4))
        self.curve.append(rec)
        return rec


# ---- runs across sessions ------------------------------------------------------------------------------------------

def find_runs_dirs(inputs: Path, mode: str) -> list[Path]:
    """Attached Experiment 4 outputs of the same mode (earlier sessions)."""
    if not Path(inputs).exists():
        return []
    return [d for d in walk_dirs(inputs) if d.name == "Experiment4_ObjectiveComparison" and run_mode(d) == mode]


def completed(run_dir: Path) -> bool:
    return (run_dir / "evaluation" / "summary.json").exists() and (run_dir / "evaluation" / "confmats.npz").exists()


SMALL = ("train_log.json", "checks.json", "evaluation/summary.json", "evaluation/confmats.npz")


def carry_forward(inputs: Path, out: Path, mode: str) -> dict:
    """Copy the small files of every completed run in attached Experiment 4 outputs (same mode) into this output,
    and the student folder of an unfinished one (to resume it). Returns what was copied."""
    copied = {}
    for root in find_runs_dirs(inputs, mode):
        for run in sorted((root / "runs").glob("*_s*")) if (root / "runs").exists() else []:
            dest = out / "runs" / run.name
            if completed(dest):
                continue
            if completed(run):
                for rel in SMALL:
                    if (run / rel).exists():
                        (dest / rel).parent.mkdir(parents=True, exist_ok=True)
                        shutil.copy(run / rel, dest / rel)
                copied[run.name] = dict(source=str(run), what="results")
            elif (run / "student" / "checkpoint.pt").exists() and not (dest / "student" / "checkpoint.pt").exists():
                (dest / "student").mkdir(parents=True, exist_ok=True)
                for f in (run / "student").iterdir():
                    shutil.copy(f, dest / "student" / f.name)
                copied[run.name] = dict(source=str(run), what="unfinished student (to resume)")
    return copied


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, default=str))


def summarise_curve(curve: list[dict]) -> dict:
    """Targets per crop, loss points, masking shares, and the first and last 50 losses."""
    def stats(key):
        v = np.array([r[key] for r in curve if key in r], float)
        return None if not len(v) else dict(mean=round(float(v.mean()), 4), p05=round(float(np.percentile(v, 5)), 4),
                                             median=round(float(np.median(v)), 4))
    return dict(targets_per_crop=stats("targets"), loss_points=stats("loss_points"), masked_grid_share=stats("masked_grid_share"),
                masked_target_share=stats("masked_target_share"),
                loss_first_50=float(np.mean([r["loss"] for r in curve[:50]])) if curve else None,
                loss_last_50=float(np.mean([r["loss"] for r in curve[-50:]])) if curve else None)
