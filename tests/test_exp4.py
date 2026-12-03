"""Experiment 4 (experiments/Experiment4_ObjectiveComparison) on CPU: masking, losses, arm differences and the decision
rules as units; then steps 0-3 end to end on synthetic rooms (every arm, a few steps), on top of Experiments 2 and 3's
own end-to-end runs, and a second "session" that carries the first one's runs forward."""

import importlib
import importlib.util
import json
import math
import shutil
import sys

import numpy as np
import pytest

from conftest import ROOT, load_script

torch = pytest.importorskip("torch")
import test_exp2 as exp2_test  # noqa: E402
import test_exp3 as exp3_test  # noqa: E402

HERE = ROOT / "experiments" / "Experiment4_ObjectiveComparison"


def fresh(monkeypatch):
    """Experiment 4's modules imported afresh against the stubbed encoder packages."""
    exp2_test.e2e.stub_packages(monkeypatch)
    for name in ("xdiag", "xprobe", "xobj", "xdecide"):
        monkeypatch.delitem(sys.modules, name, raising=False)
    for d in ("Experiment3_DistillationDiagnostics", "Experiment4_ObjectiveComparison"):
        monkeypatch.syspath_prepend(str(ROOT / "experiments" / d))
    return importlib.import_module("xobj")


def test_masking_losses_and_planned_differences(monkeypatch):
    xobj = fresh(monkeypatch)
    m = dict(size_start=0.1, size_base=0.4, ratio_start=0.3, ratio_base=0.7, warmup_ratio=0.05)
    assert xobj.mask_schedule(0, 1000, m) == (0.1, 0.3)
    assert xobj.mask_schedule(50, 1000, m) == pytest.approx((0.4, 0.7)) and xobj.mask_schedule(999, 1000, m) == pytest.approx((0.4, 0.7))
    coord = torch.rand(20000, 3) * 4
    mask = xobj.block_mask(coord, 0.4, 0.7, torch.Generator().manual_seed(0))
    assert 0.55 < float(mask.float().mean()) < 0.85  # 70 % of the cells, cells of similar size
    cell = torch.div(coord - coord.min(0).values, 0.4, rounding_mode="floor").long()
    key = cell[:, 0] * 10000 + cell[:, 1] * 100 + cell[:, 2]
    for k in key.unique()[:50]:  # whole cells are masked or kept
        assert mask[key == k].all() or not mask[key == k].any()
    p, t = torch.randn(64, 32), torch.randn(64, 32)
    assert xobj.centered_cosine_loss(p + 5, t - 3) == pytest.approx(float(xobj.centered_cosine_loss(p, t)), abs=1e-5)
    q = torch.randn(256, 16)
    assert float(xobj.info_nce(q, q, 0.07)) < 0.05
    assert float(xobj.info_nce(q, torch.randn(256, 16), 100.0)) == pytest.approx(math.log(256), rel=0.01)  # flat logits: ln(n)
    cfg = json.loads((HERE / "config.json").read_text())
    for arm, planned in cfg["planned_differences"].items():
        assert xobj.arm_diff(cfg, arm) == sorted(planned)
    assert xobj.arm_diff(cfg, "B0") == []


def synthetic_runs(rng, effects: dict) -> dict:
    """runs dict as xdecide.load_runs returns it: 2 probe seeds x 30 scenes of 100-class confusion matrices; an arm's
    effect scales its correct counts."""
    runs = {}
    for (arm, seed), eff in effects.items():
        cms = {}
        for kk in (1, 3):
            m = rng.integers(0, 20, (2, 30, 100, 100)).astype(np.int64)
            m[:, :, np.arange(100), np.arange(100)] += int(2000 * (1 + eff)) + rng.integers(0, 30, (2, 30, 100))
            cms[kk] = m
        s1 = [100 * float(np.mean(np.diag(c.sum(0)) / (c.sum(0).sum(0) + c.sum(0).sum(1) - np.diag(c.sum(0))))) for c in cms[1]]
        row = dict(top1=float(np.mean(s1)), top1_std=0.0, top3=0.0, recovered_top1=0.2 + eff)
        runs[(arm, seed)] = dict(summary=dict(arm=arm, seed=seed, row=row), scenes=[f"s{i}" for i in range(30)], cms=cms,
                                 train_log={}, checks={})
    return runs


def test_decision_rules(monkeypatch):
    fresh(monkeypatch)
    xdecide = importlib.import_module("xdecide")
    rng = np.random.default_rng(0)
    eff = {("B0", 0): 0.0, ("B0", 1): 0.0, ("L", 0): 0.3, ("CL", 0): 0.0, ("MG", 0): -0.1, ("K", 0): 0.1}
    d = xdecide.decide(synthetic_runs(rng, eff))
    assert d["status"] == "round 1 complete" and d["advance"] == ["L", "K"] and set(d["missing"]) == {"L seed 1", "K seed 1"}
    assert d["pairs"]["L - B0"]["verdict"] == "not resolved" and d["hypotheses"]["H1"] == "not resolved"
    eff.update({("L", 1): 0.3, ("K", 1): 0.1})
    d = xdecide.decide(synthetic_runs(rng, eff))
    assert d["status"] == "final" and d["pairs"]["L - B0"]["verdict"] == "better" and d["hypotheses"]["H1"] == "supported"
    assert d["pairs"]["K - L"]["verdict"] == "worse" and d["hypotheses"]["H3"] == "not supported"
    assert d["success"] == ["L"]  # recovered share 0.5 > 0.31 at both seeds; K's 0.3 is not
    eff[("L", 1)] = -0.3  # the effect flips sign between seeds: no evidence
    d = xdecide.decide(synthetic_runs(rng, eff))
    assert d["pairs"]["L - B0"]["verdict"] == "none"


def test_steps_0_to_3_on_synthetic_rooms(tmp_path, monkeypatch):
    exp3_test.test_runs_a_b_c_and_the_report_on_synthetic_rooms(tmp_path, monkeypatch)
    exp2_out, exp3_out, inp = tmp_path / "out", tmp_path / "out3", tmp_path / "input"
    pilot = tmp_path / "pilot" / "pilot_concat" / "step5"
    xobj = fresh(monkeypatch)
    xdiag = importlib.import_module("xdiag")
    monkeypatch.setattr(xdiag, "build_student", exp3_test.build_student)

    def fake_masked(model, transform, crop, seed, device, mask):
        stages = exp2_test.fake_encode_train(model, transform, crop, seed, device)
        if mask is None:
            return stages, None
        return stages, xobj.block_mask(torch.from_numpy(crop["coord"]).float(), mask[0], mask[1], torch.Generator().manual_seed(seed))

    class TokenSonata(exp2_test.FakeSonata):  # the released Sonata has embedding.mask_token (first smoke run, 2026-12-03)
        def __init__(self):
            super().__init__()
            self.embedding.mask_token = torch.nn.Parameter(torch.zeros(1, 16))

    monkeypatch.setattr(xobj, "encode_masked", fake_masked)
    monkeypatch.setattr(xobj, "load_student_model",
                        lambda arm, device: (TokenSonata(), None, dict(mask_token="fake" if arm["mask"] else None)))
    monkeypatch.setattr(xobj, "load_encoder", lambda name, seed=0: (TokenSonata(), None))  # what build_eval_student builds
    cfg = json.loads((HERE / "config.json").read_text())
    cfg["modes"]["smoke"].update(steps=6, probe_train_scenes=4, val_scenes=2,
                                 probe=dict(lrs=[0.01, 0.05], holdout=1, sweep_epochs=1, epochs=2, seeds=2, batch=256, points_per_scene=2000))
    config = tmp_path / "config4.json"
    config.write_text(json.dumps(cfg))
    out = tmp_path / "out4"
    base = ["--mode", "smoke", "--config", str(config), "--input", str(inp), "--out", str(out)]

    def run(module, extra):
        monkeypatch.setattr(sys, "argv", ["prog", *base, *[str(x) for x in extra]])
        return module.main()

    step0 = load_script("experiments/Experiment4_ObjectiveComparison/step0_collect.py")
    monkeypatch.setattr(sys, "argv", ["prog", "--mode", "smoke", "--input", str(inp), "--out", str(out), "--exp3", str(exp3_out)])
    assert step0.main() == 0
    z = np.load(out / "runs" / "B0_s0" / "evaluation" / "confmats.npz")
    assert {"B0#0|top1", "B0#1|top3"} <= set(z.files) and not any(k.startswith("C1#") for k in z.files)

    step1 = load_script("experiments/Experiment4_ObjectiveComparison/step1_train.py")
    step2 = load_script("experiments/Experiment4_ObjectiveComparison/step2_evaluate.py")
    monkeypatch.setattr(sys.modules["xprobe"], "encode_scene", exp2_test.fake_encode_scene)
    monkeypatch.setattr(step2, "OfficialGT", exp2_test.e2e.FakeGT)
    monkeypatch.setattr(step2, "make_transform", lambda name: None)
    runs = [("B0", 1), ("L", 0), ("CL", 0), ("MG", 0), ("K", 0)]
    for arm, seed in runs:
        common = ["--arm", arm, "--seed", seed]
        assert run(step1, common + ["--device", "cpu", "--exp2", exp2_out, "--any-exp2", "--exp2-config", tmp_path / "config2.json",
                                    "--points-cache", tmp_path / "points4"]) == 0, arm
        assert run(step2, common + ["--device", "cpu", "--pilot", pilot, "--features", tmp_path / f"feat_{arm}", "--tmp",
                                    tmp_path / f"tmp_{arm}", "--workers", 2]) == 0, arm
        rdir = out / "runs" / f"{arm}_s{seed}"
        checks = json.loads((rdir / "checks.json").read_text())
        log = json.loads((rdir / "train_log.json").read_text())
        s = json.loads((rdir / "evaluation" / "summary.json").read_text())
        assert checks["only_planned_differences"] and checks["first_update"]["trainable_changed"], arm
        assert log["steps"] == 6 and len(log["curve"]) == 6 and s["image_free"]["ok"], arm
        assert (s["vs_b0"] is None) == (arm == "B0"), arm
        saved = torch.load(rdir / "student" / "student.pth", weights_only=False)
        assert xobj.MASK_TOKEN not in saved["state_dict"]
        if arm == "MG":
            assert log["loss_points"]["mean"] < log["targets_per_crop"]["mean"] and 0 < log["masked_target_share"]["mean"] < 1
        if arm == "CL":
            assert log["loss_points"]["mean"] == log["targets_per_crop"]["mean"] and log["masked_grid_share"]["mean"] > 0
        if arm == "K":
            assert 0.8 < checks["contrastive_start"]["ratio"] < 1.2  # a uniform start: loss ≈ ln(targets)
    # a step rerun in the same session does nothing
    assert run(step1, ["--arm", "L", "--seed", 0, "--device", "cpu", "--exp2", exp2_out, "--any-exp2",
                       "--exp2-config", tmp_path / "config2.json"]) == 0

    xdecide = importlib.import_module("xdecide")
    d = xdecide.decide(xdecide.load_runs(out))
    assert d["status"] == "round 1 complete" and len(d["advance"]) == 2 and set(d["missing"]) == {f"{a} seed 1" for a in d["advance"]}

    # session 2: a new output; the first session's output attached as an input, Experiment 3 not attached
    inp2 = tmp_path / "input2"
    shutil.copytree(inp, inp2, symlinks=True)
    shutil.copytree(out, inp2 / "notebooks" / "me" / "exp4-session1" / "Experiment4_ObjectiveComparison")
    out2 = tmp_path / "out4b"
    monkeypatch.setattr(sys, "argv", ["prog", "--mode", "smoke", "--input", str(inp2), "--out", str(out2)])
    assert step0.main() == 0
    assert sorted(p.name for p in (out2 / "runs").iterdir()) == sorted(["B0_s0"] + [f"{a}_s{s}" for a, s in runs])
    assert all(xobj.completed(p) for p in (out2 / "runs").iterdir()) and not (out2 / "runs" / "L_s0" / "student").exists()

    if all(importlib.util.find_spec(m) for m in ("reportlab", "matplotlib")):
        report = load_script("experiments/Experiment4_ObjectiveComparison/step3_report.py")
        monkeypatch.setattr(sys, "argv", ["prog", "--mode", "smoke", "--config", str(config), "--out", str(out2)])
        assert report.main() == 0
        m = json.loads((out2 / "reports" / "metrics.json").read_text())
        assert m["decisions"]["status"] == "round 1 complete" and len(m["runs"]) == 6
        pdf = out2 / "reports" / "objective_comparison_report.pdf"
        assert pdf.exists() and pdf.stat().st_size > 30_000
        import os
        if os.environ.get("EXP4_KEEP_REPORT"):
            shutil.copytree(out2 / "reports", os.environ["EXP4_KEEP_REPORT"], dirs_exist_ok=True)
