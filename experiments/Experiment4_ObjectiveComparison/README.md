# Experiment 4: which loss carries image information into a point-only encoder?

Experiments 2 and 3 showed three things:
- A point-only Sonata student of image targets recovers 19 % of the concatenation gain in its features f(p).
- More of the information sits behind its MLP head (31 % with the head's output).
- Learned attention over cameras is not needed: the uniform camera average teaches as well.

This experiment compares four losses at Experiment 2's budget. Each one continues training Sonata on the uniform camera
average, with Experiment 2's trainer and data unchanged.

| Arm | Loss | Head | Masking | Loss on | Tests |
|---|---|---|---|---|---|
| **B0** | cosine | MLP (Experiment 2's) | none | all target points | the baseline: Experiment 3's uniform-teacher student (C1). Seed 0 is reused, seed 1 is trained here |
| **L** | cosine, mean-centred (Concerto's `enc2d_cos_shift`) | one linear layer | none | all | H1: L − B0 |
| **CL** | as L | linear | blocks with a mask token | all | H2: CL − L (Concerto-style, light: no 3D self-distillation) |
| **MG** | as L | linear | blocks | masked points only | H2: MG − L, MG − CL |
| **K** | symmetric InfoNCE, temperature 0.07 | linear projections (256-d) of f(p) and the target | none | all | H3: K − L |

The masking follows Pointcept's Sonata and Concerto code (`sonata_v1m1_base.py` `generate_mask`; Concerto's large-base
config):
- grid cells grow from 0.1 to 0.4 m;
- the masked share of cells grows from 0.3 to 0.7, both rising linearly over the first 5 % of steps;
- masked points' embeddings are replaced by a learnable mask token. Sonata's `Embedding` supports one. Whether
  `sonata.pth` carries a trained token is recorded; if it doesn't, the token starts at zero.

The decision rules are in `config.json` (`decision_rules`):
- the main measure is the top-1 mIoU of the linear probe on f(p) alone;
- round 1 trains every arm with seed 0; the best two, and B0, get seed 1;
- "X is better than Y" needs the 95 % interval above 0 at both seeds, and a mean difference larger than both arms'
  seed-to-seed differences;
- success = more than 31 % of the concatenation gain recovered at both seeds.

The design and its approval are in docs/decisions.md E4 and the Claude doc "Deney 4 tasarımı".

## Files

| File | What it does |
|---|---|
| `config.json` | Arms, planned differences from B0, masking, contrastive settings, probe recipe, decision rules, modes |
| `xobj.py` | Masked Sonata, block masking and its schedule, heads, losses, `ObjectiveTrainer` (Experiment 2's Trainer with an arm's head, loss and masking), run layout, carrying runs across sessions |
| `xdecide.py` | The decision rules applied to the evaluated runs (testable without plotting code) |
| `step0_collect.py` | First in every session: copies the finished runs of attached earlier Experiment 4 outputs (same mode), and B0 seed 0 from Experiment 3's Run C if no earlier session brought it |
| `step1_train.py` | Trains one arm with one seed, with checks: only the planned differences from B0; the first update reaches the encoder; mask token and masked shares; the contrastive loss starts near ln(targets) |
| `step2_evaluate.py` | Evaluates one run on the pilot's terms: f(p) only, all val vertices, the official metric, the image-free check; compared with frozen Sonata and with B0 of the same seed |
| `step3_report.py` | `reports/metrics.json` and `reports/objective_comparison_report.pdf`; status "round 1 incomplete" → "round 1 complete" (names the arms for seed 1) → "final" |
| `notebooks/exp4_objectives.ipynb` | The Kaggle notebook: step 0, then steps 1 and 2 for each run of the session (`RUNS`), then step 3 |

Shared code is imported unchanged from Experiments 1–3: `encoders`, `stages`, `scenes`, `official`, `probes`,
`step4_probes`, Experiment 2's `xattn`, `step3_student` and `step4_evaluate`, and Experiment 3's `xdiag`, `xprobe` and
`stepC1_uniform_student`.

## Running on Kaggle: session plan

The wheelhouse needs the pinned October environment, so the notebook is imported into existing pinned notebooks.
A notebook's output keeps only its latest version, so the sessions alternate between two notebooks, and each attaches
the other's output (step 0 carries the finished runs forward):
- **P:** your renamed `pilot_01_encoders`, which ran Experiment 3's Runs A and B. That output is no longer needed.
- **Q:** `pilot_03_probes`, which ran Experiment 3's Run C. Its output provides B0 seed 0 for session 1; after that,
  step 0 has copied it.

| Session | Notebook | `RUN` / `SESSION_RUNS` | Inputs besides the common ones | Time |
|---|---|---|---|---|
| Smoke | P | `"smoke"` (every arm for 12 steps) | Q's output (Experiment 3 Run C) | about 45 min |
| 1 | P | `"full"`, `[("L", 0), ("CL", 0)]` | Q's output (Experiment 3 Run C) | about 6.3 h |
| 2 | Q | `"full"`, `[("MG", 0), ("K", 0)]` | P's output (session 1) | about 6.3 h |
| 3 | P | `"full"`, the two arms the round-1 report names with seed 1, and `("B0", 1)` | Q's output (session 2) | about 9.5 h |

- **Common inputs:**
  - `appearance-pt-wheels`;
  - `scannetpp-core-train-a`, `-train-b`, `scannetpp-core-val`;
  - `pilot_04_eval` (the pilot's rows);
  - `exp2_cross_attention` (Experiment 2's full run: the observation store).
- **Settings:** GPU T4 x2, Internet on, `GITHUB_TOKEN`, environment pinned (check that the install step prints
  `-> OK`).
- **Approval:** every full session runs over 2 h and needs the user's go-ahead.
- **If a session is cut short:** attach its output to the other notebook and rerun the same `SESSION_RUNS`. Step 0
  copies the unfinished student and step 1 resumes from its last checkpoint.

Paste back the SUMMARY blocks of step 0, of steps 1 and 2 for every run, and of step 3. The logs are in
`/kaggle/working/logs/exp4_*.log`. Outputs are in `/kaggle/working/Experiment4_ObjectiveComparison/`: `runs/<ARM>_s<SEED>/`
and `reports/`.
