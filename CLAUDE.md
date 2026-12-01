# CLAUDE.md — context and working rules for agent sessions

## Project (direction changed 2026-10-26, docs/decisions.md D14)
Self-supervised 2D→3D representation learning on ScanNet++ v2, in the direction of Concerto: better
general point cloud encoders learned from images without labels, evaluated mainly by linear and
decoder probing of frozen encoders. **Not** a supervised segmentation method: DITR ("DINO in the
Room", 3DV 2026) is related work only.

- Reference encoders: Sonata (3D-only SSL), Concerto (joint 2D-3D SSL), Utonia. Concerto paper,
  ScanNet++ val: linear probing Sonata 38.9, Concerto 45.6 mIoU; decoder probing Concerto 48.3.
  These models saw ScanNet++ val (and test) scenes, unlabelled, during pretraining.
- **Experiment 1, pilot done (2026-10-26)** (`experiments/Experiment1_Concatenation/`, renamed from
  `experiments/pilot_concat/` on 2026-11-05; write-up `docs/pilot_concat.md`): Concerto-style linear probes on frozen
  features. Lifted DINO still adds +2.7 [+1.2, +4.0] mIoU on top of Concerto (vs +9.9 on Sonata), mostly on small,
  appearance-defined objects. Its Kaggle outputs stay under `/kaggle/working/pilot_concat/` (baseline rows are reused).
- **Experiment 2, full run done 2026-11-08** (student +1.91 [+0.83, +3.38] mIoU over frozen Sonata, 19 % of the concatenation gain; decisions.md E2 results) (`experiments/Experiment2_CrossAttention/`): a cross-attention teacher
  (frozen Sonata query, two input views, a held-out third) and continued training of Sonata as a point-only student,
  probed on the pilot's terms against the pilot's frozen Sonata and Sonata + DINO rows. Outputs under
  `/kaggle/working/Experiment2_CrossAttention/`; report `reports/sonata_cross_attention_report.pdf`. Smoke run first;
  the student's trainable layers and step budget are recorded in its `config.json` before the full run (> 2 h: ask).
- **Experiment 3, done 2026-11-30** (`experiments/Experiment3_DistillationDiagnostics/`, decisions.md E3 results):
  A: head features add +1.14 [+0.37, +1.56] mIoU (31 % of the gain); B: no overfitting; C: no evidence that learned
  attention beats the uniform camera average (−0.13 [−1.11, +0.76]).
  Diagnostics of the Experiment 2 student. Run A probes the head output h(f(p)) and [f, h(f)]. Run B measures the
  cosine to the targets on train vs val scenes; it is the only use of val images and must never reach a probe. Run C
  trains a uniform-average-teacher student. Decision rules are in its `config.json`. Two notebooks, imported into the
  pinned `pilot_01_encoders` (A+B, since renamed by the user) and `pilot_03_probes` (C); Experiment 2's full run is the
  Kaggle notebook `exp2_cross_attention`. Outputs are under `/kaggle/working/Experiment3_DistillationDiagnostics/`;
  the report is `reports/distillation_diagnostics_report.pdf`.
- **Experiment 4, design approved 2026-12-01** (`experiments/Experiment4_ObjectiveComparison/`, decisions.md E4):
  four losses (L linear head, CL Concerto-style masking, MG masked-only, K contrastive) at Experiment 2's budget against
  B0 = Experiment 3's uniform-teacher student; decision rules in its `config.json`. Sessions alternate between the
  pinned notebooks P (renamed `pilot_01_encoders`) and Q (`pilot_03_probes`); step 0 carries runs forward (README).
  Every full session is over 2 h: ask first.
- **Next phase (planned, do NOT start without the user):** continued pretraining from Sonata weights
  on ScanNet++ under a fixed GPU budget, comparing Concerto's cross-modal objective (control) with
  new objectives (likely higher-resolution cross-modal prediction using ScanNet++'s DSLR images and
  dense laser scans). Pointcept contains Concerto's pretraining code and configs (decisions.md P4).

## Platform: Kaggle notebooks (the agent cannot run code there)
- Up to 2× T4 16 GB (Turing, sm_75): no FlashAttention 2, no bf16 → `enable_flash=False`, smaller
  attention patches, fp16 AMP, DDP on both GPUs.
- ~30 GPU h/week, max 12 h/session, ~20 GB persistent `/kaggle/working`, larger temp disk
  (numbers: see notebook 00 output once the user pastes it).
- Workflow: the agent writes code + notebooks here → the user pushes to a private GitHub repo,
  runs on Kaggle, pastes logs back. Every Kaggle run = one clear entry point, readable logs.
- Notebooks are generated: edit scripts, then `python scripts/make_notebooks.py`
  (`tests/test_notebooks.py` fails on stale notebooks).
- Secrets `SCANNETPP_TOKEN`, `GITHUB_TOKEN` via `kaggle_secrets.UserSecretsClient` only. **Never write
  tokens into code, configs, logs, argv or commits.** (`scripts/setup/kaggle_bootstrap.py` shows how.)
- Compiled deps are built once into a wheelhouse → private Kaggle Dataset `appearance-pt-wheels`;
  sessions install offline (`scripts/setup/install_env.py`), refusing a mismatched image.
- Training checkpoints every ~30 min and resumes automatically; one training run must fit in one
  session (≤ 11 h).
- The local Mac has no NVIDIA GPU and its disk is nearly full: never download data locally.

## Data (M2)
- Raw data does not fit at once (meshes + semantics alone: 132 GB). Chunked, resumable pipeline:
  per batch of scenes, generate a download yml for just those scenes/assets → official download
  script → Pointcept preprocessing (`pointcept/datasets/preprocessing/scannetpp/preprocess_scannetpp.py`)
  → compact outputs → delete raw. Progress in a manifest so interrupted sessions resume.
- Outputs as versioned PRIVATE Kaggle Datasets (ScanNet++ forbids redistribution); check Kaggle's
  dataset size limits first. Process 5 scenes first, measure size/scene, extrapolate, report.
- Subset: all 50 val scenes + fixed random 200 train scenes (fixed seed; list committed).
- **ScanNet++ token (extended on 2026-10-25, new token) expires 2026-11-01.** Everything planned is downloaded
  (core, iPhone pools, train triangles); dense laser scans, panocam and full-res DSLR were skipped (D15).
- Kept per scene (private datasets `scannetpp-core-*`, `scannetpp-iphone-*`): Pointcept arrays, a 60-view
  DSLR pool with poses, val raw mesh + annotations, a 60-frame iPhone pool with depth and poses.
  Kaggle unpacks the tars into directories; read them through `appearance_pt.scannetpp_store`.
  Train-scene mesh triangles (for exact visibility / depth rendering): `scannetpp-train-faces` (D15).
- Image features (pilot): DINOv2 ViT-L/14 (with registers) patch features lifted to points from ~30 DSLR views; estimate
  storage before any feature dump (PCA to fewer channels is an option).
- Anonymization: anonymized regions are magenta (255,0,255) in meshes and images, masks provided.
  Colours there = missing (zero + validity flag channel); mask those pixels in images.
- Evaluation: official ScanNet++ toolbox, per vertex on `mesh_aligned_0.05.ply`, anonymized vertices
  excluded, top-1 and top-3 multilabel IoU, per-class IoU. Sanity-check with trivial predictions.

## Milestones — STOP after each and report to the user before continuing
- **M1 Environment**: inspect machine, repo skeleton, one environment, spconv + pointops (no
  flash-attn), Sonata/Utonia smoke test.
- **M2 Data + evaluation** (above).
- **Pilot** (`experiments/Experiment1_Concatenation/README.md`): frozen encoders + linear probes. Configs A (DINO),
  B (Utonia), C (Utonia ⊕ DINO, also PCA-equalised), S (Sonata), S+ (Sonata ⊕ DINO), K (Concerto),
  K+ (Concerto ⊕ DINO), R (random PTv3, alone and ⊕ DINO), X (xyz, colour, normal). Steps 1–5; stop
  after step 1, after the step-2 visual check, and report storage before the step-3 feature dump.
  Report per-class gains of K+ over K and the visible / never-seen split.
- **Experiment 2** (`experiments/Experiment2_CrossAttention/README.md`): stop after the smoke run (report its measurements
  and record the student choice) and before the full run.
- **Experiment 3** (`experiments/Experiment3_DistillationDiagnostics/README.md`): stop after each smoke run and
  before Run C's full run (> 2 h).
- **Experiment 4** (`experiments/Experiment4_ObjectiveComparison/README.md`): stop after the smoke run, before each
  full session, and after round 1 (report the two arms that get seed 1).
- **Pretraining phase**: planned after the pilot (see Project); not specified yet.
- **Postponed** (supervised; only if the user brings them back): M3 reduced training protocol and
  M4 PTv3 baseline. **Dropped:** the DITR reproduction (old M5–M6, baseline B).

## Working rules
- **Ask the user before:** downloading > 50 GB, starting any run > 2 h, changing a frozen protocol.
- Every run records git commit, config, seed and environment (`env_record.json`).
- Results as mean ± std over seeds; never claim differences smaller than seed variance.
- When unsure about a fact (APIs, config names, dataset formats), check the actual code/docs and say
  what was verified. Don't guess.
- Keep `docs/decisions.md` updated (dated, with evidence).
- `third_party/` = pinned submodules, never edited in place; our changes go in `src/` or `patches/`.
  DITR is AGPL-3.0 (code and weights): never copy it into `src/`. The ScanNet++ toolbox has no license:
  submodule use only. Utonia and Concerto weights are CC-BY-NC-4.0: private, non-commercial use only.
- No data or data-derived files (images, overlays, features, predictions) in git.
