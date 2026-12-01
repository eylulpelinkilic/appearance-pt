# Results

Every training/evaluation run gets one row in **Runs**. Report aggregates as mean ± std over
seeds (**Aggregates**), and don't claim differences smaller than the seed-to-seed spread.
Metrics are on the ScanNet++ v2 semantic **val** split, scored by the official toolbox per vertex
on `mesh_aligned_0.05.ply` with anonymized vertices excluded (see `configs/protocol_reduced.py`).

## Runs

| Run ID | Date | Model | Config | Git commit | Seed | Protocol | Env (torch / wheelhouse) | Iters | GPU h | Val mIoU top-1 | Val mIoU top-3 | Notes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| exp3_runC_full | 2026-11-30 | point-only Sonata student of the uniform camera average (Experiment 2 with only the target changed) + linear probe | `experiments/Experiment3_DistillationDiagnostics` | in summary.json | probes 0–2, student 0 | pilot (P7); config diff ['target'], image-free check passed | torch 2.11.0+cu128 / appearance-pt-wheels | 24,000 student steps; probes 15 epochs | ≈ 3.2 (training 2.63 + evaluation 0.4) | C1 32.62 ± 0.04; C3 33.51 ± 0.07 | C1 60.25; C3 60.44 | C1 − A1 −0.13 [−1.11, +0.76]; C3 − A3 −0.38 [−1.36, +0.87]: no evidence that learned attention matters; C1 recovers 18 % of the concatenation gain |
| exp3_runA_full | 2026-11-18 | Experiment 2 student: probes on h(f(p)) (A2) and [f(p), h(f(p))] (A3) | `experiments/Experiment3_DistillationDiagnostics` | in summary.json | probes 0–2, student 0 (Experiment 2's) | pilot (P7); reproduction check passed (A1′ − A1 −0.0024) | torch 2.11.0+cu128 / appearance-pt-wheels | probes 15 epochs | ≈ 0.4 | A2 33.60 ± 0.02; A3 33.88 ± 0.05 | A2 59.40; A3 61.27 | A3 − A1 +1.14 [+0.37, +1.56]; A2 − A1 +0.85 [−0.75, +1.52]; A3 recovers 31 % of the concatenation gain (top-3 45 %) |
| exp3_runB_full | 2026-11-18 | Experiment 2 student: cosine of h(f(p)) to the teacher's targets, 50 train vs 50 val scenes | `experiments/Experiment3_DistillationDiagnostics` | in summary.json | head B2 0 | Run B (val images, never probed) | torch 2.11.0+cu128 / appearance-pt-wheels | B2 head 30 epochs | ≈ 0.45 | — | — | student train 0.843 / val 0.780 (gap +0.063); B2 head on frozen Sonata 0.854 / 0.742 (gap +0.112); gap difference −0.050 [−0.057, −0.044] |
| exp2_full | 2026-11-08 | point-only Sonata student (cross-attention teacher) + linear probe | `experiments/Experiment2_CrossAttention` | in metrics.json | probes 0–2, student 0 | pilot (P7), protocol check passed | torch 2.11.0+cu128 / appearance-pt-wheels | 24,000 student steps; probes 15 epochs | ≈ 3.6 (steps 1–4) | 32.75 ± 0.02 | 60.91 | T − S +1.91 [+0.83, +3.38]; T − S+ −7.99; 19 % of the concatenation gain |
| pilot_04 | 2026-10-26 | linear probes on frozen features (12 configs) | `experiments/Experiment1_Concatenation` | in results.json | 0–2 | pilot (P7) | torch 2.11.0+cu128 / appearance-pt-wheels | 15 epochs | ≈ 0.75 (eval) | see Aggregates | see Aggregates | probes from pilot_03 (steps 3–4) |

## Aggregates (mean ± std over seeds)

Pilot (frozen encoders, one linear probe each; `experiments/Experiment1_Concatenation/README.md`). The supervised
PTv3 and DITR rows were removed when the project changed direction (decisions.md D14).

| Config | Features | Seeds | Val mIoU top-1 | Val mIoU top-3 |
|---|---|---|---|---|
| A | DINOv2 ViT-L/14 with registers, lifted | 3 | 33.89 ± 0.12 | 62.51 ± 0.13 |
| B | Utonia | 3 | 37.64 ± 0.03 | 64.68 ± 0.13 |
| C | Utonia ⊕ DINO | 3 | 41.47 ± 0.07 | 68.89 ± 0.05 |
| C-eq | Utonia ⊕ DINO, 512 + 512 dims | 3 | 40.86 ± 0.03 | 68.08 ± 0.03 |
| S | Sonata (paper: 38.9) | 3 | 30.83 ± 0.05 | 54.91 ± 0.04 |
| S+ | Sonata ⊕ DINO | 3 | 40.73 ± 0.02 | 69.07 ± 0.05 |
| K | Concerto (paper: 45.6) | 3 | 39.09 ± 0.03 | 66.20 ± 0.04 |
| K+ | Concerto ⊕ DINO | 3 | 41.76 ± 0.05 | 69.20 ± 0.04 |
| K+-eq | Concerto ⊕ DINO, 512 + 512 dims | 3 | 41.42 ± 0.05 | 69.50 ± 0.08 |
| R | untrained PTv3 | 3 | 6.97 ± 0.00 | 15.38 ± 0.00 |
| R+ | untrained PTv3 ⊕ DINO | 3 | 34.07 ± 0.02 | 60.01 ± 0.04 |
| X | xyz, colour, normal | 3 | 2.63 ± 0.00 | 7.91 ± 0.00 |

Seeds are probe seeds only (head initialisation and batch order; the features are fixed), so the ± understates
the uncertainty. Differences between configs are judged by a paired bootstrap over the 50 val scenes
(decisions.md P7 results); e.g. K+ − K = +2.67 [+1.22, +4.04]. Probing is lighter than the paper's (sampled
points, 15 epochs, no augmentation, 200 train scenes), so absolute numbers sit 6–8 points below it.

Reference (leaderboard, full protocol, **test** set, not comparable in absolute terms): PTv3 48.8, DITR 52.5 mIoU.

## Per-class IoU

Added in M6 (A vs B, with a focus on small and texture-defined classes such as socket and book).
