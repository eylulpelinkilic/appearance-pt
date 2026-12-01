"""Experiment 4, step 3: reports/metrics.json (every number) and reports/objective_comparison_report.pdf from the runs in
this output (step 0 has gathered the earlier sessions' runs), with the decision rules of config.json applied.

Status: "round 1 incomplete" until the four arms have seed 0; then "round 1 complete" naming the two arms (and B0)
that get seed 1 (rule 2); "final" once those three second seeds are in. Every page of a non-final report says so.

Usage: python experiments/Experiment4_ObjectiveComparison/step3_report.py --mode smoke|full
Needs matplotlib and reportlab.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from step5_report import AQUA, BLUE, FONTS, GRID, INK, ORANGE, esc, s2  # noqa: E402  (Experiment 2's style)
from xdecide import NEW_ARMS, SUCCESS_SHARE, decide, fill_watched, load_runs  # noqa: E402
from xdiag import load_config  # noqa: E402
from xobj import CONFIG, OUT  # noqa: E402

PDF_NAME = "objective_comparison_report.pdf"


# ---- PDF -----------------------------------------------------------------------------------------------------------

def fig_vs_b0(runs: dict, path: Path) -> None:
    keys = [(a, s) for a in NEW_ARMS for s in (0, 1) if (a, s) in runs and (runs[(a, s)]["summary"].get("vs_b0") or {}).get("top1")]
    fig, ax = plt.subplots(figsize=(6.6, 0.4 * max(len(keys), 1) + 0.8))
    for j, (a, s) in enumerate(keys):
        d = runs[(a, s)]["summary"]["vs_b0"]["top1"]
        col = BLUE if s == 0 else AQUA
        ax.plot([d["lo"], d["hi"]], [j, j], color=col, lw=1.8)
        ax.scatter([d["diff"]], [j], s=24, color=col, edgecolor="white", lw=0.7, zorder=3)
        ax.text(d["hi"], j - 0.2, "  " + s2(d["diff"]), va="bottom", fontsize=6.6, color=INK)
    ax.axvline(0, color="#8c8a84", lw=0.9)
    ax.set_yticks(range(len(keys)), [f"{a}, seed {s}" for a, s in keys])
    ax.tick_params(axis="y", labelsize=6.8, colors=INK)
    ax.set_ylim(len(keys) - 0.4, -0.6)
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.set_xlabel("top-1 mIoU difference from B0 of the same seed (points), 95 % interval", fontsize=7)
    fig.savefig(path, bbox_inches="tight", pad_inches=0.04, facecolor="white")
    plt.close(fig)


def build(m: dict, cfg: dict, runs: dict, out_dir: Path) -> Path:
    from PIL import Image as PILImage
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.lib.units import cm
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.pdfmetrics import registerFontFamily
    from reportlab.pdfbase.ttfonts import TTFont
    from reportlab.platypus import Image, KeepTogether, ListFlowable, ListItem, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

    for name, file in (("Serif", "DejaVuSerif"), ("Serif-Bold", "DejaVuSerif-Bold"), ("Serif-Italic", "DejaVuSerif-Italic"),
                       ("Serif-BoldItalic", "DejaVuSerif-BoldItalic"), ("Sans", "DejaVuSans"), ("Sans-Bold", "DejaVuSans-Bold"),
                       ("Sans-Italic", "DejaVuSans-Oblique"), ("Sans-BoldItalic", "DejaVuSans-BoldOblique")):
        pdfmetrics.registerFont(TTFont(name, str(FONTS / f"{file}.ttf")))
    for fam in ("Serif", "Sans"):
        registerFontFamily(fam, normal=fam, bold=f"{fam}-Bold", italic=f"{fam}-Italic", boldItalic=f"{fam}-BoldItalic")
    final = m["decisions"]["status"] == "final" and m["mode"] == "full"
    figs = out_dir / "figures"
    figs.mkdir(parents=True, exist_ok=True)
    ink, ink2, rule, shade, blue = (colors.HexColor(c) for c in ("#1b1a18", "#55534e", "#cfcdc6", "#f4f3ef", BLUE))
    W = A4[0] - 4.4 * cm
    body = ParagraphStyle("body", fontName="Serif", fontSize=9.0, leading=13.4, textColor=ink, spaceAfter=6)
    h1 = ParagraphStyle("h1", fontName="Sans-Bold", fontSize=13.5, leading=17, textColor=ink, spaceBefore=12, spaceAfter=6)
    caption = ParagraphStyle("caption", fontName="Sans", fontSize=7.4, leading=10, textColor=ink2, spaceBefore=3, spaceAfter=9)
    cell = ParagraphStyle("cell", fontName="Sans", fontSize=7.0, leading=9.0, textColor=ink)
    cellb = ParagraphStyle("cellb", parent=cell, fontName="Sans-Bold")
    boxtext = ParagraphStyle("boxtext", parent=body, fontSize=8.8, leading=12.8, spaceAfter=3)
    story = []
    P = Paragraph

    def bullets(items):
        return ListFlowable([ListItem(P(t, body), leftIndent=12, value="•") for t in items], bulletType="bullet", start="•", leftIndent=12,
                            bulletFontName="Sans", bulletFontSize=7.5, bulletColor=ink2, spaceAfter=4)

    def table(rows, widths, right=()):
        data = [[P(str(x), ParagraphStyle("a", parent=cellb if i == 0 else cell, alignment=2 if j in right else 0)) for j, x in enumerate(r)]
                for i, r in enumerate(rows)]
        t = Table(data, colWidths=widths, repeatRows=1, hAlign="LEFT")
        t.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"), ("TOPPADDING", (0, 0), (-1, -1), 2.2), ("BOTTOMPADDING", (0, 0), (-1, -1), 2.2),
                               ("LEFTPADDING", (0, 0), (-1, -1), 3), ("RIGHTPADDING", (0, 0), (-1, -1), 3), ("LINEBELOW", (0, 0), (-1, 0), 0.8, ink),
                               ("LINEBELOW", (0, -1), (-1, -1), 0.6, rule)] + [("BACKGROUND", (0, i), (-1, i), shade) for i in range(2, len(rows), 2)]))
        return t

    def boxed(flowables, colour=blue):
        t = Table([[flowables]], colWidths=[W])
        t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), shade), ("LINEBEFORE", (0, 0), (0, -1), 2.2, colour),
                               ("LEFTPADDING", (0, 0), (-1, -1), 12), ("RIGHTPADDING", (0, 0), (-1, -1), 12),
                               ("TOPPADDING", (0, 0), (-1, -1), 9), ("BOTTOMPADDING", (0, 0), (-1, -1), 7)]))
        return t

    def footer(canvas, doc):
        canvas.saveState()
        canvas.setFont("Sans", 7.2)
        canvas.setFillColor(ink2)
        canvas.drawString(2.2 * cm, 1.2 * cm, ("" if final else "PRELIMINARY · ") + "Experiment 4: objective comparison, ScanNet++ v2")
        canvas.drawRightString(A4[0] - 2.2 * cm, 1.2 * cm, f"{doc.page}")
        canvas.restoreState()

    d = m["decisions"]
    story.append(P(esc(m["title"]), ParagraphStyle("title", fontName="Sans-Bold", fontSize=16.5, leading=21, textColor=ink, spaceAfter=5)))
    story.append(P(f"Project appearance-pt · Experiment4_ObjectiveComparison · generated {esc(m['generated_utc'])} · mode {m['mode']} · "
                   f"status {esc(d['status'])}", ParagraphStyle("meta", fontName="Sans", fontSize=7.8, leading=10.5, textColor=ink2, spaceAfter=8)))
    if not final:
        story.append(boxed([P("<b>PRELIMINARY.</b> " + esc(("A smoke run. " if m["mode"] == "smoke" else "") + "Missing: "
                                                          + (", ".join(d["missing"]) or "nothing") + "."), boxtext)], colors.HexColor(ORANGE)))
        story.append(Spacer(1, 6))
    summ = [P("<b>Summary</b>", boxtext)]
    if d["advance"]:
        summ.append(P(f"<b>Round 1.</b> Highest top-1 at seed 0: {', '.join(d['advance'])}; these and B0 get seed 1 (rule 2).", boxtext))
    for h, v in d["hypotheses"].items():
        summ.append(P(f"<b>{h}:</b> {esc(v)}.", boxtext))
    summ.append(P(f"<b>Success (recovered share above {100 * SUCCESS_SHARE:.0f} % at both seeds):</b> "
                  f"{esc(', '.join(d['success']) or 'none')}.", boxtext))
    story.append(boxed(summ))

    story.append(P("1. Arms and decision rules", h1))
    at = [["Arm", "Loss", "Head", "Masking", "Loss on", "Note"]]
    for a, v in cfg["arms"].items():
        at.append([a, v["loss"] + (" (centred)" if v["center"] else ""), v["head"], "blocks" if v["mask"] else "none", v["loss_points"], esc(v["note"])])
    story.append(KeepTogether([table(at, [1.0 * cm, 2.4 * cm, 1.4 * cm, 1.4 * cm, 1.4 * cm, 9.0 * cm]),
                               P("<b>Table 1.</b> Every arm: Experiment 2's student, data and budget; target = the uniform camera average.", caption)]))
    story.append(bullets([f"<b>{k}.</b> {esc(v)}" for k, v in m["decision_rules"].items()]))

    story.append(P("2. Results", h1))
    rows = [["Run", "Top-1", "Top-3", "vs frozen Sonata, top-1 [95 %]", "Recovered top-1 · top-3", "vs B0 same seed, top-1 [95 %]", "LR"]]
    ref = next((r["summary"]["reference"] for r in runs.values() if r["summary"].get("reference")), None)
    for key in sorted(runs, key=lambda k: (["B0", *NEW_ARMS].index(k[0]) if k[0] in ["B0", *NEW_ARMS] else 9, k[1])):
        s = runs[key]["summary"]
        r = s["row"]
        vs = r.get("vs_frozen_sonata_top1")
        vb = (s.get("vs_b0") or {}).get("top1")
        rows.append([f"{key[0]}, seed {key[1]}", f"{r['top1']:.2f} ± {r['top1_std']:.2f}", f"{r['top3']:.2f}",
                     f"{s2(vs['diff'])} [{s2(vs['lo'])}, {s2(vs['hi'])}]" if vs else "—",
                     f"{100 * r['recovered_top1']:.0f} · {100 * r['recovered_top3']:.0f} %" if r.get("recovered_top1") is not None else "—",
                     f"{s2(vb['diff'])} [{s2(vb['lo'])}, {s2(vb['hi'])}]" if vb else "—", f"{r.get('lr', '—')}"])
    story.append(KeepTogether([table(rows, [2.2 * cm, 2.0 * cm, 1.2 * cm, 3.2 * cm, 2.4 * cm, 3.2 * cm, 1.3 * cm], right=(1, 2, 3, 4, 5, 6)),
                               P("<b>Table 2.</b> Official ScanNet++ val results (%, mean ± standard deviation over probe seeds); probe on f(p) only. "
                                 + (f"Frozen Sonata {ref['S']['top1']:.2f}, concatenation {ref['S_plus']['top1']:.2f}." if ref else ""), caption)]))
    if any((runs[k]["summary"].get("vs_b0") or {}).get("top1") for k in runs):
        fig_vs_b0(runs, figs / "vs_b0.png")
        with PILImage.open(figs / "vs_b0.png") as im:
            w, h = im.size
        story.append(KeepTogether([Image(str(figs / "vs_b0.png"), width=W, height=W * h / w),
                                   P("<b>Figure 1.</b> Each run against B0 of the same seed (paired bootstrap over val scenes).", caption)]))

    story.append(P("3. Hypotheses (rule 3)", h1))
    ht = [["Comparison", "Hypothesis", "Seed 0, top-1 [95 %]", "Seed 1, top-1 [95 %]", "Verdict"]]
    for k, p in d["pairs"].items():
        cellf = lambda sd: (lambda v: f"{s2(v['diff'])} [{s2(v['lo'])}, {s2(v['hi'])}]")(p["per_seed"][sd]["top1"]) if sd in p["per_seed"] else "—"  # noqa: E731
        ht.append([k.replace(" - ", " − "), p["hypothesis"], cellf(0), cellf(1), esc(p["text"])])
    story.append(KeepTogether([table(ht, [2.0 * cm, 2.6 * cm, 3.0 * cm, 3.0 * cm, 5.9 * cm], right=(2, 3)),
                               P("<b>Table 3.</b> Each comparison of rule 4, judged by rule 3.", caption)]))

    story.append(P("4. Watched classes and training", h1))
    names = list(cfg["shared"]["small_classes"]) + list(cfg["shared"]["geometric_classes"])
    ct = [["Run"] + names]
    tt = [["Run", "Steps", "Hours", "Loss first → last 50", "Targets per crop (median)", "Masked share of targets", "Mask token"]]
    for key in sorted(runs):
        s, log, ck = runs[key]["summary"], runs[key]["train_log"], runs[key]["checks"]
        wc = s.get("watched_classes") or {}
        ct.append([f"{key[0]}, s{key[1]}"] + [("—" if wc.get(c) is None else f"{wc[c]:.1f}") for c in names])
        tpc, msk = log.get("targets_per_crop") or {}, log.get("masked_target_share") or {}
        lf, ll = log.get("loss_first_50"), log.get("loss_last_50")
        tt.append([f"{key[0]}, s{key[1]}", f"{log.get('steps', '—')}", f"{log.get('session_hours', '—')}",
                   f"{lf:.3f} → {ll:.3f}" if lf is not None and ll is not None else "—", f"{tpc.get('median', '—')}",
                   f"{msk.get('mean', '—')}", esc(ck.get("mask_token") or "—")])
    story.append(KeepTogether([table(ct, [2.0 * cm] + [14.7 * cm / len(names)] * len(names), right=tuple(range(1, len(names) + 1))),
                               P("<b>Table 4.</b> Per-class top-1 IoU (%) of the pilot's small appearance-defined classes and of geometric classes "
                                 "(descriptive, rule 6).", caption)]))
    story.append(KeepTogether([table(tt, [2.0 * cm, 1.3 * cm, 1.3 * cm, 2.8 * cm, 2.6 * cm, 2.6 * cm, 4.1 * cm], right=(1, 2, 4, 5)),
                               P("<b>Table 5.</b> Training records (B0 seed 0: Experiment 3's run).", caption)]))

    story.append(P("5. Checks and reproducibility", h1))
    ch = [["Run", "Only planned differences", "First update reaches the encoder", "Image-free evaluation", "Commit"]]
    for key in sorted(runs):
        s, ck = runs[key]["summary"], runs[key]["checks"]
        fu = ck.get("first_update") or {}
        ch.append([f"{key[0]}, s{key[1]}", str(ck.get("only_planned_differences", "— (Experiment 3)")),
                   str(fu.get("trainable_changed", "—")), str((s.get("image_free") or {}).get("ok")), esc(str((s.get("git") or {}).get("commit"))[:12])])
    story.append(KeepTogether([table(ch, [2.0 * cm, 3.4 * cm, 4.0 * cm, 3.2 * cm, 4.1 * cm]),
                               P("<b>Table 6.</b> Every number in this report is in reports/metrics.json.", caption)]))
    pdf = out_dir / PDF_NAME
    SimpleDocTemplate(str(pdf), pagesize=A4, leftMargin=2.2 * cm, rightMargin=2.2 * cm, topMargin=1.9 * cm, bottomMargin=2.0 * cm,
                      title=m["title"], author="appearance-pt").build(story, onFirstPage=footer, onLaterPages=footer)
    return pdf


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("smoke", "full"), required=True)
    ap.add_argument("--config", type=Path, default=CONFIG)
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()
    cfg = load_config(args.config, args.mode)
    runs = load_runs(args.out)
    fill_watched(runs, list(cfg["shared"]["small_classes"]) + list(cfg["shared"]["geometric_classes"]))
    decisions = decide(runs)
    from appearance_pt.envinfo import collect
    m = dict(mode=args.mode, title=cfg["title"], generated_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"), git=collect()["git"],
             decision_rules=cfg["decision_rules"], decisions=decisions,
             runs={f"{a}_s{s}": dict(summary={k: v for k, v in r["summary"].items() if k != "per_scene"}, train_log={k: v for k, v in r["train_log"].items() if k != "curve"},
                                     checks=r["checks"]) for (a, s), r in runs.items()})
    reports = args.out / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    (reports / "metrics.json").write_text(json.dumps(m, indent=1, default=str))
    pdf = build(m, cfg, runs, reports)

    print("SUMMARY step 3 (paste this block back)")
    print(f"status: {decisions['status']}; missing: {decisions['missing'] or 'nothing'}")
    for (a, s), r in sorted(runs.items()):
        row, vb = r["summary"]["row"], (r["summary"].get("vs_b0") or {}).get("top1")
        print(f"  {a} seed {s}: top-1 {row['top1']:.4f}, recovered {row['recovered_top1']:+.3f}"
              + (f", vs B0 {vb['diff']:+.4f} [{vb['lo']:+.2f}, {vb['hi']:+.2f}]" if vb else ""))
    if decisions["advance"]:
        print(f"rule 2: second seeds for {decisions['advance']} and B0")
    for k, p in decisions["pairs"].items():
        print(f"  {k}: {p['text']}")
    print(f"hypotheses: {json.dumps(decisions['hypotheses'])}; success: {decisions['success'] or 'none'}")
    print(f"report: {pdf}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
