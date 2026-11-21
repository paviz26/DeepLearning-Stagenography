"""Training / evaluation charts (matplotlib), one PNG per chart.

Training (4 charts, written to <run>/plots/ after every epoch by train.py):
    total_loss.png        train vs validation total loss
    component_losses.png  hiding (cover vs stego) and revealing (secret vs recovered) loss, train + val
    val_psnr.png          validation PSNR: stego and recovered secret
    val_ssim.png          validation SSIM: stego and recovered secret
Evaluation (2 charts, written by evaluate.py next to the results file):
    attack_psnr.png / attack_ssim.png   recovered-secret quality under every attack

    python plots.py --log runs/mixed3/log.csv
    python plots.py --results results_test.csv

Charts whose numbers are not in the log (e.g. a log written by an older train.py) are skipped.
"""
import argparse
import csv
import math
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

C = {"blue": "#1f77b4", "orange": "#ff7f0e", "green": "#2ca02c", "red": "#d62728"}


def _read(path):
    with open(path) as f:
        rows = list(csv.DictReader(f))
    # a log that was resumed from an older checkpoint can hold the same epoch twice:
    # keep the latest row for each epoch, in epoch order
    latest = {}
    for r in rows:
        if r.get("epoch", "") != "":
            latest[int(r["epoch"])] = r
    rows = [latest[e] for e in sorted(latest)]
    cols = rows[0].keys() if rows else []

    def col(name):
        xs, ys = [], []
        for r in rows:
            v = r.get(name, "")
            if v not in ("", None):
                xs.append(int(r["epoch"]) + 1)
                ys.append(float(v))
        return xs, ys

    return cols, col


def _finish(fig, ax, title, ylabel, path, xlabel="Epoch", legend="best"):
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(alpha=0.3)
    if legend:
        ax.legend(loc=legend)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def _lines(path, title, ylabel, series, legend="best", robust=False):
    """series: [(label, xs, ys, color)]. robust=True: if a few epochs blew up (loss >> typical),
    keep a normal linear axis scaled to the typical loss and mark the blown-up epochs."""
    fig, ax = plt.subplots(figsize=(10, 5.2))
    note = ""
    if robust:
        def own_median(ys):
            v = sorted(x for x in ys if math.isfinite(x))
            return v[len(v) // 2] if v else 0.0

        bad = {id(s): [i for i, v in enumerate(s[2]) if not math.isfinite(v) or v > 8 * own_median(s[2])]
               for s in series}
        if any(bad.values()):
            ok = [v for s in series for i, v in enumerate(s[2]) if i not in bad[id(s)]]
            top = 1.25 * max(ok)
            for s in series:
                ys = [float("nan") if i in bad[id(s)] else v for i, v in enumerate(s[2])]
                ax.plot(s[1], ys, color=s[3], label=s[0])
                if bad[id(s)]:
                    ax.plot([s[1][i] for i in bad[id(s)]], [top] * len(bad[id(s)]), linestyle="none",
                            marker="^", color=s[3])
            ax.set_ylim(0, top * 1.05)
            worst = max(v for s in series for v in s[2] if math.isfinite(v))
            note = f"  (^ = epoch off-scale, up to {worst:.0e})"
            return _finish(fig, ax, title + note, ylabel, path, legend=legend)
    for label, xs, ys, color in series:
        ax.plot(xs, ys, color=color, label=label)
    return _finish(fig, ax, title, ylabel, path, legend=legend)


def plot_training(log_csv, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    cols, col = _read(log_csv)
    made = []

    tr, va = col("train_total"), col("val_total")
    if not tr[0]:
        tr = col("loss")  # older logs: only the optimised training loss is available
    series = [("Train total", *tr, C["blue"])]
    if va[0]:
        series.append(("Validation total", *va, C["orange"]))
    made.append(_lines(os.path.join(out_dir, "total_loss.png"), "Total Loss", "Loss", series, robust=True))

    needed = ("train_hiding", "train_revealing", "val_hiding", "val_revealing")
    if all(n in cols for n in needed) and col("val_hiding")[0]:
        made.append(_lines(os.path.join(out_dir, "component_losses.png"), "Hiding / Revealing Component Losses",
                           "Loss", [("Train hiding", *col("train_hiding"), C["blue"]),
                                    ("Train revealing", *col("train_revealing"), C["orange"]),
                                    ("Val hiding", *col("val_hiding"), C["green"]),
                                    ("Val revealing", *col("val_revealing"), C["red"])], robust=True))

    if col("val_psnr_stego_att")[0]:
        made.append(_lines(os.path.join(out_dir, "val_psnr.png"), "Validation PSNR", "PSNR (dB)",
                           [("Stego PSNR", *col("val_psnr_stego_att"), C["blue"]),
                            ("Secret Recovery PSNR", *col("val_psnr_rec_att"), C["orange"])]))

    if "val_ssim_stego" in cols and col("val_ssim_stego")[0]:
        made.append(_lines(os.path.join(out_dir, "val_ssim.png"), "Validation SSIM", "SSIM",
                           [("Stego SSIM", *col("val_ssim_stego"), C["blue"]),
                            ("Secret Recovery SSIM", *col("val_ssim_rec"), C["orange"])], legend="lower right"))
    return made


def _label(attack, strength):
    if attack == "clean":
        return "clean (float)"
    if attack == "clean_uint8":
        return "clean (8-bit)"
    return f"{attack} {strength}"


def _bars(path, title, ylabel, labels, values, cap=None):
    fig, ax = plt.subplots(figsize=(max(9, 0.8 * len(labels) + 3), 5.2))
    shown = [min(v, cap) if cap else v for v in values]
    ax.bar(labels, shown, color=C["blue"])
    if cap:
        for i, v in enumerate(values):
            if v > cap:
                ax.annotate(f"{v:.0f} (cut)", (i, cap), textcoords="offset points", xytext=(0, 4),
                            ha="center", fontsize=8)
        ax.set_ylim(0, cap * 1.08)
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", alpha=0.3)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_attacks(results_csv, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    with open(results_csv) as f:
        rows = list(csv.DictReader(f))
    labels = [_label(r["attack"], r["strength"]) for r in rows]
    psnr = [float(r["psnr_secret_recovered"]) for r in rows]
    ssim = [float(r["ssim_secret_recovered"]) for r in rows]
    finite = [v for v in psnr if v < 90]
    cap = 1.25 * max(finite) if finite and max(psnr) > 90 else None  # lossless float recovery is ~100 dB
    return [_bars(os.path.join(out_dir, "attack_psnr.png"), "Secret Recovery PSNR under Attacks",
                  "Secret PSNR (dB)", labels, psnr, cap),
            _bars(os.path.join(out_dir, "attack_ssim.png"), "Secret Recovery SSIM under Attacks",
                  "Secret SSIM", labels, ssim)]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", default="")
    ap.add_argument("--results", default="")
    args = ap.parse_args()
    if args.log:
        for p in plot_training(args.log, os.path.join(os.path.dirname(args.log) or ".", "plots")):
            print("wrote", p)
    if args.results:
        for p in plot_attacks(args.results, os.path.join(os.path.dirname(args.results) or ".", "result_plots")):
            print("wrote", p)