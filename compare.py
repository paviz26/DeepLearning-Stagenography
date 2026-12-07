"""Side-by-side comparison of experiment runs (for the report).

Reads runs/<name>/results.csv (written by evaluate.py) and the checkpoint of each run, then writes
into --out (default: comparison/):

    comparison_secret_psnr.csv   secret PSNR per attack (rows) x run (columns), plus mean and score
    comparison_full.csv          every metric of every run, long format
    secret_psnr_by_attack.png    grouped bars: recovered-secret PSNR per attack, one bar per run
    delta_vs_baseline.png        each run minus the baseline, per attack (above 0 = better)
    stego_quality.png            cover/stego PSNR and SSIM per run (imperceptibility)
    score_vs_gflops.png          selection score against compute (the trade-off plot)

Score = min(stego PSNR, 40) + mean secret PSNR over the attacked rows (clean_uint8 included,
clean float excluded), the same idea train.py uses to pick best.pt.

    python compare.py --runs A0 A1 A10 B1 D1 D1b D1c --baseline A0
    python compare.py --runs A0 A1 A10 --root runs --out comparison --size 128
"""
import argparse
import csv
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import torch  # noqa: E402
from torch.utils.flop_counter import FlopCounterMode  # noqa: E402

from model import build_model  # noqa: E402

COLORS = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b", "#e377c2", "#7f7f7f",
          "#bcbd22", "#17becf"]


def label(attack, strength):
    if attack == "clean":
        return "clean (float)"
    if attack == "clean_uint8":
        return "clean (8-bit)"
    return f"{attack} {strength}"


def read_results(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def model_cost(ckpt_path, size):
    ck = torch.load(ckpt_path, map_location="cpu")
    m = build_model(ck["args"]).eval()
    params = sum(p.numel() for p in m.parameters())
    x = torch.rand(1, 3, size, size)
    with torch.no_grad(), FlopCounterMode(display=False) as fc:
        m(x, x)
    return params / 1e6, fc.get_total_flops() / 1e9


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True, help="run folder names under --root")
    ap.add_argument("--baseline", default="A0")
    ap.add_argument("--root", default="runs")
    ap.add_argument("--out", default="comparison")
    ap.add_argument("--size", type=int, default=128, help="image size for the GFLOPs count")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    data, cost = {}, {}
    for r in args.runs:
        res = os.path.join(args.root, r, "results.csv")
        if not os.path.exists(res):
            print(f"skip {r}: no {res} (run evaluate.py first)")
            continue
        data[r] = read_results(res)
        ck = os.path.join(args.root, r, "best.pt")
        cost[r] = model_cost(ck, args.size) if os.path.exists(ck) else (float("nan"), float("nan"))
    runs = list(data)
    if not runs:
        raise SystemExit("no results found")

    attacks = [(row["attack"], row["strength"]) for row in data[runs[0]]]
    labels = [label(a, s) for a, s in attacks]

    def get(run, attack, strength, col):
        for row in data[run]:
            if row["attack"] == attack and row["strength"] == strength:
                return float(row[col])
        return float("nan")

    secret = {r: [get(r, a, s, "psnr_secret_recovered") for a, s in attacks] for r in runs}
    stego_p = {r: get(r, "clean", attacks[0][1], "psnr_cover_stego") for r in runs}
    stego_s = {r: get(r, "clean", attacks[0][1], "ssim_cover_stego") for r in runs}
    attacked = [i for i, (a, _) in enumerate(attacks) if a != "clean"]
    mean_att = {r: sum(secret[r][i] for i in attacked) / len(attacked) for r in runs}
    score = {r: min(stego_p[r], 40.0) + mean_att[r] for r in runs}

    # ---------------- tables
    with open(os.path.join(args.out, "comparison_secret_psnr.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["attack"] + runs)
        for i, lab in enumerate(labels):
            w.writerow([lab] + [f"{secret[r][i]:.2f}" for r in runs])
        w.writerow(["mean over attacks"] + [f"{mean_att[r]:.2f}" for r in runs])
        w.writerow(["stego PSNR"] + [f"{stego_p[r]:.2f}" for r in runs])
        w.writerow(["stego SSIM"] + [f"{stego_s[r]:.4f}" for r in runs])
        w.writerow(["score"] + [f"{score[r]:.2f}" for r in runs])
        w.writerow(["params (M)"] + [f"{cost[r][0]:.3f}" for r in runs])
        w.writerow(["GFLOPs fwd"] + [f"{cost[r][1]:.2f}" for r in runs])
    with open(os.path.join(args.out, "comparison_full.csv"), "w", newline="") as f:
        w = csv.writer(f)
        cols = ["psnr_cover_stego", "ssim_cover_stego", "psnr_secret_recovered", "ssim_secret_recovered"]
        w.writerow(["run", "attack", "strength"] + cols)
        for r in runs:
            for row in data[r]:
                w.writerow([r, row["attack"], row["strength"]] + [row[c] for c in cols])

    # ---------------- grouped bars: secret PSNR per attack
    n, k = len(labels), len(runs)
    width = 0.8 / k
    fig, ax = plt.subplots(figsize=(12, 5.5))
    for j, r in enumerate(runs):
        xs = [i + (j - (k - 1) / 2) * width for i in range(n)]
        ax.bar(xs, [min(v, 60) for v in secret[r]], width, label=r, color=COLORS[j % len(COLORS)])
    ax.set_xticks(range(n))
    ax.set_xticklabels(labels, rotation=30, ha="right")
    ax.set_ylabel("Recovered secret PSNR (dB)")
    ax.set_title("Secret recovery under each attack (bars capped at 60 dB)")
    ax.grid(axis="y", alpha=0.3)
    ax.set_axisbelow(True)
    ax.legend(ncol=min(k, 6))
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "secret_psnr_by_attack.png"), dpi=150)
    plt.close(fig)

    # ---------------- delta vs baseline
    if args.baseline in runs and len(runs) > 1:
        others = [r for r in runs if r != args.baseline]
        # clean float recovery is ~50-100 dB and would swamp the chart: attacked rows + 8-bit only
        idx = [i for i, (a, _) in enumerate(attacks) if a != "clean"]
        cap = 6.0
        width = 0.8 / len(others)
        fig, ax = plt.subplots(figsize=(12, 5.5))
        for j, r in enumerate(others):
            xs = [p + (j - (len(others) - 1) / 2) * width for p in range(len(idx))]
            d = [secret[r][i] - secret[args.baseline][i] for i in idx]
            ax.bar(xs, [max(-cap, min(cap, v)) for v in d], width, label=r,
                   color=COLORS[(runs.index(r)) % len(COLORS)])
            for x, v in zip(xs, d):
                if abs(v) > cap:
                    ax.annotate(f"{v:.0f}", (x, cap if v > 0 else -cap), ha="center", fontsize=7,
                                textcoords="offset points", xytext=(0, 3 if v > 0 else -10))
        ax.axhline(0, color="black", linewidth=0.8)
        ax.set_ylim(-cap * 1.15, cap * 1.15)
        ax.set_xticks(range(len(idx)))
        ax.set_xticklabels([labels[i] for i in idx], rotation=30, ha="right")
        ax.set_ylabel(f"Secret PSNR minus {args.baseline} (dB)")
        ax.set_title(f"Change against the baseline {args.baseline} (above 0 = better; bars beyond \u00b1{cap:.0f} dB are cut and labelled)")
        ax.grid(axis="y", alpha=0.3)
        ax.set_axisbelow(True)
        ax.legend(ncol=min(len(others), 6))
        fig.tight_layout()
        fig.savefig(os.path.join(args.out, "delta_vs_baseline.png"), dpi=150)
        plt.close(fig)

    # ---------------- stego quality
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.5))
    cols = [COLORS[j % len(COLORS)] for j in range(k)]
    a1.bar(runs, [stego_p[r] for r in runs], color=cols)
    a1.set_title("Cover vs stego PSNR (higher = less visible)")
    a1.set_ylabel("dB")
    a2.bar(runs, [stego_s[r] for r in runs], color=cols)
    a2.set_title("Cover vs stego SSIM")
    lo = min(stego_s.values())
    a2.set_ylim(max(0.0, lo - 0.02), 1.0)
    for a in (a1, a2):
        a.grid(axis="y", alpha=0.3)
        a.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "stego_quality.png"), dpi=150)
    plt.close(fig)

    # ---------------- score vs GFLOPs
    fig, ax = plt.subplots(figsize=(8, 5.5))
    for j, r in enumerate(runs):
        ax.scatter(cost[r][1], score[r], s=80, color=COLORS[j % len(COLORS)], zorder=3)
        ax.annotate(r, (cost[r][1], score[r]), textcoords="offset points", xytext=(6, 4))
    ax.set_xlabel(f"GFLOPs per image pair (forward, {args.size}x{args.size})")
    ax.set_ylabel("Score = min(stego PSNR, 40) + mean attacked secret PSNR")
    ax.set_title("Quality against compute")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "score_vs_gflops.png"), dpi=150)
    plt.close(fig)

    # ---------------- console table
    print(f"\n{'run':<8}{'stego dB':>9}{'stego SSIM':>11}{'mean att.':>10}{'score':>8}{'params M':>10}{'GFLOPs':>8}")
    for r in sorted(runs, key=lambda r: -score[r]):
        print(f"{r:<8}{stego_p[r]:9.2f}{stego_s[r]:11.4f}{mean_att[r]:10.2f}{score[r]:8.2f}"
              f"{cost[r][0]:10.3f}{cost[r][1]:8.2f}")
    print(f"\nwrote the tables and charts to {args.out}/")


if __name__ == "__main__":
    main()
