"""Generate 300 DPI publication-quality figures from benchmark outputs."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def _set_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.facecolor": "white",
            "axes.facecolor": "#FAFAFA",
            "grid.alpha": 0.35,
            "grid.linestyle": "--",
        }
    )


def generate_all_figures(root: str | Path | None = None) -> list[Path]:
    _set_style()
    repo_root = Path(root) if root is not None else Path(__file__).resolve().parents[1]
    res_dir = repo_root / "results"
    fig_dir = repo_root / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    with (res_dir / "benchmark_results.json").open("r", encoding="utf-8") as fh:
        bench = json.load(fh)
    turn_df = pd.read_csv(res_dir / "turn_trajectory.csv")
    train_df = pd.read_csv(res_dir / "training_history.csv")

    created: list[Path] = []

    # ------------------------------------------------------------------
    # Figure 1: Self-Healing Execution Accuracy Turn Trajectory (t=0..3)
    # ------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(8.2, 4.8), dpi=300)
    styles = {
        "PyTorch Seq2Seq + Self-Healing (t=1..3)": {
            "color": "#1D4ED8",
            "marker": "o",
            "lw": 2.8,
            "label": "PyTorch Fine-Tuned Seq2Seq + Self-Healing",
        },
        "ZeroShot + Self-Healing (t=1..3)": {
            "color": "#EA580C",
            "marker": "s",
            "lw": 2.4,
            "label": "Zero-Shot Baseline + Self-Healing",
        },
    }

    for sys_name, st in styles.items():
        sub = turn_df[turn_df["system"] == sys_name].sort_values("turn")
        if sub.empty:
            continue
        x = sub["turn"].to_numpy()
        y = sub["ex_rate"].to_numpy() * 100.0
        ax.plot(x, y, marker=st["marker"], color=st["color"], linewidth=st["lw"], markersize=7, label=st["label"])
        for xi, yi in zip(x, y):
            offset = 2.6 if "PyTorch" in sys_name else -4.4
            ax.annotate(
                f"{yi:.1f}%",
                (xi, yi),
                textcoords="offset points",
                xytext=(0, offset * 2),
                ha="center",
                fontsize=9,
                fontweight="bold",
                color=st["color"],
            )

    # Reference lines for unhealed t=0 baselines
    pt_t0 = next(s["ex_t0"] * 100.0 for s in bench["summaries"] if "PyTorch" in s["system"])
    zs_t0 = next(s["ex_t0"] * 100.0 for s in bench["summaries"] if "ZeroShot" in s["system"])
    ax.axhline(pt_t0, color="#1D4ED8", linestyle=":", alpha=0.5, label=f"PyTorch Fine-Tuned No-Heal (t=0: {pt_t0:.1f}%)")
    ax.axhline(zs_t0, color="#EA580C", linestyle=":", alpha=0.5, label=f"Zero-Shot No-Heal (t=0: {zs_t0:.1f}%)")

    ax.set_xticks([0, 1, 2, 3])
    ax.set_xticklabels(["t = 0\n(Initial)", "t = 1\n(Repair 1)", "t = 2\n(Repair 2)", "t = 3\n(Repair 3)"])
    ax.set_ylim(0, 82)
    ax.set_ylabel("Execution Accuracy (EX %)")
    ax.set_title("Iterative Schema-Aware Self-Healing Trajectory Across Repair Turns (N = 3)")
    ax.grid(True, axis="y")
    ax.legend(loc="upper right", frameon=True, facecolor="white", fontsize=8.5)
    fig.tight_layout()
    p1 = fig_dir / "self_healing_turn_trajectory.png"
    fig.savefig(p1, dpi=300)
    plt.close(fig)
    created.append(p1)

    # ------------------------------------------------------------------
    # Figure 2: Schema Hallucination, Syntax Validity & Per-Domain EX
    # ------------------------------------------------------------------
    summaries = bench["summaries"]
    short_names = [
        "Zero-Shot\n(t=0)",
        "Zero-Shot +\nSelf-Heal",
        "PyTorch FT\n(t=0)",
        "PyTorch FT +\nSelf-Heal",
    ]
    ex_vals = [s["ex_final"] * 100.0 for s in summaries]
    vsr_vals = [s["vsr_final"] * 100.0 for s in summaries]
    shr_vals = [s["shr_final"] * 100.0 for s in summaries]
    err_vals = [s["err_final"] * 100.0 for s in summaries]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.8), dpi=300)
    idx = np.arange(len(short_names))
    w = 0.2
    b1 = ax1.bar(idx - 1.5 * w, ex_vals, w, label="Execution Accuracy (EX ↑)", color="#1D4ED8")
    b2 = ax1.bar(idx - 0.5 * w, vsr_vals, w, label="Valid Syntax Rate (VSR ↑)", color="#059669")
    b3 = ax1.bar(idx + 0.5 * w, shr_vals, w, label="Schema Hallucination (SHR ↓)", color="#DC2626")
    b4 = ax1.bar(idx + 1.5 * w, err_vals, w, label="Empty Result Rate (ERR ↓)", color="#D97706")

    for bars in (b1, b2, b3, b4):
        for bar in bars:
            h = bar.get_height()
            if h >= 3.0:
                ax1.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    h + 1.5,
                    f"{h:.0f}",
                    ha="center",
                    va="bottom",
                    fontsize=7.5,
                )

    ax1.set_xticks(idx)
    ax1.set_xticklabels(short_names, fontsize=9)
    ax1.set_ylim(0, 132)
    ax1.set_ylabel("Percentage (%)")
    ax1.set_title("Execution, Syntax & Schema Hallucination Rates")
    ax1.grid(True, axis="y")
    ax1.legend(loc="upper right", ncol=2, fontsize=7.6, frameon=True, facecolor="white")

    # Right panel: per-domain EX across the 4 systems
    domains = sorted(summaries[0]["per_domain_ex_final"].keys())
    dom_idx = np.arange(len(domains))
    dw = 0.19
    sys_colors = ["#9CA3AF", "#F97316", "#60A5FA", "#1D4ED8"]
    for s_i, (s, sname, col) in enumerate(zip(summaries, short_names, sys_colors)):
        vals = [s["per_domain_ex_final"][d] * 100.0 for d in domains]
        offset = (s_i - 1.5) * dw
        bars = ax2.bar(dom_idx + offset, vals, dw, label=sname.replace("\n", " "), color=col)
        for bar in bars:
            h = bar.get_height()
            ax2.text(
                bar.get_x() + bar.get_width() / 2.0,
                h + 1.5,
                f"{h:.0f}",
                ha="center",
                va="bottom",
                fontsize=7.5,
            )

    ax2.set_xticks(dom_idx)
    ax2.set_xticklabels(domains, fontsize=9.5)
    ax2.set_ylim(0, 82)
    ax2.set_ylabel("Execution Accuracy (EX %)")
    ax2.set_title("Held-Out Test EX by Knowledge Graph Domain")
    ax2.grid(True, axis="y")
    ax2.legend(loc="upper left", ncol=2, fontsize=7.6, frameon=True, facecolor="white")

    fig.tight_layout()
    p2 = fig_dir / "schema_hallucination_and_syntax.png"
    fig.savefig(p2, dpi=300)
    plt.close(fig)
    created.append(p2)

    # ------------------------------------------------------------------
    # Figure 3: Training Curve & Error Recovery Breakdown
    # ------------------------------------------------------------------
    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(12.2, 4.7), dpi=300)

    epochs = train_df["epoch"].to_numpy()
    losses = train_df["loss"].to_numpy()
    tok_acc = train_df["token_accuracy"].to_numpy() * 100.0

    ax_l2 = ax_l.twinx()
    l1 = ax_l.plot(epochs, losses, color="#7C3AED", linewidth=2.2, label="Train NLL Loss (left)")
    l2 = ax_l2.plot(epochs, tok_acc, color="#059669", linewidth=2.2, linestyle="--", label="Token Accuracy % (right)")
    ax_l.set_xlabel("Training Epoch")
    ax_l.set_ylabel("Cross-Entropy / NLL Loss", color="#7C3AED")
    ax_l2.set_ylabel("Token Accuracy (%)", color="#059669")
    ax_l2.set_ylim(0, 105)
    ax_l.set_title("PyTorch Pointer-Generator Seq2Seq Training Curve")
    ax_l.grid(True, axis="both")
    lines = l1 + l2
    labels = [ln.get_label() for ln in lines]
    ax_l.legend(lines, labels, loc="center right", fontsize=8.5, frameon=True, facecolor="white")

    # Right panel: Error recovery breakdown for PyTorch Seq2Seq + Self-Healing
    pt_heal = summaries[-1]
    err_cats = ["CypherSyntaxError", "SchemaHallucinationError", "EmptyResult", "SemanticMismatch"]
    cat_labels = ["Syntax\nError", "Schema\nHallucination", "Empty\nResult", "Semantic\nMismatch"]
    init_cnts = [pt_heal["initial_error_counts"].get(c, 0) for c in err_cats]
    recov_cnts = [pt_heal["recovered_error_counts"].get(c, 0) for c in err_cats]
    unrecov_cnts = [max(0, i - r) for i, r in zip(init_cnts, recov_cnts)]

    e_idx = np.arange(len(err_cats))
    ew = 0.52
    b_rec = ax_r.bar(e_idx, recov_cnts, ew, label="Recovered by t=3", color="#10B981")
    b_unrec = ax_r.bar(
        e_idx,
        unrecov_cnts,
        ew,
        bottom=recov_cnts,
        label="Remaining Unresolved",
        color="#F87171",
    )

    for i, (rc, tot) in enumerate(zip(recov_cnts, init_cnts)):
        if tot > 0:
            ax_r.text(
                i,
                tot + 0.5,
                f"{rc}/{tot}\n({100.0 * rc / tot:.0f}%)",
                ha="center",
                va="bottom",
                fontsize=8.5,
                fontweight="bold",
            )

    ax_r.set_xticks(e_idx)
    ax_r.set_xticklabels(cat_labels, fontsize=9)
    ax_r.set_ylabel("Test Queries Failing at t = 0")
    ax_r.set_ylim(0, max(init_cnts + [5]) * 1.28)
    ax_r.set_title("PyTorch Seq2Seq Error Recovery Breakdown (t=0 → t=3)")
    ax_r.grid(True, axis="y")
    ax_r.legend(loc="upper right", fontsize=8.5, frameon=True, facecolor="white")

    fig.tight_layout()
    p3 = fig_dir / "error_recovery_breakdown.png"
    fig.savefig(p3, dpi=300)
    plt.close(fig)
    created.append(p3)

    return created


if __name__ == "__main__":
    paths = generate_all_figures()
    for p in paths:
        print(f"Saved {p}")
