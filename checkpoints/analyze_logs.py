"""Summarize and plot DPO vs Dr. DPO training logs.

Expects   checkpoints/DPO_runs/*.log  and  checkpoints/DrDPO_runs/*.log
(each log starts with the Hydra config dump, so run settings are parsed from it).

Usage: python analyze_logs.py [--out figures] [--bins 50]
"""
import argparse
import ast
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

HERE = Path(__file__).parent
RUN_GROUPS = ["DPO_runs", "DrDPO_runs"]
STAT_RE = re.compile(r"(train stats|eval) after (\d+)(?: examples)?: (\{.*\})")
CFG_RE = {
    "exp_name": re.compile(r"^exp_name:\s*(\S+)"),
    "noise_rate": re.compile(r"^noise_rate:\s*(\S+)"),
    "mode_loss": re.compile(r"^\s+mode_loss:\s*(\S+)"),
    "beta": re.compile(r"^\s+beta:\s*(\S+)"),
    "mode_weight": re.compile(r"^\s+mode_weight:\s*(\S+)"),
}

# Validated categorical slots 1-2 (blue, orange); noise rate is the line style.
METHOD_COLOR = {"DPO": "#257de0", "Dr. DPO": "#f47230"}
NOISE_STYLE = {0.0: "-", 0.3: "--"}
TEXT, GRID = "#333333", "#e5e5e5"


def parse_log(path: Path):
    cfg, train, evals = {}, [], []
    with open(path, encoding="utf-8", errors="ignore") as f:
        for line in f:
            m = STAT_RE.search(line)
            if m:
                kind, step, payload = m.groups()
                row = {k: float(v) for k, v in ast.literal_eval(payload).items()}
                row["examples"] = int(step)
                (train if kind == "train stats" else evals).append(row)
                continue
            if not train:  # config header only appears before training
                for key, rx in CFG_RE.items():
                    if key not in cfg and (cm := rx.match(line)):
                        cfg[key] = cm.group(1)
    method = "Dr. DPO" if cfg.get("mode_loss") == "DrDPO" else "DPO"
    meta = {
        "file": f"{path.parent.name}/{path.name}",
        "method": method,
        "noise_rate": float(cfg.get("noise_rate", "nan")),
        "beta": float(cfg.get("beta", "nan")),
        "mode_weight": cfg.get("mode_weight") if method == "Dr. DPO" else "-",
        "exp_name": cfg.get("exp_name"),
    }
    return meta, pd.DataFrame(train), pd.DataFrame(evals)


def load_runs():
    runs = []
    for group in RUN_GROUPS:
        for log in sorted((HERE / group).glob("*.log")):
            runs.append(parse_log(log))
    runs.sort(key=lambda r: (r[0]["noise_rate"], r[0]["method"]))
    return runs


def binned(train: pd.DataFrame, cols, n_bins):
    df = train.copy()
    df["bin"] = pd.cut(df["examples"], n_bins)
    out = df.groupby("bin", observed=True)[cols + ["examples"]].mean()
    return out.reset_index(drop=True)


def label(meta):
    return f"{meta['method']}, noise {meta['noise_rate']:.1f}"


def style_ax(ax, title, ylabel, examples_axis=True):
    ax.set_title(title, color=TEXT, fontsize=11, loc="left")
    ax.set_ylabel(ylabel, color=TEXT, fontsize=9)
    ax.set_xlabel("training examples seen", color=TEXT, fontsize=9)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#bbbbbb")
    ax.tick_params(colors=TEXT, labelsize=8)
    if examples_axis:
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda x, _: f"{x/1000:.0f}k"))


def plot_lines(runs, panels, n_bins, fig_title, out_path, ncols=2):
    nrows = -(-len(panels) // ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(6 * ncols, 3.6 * nrows), squeeze=False)
    cols = [c for c, *_ in panels]
    for ax, (col, title, ylabel) in zip(axes.flat, panels):
        for meta, train, _ in runs:
            if col not in train:
                continue
            b = binned(train, [c for c in cols if c in train], n_bins)
            ax.plot(b["examples"], b[col], color=METHOD_COLOR[meta["method"]],
                    linestyle=NOISE_STYLE.get(meta["noise_rate"], ":"), linewidth=2,
                    label=label(meta))
        style_ax(ax, title, ylabel)
    for ax in list(axes.flat)[len(panels):]:
        ax.axis("off")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(labels), frameon=False,
               fontsize=9, bbox_to_anchor=(0.5, 0.995))
    fig.suptitle(fig_title, color=TEXT, fontsize=13, y=1.02)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(out_path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"saved {out_path}")


def plot_eval_logps(runs, out_path):
    """Held-out log-probs: policy vs implied reference (ref = policy - reward/beta)."""
    rows = []
    for meta, _, evals in runs:
        if evals.empty:
            continue
        e = evals.iloc[-1]
        beta = meta["beta"]
        for side in ("chosen", "rejected"):
            pol = e[f"logps_eval/{side}"]
            rows.append({"run": label(meta), "method": meta["method"], "side": side,
                         "policy": pol, "reference": pol - e[f"rewards_eval/{side}"] / beta})
    if not rows:
        return
    df = pd.DataFrame(rows)
    run_names = list(dict.fromkeys(df["run"]))
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.6))

    # Left: arrow from reference (SFT) log-prob to trained-policy log-prob.
    ax = axes[0]
    width = 0.38
    for i, side in enumerate(("chosen", "rejected")):
        sub = df[df["side"] == side].set_index("run").loc[run_names]
        xs = [j + (i - 0.5) * width for j in range(len(run_names))]
        for x, ref, pol, m in zip(xs, sub["reference"], sub["policy"], sub["method"]):
            ax.annotate("", xy=(x, pol), xytext=(x, ref),
                        arrowprops=dict(arrowstyle="-|>", color=METHOD_COLOR[m], lw=2,
                                        alpha=1.0 if side == "chosen" else 0.5))
            ax.text(x + 0.05, pol, f"{pol:.0f}", va="center", fontsize=7.5, color=TEXT)
        ax.scatter(xs, sub["reference"], marker="_", s=300, color=TEXT, zorder=3,
                   label="reference (SFT)" if i == 0 else None)
        ax.scatter(xs, sub["policy"], s=36, zorder=3, edgecolor="white", linewidth=1.5,
                   color=[METHOD_COLOR[m] for m in sub["method"]],
                   alpha=1.0 if side == "chosen" else 0.5)
    for i, side in enumerate(("chosen", "rejected")):
        sub = df[df["side"] == side].set_index("run").loc[run_names]
        for j, ref in enumerate(sub["reference"]):
            ax.text(j + (i - 0.5) * width, ref + 4, side[0].upper(), ha="center",
                    va="bottom", fontsize=8, color="#777777")
    ax.margins(y=0.08)
    ax.set_xticks(range(len(run_names)), run_names, fontsize=8)
    style_ax(ax, "Held-out log-prob: SFT reference → trained policy (C = chosen, R = rejected)",
             "log p(y | x)", examples_axis=False)
    ax.set_xlabel("")
    ax.legend(fontsize=8, frameon=False, loc="lower right")

    # Right: shift from reference = reward / beta, chosen vs rejected.
    ax = axes[1]
    for i, side in enumerate(("chosen", "rejected")):
        sub = df[df["side"] == side].set_index("run").loc[run_names]
        shift = sub["policy"] - sub["reference"]
        xs = [j + (i - 0.5) * width for j in range(len(run_names))]
        ax.bar(xs, shift, width=width - 0.04, color=[METHOD_COLOR[m] for m in sub["method"]],
               alpha=1.0 if side == "chosen" else 0.45,
               hatch=None if side == "chosen" else "///", edgecolor="white",
               label=f"{side}")
        for x, v in zip(xs, shift):
            ax.text(x, v - 1, f"{v:.0f}", ha="center", va="top", fontsize=7.5, color=TEXT)
    ax.axhline(0, color="#999999", linewidth=1)
    ax.set_xticks(range(len(run_names)), run_names, fontsize=8)
    style_ax(ax, "Log-prob shift from reference (policy − SFT)", "Δ log p",
             examples_axis=False)
    ax.set_xlabel("")
    ax.legend(fontsize=8, frameon=False, loc="lower left")

    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"saved {out_path}")


def print_summary(runs, n_bins=10):
    for meta, train, evals in runs:
        print(f"\n=== {meta['file']}  {meta['exp_name']}  method={meta['method']}  "
              f"beta={meta['beta']}  mode_weight={meta['mode_weight']}  noise={meta['noise_rate']}")
        if not train.empty:
            cols = [c for c in ["loss/train", "rewards_train/accuracies", "rewards_train/margins",
                                "logps_train/chosen", "logps_train/rejected", "grad_norm"] if c in train]
            b = binned(train, cols, n_bins).set_index("examples")
            b.index = b.index.round(-3).astype(int)
            print(f"  {len(train)} train logs, last at {train['examples'].iloc[-1]} examples")
            print("    " + b.round(4).to_string().replace("\n", "\n    "))
    finals = [{**m, **e.iloc[-1].to_dict()} for m, _, e in runs if not e.empty]
    if finals:
        cols = ["method", "noise_rate", "rewards_eval/accuracies", "rewards_eval/margins",
                "loss/eval", "logps_eval/chosen", "logps_eval/rejected"]
        print("\n=== final held-out eval comparison")
        print(pd.DataFrame(finals)[cols].to_string(index=False))


def plot_kl(runs, kl_path: Path, out_path):
    """KL(pi || pi_SFT) from compute_kl.py, and held-out accuracy against KL."""
    if not kl_path.exists():
        print(f"no {kl_path.name}; run compute_kl.py on the checkpoints to add the KL figure")
        return
    kl = {(r["method"], r["noise_rate"]): r for r in json.loads(kl_path.read_text())}
    rows = []
    for meta, _, evals in runs:
        r = kl.get((meta["method"], meta["noise_rate"]))
        if r is None:
            continue
        acc = evals.iloc[-1]["rewards_eval/accuracies"] if not evals.empty else float("nan")
        rows.append({**meta, "run": label(meta), "kl": r["kl_seq_mean"], "se": r["kl_seq_se"],
                     "kl_tok": r["kl_per_token"], "acc": acc})
    if not rows:
        print("kl_results.json has no entries matching the parsed runs")
        return
    df = pd.DataFrame(rows)
    print("\n=== KL(pi || pi_SFT) on held-out prompts")
    print(df[["method", "noise_rate", "kl", "se", "kl_tok", "acc"]].round(4).to_string(index=False))

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.4))
    ax = axes[0]
    xs = range(len(df))
    ax.bar(xs, df["kl"], yerr=1.96 * df["se"], width=0.6, capsize=4, edgecolor="white",
           color=[METHOD_COLOR[m] for m in df["method"]],
           hatch=["" if n == 0 else "///" for n in df["noise_rate"]],
           error_kw=dict(ecolor="#555555", lw=1))
    for x, v in zip(xs, df["kl"]):
        ax.text(x, v, f"{v:.1f}", ha="center", va="bottom", fontsize=8, color=TEXT,
                position=(x + 0.18, v))
    ax.set_xticks(list(xs), df["run"], fontsize=8)
    style_ax(ax, "Sequence-level KL(π ‖ π_SFT), 95% CI", "KL (nats)", examples_axis=False)
    ax.set_xlabel("")

    ax = axes[1]
    for _, r in df.iterrows():
        ax.scatter(r["kl"], r["acc"], s=70, color=METHOD_COLOR[r["method"]],
                   marker="o" if r["noise_rate"] == 0 else "s", edgecolor="white", linewidth=1.5,
                   zorder=3)
        ax.annotate(r["run"], (r["kl"], r["acc"]), xytext=(6, 4), textcoords="offset points",
                    fontsize=8, color=TEXT)
    style_ax(ax, "Held-out accuracy vs. KL (○ noise 0.0, □ noise 0.3)", "preference accuracy",
             examples_axis=False)
    ax.set_xlabel("KL(π ‖ π_SFT) (nats)", color=TEXT, fontsize=9)
    ax.margins(x=0.2, y=0.15)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"saved {out_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(HERE / "figures"))
    ap.add_argument("--bins", type=int, default=50, help="smoothing bins over training")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    runs = load_runs()
    print_summary(runs)

    plot_lines(runs, [
        ("loss/train", "Per-pair DPO loss (train, noisy labels)", "loss"),
        ("rewards_train/accuracies", "Reward accuracy (train, noisy labels)", "accuracy"),
        ("rewards_train/margins", "Reward margin (chosen − rejected)", "β · Δ log-ratio"),
        ("grad_norm", "Gradient norm", "‖g‖"),
    ], args.bins, "Training statistics: DPO vs Dr. DPO", out / "training_stats.png")

    plot_lines(runs, [
        ("logps_train/chosen", "Policy log-prob of chosen response", "log p(y_w | x)"),
        ("logps_train/rejected", "Policy log-prob of rejected response", "log p(y_l | x)"),
        ("rewards_train/chosen", "Chosen reward  β·(log π − log π_ref)", "reward"),
        ("rewards_train/rejected", "Rejected reward  β·(log π − log π_ref)", "reward"),
    ], args.bins, "Model log-probabilities during training", out / "train_logps.png")

    plot_eval_logps(runs, out / "eval_logps.png")
    plot_kl(runs, HERE / "kl_results.json", out / "kl.png")


if __name__ == "__main__":
    main()
