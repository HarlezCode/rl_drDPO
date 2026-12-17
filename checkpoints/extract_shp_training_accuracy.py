"""Summarize and plot DPO vs Dr. DPO training logs.

Expects   checkpoints/DPO_runs/*.log  and  checkpoints/DrDPO_runs/*.log
(each log starts with the Hydra config dump, so run settings are parsed from it).

Usage: python analyze_logs.py [--out figures] [--bins 50] [--band std]
"""
import argparse
import ast
import json
import re
import math
from collections import defaultdict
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
    "seed": re.compile(r"^seed:\s*(\S+)"),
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
        "seed": cfg.get("seed"),
    }
    return meta, pd.DataFrame(train), pd.DataFrame(evals)


def load_runs():
    runs = []
    for group in RUN_GROUPS:
        for log in sorted((HERE / group).glob("*.log")):
            runs.append(parse_log(log))
    runs.sort(key=lambda r: (r[0]["noise_rate"], r[0]["method"], str(r[0]["seed"])))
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


def setting_key(meta):
    """One setting = objective + corruption rate + objective hyperparameters."""
    return (meta["method"], meta["noise_rate"], meta["beta"], meta["mode_weight"])


def group_runs(runs):
    groups = defaultdict(list)
    for run in runs:
        groups[setting_key(run[0])].append(run)
    return dict(sorted(groups.items(), key=lambda kv: (kv[0][1], kv[0][0])))


def aggregate_training(runs, n_bins):
    """Equal-weight runs, not equal-weight log lines.

    All runs share fixed bin edges so bin i means the same training interval.
    First compute each RUN's mean in each bin; then aggregate these run means.
    SD describes between-run variability; it is not a confidence interval.
    """
    groups = group_runs(runs)
    nonempty = [t for _, t, _ in runs if not t.empty]
    if not nonempty:
        return pd.DataFrame()
    max_examples = max(float(t["examples"].max()) for t in nonempty)
    min_examples = 0.0
    edges = [min_examples + (max_examples-min_examples)*i/n_bins for i in range(n_bins+1)]
    all_run_bins = []
    for setting, members in groups.items():
        for meta, train, _ in members:
            if train.empty:
                continue
            df = train.copy()
            df["bin"] = pd.cut(df["examples"], bins=edges, labels=False,
                               include_lowest=True)
            df = df.dropna(subset=["bin"])
            df["bin"] = df["bin"].astype(int)
            metrics = [c for c in df.columns if c not in ("bin", "examples")
                       and pd.api.types.is_numeric_dtype(df[c])]
            per_run = df.groupby("bin")[metrics].mean()
            # Set x to COMMON bin midpoint, not run-specific average examples.
            for idx, row in per_run.iterrows():
                record = {"method": setting[0], "noise_rate": setting[1],
                          "beta": setting[2], "mode_weight": setting[3],
                          "run": meta["file"], "seed": meta["seed"],
                          "bin": int(idx), "examples": (edges[idx]+edges[idx+1])/2}
                record.update(row.to_dict())
                all_run_bins.append(record)
    if not all_run_bins:
        return pd.DataFrame()
    df = pd.DataFrame(all_run_bins)
    keys = ["method", "noise_rate", "beta", "mode_weight", "bin", "examples"]
    metrics = [c for c in df.columns if c not in keys + ["run", "seed"]]
    out = df[keys].drop_duplicates().sort_values(keys).reset_index(drop=True)
    # Group each metric separately, since some metrics may be absent in a run.
    for col in metrics:
        stats = (df.groupby(keys, dropna=False)[col]
                 .agg(["mean", "std", "count"]).reset_index())
        stats.columns = keys + [f"{col}_mean", f"{col}_sd", f"{col}_n"]
        out = out.merge(stats, on=keys, how="left")
    return out


def plot_lines(aggregated, panels, fig_title, out_path, ncols=2, band="std"):
    nrows = -(-len(panels) // ncols)
    fig, axes = plt.subplots(nrows, ncols,
                             figsize=(6 * ncols, 3.6 * nrows), squeeze=False)
    unique_settings = (aggregated[["method", "noise_rate", "beta", "mode_weight"]]
                       .drop_duplicates().to_dict("records")) if not aggregated.empty else []
    for ax, (col, title, ylabel) in zip(axes.flat, panels):
        for setting in unique_settings:
            group = aggregated
            for key, value in setting.items():
                group = group[group[key] == value]
            group = group.sort_values("examples")
            mean_col, sd_col = f"{col}_mean", f"{col}_sd"
            if mean_col not in group:
                continue
            x, y = group["examples"].to_numpy(dtype=float), group[mean_col].to_numpy(dtype=float)
            color = METHOD_COLOR[setting["method"]]
            line_style = NOISE_STYLE.get(setting["noise_rate"], ":")
            n_runs = int(group[f"{col}_n"].max()) if f"{col}_n" in group else 0
            desc = f'{setting["method"]}, noise {setting["noise_rate"]:.1f} (n={n_runs})'
            ax.plot(x, y, color=color, linestyle=line_style, linewidth=2, label=desc)
            if band != "none" and sd_col in group:
                sd = group[sd_col].fillna(0).to_numpy(dtype=float)
                # For each bin where two or more runs have data, draw ±sample SD.
                ax.fill_between(x, y-sd, y+sd, color=color, alpha=0.13)
        style_ax(ax, title, ylabel)
    for ax in list(axes.flat)[len(panels):]:
        ax.axis("off")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    if handles:
        # Deduplicate legend labels just in case.
        legend = dict(zip(labels, handles))
        fig.legend(legend.values(), legend.keys(), loc="upper center",
                   ncol=min(len(legend), 4), frameon=False, fontsize=9,
                   bbox_to_anchor=(0.5, 0.995))
    fig.suptitle(fig_title + (" (mean ± sample SD)" if band == "std" else " (mean)"),
                 color=TEXT, fontsize=13, y=1.02)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(out_path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"saved {out_path}")


def aggregate_final_evals(runs):
    """Final evaluation averaged across runs within each setting."""
    rows = []
    for meta, _, evals in runs:
        if not evals.empty:
            last = evals.iloc[-1]
            rows.append({**meta, **last.to_dict()})
    if not rows:
        return pd.DataFrame(), pd.DataFrame()
    raw = pd.DataFrame(rows)
    keys = ["method", "noise_rate", "beta", "mode_weight"]
    metrics = [c for c in raw if c not in (keys + ["file", "exp_name", "seed", "examples"])
               and pd.api.types.is_numeric_dtype(raw[c])]
    summary = raw[keys].drop_duplicates().reset_index(drop=True)
    summary["n_runs"] = summary.apply(
        lambda r: len(raw.loc[(raw[keys] == r[keys].values).all(axis=1)]), axis=1)
    for col in metrics:
        stats = raw.groupby(keys, dropna=False)[col].agg(["mean", "std", "count"]).reset_index()
        stats.columns = keys + [f"{col}_mean", f"{col}_sd", f"{col}_n"]
        summary = summary.merge(stats, on=keys, how="left")
    return raw, summary


def plot_eval_logps(summary, out_path):
    """One entry per setting: averaged held-out policy log-prob and implied reference."""
    if summary.empty:
        return
    rows = []
    for _, e in summary.iterrows():
        beta = e["beta"]
        if not beta or math.isnan(beta):
            continue
        for side in ("chosen", "rejected"):
            pc, rc = f"logps_eval/{side}_mean", f"rewards_eval/{side}_mean"
            if pc not in e or rc not in e:
                continue
            pol = e[pc]
            rows.append({"setting": label(e), "method": e["method"], "side": side,
                         "policy": pol, "reference": pol - e[rc] / beta,
                         "n_runs": e["n_runs"]})
    if not rows:
        return
    df = pd.DataFrame(rows)
    names = list(dict.fromkeys(df["setting"]))
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.6))
    width = 0.38
    ax = axes[0]
    for i, side in enumerate(("chosen", "rejected")):
        sub = df[df["side"] == side].set_index("setting").loc[names]
        xs = [j + (i - 0.5) * width for j in range(len(names))]
        for x, ref, pol, m in zip(xs, sub["reference"], sub["policy"], sub["method"]):
            ax.annotate("", xy=(x, pol), xytext=(x, ref),
                        arrowprops=dict(arrowstyle="-|>", color=METHOD_COLOR[m], lw=2,
                                        alpha=1.0 if side == "chosen" else 0.5))
        ax.scatter(xs, sub["reference"], marker="_", s=300, color=TEXT,
                   label="reference (SFT)" if i == 0 else None)
        ax.scatter(xs, sub["policy"], s=36,
                   color=[METHOD_COLOR[m] for m in sub["method"]],
                   alpha=1.0 if side == "chosen" else 0.5)
    ax.set_xticks(range(len(names)), names, fontsize=8)
    style_ax(ax, "Held-out log-prob (averaged across runs)", "log p(y | x)", examples_axis=False)
    ax.set_xlabel("")
    ax.legend(fontsize=8, frameon=False)
    ax = axes[1]
    for i, side in enumerate(("chosen", "rejected")):
        sub = df[df["side"] == side].set_index("setting").loc[names]
        shift = sub["policy"] - sub["reference"]
        xs = [j + (i - 0.5) * width for j in range(len(names))]
        ax.bar(xs, shift, width=width - 0.04,
               color=[METHOD_COLOR[m] for m in sub["method"]],
               alpha=1.0 if side == "chosen" else 0.45,
               hatch=None if side == "chosen" else "///", label=side)
    ax.axhline(0, color="#999999", linewidth=1)
    ax.set_xticks(range(len(names)), names, fontsize=8)
    style_ax(ax, "Mean log-prob shift from reference", "Δ log p", examples_axis=False)
    ax.set_xlabel("")
    ax.legend(fontsize=8, frameon=False)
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
    ap.add_argument("--bins", type=int, default=50, help="common bins over examples seen")
    ap.add_argument("--band", choices=["std", "none"], default="std",
                    help="shade mean ± sample SD across runs, or no band")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    runs = load_runs()
    if not runs:
        ap.error("No .log files found in DPO_runs/ or DrDPO_runs/ next to this script")
    if args.bins <= 0:
        ap.error("--bins must be > 0")
    groups = group_runs(runs)
    print(f"Found {len(runs)} log files across {len(groups)} settings:")
    for setting, members in groups.items():
        print(f"  {setting[0]} noise={setting[1]:.1f}, beta={setting[2]}: {len(members)} runs")
    aggregated = aggregate_training(runs, args.bins)
    aggregated.to_csv(out / "training_mean_sd.csv", index=False)
    raw_evals, final_evals = aggregate_final_evals(runs)
    raw_evals.to_csv(out / "final_eval_per_run.csv", index=False)
    final_evals.to_csv(out / "final_eval_mean_sd.csv", index=False)
    if not final_evals.empty:
        print("\nFinal evaluation: mean and sample SD per setting")
        desired = ["method", "noise_rate", "n_runs", "rewards_eval/accuracies_mean",
                   "rewards_eval/accuracies_sd"]
        print(final_evals[[c for c in desired if c in final_evals]].to_string(index=False))

    plot_lines(aggregated, [
        ("loss/train", "Per-pair DPO loss (train, noisy labels)", "loss"),
        ("rewards_train/accuracies", "Reward accuracy (train, noisy labels)", "accuracy"),
        ("rewards_train/margins", "Reward margin (chosen − rejected)", "β · Δ log-ratio"),
        ("grad_norm", "Gradient norm", "‖g‖"),
    ], "Training statistics: DPO vs Dr. DPO", out / "training_stats.png", band=args.band)

    plot_lines(aggregated, [
        ("logps_train/chosen", "Policy log-prob of chosen response", "log p(y_w | x)"),
        ("logps_train/rejected", "Policy log-prob of rejected response", "log p(y_l | x)"),
        ("rewards_train/chosen", "Chosen reward  β·(log π − log π_ref)", "reward"),
        ("rewards_train/rejected", "Rejected reward  β·(log π − log π_ref)", "reward"),
    ], "Model log-probabilities during training", out / "train_logps.png", band=args.band)

    plot_eval_logps(final_evals, out / "eval_logps.png")
    # KL requires one record per checkpoint/run. The original kl_results.json
    # is keyed only by (method, noise), so multi-seed KL cannot be matched safely.
    if len(runs) == len(groups):
        plot_kl(runs, HERE / "kl_results.json", out / "kl.png")
    elif (HERE / "kl_results.json").exists():
        print("Skipping KL plot: kl_results.json has no seed/checkpoint identifier; "
              "cannot match KL values to individual runs safely.")


if __name__ == "__main__":
    main()
