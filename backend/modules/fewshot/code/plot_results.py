"""Generate publication-ready 300-DPI figures and Markdown summary tables."""

import argparse
import os
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")  # CRITICAL: set non-interactive backend before importing pyplot

import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.manifold import TSNE

from utils import ensure_dir, load_json


CJK_FONT_CANDIDATES = [
    "SimHei",
    "Microsoft YaHei",
    "WenQuanYi Zen Hei",
    "WenQuanYi Micro Hei",
    "Noto Sans CJK SC",
    "Noto Sans SC",
    "Source Han Sans SC",
    "PingFang SC",
    "STHeiti",
    "Droid Sans Fallback",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot evaluation figures and summary tables.")
    parser.add_argument("--output_dir", type=str, default="./outputs")
    return parser.parse_args()


def configure_matplotlib_fonts() -> bool:
    """Detect available CJK font; fall back cleanly to DejaVu Sans (English labels)."""
    installed_names = {f.name for f in fm.fontManager.ttflist}
    chosen_cjk: Optional[str] = None
    for candidate in CJK_FONT_CANDIDATES:
        if candidate in installed_names:
            chosen_cjk = candidate
            break

    if chosen_cjk is not None:
        plt.rcParams["font.sans-serif"] = [chosen_cjk, "DejaVu Sans"]
        has_cjk = True
        print(f"[plot_results] Detected CJK font: {chosen_cjk}")
    else:
        plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]
        has_cjk = False
        print("[plot_results] No CJK font found; falling back to DejaVu Sans (English labels)")

    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["axes.edgecolor"] = "#333333"
    plt.rcParams["axes.linewidth"] = 0.8
    plt.rcParams["grid.alpha"] = 0.3
    plt.rcParams["grid.linestyle"] = "--"
    return has_cjk


def txt(has_cjk: bool, zh: str, en: str) -> str:
    return zh if has_cjk else en


def shorten_method_label(name: str) -> str:
    replacements = {
        "Baseline (ResNet18 FT)": "Baseline\n(ResNet18 FT)",
        "MAML (ResNet12 FOMAML)": "MAML\n(ResNet12)",
        "ResNet12 (CE) + ProtoNet": "ProtoNet\n(ResNet12 CE)",
        "ResNet12 (CE+Align) + ProtoNet": "CE+Align\n+ProtoNet",
        "ResNet12 (CE+Align) + Tukey+L2": "CE+Align\n+Tukey+L2",
        "ResNet12 (CE+Align) + DC": "CE+Align\n+DC",
        "ResNet12 (CE+Align) + APU": "CE+Align\n+APU",
        "Ours (CE+Align + DC + APU)": "Ours\n(Align+DC+APU)",
    }
    return replacements.get(name, name)


def plot_fig1_main_comparison(metrics_dir: str, figures_dir: str, has_cjk: bool) -> None:
    csv_path = os.path.join(metrics_dir, "main_comparison.csv")
    if not os.path.exists(csv_path):
        print(f"[plot_results] Skipping fig1: {csv_path} not found")
        return

    df = pd.read_csv(csv_path)
    if df.empty:
        print("[plot_results] Skipping fig1: main_comparison.csv is empty")
        return

    labels = [shorten_method_label(m) for m in df["method"].tolist()]
    means_5 = df["shot_5_mean"].astype(float).tolist()
    cis_5 = df["shot_5_ci95"].fillna(0.0).astype(float).tolist()
    means_1 = df["shot_1_mean"].tolist()

    colors = ["#7F8C8D", "#5B8FF9", "#F6BD16", "#E86452"]
    bar_colors = [colors[i % len(colors)] for i in range(len(labels))]

    fig, ax = plt.subplots(figsize=(8.6, 5.4), dpi=300)
    x = np.arange(len(labels))
    bars = ax.bar(
        x,
        means_5,
        yerr=cis_5,
        capsize=5,
        width=0.52,
        color=bar_colors,
        edgecolor="#222222",
        linewidth=0.8,
        error_kw={"elinewidth": 1.3, "ecolor": "#222222"},
        zorder=3,
    )

    for i, bar in enumerate(bars):
        h = bar.get_height()
        ci = cis_5[i]
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            h + ci + 0.8,
            f"{h:.2f}±{ci:.2f}%",
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
            color="#222222",
        )
        m1 = means_1[i]
        if m1 is not None and not pd.isna(m1):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                max(h * 0.5, 12.0),
                f"1-shot:\n{float(m1):.2f}%",
                ha="center",
                va="center",
                fontsize=8.5,
                color="white",
                fontweight="bold",
                bbox={"boxstyle": "round,pad=0.25", "facecolor": "#000000", "alpha": 0.35, "edgecolor": "none"},
            )

    y_min = max(0.0, min(means_5) - 12.0)
    y_max = min(100.0, max(m + c for m, c in zip(means_5, cis_5)) + 7.5)
    ax.set_ylim(y_min, y_max)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9.5)
    ax.set_ylabel(txt(has_cjk, "5-way 5-shot 分类准确率 (%)", "5-way 5-shot Accuracy (%)"), fontsize=11)
    ax.set_title(
        txt(
            has_cjk,
            "mini-ImageNet 主对比实验结果（含 95% 置信区间）",
            "Main Comparison on mini-ImageNet (Mean ± 95% CI)",
        ),
        fontsize=12.5,
        fontweight="bold",
        pad=12,
    )
    ax.grid(axis="y", zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    out_path = os.path.join(figures_dir, "fig1_main_comparison.png")
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[plot_results] Saved {out_path}")


def plot_fig2_ablation_shots(metrics_dir: str, figures_dir: str, has_cjk: bool) -> None:
    csv_path = os.path.join(metrics_dir, "ablation_table.csv")
    if not os.path.exists(csv_path):
        print(f"[plot_results] Skipping fig2: {csv_path} not found")
        return

    df = pd.read_csv(csv_path)
    if df.empty:
        print("[plot_results] Skipping fig2: ablation_table.csv is empty")
        return

    labels = [shorten_method_label(m) for m in df["method"].tolist()]
    m5 = df["shot_5_mean"].astype(float).tolist()
    c5 = df["shot_5_ci95"].fillna(0.0).astype(float).tolist()
    m1 = df["shot_1_mean"].astype(float).tolist()
    c1 = df["shot_1_ci95"].fillna(0.0).astype(float).tolist()

    x = np.arange(len(labels))
    width = 0.36

    fig, ax = plt.subplots(figsize=(10.5, 5.6), dpi=300)
    bars5 = ax.bar(
        x - width / 2,
        m5,
        yerr=c5,
        width=width,
        capsize=4,
        label="5-way 5-shot",
        color="#3B7DDD",
        edgecolor="#222222",
        linewidth=0.7,
        zorder=3,
    )
    bars1 = ax.bar(
        x + width / 2,
        m1,
        yerr=c1,
        width=width,
        capsize=4,
        label="5-way 1-shot",
        color="#F2994A",
        edgecolor="#222222",
        linewidth=0.7,
        zorder=3,
    )

    for i, bar in enumerate(bars5):
        h = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            h + c5[i] + 0.6,
            f"{h:.2f}",
            ha="center",
            va="bottom",
            fontsize=8.2,
            fontweight="bold",
            color="#1F4E99",
        )
    for i, bar in enumerate(bars1):
        h = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            h + c1[i] + 0.6,
            f"{h:.2f}",
            ha="center",
            va="bottom",
            fontsize=8.2,
            fontweight="bold",
            color="#A6540A",
        )

    y_min = max(0.0, min(m1) - 10.0)
    y_max = min(100.0, max(a + b for a, b in zip(m5, c5)) + 7.0)
    ax.set_ylim(y_min, y_max)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel(txt(has_cjk, "小样本分类准确率 (%)", "Few-Shot Accuracy (%)"), fontsize=11)
    ax.set_title(
        txt(
            has_cjk,
            "消融实验：各模块对 5-shot 与 1-shot 性能的贡献",
            "Ablation Study Across 5-way 5-shot and 5-way 1-shot",
        ),
        fontsize=12.5,
        fontweight="bold",
        pad=12,
    )
    ax.legend(frameon=True, fontsize=10, loc="upper left")
    ax.grid(axis="y", zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    out_path = os.path.join(figures_dir, "fig2_ablation_shots.png")
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[plot_results] Saved {out_path}")


def _run_tsne(support: np.ndarray, query: np.ndarray, protos: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    combined = np.concatenate([support, query, protos], axis=0)
    n_samples = combined.shape[0]
    perplexity = min(20, max(5, (n_samples - 1) // 4))
    tsne = TSNE(
        n_components=2,
        perplexity=perplexity,
        init="pca",
        learning_rate="auto",
        random_state=42,
    )
    emb = tsne.fit_transform(combined)
    n_s = support.shape[0]
    n_q = query.shape[0]
    return emb[:n_s], emb[n_s : n_s + n_q], emb[n_s + n_q :]


def plot_fig3_tsne_shift(metrics_dir: str, figures_dir: str, has_cjk: bool) -> None:
    npz_path = os.path.join(metrics_dir, "tsne_episode.npz")
    if not os.path.exists(npz_path):
        print(f"[plot_results] Skipping fig3: {npz_path} not found")
        return

    data = np.load(npz_path)
    raw_s, raw_q, raw_p = _run_tsne(data["raw_support"], data["raw_query"], data["raw_prototypes"])
    cal_s, cal_q, cal_p = _run_tsne(data["cal_support"], data["cal_query"], data["cal_prototypes"])

    s_lbl = data["support_labels"]
    q_lbl = data["query_labels"]
    n_way = int(data["raw_prototypes"].shape[0])
    raw_acc = float(data["raw_acc"]) if "raw_acc" in data else None
    cal_acc = float(data["cal_acc"]) if "cal_acc" in data else None

    palette = ["#1F77B4", "#FF7F0E", "#2CA02C", "#D62728", "#9467BD"]

    fig, axes = plt.subplots(1, 2, figsize=(11.6, 5.2), dpi=300)
    panels = [
        (
            axes[0],
            raw_s,
            raw_q,
            raw_p,
            txt(has_cjk, "原始特征空间 (ProtoNet)", "Raw Feature Space (ProtoNet)")
            + (f"  [Acc: {raw_acc:.1f}%]" if raw_acc is not None else ""),
        ),
        (
            axes[1],
            cal_s,
            cal_q,
            cal_p,
            txt(has_cjk, "校准 + APU 特征空间 (Ours)", "Calibrated + APU Space (Ours)")
            + (f"  [Acc: {cal_acc:.1f}%]" if cal_acc is not None else ""),
        ),
    ]

    for ax, emb_s, emb_q, emb_p, title in panels:
        for c in range(n_way):
            color = palette[c % len(palette)]
            q_mask = q_lbl == c
            s_mask = s_lbl == c
            ax.scatter(
                emb_q[q_mask, 0],
                emb_q[q_mask, 1],
                c=color,
                marker="o",
                s=42,
                alpha=0.55,
                edgecolors="none",
                label=f"Class {c} Query" if c == 0 else None,
            )
            ax.scatter(
                emb_s[s_mask, 0],
                emb_s[s_mask, 1],
                c=color,
                marker="^",
                s=95,
                alpha=0.95,
                edgecolors="#111111",
                linewidths=0.9,
            )
            ax.scatter(
                emb_p[c, 0],
                emb_p[c, 1],
                c=color,
                marker="*",
                s=280,
                alpha=1.0,
                edgecolors="#111111",
                linewidths=1.0,
                zorder=5,
            )

        ax.set_title(title, fontsize=11.5, fontweight="bold", pad=10)
        ax.set_xlabel("t-SNE Dim 1", fontsize=9.5)
        ax.set_ylabel("t-SNE Dim 2", fontsize=9.5)
        ax.grid(True, alpha=0.25)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    # Custom legend shared across panels
    legend_handles = [
        plt.Line2D([0], [0], marker="o", color="w", label=txt(has_cjk, "Query 样本", "Query Sample"),
                   markerfacecolor="#555555", alpha=0.65, markersize=8),
        plt.Line2D([0], [0], marker="^", color="w", label=txt(has_cjk, "Support 样本", "Support Sample"),
                   markerfacecolor="#555555", markeredgecolor="#111111", markersize=9),
        plt.Line2D([0], [0], marker="*", color="w", label=txt(has_cjk, "类原型 (Prototype)", "Class Prototype"),
                   markerfacecolor="#555555", markeredgecolor="#111111", markersize=13),
    ]
    fig.legend(handles=legend_handles, loc="lower center", ncol=3, frameon=True, fontsize=9.5, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle(
        txt(
            has_cjk,
            "5-way 5-shot 测试 Episode 特征分布对比 (t-SNE)",
            "t-SNE Visualization of Feature Shift on a 5-way 5-shot Test Episode",
        ),
        fontsize=13,
        fontweight="bold",
        y=1.01,
    )

    plt.tight_layout(rect=[0, 0.05, 1, 0.98])
    out_path = os.path.join(figures_dir, "fig3_tsne_shift.png")
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[plot_results] Saved {out_path}")


def plot_fig4_hyperparam_sensitivity(metrics_dir: str, figures_dir: str, has_cjk: bool) -> None:
    json_path = os.path.join(metrics_dir, "hyperparam_sweep.json")
    if not os.path.exists(json_path):
        print(f"[plot_results] Skipping fig4: {json_path} not found")
        return

    sweep = load_json(json_path)
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.8), dpi=300)

    panels = [
        (
            axes[0],
            sweep["top_k_sweep"],
            "Top-k Nearest Base Classes (k)",
            txt(has_cjk, "Top-k 基类邻居数敏感性 (APU=3)", "Sensitivity to Top-k Base Neighbors (APU=3)"),
            2,
        ),
        (
            axes[1],
            sweep["apu_iters_sweep"],
            "APU Iterations (T)",
            txt(has_cjk, "APU 迭代次数敏感性 (Top-k=2)", "Sensitivity to APU Iterations (Top-k=2)"),
            3,
        ),
    ]

    for ax, block, xlabel, title, default_val in panels:
        xs = block["values"]
        m5 = block["5shot"]["mean"]
        c5 = block["5shot"]["ci95"]
        m1 = block["1shot"]["mean"]
        c1 = block["1shot"]["ci95"]

        ax.errorbar(
            xs,
            m5,
            yerr=c5,
            marker="o",
            linewidth=2.0,
            capsize=4,
            color="#2F6BFF",
            label="5-way 5-shot",
        )
        ax.errorbar(
            xs,
            m1,
            yerr=c1,
            marker="s",
            linewidth=2.0,
            capsize=4,
            color="#F27D32",
            label="5-way 1-shot",
        )
        if default_val in xs:
            ax.axvline(default_val, color="#888888", linestyle=":", linewidth=1.3, label=f"Default ({default_val})")

        for x_v, y5, y1 in zip(xs, m5, m1):
            ax.annotate(f"{y5:.2f}", (x_v, y5), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8.2, color="#1D4ED8")
            ax.annotate(f"{y1:.2f}", (x_v, y1), textcoords="offset points", xytext=(0, -14), ha="center", fontsize=8.2, color="#C2410C")

        ax.set_xticks(xs)
        ax.set_xlabel(xlabel, fontsize=10.5)
        ax.set_ylabel(txt(has_cjk, "测试准确率 (%)", "Test Accuracy (%)"), fontsize=10.5)
        ax.set_title(title, fontsize=11.5, fontweight="bold", pad=10)
        ax.grid(True, alpha=0.3)
        ax.legend(frameon=True, fontsize=9, loc="best")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    plt.tight_layout()
    out_path = os.path.join(figures_dir, "fig4_hyperparam_sensitivity.png")
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[plot_results] Saved {out_path}")


def plot_fig5_training_curves(logs_dir: str, figures_dir: str, has_cjk: bool) -> None:
    log_specs = [
        ("baseline_resnet18_log.json", "Baseline (ResNet18)", "#7F8C8D", "-."),
        ("resnet12_ce_log.json", "ResNet12 (CE)", "#3B7DDD", "--"),
        ("resnet12_align_log.json", "ResNet12 (CE+Align+CalUnit)", "#E86452", "-"),
        ("maml_resnet12_log.json", "FOMAML (ResNet12)", "#2CA02C", ":"),
    ]

    loaded: List[Tuple[str, dict, str, str]] = []
    for fname, label, color, ls in log_specs:
        fpath = os.path.join(logs_dir, fname)
        if os.path.exists(fpath):
            loaded.append((label, load_json(fpath), color, ls))

    if not loaded:
        print(f"[plot_results] Skipping fig5: no log JSON files found in {logs_dir}")
        return

    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.8), dpi=300)

    # Panel 1: Training Loss
    ax_loss = axes[0]
    for label, d, color, ls in loaded:
        epochs = d.get("epochs", [])
        loss = d.get("train_total_loss", d.get("train_loss", []))
        if epochs and loss and len(epochs) == len(loss):
            ax_loss.plot(epochs, loss, label=label, color=color, linestyle=ls, linewidth=1.9)

    ax_loss.set_xlabel("Epoch", fontsize=10.5)
    ax_loss.set_ylabel(txt(has_cjk, "训练损失 (Training Loss)", "Training Loss"), fontsize=10.5)
    ax_loss.set_title(txt(has_cjk, "训练损失收敛曲线", "Training Loss Curves"), fontsize=11.5, fontweight="bold")
    ax_loss.grid(True, alpha=0.3)
    ax_loss.legend(frameon=True, fontsize=8.8, loc="upper right")
    ax_loss.spines["top"].set_visible(False)
    ax_loss.spines["right"].set_visible(False)

    # Panel 2: Validation 5-way 5-shot Accuracy
    ax_val = axes[1]
    for label, d, color, ls in loaded:
        epochs = d.get("epochs", [])
        val_acc = d.get("val_acc", [])
        if epochs and val_acc:
            # Handle logs that evaluate validation every N epochs
            if len(val_acc) == len(epochs):
                ax_val.plot(epochs, val_acc, label=label, color=color, linestyle=ls, linewidth=1.9)
            elif "val_epochs" in d and len(d["val_epochs"]) == len(val_acc):
                ax_val.plot(d["val_epochs"], val_acc, label=label, color=color, linestyle=ls, linewidth=1.9)
            else:
                xs = np.linspace(epochs[0], epochs[-1], num=len(val_acc))
                ax_val.plot(xs, val_acc, label=label, color=color, linestyle=ls, linewidth=1.9)

    ax_val.set_xlabel("Epoch", fontsize=10.5)
    ax_val.set_ylabel(txt(has_cjk, "验证集准确率 (%)", "Validation Accuracy (%)"), fontsize=10.5)
    ax_val.set_title(
        txt(has_cjk, "验证集 5-way 5-shot 准确率曲线", "Validation 5-way 5-shot Accuracy"),
        fontsize=11.5,
        fontweight="bold",
    )
    ax_val.grid(True, alpha=0.3)
    ax_val.legend(frameon=True, fontsize=8.8, loc="lower right")
    ax_val.spines["top"].set_visible(False)
    ax_val.spines["right"].set_visible(False)

    plt.tight_layout()
    out_path = os.path.join(figures_dir, "fig5_training_curves.png")
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[plot_results] Saved {out_path}")


def write_summary_markdown(output_dir: str, metrics_dir: str) -> None:
    lines: List[str] = [
        "# Few-Shot Classification Experiment Summary (mini-ImageNet)",
        "",
    ]

    main_csv = os.path.join(metrics_dir, "main_comparison.csv")
    if os.path.exists(main_csv):
        df_main = pd.read_csv(main_csv)
        lines.extend([
            "## 1. Main Comparison",
            "",
            "| Method | Backbone | 5-way 5-shot (%) | 5-way 1-shot (%) | Params (M) | Latency (ms/ep) |",
            "| :--- | :--- | :---: | :---: | :---: | :---: |",
        ])
        for _, row in df_main.iterrows():
            lines.append(
                f"| {row['method']} | {row['backbone']} | {row['shot_5_str']} | "
                f"{row['shot_1_str']} | {float(row['params_m']):.2f} | {float(row['ms_per_episode']):.2f} |"
            )
        lines.append("")

    ablation_csv = os.path.join(metrics_dir, "ablation_table.csv")
    if os.path.exists(ablation_csv):
        df_abl = pd.read_csv(ablation_csv)
        lines.extend([
            "## 2. Ablation Study",
            "",
            "| Configuration | Backbone | 5-way 5-shot (%) | 5-way 1-shot (%) | Params (M) | Latency (ms/ep) |",
            "| :--- | :--- | :---: | :---: | :---: | :---: |",
        ])
        for _, row in df_abl.iterrows():
            lines.append(
                f"| {row['method']} | {row['backbone']} | {row['shot_5_str']} | "
                f"{row['shot_1_str']} | {float(row['params_m']):.2f} | {float(row['ms_per_episode']):.2f} |"
            )
        lines.append("")

    sweep_json = os.path.join(metrics_dir, "hyperparam_sweep.json")
    if os.path.exists(sweep_json):
        sweep = load_json(sweep_json)
        lines.extend([
            f"## 3. Hyperparameter Sensitivity ({sweep.get('num_episodes', 300)} episodes)",
            "",
            "### Top-k Nearest Base Classes (APU iters = 3)",
            "",
            "| Top-k | 5-way 5-shot (%) | 5-way 1-shot (%) |",
            "| :---: | :---: | :---: |",
        ])
        tk = sweep["top_k_sweep"]
        for k_v, m5, c5, m1, c1 in zip(
            tk["values"], tk["5shot"]["mean"], tk["5shot"]["ci95"], tk["1shot"]["mean"], tk["1shot"]["ci95"]
        ):
            lines.append(f"| {k_v} | {m5:.2f} ± {c5:.2f} | {m1:.2f} ± {c1:.2f} |")
        lines.append("")

        lines.extend([
            "### APU Iterations (Top-k = 2)",
            "",
            "| APU Iters | 5-way 5-shot (%) | 5-way 1-shot (%) |",
            "| :---: | :---: | :---: |",
        ])
        ap = sweep["apu_iters_sweep"]
        for it_v, m5, c5, m1, c1 in zip(
            ap["values"], ap["5shot"]["mean"], ap["5shot"]["ci95"], ap["1shot"]["mean"], ap["1shot"]["ci95"]
        ):
            lines.append(f"| {it_v} | {m5:.2f} ± {c5:.2f} | {m1:.2f} ± {c1:.2f} |")
        lines.append("")

    md_path = os.path.join(output_dir, "summary_table.md")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"[plot_results] Saved {md_path}")


def main() -> None:
    args = parse_args()
    has_cjk = configure_matplotlib_fonts()

    metrics_dir = os.path.join(args.output_dir, "metrics")
    logs_dir = os.path.join(args.output_dir, "logs")
    figures_dir = ensure_dir(os.path.join(args.output_dir, "figures"))

    plot_fig1_main_comparison(metrics_dir, figures_dir, has_cjk)
    plot_fig2_ablation_shots(metrics_dir, figures_dir, has_cjk)
    plot_fig3_tsne_shift(metrics_dir, figures_dir, has_cjk)
    plot_fig4_hyperparam_sensitivity(metrics_dir, figures_dir, has_cjk)
    plot_fig5_training_curves(logs_dir, figures_dir, has_cjk)
    write_summary_markdown(args.output_dir, metrics_dir)


if __name__ == "__main__":
    main()
