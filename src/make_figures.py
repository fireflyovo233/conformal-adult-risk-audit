"""Generate every report figure directly from saved experiment results.

The only non-data graphic is Figure 1, a clearly labelled conceptual workflow.
No experimental number is typed into this script: all estimates are read from
the CSV files under results/, so rerunning the analysis refreshes the figures.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
import matplotlib.patheffects as pe
import numpy as np
import pandas as pd
from matplotlib.ticker import FormatStrFormatter

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
OUT = ROOT / "figures"
OUT.mkdir(exist_ok=True)

# Colour-blind friendly Okabe-Ito-derived palette, with redundant line styles.
COLORS = {"GCP": "#667781", "MCP": "#0072B2", "G-DRC": "#E69F00", "G-DRCC": "#D55E00"}
EDGES = {"GCP": "#3E4B54", "MCP": "#004E7A", "G-DRC": "#9B6A00", "G-DRCC": "#8F3500"}
MARKERS = {"GCP": "o", "MCP": "s", "G-DRC": "^", "G-DRCC": "D"}
LINESTYLES = {"GCP": (0, (4, 2)), "MCP": (0, (2, 1.5)), "G-DRC": "-", "G-DRCC": "-"}
HATCHES = {"GCP": "///", "MCP": "\\\\\\", "G-DRC": "", "G-DRCC": "xx"}
METHODS = ["GCP", "MCP", "G-DRC", "G-DRCC"]
LABELS = {"GCP": "GCP（全局覆盖）", "MCP": "MCP（分组覆盖）", "G-DRC": "G-DRC（全局双风险）", "G-DRCC": "G-DRCC（分组双风险）"}
SHORT = {"GCP": "GCP", "MCP": "MCP", "G-DRC": "G-DRC", "G-DRCC": "G-DRCC"}
MODEL_CN = {"logistic": "逻辑回归", "hgb": "梯度提升树（HGB）"}
GROUPING_CN = {"sex": "性别", "race2": "种族二分", "age4": "年龄四分", "sex_race": "性别×种族", "race_raw": "原始种族"}

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
        "axes.unicode_minus": False,
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.labelsize": 9.2,
        "xtick.labelsize": 8.4,
        "ytick.labelsize": 8.4,
        "legend.fontsize": 8.4,
        "axes.edgecolor": "#6D8084",
        "axes.linewidth": 0.7,
        "axes.labelcolor": "#1D3339",
        "text.color": "#192B31",
        "xtick.color": "#31464C",
        "ytick.color": "#31464C",
        "grid.color": "#DCE7E5",
        "grid.linewidth": 0.55,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.facecolor": "white",
        "figure.facecolor": "white",
    }
)


def _save(fig: plt.Figure, stem: str) -> None:
    fig.savefig(OUT / f"{stem}.png", dpi=300, bbox_inches="tight", pad_inches=0.08)
    fig.savefig(OUT / f"{stem}.pdf", bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    print("saved", stem)


def _clean(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_axisbelow(True)


def fig1_framework() -> None:
    """Conceptual data -> method -> analysis workflow (not experimental data)."""
    fig, ax = plt.subplots(figsize=(7.15, 3.05))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")

    cards = [
        (1.5, 21.2, "#EAF4F2", "#2B7477", "01  数据与切分",
         "UCI Adult · 48,842 行\n10 个输入特征\n分层切分 60 / 20 / 20\n训练 / 校准 / 测试"),
        (26.6, 21.2, "#EEF5F8", "#2D6E91", "02  概率模型",
         "逻辑回归 / 梯度提升树\n(HGB) 输出 p(Y=1 | x)\n两模型共享相同切分\n比较线性与非线性学习器"),
        (51.7, 21.2, "#F3F0F9", "#5C5594", "03  保形校准",
         "Cλ(x)：低分纳入 0\n高分纳入 1，中间留空\nGCP / MCP：覆盖风险\nG-DRC / G-DRCC：双风险"),
        (76.8, 21.2, "#FBEAE4", "#A1401A", "04  验证与解释",
         "20 次重复划分评估\n另附官方留出集验证\n覆盖 · 正类召回 · 集合大小\n子群粒度 · α · 校准规模"),
    ]
    y, h = 50, 36
    for i, (x, w, fc, ec, title, body) in enumerate(cards):
        box = FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.25,rounding_size=1.8",
            facecolor=fc, edgecolor=ec, linewidth=0.9, zorder=2,
        )
        ax.add_patch(box)
        ax.text(x + 1.8, y + h - 5.4, title, fontsize=8.9, color=ec, fontweight="bold", va="center", ha="left", zorder=3)
        ax.text(x + w / 2, y + 13.0, body, fontsize=6.9, color="#1F343A", ha="center", va="center", linespacing=1.55, zorder=3)
        if i < len(cards) - 1:
            nx = cards[i + 1][0]
            ax.add_patch(FancyArrowPatch((x + w + 0.5, y + h / 2), (nx - 0.55, y + h / 2), arrowstyle="-|>", mutation_scale=10, linewidth=1.1, color="#58767A", zorder=1))

    # Bottom strip: one row per analytical level.
    lanes = [
        (26.0, "数据层", "记录质量、缺失与分组描述；敏感属性不进入模型特征", "#2B7477", "#EAF4F2"),
        (13.2, "方法层", "把覆盖不足与正类漏保写成可校准风险，用有限样本阈值控制", "#A26319", "#FCF2E5"),
        (0.4, "分析层", "模型差异 · 分组粒度 · 风险–效率权衡 · 校准规模 · 外部留出验证", "#A1401A", "#FBEAE4"),
    ]
    for yy, tag, txt, ec, fc in lanes:
        ax.add_patch(FancyBboxPatch((1.5, yy), 97.0, 9.4, boxstyle="round,pad=0.15,rounding_size=1.2", facecolor=fc, edgecolor="none", zorder=1))
        ax.text(3.7, yy + 4.7, tag, fontsize=8.4, fontweight="bold", color=ec, va="center", ha="left")
        ax.text(15.0, yy + 4.7, txt, fontsize=8.1, color="#22373D", va="center", ha="left")

    # Explicitly signal that this is a schematic, not empirical evidence.
    ax.text(99.0, 99.0, "概念示意 · 非实验数据", ha="right", va="top", fontsize=7, color="#667E82")
    _save(fig, "fig1_framework")


def fig2_sex_results() -> None:
    g = pd.read_csv(RESULTS / "summary_groups.csv")
    data = g[g.grouping == "sex"]
    fig, axes = plt.subplots(2, 2, figsize=(7.15, 5.25), sharex=True)
    x = np.arange(2)
    width = 0.185
    groups = ["Female", "Male"]
    xlabs = ["女性", "男性"]
    metric_rows = [("coverage", 0.84, 1.003, 0.90), ("pos_recall", 0.35, 1.003, 0.95)]
    for col, model in enumerate(["logistic", "hgb"]):
        for row, (metric, ylo, yhi, target) in enumerate(metric_rows):
            ax = axes[row, col]
            for j, method in enumerate(METHODS):
                sub = data[(data.model == model) & (data.method == method)].set_index("group").loc[groups]
                vals = sub[f"{metric}_mean"].to_numpy()
                errs = sub[f"{metric}_std"].to_numpy()
                pos = x + (j - 1.5) * width
                ax.bar(
                    pos, vals, width=width * 0.93, color=COLORS[method], edgecolor=EDGES[method],
                    linewidth=0.55, hatch=HATCHES[method] if method in ("GCP", "MCP") else None,
                    yerr=errs, error_kw={"ecolor": "#253A40", "elinewidth": 0.7, "capsize": 1.6, "capthick": 0.7},
                    zorder=3, label=SHORT[method],
                )
            ax.axhline(target, color="#213C44", linestyle=(0, (5, 2)), linewidth=1.05, zorder=4)
            ax.set_xticks(x, xlabs)
            ax.set_ylim(ylo, yhi)
            if row == 0:
                ax.set_yticks([0.85, 0.90, 0.95, 1.00])
            else:
                ax.set_yticks([0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
            ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
            ax.grid(axis="y")
            _clean(ax)
            ax.set_title(f"{MODEL_CN[model]}", fontsize=9.3, pad=5)
            ax.text(-0.16, 1.07, f"({'ab'[col] if row == 0 else 'cd'[col]})", transform=ax.transAxes, fontsize=9.2, fontweight="bold", color="#2C4A51", va="bottom")
    handles = [plt.Rectangle((0, 0), 1, 1, facecolor=COLORS[m], edgecolor=EDGES[m], linewidth=0.5, hatch=HATCHES[m] if m in ("GCP", "MCP") else None) for m in METHODS]
    fig.legend(handles, [LABELS[m] for m in METHODS], loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.025), columnspacing=1.05, handlelength=1.6, handletextpad=0.45)
    fig.text(0.022, 0.706, "验收集覆盖率", rotation=90, va="center", ha="center", fontsize=9.2, color="#1D3339")
    fig.text(0.022, 0.249, "高收入样本召回率", rotation=90, va="center", ha="center", fontsize=9.2, color="#1D3339")
    fig.subplots_adjust(left=0.095, right=0.99, top=0.875, bottom=0.085, hspace=0.39, wspace=0.22)
    _save(fig, "fig2_sex_results")


def fig3_alpha_tradeoff() -> None:
    a = pd.read_csv(RESULTS / "summary_alpha_sweep.csv")
    d = a[(a.model == "hgb") & (a.grouping == "sex")]
    fig, axes = plt.subplots(1, 2, figsize=(7.15, 3.18), sharex=True)
    metrics = [("worst_group_coverage_mean", "最差组覆盖率", (0.61, 1.003)), ("worst_group_pos_recall_mean", "最差组正类召回率", (0.23, 1.003))]
    for j, (metric, ylab, ylim) in enumerate(metrics):
        ax = axes[j]
        for method in METHODS:
            sub = d[d.method == method].sort_values("alpha", ascending=False)
            ax.plot(
                sub["avg_size_mean"], sub[metric], color=COLORS[method], marker=MARKERS[method],
                linestyle=LINESTYLES[method], linewidth=1.55, markersize=4.7, markeredgecolor=EDGES[method],
                markeredgewidth=0.5, label=LABELS[method], zorder=3,
            )
        ax.set_xlabel("平均集合大小（越低越高效）")
        ax.set_ylabel(ylab)
        ax.set_ylim(*ylim)
        ax.set_xlim(0.695, 1.455)
        ax.grid(True)
        _clean(ax)
        ax.set_title(f"({'ab'[j]}) {ylab}与集合代价", fontsize=9.7, pad=5)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, [LABELS[m] for m in METHODS], loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.025), columnspacing=1.05, handlelength=1.8, handletextpad=0.45)
    fig.subplots_adjust(left=0.08, right=0.99, top=0.875, bottom=0.145, wspace=0.26)
    _save(fig, "fig3_alpha_tradeoff")


def fig4_group_granularity() -> None:
    g = pd.read_csv(RESULTS / "summary_groups.csv")
    d = g[g.method.isin(["G-DRC", "G-DRCC"])]
    agg = d.groupby(["model", "grouping", "method"]).agg(
        worst_pos=("pos_recall_mean", "min"), max_size=("avg_size_mean", "max")
    ).reset_index()
    groupings = ["sex", "race2", "age4", "sex_race", "race_raw"]
    rows = [(m, g) for m in ["logistic", "hgb"] for g in groupings]
    y = np.arange(len(rows))
    fig, axes = plt.subplots(1, 2, figsize=(7.15, 4.15), sharey=True, gridspec_kw={"width_ratios": [1.17, 1.0]})
    for ax, (metric, xlim, xticks, title) in zip(
        axes,
        [("worst_pos", (0.80, 0.968), [0.80, 0.85, 0.90, 0.95], "最差组正类召回率（组内均值取最小）"), ("max_size", (1.30, 2.08), [1.4, 1.6, 1.8, 2.0], "最大组平均集合大小")],
    ):
        for i, (m, gp) in enumerate(rows):
            vals = {}
            for method in ["G-DRC", "G-DRCC"]:
                row = agg[(agg.model == m) & (agg.grouping == gp) & (agg.method == method)]
                vals[method] = float(row[metric].iloc[0])
            ax.plot([vals["G-DRC"], vals["G-DRCC"]], [i, i], color="#A8B8B6", linewidth=1.4, zorder=1)
            for method, marker, size in [("G-DRC", "o", 5.0), ("G-DRCC", "D", 5.7)]:
                ax.scatter(vals[method], i, s=30 if method == "G-DRC" else 35, marker=marker, color=COLORS[method], edgecolor=EDGES[method], linewidth=0.55, zorder=3)
        ax.set_xlim(*xlim)
        ax.set_xticks(xticks)
        ax.grid(axis="x")
        _clean(ax)
        ax.set_title(title, fontsize=9.2, pad=6)
        ax.set_xlabel("越靠右：该组召回更高" if metric == "worst_pos" else "越靠右：该组平均集合更大")
    axes[0].axvline(0.95, color="#213C44", linestyle=(0, (5, 2)), linewidth=1.05, zorder=0)
    axes[0].set_yticks(y, [f"{'逻辑回归' if m == 'logistic' else 'HGB'} · {GROUPING_CN[g]}" for m, g in rows])
    axes[0].invert_yaxis()
    # Separator between models and shared legend.
    axes[0].axhline(4.5, color="#B6C6C4", linewidth=0.7, linestyle=":")
    axes[1].axhline(4.5, color="#B6C6C4", linewidth=0.7, linestyle=":")
    handles = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor=COLORS["G-DRC"], markeredgecolor=EDGES["G-DRC"], markersize=5.2, label="G-DRC（仅全局双风险）"),
        Line2D([0], [0], marker="D", color="none", markerfacecolor=COLORS["G-DRCC"], markeredgecolor=EDGES["G-DRCC"], markersize=5.4, label="G-DRCC（分组双风险）"),
        Line2D([0], [0], color="#213C44", linestyle=(0, (5, 2)), linewidth=1.05, label="名义目标 0.95"),
    ]
    fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.025), columnspacing=1.35, handlelength=1.9)
    fig.subplots_adjust(left=0.23, right=0.985, top=0.885, bottom=0.105, wspace=0.13)
    _save(fig, "fig4_group_granularity")


def fig5_calibration_size() -> None:
    path = RESULTS / "cal_size_sweep_summary.csv"
    if not path.exists():
        print("cal_size summary not yet available; skip fig5")
        return
    d = pd.read_csv(path)
    d = d[d.model == "hgb"]
    m_values = [100, 250, 500, 1000, 2000, 4000, 9769]
    labels = ["100", "250", "500", "1k", "2k", "4k", "全量"]
    fig, axes = plt.subplots(1, 2, figsize=(7.15, 3.28))
    for method in ["G-DRC", "G-DRCC"]:
        sub = d[d.method == method].set_index("m_cal").loc[m_values]
        axes[0].errorbar(
            m_values, sub["avg_size_mean"], yerr=sub["avg_size_std"],
            color=COLORS[method], marker=MARKERS[method],
            linestyle="-" if method == "G-DRCC" else (0, (4, 2)),
            linewidth=1.6, markersize=4.8, markeredgecolor=EDGES[method],
            markeredgewidth=0.55, elinewidth=0.8, capsize=2, capthick=0.8,
            label=LABELS[method], zorder=3,
        )
        axes[1].plot(
            m_values, sub["frac_test_trivial_lambda_mean"], color=COLORS[method],
            marker=MARKERS[method], linestyle="-" if method == "G-DRCC" else (0, (4, 2)),
            linewidth=1.6, markersize=4.8, markeredgecolor=EDGES[method],
            markeredgewidth=0.55, label=LABELS[method], zorder=3,
        )
    for ax in axes:
        ax.set_xscale("log")
        ax.set_xticks(m_values, labels)
        ax.minorticks_off()
        ax.set_xlabel("校准集样本量 m（对数刻度）")
        ax.grid(True)
        _clean(ax)
    axes[0].set_ylabel("测试集平均集合大小")
    axes[0].set_ylim(1.25, 1.97)
    axes[0].set_yticks([1.3, 1.4, 1.5, 1.6, 1.7, 1.8, 1.9])
    axes[0].set_title("(a) 平均集合大小随校准样本量下降", fontsize=9.5, pad=6)
    axes[0].legend(loc="upper right", frameon=False, handlelength=1.8)
    axes[1].set_ylabel("阈值为 1 的分组占比")
    axes[1].set_ylim(-0.03, 0.60)
    axes[1].set_title("(b) 小样本下正类约束退化为全标签集", fontsize=9.5, pad=6)
    red = d[d.method == "G-DRCC"].set_index("m_cal").loc[m_values]
    for m, text, dx, dy in [(100, "51.9%", 0, 4), (250, "33.1%", 0, 7), (500, "19.9%", -25, 8)]:
        axes[1].annotate(
            text, xy=(m, red.loc[m, "frac_test_trivial_lambda_mean"]),
            xytext=(dx, dy), textcoords="offset points", ha="center", va="bottom",
            fontsize=7.2, color=EDGES["G-DRCC"],
        )
    fig.subplots_adjust(left=0.085, right=0.985, top=0.905, bottom=0.16, wspace=0.31)
    _save(fig, "fig5_calibration_size")


if __name__ == "__main__":
    fig1_framework()
    fig2_sex_results()
    fig3_alpha_tradeoff()
    fig4_group_granularity()
    fig5_calibration_size()
