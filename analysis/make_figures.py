"""Reproduce Figures 1-5 of the paper.

    python analysis/make_figures.py --results <folder with run10_ciciomt/, run10_ciciot/, run10_edge/> --out figures/

Fig. 1 is the method schematic (no data). Figs. 2-5 are drawn from the Run 10 outputs:
  fig2_subtype_coverage.png  per-sub-type coverage at alpha = 0.05 (CICIoMT2024, Edge-IIoTset)
  fig3_tradeoff.png          worst sub-type coverage vs escalation, per classifier
  fig4_alpha_sweep.png       worst sub-type coverage and escalation vs alpha
  fig5_robustness.png        settings meeting the target, escalation anatomy, calibration designs
"""
import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch  # noqa: E402

from common import DATASETS, MAIN_DESIGN, classifier_means, half_up_percent, load, subtype_means  # noqa: E402

OURS = "#1F4E9C"
TARGET = "#B5562A"
COL = {"M1_family": "#8A8A8A", "Clustered_family": "#E69F00", "Clustered_label": "#CC79A7",
       "M3_label_model": "#009E73", "M2_pooled": OURS}
NAME = {"M1_family": "Family-Mondrian CP (standard)", "Clustered_family": "Clustered CP (Ding et al., 2023)",
        "Clustered_label": "Clustered CP, sub-type model", "M3_label_model": "Sub-type-model Mondrian CP",
        "M2_pooled": "SubMax-CP (ours)"}
SHORT = {"M1_family": "Family-Mondrian", "Clustered_family": "Clustered CP", "Clustered_label": "Clustered CP\n(sub-type model)",
         "M3_label_model": "Sub-type-model\nMondrian", "M2_pooled": "SubMax-CP (ours)"}
MARK = {"lgbm": "o", "et": "s", "mlp": "^"}
CLF = {"lgbm": "LightGBM", "et": "ExtraTrees", "mlp": "MLP"}


def style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 8, "legend.frameon": False,
        "axes.spines.top": False, "axes.spines.right": False, "axes.titlelocation": "left",
        "xtick.direction": "out", "ytick.direction": "out", "savefig.dpi": 400, "savefig.bbox": "tight",
    })


def letter(ax, s, dx=-0.18, dy=1.02):
    ax.text(dx, dy, s, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom", ha="left")


# ----------------------------------------------------------------------------- Fig. 1
def fig1(path):
    fig = plt.figure(figsize=(6.5, 5.0))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 100); ax.set_ylim(0, 80); ax.axis("off")
    FS = 7.1

    def box(x, y, w, h, txt, fc="#FFFFFF", ec="#404040", color="black", fs=FS):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2", fc=fc, ec=ec, lw=0.9))
        ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=fs, color=color, linespacing=1.3)

    def diamond(cx, cy, w, h, txt):
        ax.add_patch(plt.Polygon([(cx, cy + h / 2), (cx + w / 2, cy), (cx, cy - h / 2), (cx - w / 2, cy)], closed=True,
                                 fc="#FFF8E7", ec="#B07D10", lw=0.9))
        ax.text(cx, cy, txt, ha="center", va="center", fontsize=7, linespacing=1.2)

    def arr(p0, p1, color="#303030"):
        ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=8, lw=0.9, color=color, shrinkA=0, shrinkB=0))

    def lab(x, y, t, ha="center"):
        ax.text(x, y, t, fontsize=7, style="italic", ha=ha, va="center")

    ax.add_patch(FancyBboxPatch((1, 29), 98, 50, boxstyle="round,pad=0,rounding_size=1.5", fc="#F3F6FB", ec="#C9D3E6", lw=0.8))
    ax.add_patch(FancyBboxPatch((1, 1), 98, 26, boxstyle="round,pad=0,rounding_size=1.5", fc="#F4F8F1", ec="#CFDDC5", lw=0.8))
    ax.text(3, 76.5, "A   Offline calibration (once per deployment; requires sub-type labels)", fontsize=8.5, fontweight="bold", color=OURS, va="center")
    ax.text(3, 24.5, "B   Online triage (per flow)", fontsize=8.5, fontweight="bold", color="#3C6E2F", va="center")
    ax.text(97, 24.5, "family classifier only; no sub-type inference", fontsize=7.2, color="#3C6E2F", va="center", ha="right", style="italic")
    box(3, 61, 19, 11, "Labelled calibration\nset $(x_i,\\,g_i,\\,s_i)$\nfamily $g$, sub-type $s$")
    box(26, 61, 17, 11, "Family classifier\n$\\hat p(g\\mid x)$\n(trained separately)")
    box(47, 61, 22, 11, "Score of the true family\n(LAC non-conformity)\n$S_i = 1-\\hat p(g(s_i)\\mid x_i)$")
    box(73, 61, 24, 11, "Partition by sub-type\n$\\mathcal{S}_s=\\{S_i : s_i=s\\}$\n$n_s=|\\mathcal{S}_s|$")
    arr((22.8, 66.5), (25.2, 66.5)); arr((43.8, 66.5), (46.2, 66.5)); arr((69.8, 66.5), (72.2, 66.5))
    diamond(85, 51.5, 22, 9, "$n_s \\geq n_{\\min}$ ?\n$n_{\\min}=\\lceil (1-\\alpha)/\\alpha \\rceil$")
    arr((85, 60.2), (85, 56.2))
    box(53, 46, 18, 11, "Sub-type quantile\n$q_s=S_{(\\lceil (n_s+1)(1-\\alpha)\\rceil)}$\nwithin $\\mathcal{S}_s$", fc="#E8EEF8", ec=OURS)
    arr((73.8, 51.5), (71.8, 51.5)); lab(72.9, 53.6, "yes")
    box(73, 31.5, 24, 11, "Pool rare sub-types\nof the same family\n$\\rightarrow q_{\\mathrm{pool}}(g)$", fc="#E8EEF8", ec=OURS)
    arr((85, 46.8), (85, 43.3)); lab(86.3, 45.0, "no", ha="left")
    box(21, 40, 28, 11, "Family threshold = most\npermissive sub-type threshold\n$\\tau_g=\\max_{s\\,\\in\\, g}\\,\\{q_s,\\ q_{\\mathrm{pool}}(g)\\}$",
        fc=OURS, ec=OURS, color="white", fs=7.2)
    arr((52.2, 49.0), (49.8, 47.5)); arr((72.2, 38.5), (49.8, 43.0))
    box(3, 40, 14, 11, "Threshold table\n$\\{\\tau_g\\}_{g\\in\\mathcal{G}}$")
    arr((20.2, 45.5), (17.8, 45.5))
    ax.text(48, 35.4, "Guarantee: $\\mathbb{P}\\{g(s)\\in C(X)\\mid s\\}\\geq 1-\\alpha$ whenever $n_s\\geq n_{\\min}$", fontsize=7.1, ha="center", va="center", color=OURS)
    box(3, 8, 14, 11, "Incoming\nflow $x$")
    box(21, 8, 17, 11, "Family classifier\n$\\hat p(g\\mid x)$, all $g$")
    box(42, 8, 23, 11, "Prediction set\n$C(x)=\\{g:1-\\hat p(g\\mid x)\\leq\\tau_g\\}$", fc="#E8EEF8", ec=OURS)
    diamond(73.5, 13.5, 11, 10, "$|C(x)|=1$ ?")
    box(82, 15.8, 16, 6.5, "Automated response\n(single family)", fc="#EAF3E3", ec="#3C6E2F")
    box(82, 4.0, 16, 7.5, "Escalate to analyst\n(empty set or\n$\\geq 2$ families)", fc="#FBEDE6", ec=TARGET)
    arr((17.8, 13.5), (20.2, 13.5)); arr((38.8, 13.5), (41.2, 13.5)); arr((65.8, 13.5), (68.0, 13.5))
    arr((79.0, 15.5), (81.2, 18.5)); lab(79.0, 19.6, "yes")
    arr((79.0, 11.5), (81.2, 8.5)); lab(79.0, 7.2, "no")
    ax.plot([10, 10, 53.5], [39.2, 31.2, 31.2], color=OURS, lw=1.0, zorder=2)
    arr((53.5, 31.2), (53.5, 19.8), color=OURS)
    ax.text(11.0, 35.2, "thresholds $\\tau_g$", fontsize=7, color=OURS, style="italic", ha="left", va="center")
    fig.savefig(path, bbox_inches=None); plt.close(fig)


# ----------------------------------------------------------------------------- Fig. 2
def fig2(S, path):
    P = subtype_means(S)
    pretty = lambda s: s.replace("_", " ").replace("Recon VulScan", "VulScan").replace("benign", "Benign")
    fig, axs = plt.subplots(1, 2, figsize=(6.3, 4.6), gridspec_kw=dict(wspace=0.85))
    for ax, (d, title) in zip(axs, [("ciciomt", "CICIoMT2024: 18 sub-types"), ("edge", "Edge-IIoTset: 14 sub-types")]):
        q = P[P.dataset == d].sort_values(["family", "M1_family"], ascending=[True, False]).reset_index(drop=True)
        y = np.arange(len(q))[::-1]
        for i, r in q.iterrows():
            ax.plot([r.M1_family, r.M2_pooled], [y[i], y[i]], color="#C8C8C8", lw=1.0, zorder=1)
        rare = q.n_cal < 19
        for m, mk, sz in [("M1_family", "o", 22), ("Clustered_family", "D", 14), ("M2_pooled", "o", 26)]:
            ax.scatter(q.loc[~rare, m], y[~rare], marker=mk, s=sz, color=COL[m], zorder=3, lw=0)
            ax.scatter(q.loc[rare, m], y[rare], marker=mk, s=sz, facecolor="white", edgecolor=COL[m], lw=0.9, zorder=3)
        ax.axvline(0.95, color=TARGET, lw=0.8, ls=(0, (3, 2)), zorder=0)
        ax.set_yticks(y); ax.set_yticklabels([pretty(s) for s in q.subtype]); ax.tick_params(axis="y", length=0)
        fams, start = q.family.values, 0
        for j in range(1, len(q) + 1):
            if j == len(q) or fams[j] != fams[start]:
                if j < len(q):
                    ax.axhline(y[j] + 0.5, color="#E3E3E3", lw=0.6, zorder=0)
                lbl = pretty(fams[start]).replace("InfoGathering", "Info.\ngathering").replace("DoS DDoS", "DoS/\nDDoS")
                ax.text(1.03, (y[start] + y[j - 1]) / 2, lbl, transform=ax.get_yaxis_transform(), fontsize=7, color="#666666", va="center", ha="left")
                start = j
        ax.set_xlim(-0.03, 1.03); ax.set_ylim(-0.7, len(q) - 0.3)
        ax.set_xlabel("Coverage of the true family"); ax.set_title(title)
    letter(axs[0], "a", dx=-0.62); letter(axs[1], "b", dx=-0.62)
    h = [Line2D([], [], marker="o", ls="", color=COL["M1_family"], ms=5), Line2D([], [], marker="D", ls="", color=COL["Clustered_family"], ms=4),
         Line2D([], [], marker="o", ls="", color=OURS, ms=5.5), Line2D([], [], marker="o", ls="", mfc="white", mec="#555555", ms=5),
         Line2D([], [], color=TARGET, lw=0.8, ls=(0, (3, 2)))]
    fig.legend(h, [NAME["M1_family"], NAME["Clustered_family"], NAME["M2_pooled"], "fewer than 19 calibration rows", "target coverage 1 − α = 0.95"],
               loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.11), handletextpad=0.3, columnspacing=1.5)
    fig.savefig(path); plt.close(fig)


# ----------------------------------------------------------------------------- Fig. 3
def fig3(R, path):
    cm = classifier_means(R)
    meths = ["M1_family", "Clustered_family", "Clustered_label", "M3_label_model", "M2_pooled"]
    fig, axs = plt.subplots(1, 3, figsize=(6.5, 2.75), sharey=True, gridspec_kw=dict(wspace=0.08))
    for ax, d in zip(axs, DATASETS):
        ax.axhspan(0.94, 1.0, color="#E8EEF8", zorder=0, lw=0); ax.axhline(0.95, color=TARGET, lw=0.7, ls=(0, (3, 2)), zorder=1)
        for _, r in cm[(cm.dataset == d) & cm.method.isin(meths)].iterrows():
            ours = r.method == "M2_pooled"
            ax.scatter(max(r.escalation, 0.004), r.min_subtype_cov_sufficient, marker=MARK[r.classifier], s=30 if ours else 20,
                       color=COL[r.method], edgecolor="white", lw=0.4, zorder=4 if ours else 3)
        ax.set_xscale("log"); ax.set_xlim(0.003, 1.6); ax.set_xticks([0.01, 0.1, 1]); ax.set_xticklabels(["1%", "10%", "100%"])
        ax.set_title(DATASETS[d]); ax.set_xlabel("Flows escalated"); ax.set_ylim(-0.04, 1.04)
    axs[0].set_ylabel("Worst sub-type coverage")
    letter(axs[0], "a", dx=-0.32); letter(axs[1], "b", dx=-0.08); letter(axs[2], "c", dx=-0.08)
    axs[0].text(0.03, 0.03, "↑ upper left = better", transform=axs[0].transAxes, fontsize=8, color="#888888")
    h = [Line2D([], [], marker="o", ls="", color=COL[m], ms=5) for m in meths] + [Line2D([], [], marker=MARK[c], ls="", color="#555555", ms=4.5) for c in MARK]
    fig.legend(h, [NAME[m] for m in meths] + [CLF[c] for c in MARK], loc="upper center", ncol=4, bbox_to_anchor=(0.5, -0.05),
               fontsize=7.5, handletextpad=0.2, columnspacing=1.0)
    fig.savefig(path); plt.close(fig)


# ----------------------------------------------------------------------------- Fig. 4
def fig4(R, path):
    m4 = ["M1_family", "Clustered_family", "M3_label_model", "M2_pooled"]
    A = R[R.main & (R.design == MAIN_DESIGN) & (R.score == "LAC") & R.method.isin(m4)].groupby(["dataset", "method", "alpha"])[
        ["min_subtype_cov_sufficient", "escalation"]].mean().reset_index()
    al = np.array([0.01, 0.025, 0.05, 0.10])
    fig, axs = plt.subplots(2, 3, figsize=(6.5, 4.3), sharex=True, sharey="row", gridspec_kw=dict(wspace=0.08, hspace=0.18))
    for j, d in enumerate(DATASETS):
        for m in m4:
            q = A[(A.dataset == d) & (A.method == m)].sort_values("alpha")
            kw = dict(color=COL[m], lw=1.8 if m == "M2_pooled" else 1.1, marker="o", ms=4 if m == "M2_pooled" else 3, zorder=4 if m == "M2_pooled" else 3)
            axs[0, j].plot(q.alpha, q.min_subtype_cov_sufficient, **kw); axs[1, j].plot(q.alpha, q.escalation * 100, **kw)
        axs[0, j].plot(al, 1 - al, color=TARGET, lw=0.8, ls=(0, (3, 2)), zorder=2)
        axs[0, j].set_title(DATASETS[d]); axs[1, j].set_xscale("log"); axs[1, j].set_xticks(al)
        axs[1, j].set_xticklabels(["0.01", "0.025", "0.05", "0.10"]); axs[1, j].minorticks_off(); axs[1, j].set_xlabel("Miscoverage level α")
        axs[0, j].set_ylim(-0.03, 1.03); axs[1, j].set_ylim(-3, 103)
    axs[0, 0].set_ylabel("Worst sub-type\ncoverage"); axs[1, 0].set_ylabel("Flows escalated (%)")
    for k, (i, j) in enumerate([(0, 0), (0, 1), (0, 2), (1, 0), (1, 1), (1, 2)]):
        letter(axs[i, j], "abcdef"[k], dx=-0.3 if j == 0 else -0.08)
    hh = [Line2D([], [], color=COL[m], lw=1.8 if m == "M2_pooled" else 1.1, marker="o", ms=3.5) for m in m4] + [Line2D([], [], color=TARGET, lw=0.8, ls=(0, (3, 2)))]
    fig.legend(hh, [NAME[m] for m in m4] + ["target 1 − α"], loc="upper center", ncol=3, bbox_to_anchor=(0.5, 0.0), fontsize=7.5, handletextpad=0.3, columnspacing=1.2)
    fig.savefig(path); plt.close(fig)


# ----------------------------------------------------------------------------- Fig. 5
def fig5(R, path):
    mh = ["M1_family", "Clustered_family", "Clustered_label", "M3_label_model", "M2_pooled"]
    rob = R[R.main & (R.design == MAIN_DESIGN)].pivot_table(index="method", columns="dataset", values="meets_target").reindex(mh)[list(DATASETS)]
    M = rob.values * 100
    D5 = R[R.main & (R.design == MAIN_DESIGN) & (R.score == "LAC") & (R.alpha == 0.05) & R.method.isin(["M1_family", "M2_pooled"])].groupby(
        ["dataset", "method"])[["empty", "ambiguous"]].mean() * 100
    T = R[R.main & (R.score == "LAC") & (R.alpha == 0.05)].groupby(["dataset", "design", "method"]).min_subtype_cov_sufficient.mean()
    fig = plt.figure(figsize=(6.5, 5.6))
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.05], width_ratios=[1.05, 1], hspace=0.55, wspace=0.55)
    ax = fig.add_subplot(gs[0, 0])
    ax.imshow(M, cmap="Blues", vmin=0, vmax=100, aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, f"{half_up_percent(M[i, j] / 100)}%", ha="center", va="center", fontsize=7.5,
                    color="white" if M[i, j] > 60 else "black", fontweight="bold" if mh[i] == "M2_pooled" else "normal")
    ax.set_xticks(range(3)); ax.set_xticklabels(list(DATASETS.values()), rotation=20, ha="right")
    ax.set_yticks(range(len(mh))); ax.set_yticklabels([SHORT[m] for m in mh]); ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title("Settings meeting the target")
    ax2 = fig.add_subplot(gs[0, 1])
    for j, d in enumerate(DATASETS):
        for mm, off in [("M1_family", -0.2), ("M2_pooled", 0.2)]:
            e, a = D5.loc[(d, mm)]
            ax2.bar(j + off, e, width=0.36, color=COL[mm], alpha=0.35, lw=0); ax2.bar(j + off, a, bottom=e, width=0.36, color=COL[mm], lw=0)
    ax2.set_xticks(range(3)); ax2.set_xticklabels(list(DATASETS.values()), rotation=20, ha="right")
    ax2.set_ylabel("Flows escalated (%)"); ax2.set_title("What the escalations are"); ax2.set_ylim(0, 30)
    ax2.legend([Patch(color=COL["M1_family"]), Patch(color=OURS), Patch(color="#999999", alpha=0.35), Patch(color="#999999")],
               ["Family-Mondrian", "SubMax-CP (ours)", "light: empty set", "dark: ≥ 2 families"], fontsize=7, loc="upper left", ncol=2, handlelength=1.0, columnspacing=0.8)
    ax3 = fig.add_subplot(gs[1, :])
    m3, w = ["M1_family", "Clustered_family", "M3_label_model", "M2_pooled"], 0.18
    for k, mm in enumerate(m3):
        for j, d in enumerate(DATASETS):
            tr, te, x = T.loc[(d, "train_cal", mm)], T.loc[(d, MAIN_DESIGN, mm)], j + (k - 1.5) * w
            ax3.plot([x, x], [tr, te], color="#CFCFCF", lw=0.9, zorder=1)
            ax3.scatter(x, te, s=26, facecolor="white", edgecolor=COL[mm], lw=1.0, zorder=3)
            ax3.scatter(x, tr, s=30, color=COL[mm], zorder=4)
    ax3.axhline(0.95, color=TARGET, lw=0.7, ls=(0, (3, 2)))
    ax3.set_xticks(range(3)); ax3.set_xticklabels(list(DATASETS.values())); ax3.set_xlim(-0.55, 2.55); ax3.set_ylim(0, 1.03)
    ax3.set_ylabel("Worst sub-type coverage"); ax3.set_title("Calibration on training-side data (filled) vs test-side data (open)")
    ax3.legend([Line2D([], [], marker="o", ls="", color=COL[m], ms=5) for m in m3], [SHORT[m].replace("\n", " ") for m in m3],
               fontsize=7, ncol=4, loc="lower center", bbox_to_anchor=(0.5, -0.33))
    ax3.text(0, 0.30, "train/test shift\n(test files captured last)", fontsize=7, color="#666666", ha="center")
    letter(ax, "a", dx=-0.62); letter(ax2, "b", dx=-0.3); letter(ax3, "c", dx=-0.09)
    fig.savefig(path); plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", required=True, help="folder holding run10_ciciomt/, run10_ciciot/, run10_edge/")
    ap.add_argument("--out", default="figures")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    style()
    fig1(os.path.join(a.out, "fig1_flowchart.png"))
    R, S, _ = load(a.results)
    fig2(S, os.path.join(a.out, "fig2_subtype_coverage.png"))
    fig3(R, os.path.join(a.out, "fig3_tradeoff.png"))
    fig4(R, os.path.join(a.out, "fig4_alpha_sweep.png"))
    fig5(R, os.path.join(a.out, "fig5_robustness.png"))
    print(f"figures written to {a.out}/")


if __name__ == "__main__":
    main()
