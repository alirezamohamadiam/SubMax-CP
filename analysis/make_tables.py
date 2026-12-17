"""Reproduce the tables of the paper from the Run 10 outputs.

    python analysis/make_tables.py --results <folder with run10_ciciomt/, run10_ciciot/, run10_edge/> --out tables/

Writes CSV files and a Markdown summary (tables.md):
  table3_classification.csv   family / sub-type accuracy and macro-F1 (Table 3)
  table4_main.csv             main comparison at alpha = 0.05, LAC, test-side calibration (Table 4)
  robustness_share.csv        share of the 72 settings per dataset meeting the target (Fig. 5a)
  alpha_sweep.csv             worst sub-type coverage and escalation vs alpha (Fig. 4)
  calibration_designs.csv     training-side vs test-side calibration (Fig. 5c)
  aps_vs_lac.csv              LAC vs APS score at alpha = 0.05
"""
import argparse
import os

import pandas as pd

from common import DATASETS, MAIN_DESIGN, METHOD_NAMES, METHOD_ORDER, classifier_means, load


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", required=True)
    ap.add_argument("--out", default="tables")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    R, S, K = load(a.results)
    md = []

    # Table 3
    t3 = K.groupby(["dataset", "classifier"])[["family_acc", "family_macroF1", "label_acc", "label_macroF1"]].agg(["mean", "std"]).round(3)
    t3.columns = [f"{m}_{s}" for m, s in t3.columns]
    t3 = t3.reset_index()
    t3.to_csv(os.path.join(a.out, "table3_classification.csv"), index=False)
    md += ["## Table 3 - classification performance (mean, std over seeds)", "", t3.to_markdown(index=False), ""]

    # Table 4
    cm = classifier_means(R)
    g = cm.drop(columns="classifier").groupby(["dataset", "method"])
    t4 = g.mean().join(g[["min_subtype_cov_sufficient", "escalation"]].agg(["min", "max"]).set_axis(
        ["worst_min", "worst_max", "esc_min", "esc_max"], axis=1)).reset_index()
    t4["method"] = pd.Categorical(t4.method, METHOD_ORDER, ordered=True)
    t4 = t4.sort_values(["dataset", "method"])
    t4.insert(2, "method_name", t4.method.map(METHOD_NAMES))
    t4.round(4).to_csv(os.path.join(a.out, "table4_main.csv"), index=False)
    show = t4[["dataset", "method_name", "coverage", "min_subtype_cov_sufficient", "n_subtypes_below_090", "escalation", "empty", "ambiguous"]].copy()
    show["dataset"] = show.dataset.map(DATASETS)
    md += ["## Table 4 - main comparison (alpha = 0.05, LAC, test-side calibration)", "", show.round(3).to_markdown(index=False), ""]

    # robustness share (Fig. 5a)
    rob = R[R.main & (R.design == MAIN_DESIGN)].pivot_table(index="method", columns="dataset", values="meets_target")
    rob = rob.reindex([m for m in METHOD_ORDER if m in rob.index]).rename(index=METHOD_NAMES, columns=DATASETS)
    (100 * rob).round(1).to_csv(os.path.join(a.out, "robustness_share.csv"))
    md += ["## Share of settings meeting the target (%, 3 classifiers x 2 scores x 4 alpha x 3 seeds)", "", (100 * rob).round(1).to_markdown(), ""]

    # alpha sweep (Fig. 4)
    A = R[R.main & (R.design == MAIN_DESIGN) & (R.score == "LAC")].groupby(["dataset", "method", "alpha"])[
        ["min_subtype_cov_sufficient", "escalation"]].mean().reset_index()
    A.round(4).to_csv(os.path.join(a.out, "alpha_sweep.csv"), index=False)

    # calibration designs (Fig. 5c)
    T = R[R.main & (R.score == "LAC") & (R.alpha == 0.05)].groupby(["dataset", "design", "method"])[
        ["coverage", "min_subtype_cov_sufficient", "escalation", "empty", "ambiguous"]].mean().reset_index()
    T.round(4).to_csv(os.path.join(a.out, "calibration_designs.csv"), index=False)

    # APS vs LAC
    AP = R[R.main & (R.design == MAIN_DESIGN) & (R.alpha == 0.05)].groupby(["dataset", "score", "method"])[
        ["min_subtype_cov_sufficient", "escalation"]].mean().reset_index()
    AP.round(4).to_csv(os.path.join(a.out, "aps_vs_lac.csv"), index=False)

    with open(os.path.join(a.out, "tables.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(md))
    print(f"tables written to {a.out}/")


if __name__ == "__main__":
    main()
