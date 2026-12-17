"""Load and summarise the Run 10 outputs (run10_<dataset>/ folders written by experiments/run10_robustness.py)."""
import glob
import os

import numpy as np
import pandas as pd

DATASETS = {"ciciomt": "CICIoMT2024", "ciciot": "CICIoT2023", "edge": "Edge-IIoTset"}
METHOD_NAMES = {
    "marginal": "Marginal CP",
    "M1_family": "Family-Mondrian CP",
    "Clustered_family": "Clustered CP (family model)",
    "Clustered_label": "Clustered CP (sub-type model)",
    "M3_label_model": "Sub-type-model Mondrian CP",
    "M2_subtype_max": "SubMax-CP without pooling",
    "M2_pooled": "SubMax-CP (ours)",
}
METHOD_ORDER = list(METHOD_NAMES)
MAIN_DESIGN = "random_test_cal_20"


def _main_grouping(df):
    """DDoS and DoS merged for the two CIC datasets; plain families for Edge-IIoTset (Section 5.2)."""
    return ((df.dataset != "edge") & (df.grouping == "merged")) | ((df.dataset == "edge") & (df.grouping == "family"))


def load(results_dir):
    """Return (methods, subtypes, classification) DataFrames from a folder holding run10_<dataset>/ subfolders."""
    def cat(pattern, add_dataset=False):
        parts = []
        for f in sorted(glob.glob(os.path.join(results_dir, "run10_*", pattern))):
            d = pd.read_csv(f)
            if add_dataset:
                d["dataset"] = os.path.basename(os.path.dirname(f)).replace("run10_", "")
            parts.append(d)
        if not parts:
            raise FileNotFoundError(f"no run10_*/{pattern} under {results_dir}")
        return pd.concat(parts, ignore_index=True)

    R = cat("run10_methods_raw.csv")
    S = cat("run10_subtype_cov_raw.csv", add_dataset=True)
    K = cat("run10_classification.csv")
    for d in (R, S):
        d["main"] = _main_grouping(d)
    R["ambiguous"] = R["escalation"] - R["empty"]
    R["meets_target"] = R.min_subtype_cov_sufficient >= (1 - R.alpha) - 0.01
    return R, S, K


def classifier_means(R, alpha=0.05, score="LAC", design=MAIN_DESIGN):
    """Mean over seeds for each dataset x method x classifier (main grouping)."""
    m = R[R.main & (R.design == design) & (R.score == score) & (R.alpha == alpha)]
    cols = ["coverage", "min_subtype_cov_sufficient", "n_subtypes_below_090", "escalation", "empty", "ambiguous", "errors_caught"]
    return m.groupby(["dataset", "method", "classifier"])[cols].mean().reset_index()


def subtype_means(S, alpha=0.05, score="LAC", design=MAIN_DESIGN, methods=("M1_family", "Clustered_family", "M2_pooled")):
    """Per-sub-type coverage averaged over classifiers and seeds, one column per method."""
    sel = S[S.main & (S.design == design) & (S.score == score) & (S.alpha == alpha) & S.method.isin(methods)]
    cov = sel.pivot_table(index=["dataset", "family", "subtype"], columns="method", values="coverage", aggfunc="mean")
    ncal = sel.groupby(["dataset", "family", "subtype"]).n_cal.mean().rename("n_cal")
    return cov.join(ncal).reset_index()


def half_up_percent(x):
    return int(np.floor(100 * x + 0.5 + 1e-9))
