"""Quickstart: hidden sub-type failure and how SubMax-CP fixes it (synthetic data, < 1 s).

    python examples/quickstart.py

Family 1 ("Recon") mixes an abundant, easy sub-type (port scan) with two rarer, harder ones
(ping sweep, vulnerability scan). Family-level Mondrian CP meets its 95% target on average but
misses the hard sub-types; SubMax-CP covers every sub-type at a small extra escalation cost.
"""
import numpy as np

from submaxcp import FamilyMondrianCP, SubMaxCP, coverage_report

FAMILIES = ["Benign", "Recon"]
SUBTYPES = {  # name: (family index, mean confidence in the true family, share of traffic)
    "benign": (0, 0.93, 0.55),
    "port_scan": (1, 0.95, 0.38),
    "ping_sweep": (1, 0.55, 0.04),
    "vuln_scan": (1, 0.62, 0.03),
}


def simulate(n, seed):
    rng = np.random.default_rng(seed)
    names = list(SUBTYPES)
    sub = rng.choice(names, size=n, p=[SUBTYPES[s][2] for s in names])
    fam = np.array([SUBTYPES[s][0] for s in sub])
    conf = np.clip(rng.normal([SUBTYPES[s][1] for s in sub], 0.12), 0.01, 0.99)
    proba = np.zeros((n, 2))
    proba[np.arange(n), fam] = conf
    proba[np.arange(n), 1 - fam] = 1 - conf
    return proba, fam, sub


proba_cal, fam_cal, sub_cal = simulate(20_000, seed=0)   # labelled calibration sample
proba_new, fam_new, sub_new = simulate(80_000, seed=1)   # new traffic

methods = {
    "Family-Mondrian CP (standard)": FamilyMondrianCP(alpha=0.05).fit(proba_cal, fam_cal),
    "SubMax-CP (ours)": SubMaxCP(alpha=0.05).fit(proba_cal, fam_cal, sub_cal),
}
print(f"{'':32s}" + "".join(f"{s:>12s}" for s in SUBTYPES) + f"{'escalated':>12s}")
for name, cp in methods.items():
    rep = coverage_report(cp.predict_set(proba_new), fam_new, sub_new)
    print(f"{name:32s}" + "".join(f"{rep['per_subtype'][s]:12.3f}" for s in SUBTYPES) + f"{rep['escalation']:12.1%}")

cp = methods["SubMax-CP (ours)"]
for g, src in cp.threshold_source_.items():
    print(f"threshold of family {FAMILIES[g]!r} is set by sub-type {src!r}: tau = {cp.thresholds_[g]:.3f}")
