"""Tests for the submaxcp package.

1. Equivalence: the package gives exactly the thresholds of the experiment code
   (``q_submax`` and ``q_family`` in experiments/run10_robustness.py), which produced the paper's numbers.
2. Validity: on synthetic hierarchical data, SubMax-CP covers every sufficiently sampled sub-type
   at about 1 - alpha, while family-level Mondrian CP hides an under-covered sub-type.

Run with:  python -m pytest tests -q
"""
import ast
import pathlib

import numpy as np
import pytest

from submaxcp import FamilyMondrianCP, SubMaxCP, conformal_quantile, coverage_report, n_min

ROOT = pathlib.Path(__file__).resolve().parents[1]
RUN10 = ROOT / "experiments" / "run10_robustness.py"


def _load_run10_functions():
    """Extract the calibration functions from run10_robustness.py without running its data loading."""
    tree = ast.parse(RUN10.read_text(encoding="utf-8"))
    wanted = {"nmin_of", "cpq", "q_marginal", "q_family", "q_submax"}
    nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in wanted]
    eps = [n for n in tree.body if isinstance(n, ast.Assign) and any(getattr(t, "id", "") == "EPS" for t in n.targets)]
    mod = ast.Module(body=eps + nodes, type_ignores=[])
    ns = {"np": np}
    exec(compile(mod, str(RUN10), "exec"), ns)
    return ns


def _synthetic(n_per_sub, seed=0, hard=("R2",)):
    """Two families; family 1 has an easy abundant sub-type and hard (less confident) ones."""
    rng = np.random.default_rng(seed)
    spec = {"A1": (0, 0.9), "A2": (0, 0.85), "R1": (1, 0.95), "R2": (1, 0.55), "R3": (1, 0.6)}
    fam, sub, conf = [], [], []
    for s, n in n_per_sub.items():
        g, mu = spec[s]
        fam += [g] * n
        sub += [s] * n
        conf.append(np.clip(rng.normal(mu, 0.12, n), 0.01, 0.99))
    conf = np.concatenate(conf)
    fam = np.array(fam)
    proba = np.zeros((len(fam), 2))
    proba[np.arange(len(fam)), fam] = conf
    proba[np.arange(len(fam)), 1 - fam] = 1 - conf
    return proba, fam, np.array(sub)


@pytest.mark.parametrize("alpha", [0.01, 0.025, 0.05, 0.10])
@pytest.mark.parametrize("pool", [True, False])
def test_equivalence_with_experiment_code(alpha, pool):
    ns = _load_run10_functions()
    sizes = {"A1": 800, "A2": 40, "R1": 3000, "R2": 25, "R3": 7}
    proba, fam, sub = _synthetic(sizes, seed=int(alpha * 1000))
    st = 1.0 - proba[np.arange(len(fam)), fam].astype(np.float32)
    s2g = {s: int(fam[sub == s][0]) for s in np.unique(sub)}
    ref = ns["q_submax"](st, fam, sub, s2g, 2, alpha, pool)
    ours = SubMaxCP(alpha=alpha, pool=pool).fit(proba, fam, sub).thresholds_
    np.testing.assert_allclose(ours, ref, rtol=0, atol=1e-7)
    ref_m1 = ns["q_family"](st, fam, 2, alpha)
    np.testing.assert_allclose(FamilyMondrianCP(alpha).fit(proba, fam).thresholds_, ref_m1, rtol=0, atol=1e-7)


def test_n_min_values():
    assert [n_min(a) for a in (0.01, 0.025, 0.05, 0.10)] == [99, 39, 19, 9]
    assert np.isinf(conformal_quantile(np.arange(18), 0.05))
    assert np.isfinite(conformal_quantile(np.arange(19), 0.05))


def test_subtype_validity_and_hidden_failure():
    alpha = 0.05
    cal_sizes = {"A1": 2000, "A2": 400, "R1": 6000, "R2": 300, "R3": 200}
    test_sizes = {k: 5 * v for k, v in cal_sizes.items()}
    pc, fc, sc = _synthetic(cal_sizes, seed=1)
    pt, ft, stt = _synthetic(test_sizes, seed=2)
    m1 = coverage_report(FamilyMondrianCP(alpha).fit(pc, fc).predict_set(pt), ft, stt)
    sm = coverage_report(SubMaxCP(alpha).fit(pc, fc, sc).predict_set(pt), ft, stt)
    assert m1["coverage"] >= 1 - alpha - 0.01            # family-level guarantee holds on average ...
    assert m1["worst_subtype_coverage"] < 0.8             # ... but a hard sub-type is hidden
    assert sm["worst_subtype_coverage"] >= 1 - alpha - 0.02  # SubMax-CP covers every sub-type


def test_threshold_source_points_to_hard_subtype():
    proba, fam, sub = _synthetic({"A1": 500, "A2": 500, "R1": 3000, "R2": 300, "R3": 300}, seed=3)
    cp = SubMaxCP(0.05).fit(proba, fam, sub)
    assert cp.threshold_source_[1] in {"R2", "R3"}


def test_triage_outputs():
    proba, fam, sub = _synthetic({"A1": 300, "A2": 300, "R1": 300, "R2": 300, "R3": 300}, seed=4)
    cp = SubMaxCP(0.05).fit(proba, fam, sub)
    decision, family = cp.triage(proba)
    sets = cp.predict_set(proba)
    assert set(np.unique(decision)) <= {"automate", "escalate"}
    assert np.all((family == -1) == (sets.sum(1) != 1))
