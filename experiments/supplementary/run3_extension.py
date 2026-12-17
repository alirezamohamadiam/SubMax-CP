# ============================================================
# CICIoMT2024 — Run 3: extension experiments (Kaggle CPU, one cell)
#
#  (A) Row-order check (is the CSV still in file order?)
#  (B) IAT audit per original label (proxy for capture file), incl. FLOOD files
#      -> regime split, interval per label, train/test endpoint relation, overlaps
#  (C) Exact twins and label conflicts WITHOUT IAT (replicates Eltaief 2026)
#      + duplicate-vector error floor for 6 classes vs merged Flood
#  (D) Conformal calibration designs (LightGBM + linear baseline, 3 seeds,
#      F_all / F_noIAT, 6-class and merged Flood):
#        - train_cal (training side)               [old baseline]
#        - random test_cal, budget curve (fraction and k-per-class, 10 redraws)
#        - contiguous-block (file-order) calibration: first rows of each class
#          calibrate, later rows evaluate; plus a "gap" design
#        - weighted CP (Tibshirani et al. 2019) with UNLABELLED test data
#        - alpha sensitivity (0.10 / 0.05 / 0.01)
#  (E) Block-bootstrap 95% CIs for the key deltas (seed 0, LightGBM)
#  (F) Calibration-budget figure + all CSVs zipped to results_run3.zip
#
# Expected run time on Kaggle CPU: ~40-60 min.
# ============================================================
import os, time, gc, json, zipfile, warnings
import numpy as np, pandas as pd
import lightgbm as lgb
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import SGDClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score, accuracy_score, roc_auc_score
warnings.filterwarnings("ignore")
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 80); pd.set_option("display.max_rows", 200)

# ---------------- CONFIG ----------------
TRAIN_PATH = os.environ.get("TRAIN_PATH", "/kaggle/input/datasets/amineipad/cic-iomt-dataset-2024/train_iomt.csv")
TEST_PATH  = os.environ.get("TEST_PATH",  "/kaggle/input/datasets/amineipad/cic-iomt-dataset-2024/test_iomt.csv")
OUT_DIR    = os.environ.get("OUT_DIR",    "/kaggle/working/run3")
LABEL_COL  = "label"
REDUNDANT  = ["Drate", "Srate", "LLC"]
SHORTCUT   = ["IAT"]
SEEDS      = [0, 1, 2]
MAX_PER_CLASS_FIT = int(os.environ.get("MAX_PER_CLASS_FIT", 300_000))
MAX_PER_CLASS_CAL = 50_000
LIN_PER_CLASS     = 100_000            # linear baseline training cap
POOL_FRAC  = 0.20                       # max test-side calibration pool
FRACS      = [0.005, 0.01, 0.02, 0.05, 0.10, 0.20]   # of each class in the test set
KS         = [25, 50, 100, 250, 500, 1000]           # labelled rows per class
REDRAWS    = 10                         # redraws for budgets < full pool
ALPHA      = 0.05
ALPHAS     = [0.10, 0.05, 0.01]
WCLIP      = 50.0                       # weight clip for weighted CP
BOOT_REPS  = 500
BOOT_BLOCK = 1000
LARGE_IAT  = 1e6                        # regime threshold (Qasim & Lu use 1e6)
os.makedirs(OUT_DIR, exist_ok=True)

T0 = time.time()
def log(msg): print(f"[{time.time()-T0:7.1f}s] {msg}", flush=True)
def save(df, name, index=False):
    df.to_csv(f"{OUT_DIR}/{name}", index=index); return df

def to_family(s):
    t = str(s).lower().replace("_", " ").replace("-", " ")
    if "benign" in t: return "Benign"
    if "mqtt" in t or "connect flood" in t or "publish flood" in t or "malformed" in t: return "MQTT"
    if "spoof" in t or "arp" in t: return "Spoofing"
    if "recon" in t or "scan" in t or "sweep" in t: return "Recon"
    if "ddos" in t: return "DDoS"
    if "dos" in t: return "DoS"
    return "UNKNOWN"

# ============================================================
# LOAD (float64 as stored; original row order kept in _row)
# ============================================================
log("Loading...")
train = pd.read_csv(TRAIN_PATH); test = pd.read_csv(TEST_PATH)
for df in (train, test):
    df.columns = [c.strip().replace(" ", "_") for c in df.columns]
FEATS = [c for c in train.columns if c != LABEL_COL]
for df in (train, test):
    df[FEATS] = df[FEATS].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    df[LABEL_COL] = df[LABEL_COL].astype(str).str.strip()
    df["family"] = df[LABEL_COL].map(to_family)
    df["_row"] = np.arange(len(df))
assert not (train.family == "UNKNOWN").any() and not (test.family == "UNKNOWN").any(), "unmapped labels"
CLASSES = sorted(train.family.unique()); CMAP = {c: i for i, c in enumerate(CLASSES)}; K = len(CLASSES)
log(f"train {len(train):,}  test {len(test):,}  features {len(FEATS)}  classes {CLASSES}")

# ============================================================
# (A) Row-order check
# ============================================================
print("\n=== (A) ROW-ORDER CHECK ===")
order_rows = []
for nm, df in [("train", train), ("test", test)]:
    runs = int((df[LABEL_COL] != df[LABEL_COL].shift()).sum())
    big = df["IAT"] > LARGE_IAT
    order_rows.append({"split": nm, "n_labels": df[LABEL_COL].nunique(), "label_runs": runs,
                       "IAT_regime_switch_rate": float((big != big.shift()).iloc[1:].mean()),
                       "frac_large_IAT": float(big.mean())})
order_df = save(pd.DataFrame(order_rows), "run3_A_order_check.csv")
print(order_df.to_string(index=False))
ORDER_OK = bool((order_df.label_runs <= 10 * order_df.n_labels).all())
print(f"File order preserved: {ORDER_OK}  "
      f"({'contiguous-block designs and block bootstrap enabled' if ORDER_OK else 'rows look shuffled -> block designs skipped, iid bootstrap'})")

# ============================================================
# (B) IAT audit per original label (label = proxy for capture file(s))
# ============================================================
log("(B) IAT audit per label...")
rows = []
for nm, df in [("train", train), ("test", test)]:
    for lab, g in df.groupby(LABEL_COL):
        v = g["IAT"].astype(np.float64).dropna(); big = v[v > LARGE_IAT]; small = v[v <= LARGE_IAT]
        r = {"split": nm, "label": lab, "family": to_family(lab), "n": len(v),
             "frac_large": len(big) / max(len(v), 1),
             "frac_80_90M": float(((v > 8e7) & (v < 9e7)).mean()),
             "frac_160_180M": float(((v > 1.6e8) & (v < 1.8e8)).mean()),
             "small_median": float(small.median()) if len(small) else np.nan}
        if len(big):
            q = big.quantile([0.005, 0.5, 0.995]).values
            r.update({"large_min": big.min(), "large_p005": q[0], "large_median": q[1],
                      "large_p995": q[2], "large_max": big.max(), "large_n_distinct": big.nunique()})
        rows.append(r)
iat_lab = save(pd.DataFrame(rows), "run3_B_iat_per_label.csv")

# train/test endpoint relation per label
piv = iat_lab.pivot(index="label", columns="split", values=["large_min", "large_max", "large_median"])
rel = pd.DataFrame({"family": [to_family(l) for l in piv.index],
                    "train_min": piv[("large_min", "train")], "train_max": piv[("large_max", "train")],
                    "test_min": piv[("large_min", "test")], "test_max": piv[("large_max", "test")]})
rel["test_min_minus_train_max"] = rel.test_min - rel.train_max
rel["test_starts_where_train_ends"] = rel.test_min == rel.train_max
rel["test_after_train"] = rel.test_min >= rel.train_max
rel = save(rel.reset_index(), "run3_B_iat_train_test_relation.csv")

# interval overlap between DIFFERENT labels (robust p0.5-p99.5 of the large regime, train+test union)
uni = iat_lab.groupby("label").agg(lo=("large_p005", "min"), hi=("large_p995", "max")).dropna()
ov = []
labs = list(uni.index)
for i in range(len(labs)):
    for j in range(i + 1, len(labs)):
        a, b = uni.loc[labs[i]], uni.loc[labs[j]]
        inter = min(a.hi, b.hi) - max(a.lo, b.lo)
        ov.append({"label_a": labs[i], "label_b": labs[j], "fam_a": to_family(labs[i]), "fam_b": to_family(labs[j]),
                   "overlap_width": inter, "interiors_overlap": inter > 0})
ov = save(pd.DataFrame(ov), "run3_B_iat_label_overlap.csv")
print("\n=== (B) IAT per label (large regime = IAT > 1e6) ===")
print(iat_lab[["split", "label", "family", "n", "frac_large", "frac_80_90M", "frac_160_180M",
               "large_p005", "large_median", "large_p995"]].sort_values(["family", "label", "split"]).to_string(index=False))
print("\nTrain/test relation in the large regime:")
print(rel[["label", "family", "train_max", "test_min", "test_min_minus_train_max", "test_after_train"]].to_string(index=False))
n_ov = int(ov.interiors_overlap.sum())
print(f"\nPairs of different labels whose large-regime intervals overlap: {n_ov} of {len(ov)} "
      f"(same family: {int((ov.interiors_overlap & (ov.fam_a == ov.fam_b)).sum())}, "
      f"different family: {int((ov.interiors_overlap & (ov.fam_a != ov.fam_b)).sum())})")

# ============================================================
# (C) Twins and label conflicts with / without IAT
# ============================================================
log("(C) Hashing (float64)...")
FEATS_NI = [f for f in FEATS if f not in SHORTCUT]
h_all_tr = pd.util.hash_pandas_object(train[FEATS], index=False).values
h_all_te = pd.util.hash_pandas_object(test[FEATS], index=False).values
h_ni_tr = pd.util.hash_pandas_object(train[FEATS_NI], index=False).values
h_ni_te = pd.util.hash_pandas_object(test[FEATS_NI], index=False).values
fam_tr = train.family.map(CMAP).values.astype(np.uint64); fam_te = test.family.map(CMAP).values.astype(np.uint64)
LAB = {l: i for i, l in enumerate(sorted(set(train[LABEL_COL]) | set(test[LABEL_COL])))}
lab_tr = train[LABEL_COL].map(LAB).values.astype(np.uint64); lab_te = test[LABEL_COL].map(LAB).values.astype(np.uint64)
GOLD = np.uint64(0x9E3779B97F4A7C15)
def key(h, c):
    with np.errstate(over="ignore"): return h ^ ((c + np.uint64(1)) * GOLD)

def twin_stats(h_tr, h_te, name):
    """Exact twins of test rows in train and how often their labels disagree."""
    twin = np.isin(h_te, np.unique(h_tr))
    own_fam = np.isin(key(h_te, fam_te), np.unique(key(h_tr, fam_tr)))
    own_lab = np.isin(key(h_te, lab_te), np.unique(key(h_tr, lab_tr)))
    # train majority family per hash
    fc = pd.DataFrame({"h": h_tr, "f": fam_tr}).value_counts().rename("n").reset_index()
    fc = fc.sort_values(["h", "n"], ascending=[True, False])
    maj = fc.drop_duplicates("h").set_index("h")["f"]
    nf = fc.groupby("h").size()
    tw_maj = pd.Series(h_te[twin]).map(maj).values.astype(np.uint64)
    tw_nf = pd.Series(h_te[twin]).map(nf).values
    out = {"feature_set": name, "test_rows": len(h_te), "twin_rate": twin.mean(),
           "twins_majority_family_differs": (tw_maj != fam_te[twin]).mean() if twin.any() else np.nan,
           "twins_family_never_seen_with_vector": (~own_fam[twin]).mean() if twin.any() else np.nan,
           "twins_with_any_other_family": ((tw_nf - own_fam[twin].astype(int)) > 0).mean() if twin.any() else np.nan,
           "twins_18label_never_seen_with_vector": (~own_lab[twin]).mean() if twin.any() else np.nan}
    xt = pd.crosstab(pd.Series(fam_te[twin]).map(dict(enumerate(CLASSES))).rename("test_family"),
                     pd.Series(tw_maj).map(dict(enumerate(CLASSES))).rename("train_majority_family"))
    return out, xt, twin

def within_train_conflict(h_tr, name):
    fc = pd.DataFrame({"h": h_tr, "f": fam_tr}).drop_duplicates()
    nf = fc.groupby("h").size()
    multi = pd.Series(h_tr).map(nf).values > 1
    r = {"feature_set": name, "train_rows_in_multi_family_groups": multi.mean()}
    for c, i in CMAP.items(): r[f"multi_{c}"] = multi[fam_tr == i].mean()
    return r

def error_floor(h, y, classes, name, labels):
    """Fraction of rows that NO deterministic classifier can get right on exactly repeated inputs
    (rows outside the majority label of their identical-feature group). Lower bound, pooled train+test."""
    pc = pd.DataFrame({"h": h, "y": y}).value_counts().rename("n").reset_index()
    pc = pc.sort_values(["h", "n"], ascending=[True, False])
    maj = pc.drop_duplicates("h").set_index("h")["y"]
    wrong = pd.Series(h).map(maj).values != y
    r = {"feature_set": name, "labels": labels, "overall": wrong.mean()}
    for i, c in enumerate(classes): r[c] = wrong[y == i].mean() if (y == i).any() else np.nan
    return r

tw_rows, ct_rows, fl_rows = [], [], []
for name, (htr, hte) in {"all_features": (h_all_tr, h_all_te), "no_IAT": (h_ni_tr, h_ni_te)}.items():
    o, xt, _ = twin_stats(htr, hte, name); tw_rows.append(o)
    save(xt, f"run3_C_twin_crosstab_{name}.csv", index=True)
    ct_rows.append(within_train_conflict(htr, name))
    hp = np.concatenate([htr, hte]); yp = np.concatenate([fam_tr, fam_te]).astype(int)
    MERGE = {"DDoS": "Flood", "DoS": "Flood"}
    M_CLASSES = sorted(set(MERGE.get(c, c) for c in CLASSES))
    M_IDX = np.array([M_CLASSES.index(MERGE.get(c, c)) for c in CLASSES])
    fl_rows.append(error_floor(hp, yp, CLASSES, name, "6-class"))
    fl_rows.append(error_floor(hp, M_IDX[yp], M_CLASSES, name, "merged"))
    if name == "no_IAT":
        print("\nTest-family x train-majority-family of twins (no IAT, row-normalised):")
        print((xt.div(xt.sum(1), axis=0)).round(3).to_string())
tw = save(pd.DataFrame(tw_rows), "run3_C_twins.csv")
ct = save(pd.DataFrame(ct_rows), "run3_C_within_train_conflict.csv")
fl = save(pd.DataFrame(fl_rows), "run3_C_error_floor.csv")
print("\n=== (C) TWINS OF TEST ROWS IN TRAIN ===");  print(tw.round(4).to_string(index=False))
print("\n=== (C) WITHIN-TRAIN MULTI-FAMILY VECTORS ==="); print(ct.round(4).to_string(index=False))
print("\n=== (C) DUPLICATE-VECTOR ERROR FLOOR (pooled train+test) ==="); print(fl.round(4).to_string(index=False))

# ---------------- clean sets (same rule as Run 2: float64, all features) ----------------
train["_h"] = h_all_tr; test["_h"] = h_all_te
nun = train.groupby("_h")["family"].transform("nunique").values
tin = np.isin(h_all_te, np.unique(h_all_tr))
train_c = train[nun == 1].drop_duplicates(subset=["_h", "family"]).reset_index(drop=True)
test_c = test[~tin].drop_duplicates(subset=["_h"]).sort_values("_row").reset_index(drop=True)
for df in (train_c, test_c):
    df[FEATS] = df[FEATS].astype(np.float32)
del train, test, h_all_tr, h_all_te, h_ni_tr, h_ni_te, nun, tin; gc.collect()
print("\nClean sizes:"); print(pd.DataFrame({"train_clean": train_c.family.value_counts(),
                                             "test_clean": test_c.family.value_counts()}).fillna(0).astype(int))

# ============================================================
# helpers
# ============================================================
BASE = [f for f in FEATS if f not in REDUNDANT]
FSETS = {"F_all": BASE, "F_noIAT": [f for f in BASE if f not in SHORTCUT]}
MERGE = {"DDoS": "Flood", "DoS": "Flood"}
M_CLASSES = sorted(set(MERGE.get(c, c) for c in CLASSES))
M_IDX = np.array([M_CLASSES.index(MERGE.get(c, c)) for c in CLASSES])
M_MAT = np.zeros((K, len(M_CLASSES))); M_MAT[np.arange(K), M_IDX] = 1.0
iDD, iDo = CMAP["DDoS"], CMAP["DoS"]

def cap_per_class(df, n, seed):
    r = np.random.RandomState(seed); idx = []
    for _, g in df.groupby("family").indices.items():
        idx.append(g if len(g) <= n else r.choice(g, n, replace=False))
    return df.iloc[np.concatenate(idx)].reset_index(drop=True)
def enc(df): return df.family.map(CMAP).values

def cp_quantile(scores, alpha):
    n = len(scores)
    if n == 0: return 1.0
    lvl = np.ceil((n + 1) * (1 - alpha)) / n
    return 1.0 if lvl > 1 else float(np.quantile(scores, lvl, method="higher"))
def mondrian_q(P, y, a): return np.array([cp_quantile(1 - P[y == k, k], a) for k in range(P.shape[1])])
def marginal_q(P, y, a): return np.full(P.shape[1], cp_quantile(1 - P[np.arange(len(y)), y], a))

def set_metrics(S, ye, err, names, pair=False):
    size = S.sum(1); single = size == 1
    cov = S[np.arange(len(ye)), ye]
    per = {f"cov_{c}": cov[ye == k].mean() for k, c in enumerate(names) if (ye == k).any()}
    out = {"coverage": cov.mean(), "min_class_cov": min(per.values()), "escalation": (~single).mean(),
           "empty_sets": (size == 0).mean(), "avg_set_size": size.mean(),
           "errors_caught": (~single[err]).mean() if err.any() else np.nan, **per}
    if pair:
        pr = S[:, iDD] & S[:, iDo] & (size == 2)
        out["esc_DDoS_DoS_pair_share"] = pr.sum() / max((~single).sum(), 1)
    return out

def cp_run(Pc, yc, Pe, ye, kind, alpha, names, pair):
    q = (mondrian_q if kind == "mondrian" else marginal_q)(Pc, yc, alpha)
    S = (1 - Pe) <= q[None, :]
    ncal = {f"ncal_{c}": int((yc == k).sum()) for k, c in enumerate(names)}
    return {**set_metrics(S, ye, Pe.argmax(1) != ye, names, pair), "ncal_min": min(ncal.values()), **ncal}

def weighted_mondrian(Pc, yc, wc, Pe, we, alpha, names, pair):
    """Weighted split CP (Tibshirani et al. 2019), class-conditional; weights from a train-vs-test
    domain classifier fitted on UNLABELLED test rows. Test-point weight enters the normaliser."""
    S = np.zeros(Pe.shape, bool); ess = {}
    for k in range(Pe.shape[1]):
        m = yc == k
        s, w = 1 - Pc[m, k], wc[m]
        o = np.argsort(s); s, w = s[o], w[o]; cw = np.cumsum(w); W = cw[-1]
        j = np.searchsorted(cw, (1 - alpha) * (W + we), side="left")
        thr = np.where(j < len(s), s[np.minimum(j, len(s) - 1)], np.inf)
        S[:, k] = (1 - Pe[:, k]) <= thr
        ess[f"ess_frac_{names[k]}"] = (w.sum() ** 2 / (w ** 2).sum()) / len(w)
    return {**set_metrics(S, ye, Pe.argmax(1) != ye, names, pair), **ess}

def train_lgb(Xtr, ytr, Xva, yva, seed):
    m = lgb.LGBMClassifier(objective="multiclass", learning_rate=0.1, num_leaves=63, n_estimators=1000,
                           subsample=0.8, subsample_freq=1, colsample_bytree=0.8, class_weight="balanced",
                           n_jobs=-1, random_state=seed, verbose=-1)
    m.fit(Xtr, ytr, eval_set=[(Xva, yva)], callbacks=[lgb.early_stopping(50, verbose=False)])
    return m

def lin_transform(X):
    X = X.values.astype(np.float64)
    return np.nan_to_num(np.sign(X) * np.log1p(np.abs(X)))

def per_class_take(idx_pool, y, frac_of_pool=None, k=None, rng=None, first=False):
    """Pick calibration rows from a pool, per class: a fraction of the pool or k rows; random or first-in-order."""
    out = []
    for c in np.unique(y[idx_pool]):
        g = idx_pool[y[idx_pool] == c]
        n = len(g) if (frac_of_pool is None and k is None) else \
            (max(1, int(np.ceil(frac_of_pool * len(g)))) if frac_of_pool is not None else min(k, len(g)))
        out.append(g[:n] if first else rng.choice(g, n, replace=False))
    return np.sort(np.concatenate(out))

# ============================================================
# (D) Main loop
# ============================================================
y_trc, y_tc = enc(train_c), enc(test_c)
N_te = len(test_c)
# contiguous-block positions: rank of each test row within its class (file order)
rank_in_class = np.zeros(N_te, float)
for c in range(K):
    ii = np.where(y_tc == c)[0]; rank_in_class[ii] = np.arange(len(ii)) / len(ii)

clf_rows, cp_rows, boot_store = [], [], {}
for seed in SEEDS:
    log(f"===== seed {seed} =====")
    rng = np.random.RandomState(seed)
    fit_pos, cal_pos = train_test_split(np.arange(len(train_c)), test_size=0.3, stratify=y_trc, random_state=seed)
    fit_df = cap_per_class(train_c.iloc[fit_pos], MAX_PER_CLASS_FIT, seed)
    cal_df = cap_per_class(train_c.iloc[cal_pos], MAX_PER_CLASS_CAL, seed + 100)
    tr_i, va_i = train_test_split(np.arange(len(fit_df)), test_size=0.1, stratify=enc(fit_df), random_state=seed)
    fit_tr, fit_va = fit_df.iloc[tr_i], fit_df.iloc[va_i]
    lin_df = cap_per_class(fit_df, LIN_PER_CLASS, seed)
    y_cal = enc(cal_df)

    # test-side designs (index arrays into test_c)
    pool_i, eval_i = train_test_split(np.arange(N_te), train_size=POOL_FRAC, stratify=y_tc, random_state=seed)
    pool_i, eval_i = np.sort(pool_i), np.sort(eval_i)
    designs_idx = {}
    if ORDER_OK:
        blk_pool = np.where(rank_in_class < POOL_FRAC)[0]; blk_eval = np.where(rank_in_class >= POOL_FRAC)[0]
        gap_cal = np.where(rank_in_class < 0.10)[0];      gap_eval = np.where(rank_in_class >= 0.50)[0]

    for fname, F in FSETS.items():
        # domain classifier for weighted CP: training-side cal rows vs UNLABELLED test pool rows
        d0 = cal_df[F].sample(min(len(cal_df), 100_000), random_state=seed)
        d1 = test_c[F].iloc[pool_i].sample(min(len(pool_i), 100_000), random_state=seed)
        dX = pd.concat([d0, d1]); dy = np.r_[np.zeros(len(d0)), np.ones(len(d1))]
        dm = lgb.LGBMClassifier(n_estimators=200, num_leaves=31, random_state=seed, verbose=-1).fit(dX, dy)
        ratio = len(d0) / len(d1)
        def wfun(X):
            p = np.clip(dm.predict_proba(X)[:, 1], 1e-6, 1 - 1e-6)
            return np.clip(p / (1 - p) * ratio, 1e-3, WCLIP)
        w_cal, w_eval = wfun(cal_df[F]), wfun(test_c[F].iloc[eval_i])

        for model_name in ["LightGBM", "LinearSGD"]:
            log(f"  {model_name} / {fname}")
            if model_name == "LightGBM":
                m = train_lgb(fit_tr[F], enc(fit_tr), fit_va[F], enc(fit_va), seed)
                prob = lambda X: m.predict_proba(X)
            else:
                sc = StandardScaler().fit(lin_transform(lin_df[F]))
                m = SGDClassifier(loss="log_loss", alpha=1e-5, class_weight="balanced", max_iter=30, tol=1e-4,
                                  random_state=seed).fit(sc.transform(lin_transform(lin_df[F])), enc(lin_df))
                prob = lambda X: m.predict_proba(sc.transform(lin_transform(X)))
            P_tc, P_cal = prob(test_c[F]), prob(cal_df[F])
            pred = P_tc.argmax(1)
            f1c = f1_score(y_tc, pred, average=None, labels=list(range(K)))
            clf_rows.append({"seed": seed, "model": model_name, "features": fname,
                             "acc": accuracy_score(y_tc, pred), "macroF1": f1_score(y_tc, pred, average="macro"),
                             "acc_merged": accuracy_score(M_IDX[y_tc], M_IDX[pred]),
                             "macroF1_merged": f1_score(M_IDX[y_tc], M_IDX[pred], average="macro"),
                             "DDoS_pred_as_DoS": (pred[y_tc == iDD] == iDo).mean(),
                             "DoS_pred_as_DDoS": (pred[y_tc == iDo] == iDD).mean(),
                             **{f"F1_{c}": f1c[i] for i, c in enumerate(CLASSES)}})

            for labels in ["6-class", "merged"]:
                if labels == "6-class": T = lambda P: P; Ty = lambda y: y; names = CLASSES; pair = True
                else: T = lambda P: P @ M_MAT; Ty = lambda y: M_IDX[y]; names = M_CLASSES; pair = False
                Pt, yt = T(P_tc), Ty(y_tc); Pc_tr, yc_tr = T(P_cal), Ty(y_cal)
                Pe, ye = Pt[eval_i], yt[eval_i]
                base = {"seed": seed, "model": model_name, "features": fname, "labels": labels}
                def add(design, budget, rep, alpha, kind, res):
                    cp_rows.append({**base, "design": design, "budget": budget, "rep": rep, "alpha": alpha, "cp": kind, **res})

                for a in ALPHAS:
                    for kind in (["marginal", "mondrian"] if a == ALPHA else ["mondrian"]):
                        add("train_cal", "all", 0, a, kind, cp_run(Pc_tr, yc_tr, Pe, ye, kind, a, names, pair))
                        add("random_test_cal", POOL_FRAC, 0, a, kind, cp_run(Pt[pool_i], yt[pool_i], Pe, ye, kind, a, names, pair))
                # budget curves (always evaluated on the same eval_i)
                for f in FRACS:
                    for r in range(1 if f >= POOL_FRAC else REDRAWS):
                        ci = per_class_take(pool_i, yt, frac_of_pool=min(f / POOL_FRAC, 1.0), rng=rng)
                        add("random_frac", f, r, ALPHA, "mondrian", cp_run(Pt[ci], yt[ci], Pe, ye, "mondrian", ALPHA, names, pair))
                for k in KS:
                    for r in range(REDRAWS):
                        ci = per_class_take(pool_i, yt, k=k, rng=rng)
                        add("random_k", k, r, ALPHA, "mondrian", cp_run(Pt[ci], yt[ci], Pe, ye, "mondrian", ALPHA, names, pair))
                # weighted CP: training-side calibration + unlabelled test
                add("weighted_train_cal", "all", 0, ALPHA, "mondrian_weighted",
                    weighted_mondrian(Pc_tr, yc_tr, w_cal, Pe, w_eval, ALPHA, names, pair))
                # contiguous-block (file-order) designs
                if ORDER_OK:
                    Pbe, ybe = Pt[blk_eval], yt[blk_eval]
                    for f in FRACS:
                        ci = np.where(rank_in_class < f)[0]
                        add("block_frac", f, 0, ALPHA, "mondrian", cp_run(Pt[ci], yt[ci], Pbe, ybe, "mondrian", ALPHA, names, pair))
                    for a in ALPHAS:
                        if a != ALPHA:   # alpha=ALPHA at the full pool is already added in the loop above
                            add("block_frac", POOL_FRAC, 0, a, "mondrian",
                                cp_run(Pt[blk_pool], yt[blk_pool], Pbe, ybe, "mondrian", a, names, pair))
                    add("train_cal_on_block_eval", "all", 0, ALPHA, "mondrian", cp_run(Pc_tr, yc_tr, Pbe, ybe, "mondrian", ALPHA, names, pair))
                    add("block_gap", "first10%->last50%", 0, ALPHA, "mondrian",
                        cp_run(Pt[gap_cal], yt[gap_cal], Pt[gap_eval], yt[gap_eval], "mondrian", ALPHA, names, pair))

            # store per-row quantities for the bootstrap (seed 0, LightGBM)
            if seed == SEEDS[0] and model_name == "LightGBM":
                ye6 = y_tc[eval_i]; Pe6 = P_tc[eval_i]
                S_tc = (1 - Pe6) <= mondrian_q(P_tc[pool_i], y_tc[pool_i], ALPHA)[None, :]
                S_tr = (1 - Pe6) <= mondrian_q(P_cal, y_cal, ALPHA)[None, :]
                PeM, yeM = Pe6 @ M_MAT, M_IDX[ye6]
                S_m = (1 - PeM) <= mondrian_q(P_tc[pool_i] @ M_MAT, M_IDX[y_tc[pool_i]], ALPHA)[None, :]
                boot_store[fname] = {"correct": Pe6.argmax(1) == ye6,
                                     "cov_tc": S_tc[np.arange(len(ye6)), ye6], "single_tc": S_tc.sum(1) == 1,
                                     "cov_tr": S_tr[np.arange(len(ye6)), ye6], "single_m": S_m.sum(1) == 1}
                boot_store["y"] = ye6
            del m, P_tc, P_cal; gc.collect()
        del dm; gc.collect()

clf_df = save(pd.DataFrame(clf_rows), "run3_D_classification_raw.csv")
cp_df = save(pd.DataFrame(cp_rows), "run3_D_conformal_raw.csv")

# ============================================================
# (E) Block bootstrap CIs (conditional on the fitted model and the calibration set)
# ============================================================
log("(E) Bootstrap...")
y_b = boot_store["y"]; n_b = len(y_b)
block = BOOT_BLOCK if ORDER_OK else 1
starts = np.arange(0, n_b, block); nblk = len(starts)
A, Nn = boot_store["F_all"], boot_store["F_noIAT"]
def stats(ix):
    y = y_b[ix]
    def mincov(c): return min(np.bincount(y, weights=c[ix], minlength=K)[k] / max((y == k).sum(), 1) for k in range(K) if (y == k).any())
    def caught(d): e = ~d["correct"][ix]; return (~d["single_tc"][ix][e]).mean() if e.any() else np.nan
    return {"acc_drop_Fall_minus_FnoIAT": A["correct"][ix].mean() - Nn["correct"][ix].mean(),
            "mincov_testcal_FnoIAT": mincov(Nn["cov_tc"]), "mincov_traincal_FnoIAT": mincov(Nn["cov_tr"]),
            "mincov_gain_testcal_minus_traincal_FnoIAT": mincov(Nn["cov_tc"]) - mincov(Nn["cov_tr"]),
            "mincov_gain_testcal_minus_traincal_Fall": mincov(A["cov_tc"]) - mincov(A["cov_tr"]),
            "errors_caught_FnoIAT": caught(Nn), "errors_caught_Fall": caught(A),
            "errors_caught_gap_FnoIAT_minus_Fall": caught(Nn) - caught(A),
            "escalation_merged_FnoIAT": 1 - Nn["single_m"][ix].mean()}
point = stats(np.arange(n_b))
rb = np.random.RandomState(123); boots = []
for _ in range(BOOT_REPS):
    sb = starts[rb.randint(0, nblk, nblk)]
    ix = (sb[:, None] + np.arange(block)[None, :]).ravel(); ix = ix[ix < n_b]
    boots.append(stats(ix))
bdf = pd.DataFrame(boots)
ci = save(pd.DataFrame({"metric": list(point), "point": list(point.values()),
                        "ci_low": bdf.quantile(0.025).values, "ci_high": bdf.quantile(0.975).values}),
          "run3_E_bootstrap_ci.csv")
print(f"\n=== (E) BLOCK-BOOTSTRAP 95% CI (seed {SEEDS[0]}, LightGBM, block={block}, reps={BOOT_REPS}) ===")
print(ci.round(4).to_string(index=False))

# ============================================================
# Summaries
# ============================================================
def mean_std(df, keys, cols=None):
    cols = cols or [c for c in df.columns if c not in keys + ["seed", "rep"] and pd.api.types.is_numeric_dtype(df[c])]
    g = df.groupby(keys, sort=False)[cols]; mu, sd = g.mean(), g.std()
    out = mu.copy().astype(object)
    for c in cols: out[c] = [f"{x:.4f} ± {s:.4f}" if pd.notna(x) else "" for x, s in zip(mu[c], sd[c])]
    return out.reset_index()

print("\n=== (D1) CLASSIFICATION on clean test (mean ± std over seeds) ===")
t = mean_std(clf_df, ["model", "features"], ["acc", "macroF1", "acc_merged", "macroF1_merged", "DDoS_pred_as_DoS", "DoS_pred_as_DDoS"])
print(t.to_string(index=False)); save(t, "run3_D1_classification_summary.csv")

KEY = ["coverage", "min_class_cov", "escalation", "errors_caught", "ncal_min"]
main = cp_df[(cp_df.alpha == ALPHA) & cp_df.design.isin(["train_cal", "random_test_cal", "weighted_train_cal",
                                                           "train_cal_on_block_eval", "block_frac", "block_gap"])]
main = main[(main.design != "block_frac") | (main.budget == POOL_FRAC)]
print(f"\n=== (D2) CALIBRATION DESIGNS, alpha={ALPHA} (mean ± std over seeds) ===")
t = mean_std(main, ["model", "features", "labels", "design", "cp"], KEY + (["esc_DDoS_DoS_pair_share"] if "esc_DDoS_DoS_pair_share" in main else []))
print(t.to_string(index=False)); save(t, "run3_D2_designs_summary.csv")

bud = cp_df[cp_df.design.isin(["random_frac", "random_k", "block_frac"]) & (cp_df.alpha == ALPHA)]
bsum = bud.groupby(["model", "features", "labels", "design", "budget"]).agg(
    min_cov_mean=("min_class_cov", "mean"), min_cov_p10=("min_class_cov", lambda s: s.quantile(0.10)),
    coverage_mean=("coverage", "mean"), escalation_mean=("escalation", "mean"), ncal_min=("ncal_min", "mean")).reset_index()
save(bsum, "run3_D3_budget_summary.csv")
print(f"\n=== (D3) CALIBRATION BUDGET (LightGBM, alpha={ALPHA}; p10 = worst 10% of redraws) ===")
print(bsum[bsum.model == "LightGBM"].round(4).to_string(index=False))

asum = cp_df[(cp_df.cp == "mondrian") & cp_df.design.isin(["train_cal", "random_test_cal", "block_frac"])]
asum = asum[(asum.design != "block_frac") | (asum.budget == POOL_FRAC)]
asum = asum[(asum.design != "random_test_cal") | (asum.budget == POOL_FRAC)]
t = asum.groupby(["model", "features", "labels", "design", "alpha"])[["coverage", "min_class_cov", "escalation"]].mean().reset_index()
save(t, "run3_D4_alpha_summary.csv")
print("\n=== (D4) ALPHA SENSITIVITY (Mondrian, LightGBM, mean over seeds) ===")
print(t[t.model == "LightGBM"].round(4).to_string(index=False))

# ============================================================
# (F) Figure: calibration budget curve
# ============================================================
try:
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
    for ax, design, xl in [(axes[0], "random_frac", "test-side calibration budget (fraction of each class)"),
                           (axes[1], "random_k", "labelled calibration rows per class (k)")]:
        for (fname, labels), ls, col in [(("F_noIAT", "6-class"), "-", "#1f4e79"), (("F_noIAT", "merged"), "--", "#1f4e79"),
                                         (("F_all", "6-class"), "-", "#b03a2e")]:
            s = bsum[(bsum.model == "LightGBM") & (bsum.design == design) & (bsum.features == fname) & (bsum.labels == labels)].sort_values("budget")
            if len(s) == 0: continue
            x = s.budget.astype(float).values
            ax.plot(x, s.min_cov_mean, ls, color=col, marker="o", ms=3, label=f"{fname}, {labels} (mean)")
            ax.fill_between(x, s.min_cov_p10, s.min_cov_mean, color=col, alpha=0.12, lw=0)
        tc = cp_df[(cp_df.model == "LightGBM") & (cp_df.design == "train_cal") & (cp_df.cp == "mondrian") &
                   (cp_df.alpha == ALPHA) & (cp_df.features == "F_noIAT") & (cp_df.labels == "6-class")].min_class_cov.mean()
        ax.axhline(1 - ALPHA, color="k", lw=0.8, ls=":"); ax.axhline(tc, color="grey", lw=0.8, ls="-.")
        ax.text(x.min(), tc - 0.012, "train_cal (F_noIAT)", fontsize=7, color="grey")
        ax.set_xscale("log"); ax.set_xlabel(xl, fontsize=8); ax.tick_params(labelsize=7)
    axes[0].set_ylabel("worst-class coverage", fontsize=8)
    axes[0].legend(fontsize=7, loc="lower right", frameon=False)
    plt.tight_layout(); plt.savefig(f"{OUT_DIR}/fig_calibration_budget.png", dpi=300); plt.savefig(f"{OUT_DIR}/fig_calibration_budget.pdf")
    plt.close(); print("Saved fig_calibration_budget.png/.pdf")
except Exception as e:
    print("Figure skipped:", e)

with open(f"{OUT_DIR}/run3_config.json", "w") as fh:
    json.dump({"seeds": SEEDS, "alpha": ALPHA, "alphas": ALPHAS, "fracs": FRACS, "ks": KS, "redraws": REDRAWS,
               "pool_frac": POOL_FRAC, "wclip": WCLIP, "boot_reps": BOOT_REPS, "boot_block": block,
               "order_ok": ORDER_OK, "max_per_class_fit": MAX_PER_CLASS_FIT}, fh, indent=1)
zp = os.path.join(os.path.dirname(OUT_DIR.rstrip("/")), "results_run3.zip")
with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
    for f in sorted(os.listdir(OUT_DIR)): z.write(os.path.join(OUT_DIR, f), arcname=f)
log(f"Done. Download {zp}")
