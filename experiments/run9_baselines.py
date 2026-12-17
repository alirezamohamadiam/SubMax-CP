# ============================================================
# Run 9 — Comparison with existing conformal methods for sub-type coverage (Kaggle CPU, one cell)
# Set DATASET below (or env DATASET) to "ciciomt", "ciciot" or "edge" and run once per dataset.
#
# Methods (all return prediction sets over attack FAMILIES; target: >= 1-alpha coverage for every SUB-TYPE):
#   marginal          split conformal, one threshold
#   M1_family         Mondrian by family
#   M2_subtype_max    threshold per sub-type, family threshold = max over its sub-types (ours, no size rule)
#   M2_pooled_min19   M2 with sub-types < 19 calibration rows pooled within the family (ours)
#   M3_label_model    sub-type (label) model, Mondrian by label, label sets mapped to families
#                     (bottom-up hierarchical conformal)
#   Clustered_family  clustered conformal (Ding et al., 2023, "Class-Conditional Conformal Prediction with
#                     Many Classes"): sub-types embedded by quantiles of their scores (family-model score of
#                     their family), k-means clusters share a threshold, rare sub-types use the marginal
#                     ("null") threshold; family threshold = max over its sub-types
#   Clustered_label   clustered conformal on the label model (Ding et al.'s original flat setting),
#                     label sets mapped to families
# Calibration: training-side (train_cal) and a random 20% labelled sample of the test side (random_test_cal_20).
# Features: no IAT; for CIC datasets also no Number/Weight (processing constants, cf. Noura & Salman 2026)
# and no Drate/Srate/LLC. Edge-IIoTset: Run 8 v3 rule (identifiers, time, ports, payloads removed).
# Expected run time: ~20-45 min per dataset.
# ============================================================
import os, glob, time, gc, json, zipfile, warnings
import numpy as np, pandas as pd
import lightgbm as lgb
from sklearn.model_selection import train_test_split
from sklearn.cluster import KMeans
from sklearn.metrics import f1_score, accuracy_score
warnings.filterwarnings("ignore")
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 60); pd.set_option("display.max_rows", 300)

DATASET = os.environ.get("DATASET", "ciciomt")          # <-- "ciciomt", "ciciot" or "edge"
OUT9 = os.environ.get("OUT_DIR9", f"/kaggle/working/run9_{DATASET}")
SEEDS9 = [0, 1, 2]
ALPHA9 = 0.05; NMIN9 = int(np.ceil((1 - ALPHA9) / ALPHA9))
GAMMA = 0.30                                               # share of each sub-type's calibration rows used to build clusters
QLEVELS = [0.5, 0.6, 0.7, 0.8, 0.9, 1 - ALPHA9]
FIT_CAP9 = int(os.environ.get("MAX_PER_CLASS_FIT", 200_000)); LAB_CAP9 = int(os.environ.get("MAX_PER_LABEL_FIT", 60_000)); CAL_CAP9 = 30_000
os.makedirs(OUT9, exist_ok=True)
T9 = time.time()
def log9(m): print(f"[{time.time()-T9:7.1f}s] {m}", flush=True)
def save9(df, name, index=False): df.to_csv(f"{OUT9}/{name}", index=index); return df

def fam_iomt(s):
    t = str(s).lower().replace("_", " ").replace("-", " ")
    if "benign" in t: return "Benign"
    if "mqtt" in t or "connect flood" in t or "publish flood" in t or "malformed" in t: return "MQTT"
    if "spoof" in t or "arp" in t: return "Spoofing"
    if "recon" in t or "scan" in t or "sweep" in t: return "Recon"
    if "ddos" in t: return "DDoS"
    if "dos" in t: return "DoS"
    return "UNKNOWN"
def fam_iot(s):
    t = str(s).lower().replace("_", " ").replace("-", " ")
    if "benign" in t: return "Benign"
    if "mirai" in t: return "Mirai"
    if "ddos" in t: return "DDoS"
    if "dos" in t.split() or t.startswith("dos"): return "DoS"
    if "recon" in t or "vulnerab" in t or "scan" in t: return "Recon"
    if "spoof" in t or "mitm" in t: return "Spoofing"
    if "brute" in t or "dictionary" in t: return "BruteForce"
    if any(k in t for k in ["sql", "xss", "command", "upload", "backdoor", "browser", "hijack"]): return "Web"
    return "UNKNOWN"
def fam_edge(s):
    t = str(s).lower().replace("-", "_").replace(" ", "_")
    if t in ("normal", "benign"): return "Normal"
    if t.startswith("ddos") or t.startswith("dos"): return "DoS_DDoS"
    if any(k in t for k in ("port_scan", "vulnerability", "fingerprint", "scan")): return "InfoGathering"
    if "mitm" in t or "spoof" in t: return "MITM"
    if any(k in t for k in ("sql", "xss", "upload", "injection")): return "Injection"
    if any(k in t for k in ("backdoor", "password", "ransom", "malware")): return "Malware"
    return "UNKNOWN"
def norm_cols(cols): return [c.strip().replace(" ", "_") for c in cols]
def capf(df, col, n, seed):
    r = np.random.RandomState(seed); idx = []
    for _, g in df.groupby(col).indices.items(): idx.append(g if len(g) <= n else r.choice(g, n, replace=False))
    return df.iloc[np.concatenate(idx)].reset_index(drop=True)
CIC_DROP = ["IAT", "Number", "Weight", "Drate", "Srate", "LLC"]

# ============================================================
# Loaders -> TR, TE (columns: features..., "sub" = sub-type label, "fam" = family)
# ============================================================
def clean_split(tr, te, F):
    """Run 3 rule: drop train vectors with conflicting families, unique vectors, drop test rows seen in train."""
    htr = pd.util.hash_pandas_object(tr[F], index=False).values; hte = pd.util.hash_pandas_object(te[F], index=False).values
    tr = tr.assign(_h=htr); te = te.assign(_h=hte)
    nun = tr.groupby("_h")["fam"].transform("nunique").values
    tr = tr[nun == 1].drop_duplicates(subset=["_h"]).reset_index(drop=True)
    te = te[~np.isin(hte, np.unique(htr))].drop_duplicates(subset=["_h"]).reset_index(drop=True)
    return tr.drop(columns="_h"), te.drop(columns="_h")

if DATASET == "ciciomt":
    TRP = os.environ.get("TRAIN_PATH", "/kaggle/input/datasets/amineipad/cic-iomt-dataset-2024/train_iomt.csv")
    TEP = os.environ.get("TEST_PATH", "/kaggle/input/datasets/amineipad/cic-iomt-dataset-2024/test_iomt.csv")
    tr = pd.read_csv(TRP); te = pd.read_csv(TEP)
    for d in (tr, te):
        d.columns = norm_cols(d.columns); d["sub"] = d["label"].astype(str).str.strip(); d["fam"] = d["sub"].map(fam_iomt)
    FALL = [c for c in tr.columns if c not in ("label", "sub", "fam")]
    for d in (tr, te): d[FALL] = d[FALL].apply(pd.to_numeric, errors="coerce")
    TR, TE = clean_split(tr, te, FALL); del tr, te
    FEAT = [c for c in FALL if c not in CIC_DROP]; FAMF = fam_iomt
    MERGE = {"DDoS": "Flood", "DoS": "Flood"}
elif DATASET == "ciciot":
    root = os.environ.get("CIOT_SEARCH_ROOT", "/kaggle/input")
    files = []
    for f in glob.glob(os.path.join(root, "**", "*.csv"), recursive=True):
        if "iomt" in f.lower() or "edge" in f.lower(): continue
        try: h = norm_cols(pd.read_csv(f, nrows=0).columns)
        except Exception: continue
        if "IAT" in h and any(c.lower() == "label" for c in h): files.append(f)
    split_of = lambda f: "test" if "test" in os.path.basename(f).lower() else "train"
    assert {"train", "test"} <= {split_of(f) for f in files}, f"Expected train/test CSVs of CICIoT2023, found {files}"
    parts, gid = [], 0
    for f in sorted(files):
        for ch in pd.read_csv(f, chunksize=500_000):
            ch.columns = norm_cols(ch.columns); lab = [c for c in ch.columns if c.lower() == "label"][0]
            ch["sub"] = ch[lab].astype(str).str.strip()
            r = np.random.RandomState(gid)
            idx = np.concatenate([g if len(g) <= 1500 else r.choice(g, 1500, replace=False) for g in ch.groupby("sub").indices.values()])
            s = ch.iloc[np.sort(idx)].drop(columns=[lab] if lab != "sub" else []).copy(); s["_split"] = split_of(f); parts.append(s); gid += 1
    D = pd.concat(parts, ignore_index=True); del parts
    idxlike = [c for c in D.columns if c.lower().startswith("unnamed") or c.lower() in ("index", "id")]
    D = D.drop(columns=idxlike); D["fam"] = D["sub"].map(fam_iot)
    FALL = [c for c in D.columns if c not in ("sub", "fam", "_split")]
    D[FALL] = D[FALL].apply(pd.to_numeric, errors="coerce")
    TR, TE = clean_split(D[D._split == "train"].drop(columns="_split"), D[D._split == "test"].drop(columns="_split"), FALL); del D
    FEAT = [c for c in FALL if c not in CIC_DROP]; FAMF = fam_iot
    MERGE = {"DDoS": "Flood", "DoS": "Flood"}
elif DATASET == "edge":
    root = os.environ.get("EDGE_SEARCH_ROOT", "/kaggle/input")
    c = [f for f in glob.glob(os.path.join(root, "**", "*.csv"), recursive=True) if "dnn" in os.path.basename(f).lower() and "edge" in f.lower()]
    path = os.environ.get("EDGE_FILE", c[0] if c else "")
    assert path, "DNN-EdgeIIoT-dataset.csv not found; set EDGE_FILE"
    D = pd.read_csv(path, low_memory=False); D.columns = [x.strip() for x in D.columns]
    D["sub"] = D["Attack_type"].astype(str).str.strip(); D["fam"] = D["sub"].map(fam_edge)
    LEAK = ["frame.time", "ip.src", "ip.dst", "src_host", "dst_host", "proto_ipv4", "srcport", "dstport", "udp.port", "tcp.payload",
            "tcp.options", "http.file_data", "full_uri", "uri.query", "http.referer", "mqtt.msg", "transmit_timestamp", "timestamp", "mac",
            "tcp.ack_raw", "udp.stream", "trans_id", "checksum"]
    drop = [x for x in D.columns if x not in ("sub", "fam") and (any(p in x.lower() for p in LEAK) or x in ("Attack_label", "Attack_type"))]
    X = D.drop(columns=drop + ["sub", "fam"])
    for col in list(X.columns):
        if not pd.api.types.is_numeric_dtype(X[col]):
            num = pd.to_numeric(X[col], errors="coerce")
            if num.notna().mean() > 0.99: X[col] = num
            elif X[col].nunique() <= 50: X[col] = X[col].astype("category").cat.codes
            else: X = X.drop(columns=col)
    X = X.apply(pd.to_numeric, errors="coerce").astype(np.float32); X = X.loc[:, X.nunique(dropna=False) > 1]
    FEAT = list(X.columns); D = pd.concat([X, D[["sub", "fam"]]], axis=1); del X
    h = pd.util.hash_pandas_object(D[FEAT], index=False).values; D["_h"] = h
    nf = D.groupby("_h")["fam"].transform("nunique").values
    D = D[nf == 1].drop_duplicates(subset=["_h"]).drop(columns="_h").reset_index(drop=True)
    cnt = D["sub"].value_counts(); strat = D["sub"] if cnt.min() >= 2 else D["fam"]
    a, b = train_test_split(np.arange(len(D)), test_size=0.30, stratify=strat, random_state=0)
    TR, TE = D.iloc[a].reset_index(drop=True), D.iloc[b].reset_index(drop=True); del D
    FAMF = fam_edge; MERGE = {}
else:
    raise ValueError("DATASET must be ciciomt, ciciot or edge")

unk = sorted(set(TR.loc[TR.fam == "UNKNOWN", "sub"]) | set(TE.loc[TE.fam == "UNKNOWN", "sub"]))
assert not unk, f"Unmapped sub-types, please send this list: {unk}"
for d in (TR, TE): d[FEAT] = d[FEAT].astype(np.float32)
log9(f"{DATASET}: train {len(TR):,} / test {len(TE):,} unique rows, {len(FEAT)} features")
print("Features:", FEAT)
print(pd.DataFrame({"train": TR["sub"].value_counts(), "test": TE["sub"].value_counts()}).fillna(0).astype(int).to_string())

FAM = sorted(set(TR.fam) | set(TE.fam)); FI = {c: i for i, c in enumerate(FAM)}; KF = len(FAM)
LABS = sorted(set(TR["sub"]) | set(TE["sub"])); LI = {l: i for i, l in enumerate(LABS)}; KL = len(LABS)
L2F = np.array([FI[FAMF(l)] for l in LABS])
yf_tr, yf_te = TR.fam.map(FI).values, TE.fam.map(FI).values
yl_tr, yl_te = TR["sub"].map(LI).values, TE["sub"].map(LI).values
GROUPINGS = {"family": np.eye(KF)}
if MERGE:
    MCL = sorted(set(MERGE.get(c, c) for c in FAM)); A = np.zeros((KF, len(MCL)))
    for i, c in enumerate(FAM): A[i, MCL.index(MERGE.get(c, c))] = 1.0
    GROUPINGS["merged"] = A

# ============================================================
# conformal methods (group-level sets; g = group index of each sub-type: s2g)
# ============================================================
def cpq(s, a=ALPHA9):
    n = len(s)
    if n == 0: return 1.0
    lv = np.ceil((n + 1) * (1 - a)) / n
    return 1.0 if lv > 1 else float(np.quantile(s, lv, method="higher"))
def sub_scores(Pc, sc, s2g): return {s: 1 - Pc[sc == s, s2g[s]] for s in np.unique(sc)}

def q_marginal(Pc, yc): return np.full(Pc.shape[1], cpq(1 - Pc[np.arange(len(yc)), yc]))
def q_family(Pc, yc): return np.array([cpq(1 - Pc[yc == g, g]) for g in range(Pc.shape[1])])
def q_submax(Pc, yc, sc, s2g, pooled):
    qf = q_family(Pc, yc); q = qf.copy(); S = sub_scores(Pc, sc, s2g)
    for g in range(Pc.shape[1]):
        subs = [s for s in S if s2g[s] == g]
        if not subs: continue
        if not pooled: q[g] = max(cpq(S[s]) for s in subs); continue
        big = [s for s in subs if len(S[s]) >= NMIN9]; small = [s for s in subs if s not in big]
        vals = [cpq(S[s]) for s in big]
        if small:
            pool = np.concatenate([S[s] for s in small]); vals.append(cpq(pool) if len(pool) >= NMIN9 else qf[g])
        q[g] = max(vals)
    return q
def clustered_thresholds(S, rng):
    """Ding et al. (2023): split each class's scores into a clustering part (GAMMA) and a calibration part;
    classes with enough rows are embedded by score quantiles and clustered with k-means; each cluster shares
    one conformal threshold; the rest form a null cluster that uses the marginal threshold over all
    calibration-part scores. Returns {class: threshold}."""
    clus_part, cal_part = {}, {}
    for s, v in S.items():
        v = rng.permutation(v); m = int(np.floor(GAMMA * len(v))); clus_part[s], cal_part[s] = v[:m], v[m:]
    eligible = [s for s in S if len(clus_part[s]) >= 5 and len(cal_part[s]) >= NMIN9]
    q_null = cpq(np.concatenate(list(cal_part.values()))) if cal_part else 1.0
    th = {s: q_null for s in S}
    if len(eligible) >= 2:
        emb = np.array([np.quantile(clus_part[s], QLEVELS) for s in eligible])
        k = int(min(len(eligible), max(2, round(np.sqrt(len(eligible))))))
        lab = KMeans(n_clusters=k, n_init=10, random_state=0).fit_predict(emb)
        for c in range(k):
            mem = [s for s, l in zip(eligible, lab) if l == c]
            qc = cpq(np.concatenate([cal_part[s] for s in mem]))
            for s in mem: th[s] = qc
    elif len(eligible) == 1:
        th[eligible[0]] = cpq(cal_part[eligible[0]])
    return th
def q_clustered_family(Pc, yc, sc, s2g, rng):
    qf = q_family(Pc, yc); q = qf.copy(); th = clustered_thresholds(sub_scores(Pc, sc, s2g), rng)
    for g in range(Pc.shape[1]):
        vals = [th[s] for s in th if s2g[s] == g]
        if vals: q[g] = max(vals)
    return q
def label_sets(PLc, slc, PLe, rng=None, clustered=False):
    if clustered:
        th = clustered_thresholds({l: 1 - PLc[slc == l, l] for l in np.unique(slc)}, rng)
        q = np.array([th.get(l, 1.0) for l in range(PLc.shape[1])])
    else:
        q = np.array([cpq(1 - PLc[slc == l, l]) for l in range(PLc.shape[1])])
    return (1 - PLe) <= q[None, :]

def evaluate(S, ye, se, pred, ncal):
    size = S.sum(1); single = size == 1; cov = S[np.arange(len(ye)), ye]; err = pred != ye
    scv = {LABS[s]: cov[se == s].mean() for s in np.unique(se)}
    suff = {k: v for k, v in scv.items() if ncal.get(k, 0) >= NMIN9}; rare = {k: v for k, v in scv.items() if ncal.get(k, 0) < NMIN9}
    gcv = [cov[ye == g].mean() for g in np.unique(ye)]
    return ({"coverage": cov.mean(), "min_group_cov": min(gcv), "min_subtype_cov": min(scv.values()),
             "min_subtype_cov_sufficient": min(suff.values()) if suff else np.nan,
             "mean_cov_rare_subtypes": np.mean(list(rare.values())) if rare else np.nan, "n_rare_subtypes": len(rare),
             "n_subtypes_below_090": int(sum(v < 0.9 for v in scv.values())), "escalation": (~single).mean(),
             "empty": (size == 0).mean(), "avg_set_size": size.mean(), "errors_caught": (~single[err]).mean() if err.any() else np.nan}, scv)
def fit9(X, y, Xv, yv, seed):
    m = lgb.LGBMClassifier(objective="multiclass", learning_rate=0.1, num_leaves=63, n_estimators=1000, subsample=0.8, subsample_freq=1,
                           colsample_bytree=0.8, class_weight="balanced", n_jobs=-1, random_state=seed, verbose=-1)
    m.fit(X, y, eval_set=[(Xv, yv)], callbacks=[lgb.early_stopping(50, verbose=False)]); return m
def strat_ok(y): return y if np.bincount(y).min() >= 2 else None

# ============================================================
# main loop
# ============================================================
rows, subrows, clf = [], [], []
for seed in SEEDS9:
    log9(f"===== seed {seed} =====")
    rng = np.random.RandomState(seed)
    st = yl_tr if np.bincount(yl_tr)[np.bincount(yl_tr) > 0].min() >= 2 else yf_tr
    fit_pos, cal_pos = train_test_split(np.arange(len(TR)), test_size=0.3, stratify=st, random_state=seed)
    fit_all = TR.iloc[fit_pos]; cal_df = capf(TR.iloc[cal_pos], "sub", CAL_CAP9, seed + 100)
    yf_cal, yl_cal = cal_df.fam.map(FI).values, cal_df["sub"].map(LI).values
    fd = capf(fit_all, "fam", FIT_CAP9, seed); yfd = fd.fam.map(FI).values
    a, b = train_test_split(np.arange(len(fd)), test_size=0.1, stratify=strat_ok(yfd), random_state=seed)
    mf = fit9(fd[FEAT].iloc[a], yfd[a], fd[FEAT].iloc[b], yfd[b], seed)
    PF = np.zeros((len(TE), KF)); PFc = np.zeros((len(cal_df), KF))
    PF[:, mf.classes_] = mf.predict_proba(TE[FEAT]); PFc[:, mf.classes_] = mf.predict_proba(cal_df[FEAT]); del mf, fd
    ld = capf(fit_all, "sub", LAB_CAP9, seed); yld = ld["sub"].map(LI).values
    a, b = train_test_split(np.arange(len(ld)), test_size=0.1, stratify=strat_ok(yld), random_state=seed)
    ml = fit9(ld[FEAT].iloc[a], yld[a], ld[FEAT].iloc[b], yld[b], seed)
    PL = np.zeros((len(TE), KL)); PLc = np.zeros((len(cal_df), KL))
    PL[:, ml.classes_] = ml.predict_proba(TE[FEAT]); PLc[:, ml.classes_] = ml.predict_proba(cal_df[FEAT]); del ml, ld; gc.collect()
    clf.append({"seed": seed, "family_acc": accuracy_score(yf_te, PF.argmax(1)), "family_macroF1": f1_score(yf_te, PF.argmax(1), average="macro"),
                "label_acc": accuracy_score(yl_te, PL.argmax(1))})
    log9(f"  family acc {clf[-1]['family_acc']:.4f}, label acc {clf[-1]['label_acc']:.4f}")
    st_te = yl_te if np.bincount(yl_te)[np.bincount(yl_te) > 0].min() >= 2 else yf_te
    rc, re_ = train_test_split(np.arange(len(TE)), train_size=0.2, stratify=st_te, random_state=seed); rc, re_ = np.sort(rc), np.sort(re_)
    for gname, Ag in GROUPINGS.items():
        s2g = (np.eye(KF)[L2F] @ Ag).argmax(1); ALg = np.eye(KF)[L2F] @ Ag
        Pt, Pcl = PF @ Ag, PFc @ Ag; yt, ycl = s2g[yl_te], s2g[yl_cal]
        for dn in ["train_cal", "random_test_cal_20"]:
            if dn == "train_cal": Pc, yc, sc, PLcal = Pcl, ycl, yl_cal, PLc
            else: Pc, yc, sc, PLcal = Pt[rc], yt[rc], yl_te[rc], PL[rc]
            Pe, ye, se = Pt[re_], yt[re_], yl_te[re_]; PLe = PL[re_]
            ncal = {LABS[s]: int(n) for s, n in zip(*np.unique(sc, return_counts=True))}
            grp = lambda q: (1 - Pe) <= q[None, :]
            M = {"marginal": grp(q_marginal(Pc, yc)), "M1_family": grp(q_family(Pc, yc)),
                 "M2_subtype_max": grp(q_submax(Pc, yc, sc, s2g, False)), "M2_pooled_min19": grp(q_submax(Pc, yc, sc, s2g, True)),
                 "Clustered_family": grp(q_clustered_family(Pc, yc, sc, s2g, np.random.RandomState(seed))),
                 "M3_label_model": (label_sets(PLcal, sc, PLe).astype(float) @ ALg) > 0,
                 "Clustered_label": (label_sets(PLcal, sc, PLe, np.random.RandomState(seed), True).astype(float) @ ALg) > 0}
            predg = Pe.argmax(1); predl = (PLe @ ALg).argmax(1)
            for mn, S in M.items():
                res, scv = evaluate(S, ye, se, predl if "label" in mn.lower() else predg, ncal)
                rows.append({"dataset": DATASET, "seed": seed, "grouping": gname, "design": dn, "method": mn, **res})
                for s, v in scv.items(): subrows.append({"seed": seed, "grouping": gname, "design": dn, "method": mn, "subtype": s,
                                                         "family": FAMF(s), "n_cal": ncal.get(s, 0), "coverage": v})
    del PF, PFc, PL, PLc; gc.collect()

rz = save9(pd.DataFrame(rows), "run9_methods_raw.csv")
sz = save9(pd.DataFrame(subrows), "run9_subtype_cov_raw.csv")
save9(pd.DataFrame(clf), "run9_classification.csv")
def ms(df, keys, cols):
    g = df.groupby(keys, sort=False)[cols]; mu, sd = g.mean(), g.std(); out = mu.copy().astype(object)
    for c in cols: out[c] = [f"{x:.3f} ± {s:.3f}" if pd.notna(x) else "" for x, s in zip(mu[c], sd[c])]
    return out.reset_index()
COLS = ["coverage", "min_group_cov", "min_subtype_cov", "min_subtype_cov_sufficient", "mean_cov_rare_subtypes", "n_rare_subtypes",
        "n_subtypes_below_090", "escalation", "avg_set_size", "errors_caught"]
print(f"\n=== {DATASET}: METHOD COMPARISON (alpha={ALPHA9}; mean ± std over seeds) ===")
t = ms(rz, ["grouping", "design", "method"], COLS); print(t.to_string(index=False)); save9(t, "run9_methods_summary.csv")
print("\n=== SUB-TYPE COVERAGE (random_test_cal_20; mean over seeds) ===")
for gname in GROUPINGS:
    p = sz[(sz.design == "random_test_cal_20") & (sz.grouping == gname)].pivot_table(index=["family", "subtype"], columns="method", values="coverage").round(3)
    nc = sz[(sz.design == "random_test_cal_20") & (sz.grouping == gname)].groupby("subtype").n_cal.mean().round(0)
    p.insert(0, "n_cal", p.index.get_level_values(1).map(nc)); print(f"-- grouping: {gname}"); print(p.to_string())
save9(sz.groupby(["grouping", "design", "method", "family", "subtype"]).agg(coverage=("coverage", "mean"), n_cal=("n_cal", "mean")).reset_index(), "run9_subtype_cov_summary.csv")
with open(f"{OUT9}/run9_config.json", "w") as fh:
    json.dump({"dataset": DATASET, "features": FEAT, "seeds": SEEDS9, "alpha": ALPHA9, "n_min": NMIN9, "gamma": GAMMA, "qlevels": QLEVELS}, fh, indent=1)
zp9 = os.path.join(os.path.dirname(OUT9.rstrip("/")), f"results_run9_{DATASET}.zip")
with zipfile.ZipFile(zp9, "w", zipfile.ZIP_DEFLATED) as z:
    for f in sorted(os.listdir(OUT9)): z.write(os.path.join(OUT9, f), arcname=f)
log9(f"Done. Download {zp9}")
