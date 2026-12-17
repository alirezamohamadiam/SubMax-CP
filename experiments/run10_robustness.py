# ============================================================
# Run 10 — Robustness of the sub-type coverage results (Kaggle CPU)
# Same data, features, splits and methods as Run 9, varied along three axes:
#   classifier : LightGBM (as Run 9), ExtraTrees, MLP
#   score      : LAC (1 - p_true, as Run 9) and APS (adaptive prediction sets, non-randomised)
#   alpha      : 0.01, 0.025, 0.05, 0.10  (pooling size n_min = ceil((1-alpha)/alpha) = 99, 39, 19, 9)
# Set DATASET (env) to "ciciomt", "ciciot" or "edge"; CLFS (env, comma list) to choose classifiers.
# Results are saved after each classifier, so a failure in one does not lose the others.
# ============================================================
import os, glob, time, gc, json, zipfile, warnings, traceback
import numpy as np, pandas as pd
import lightgbm as lgb
from sklearn.model_selection import train_test_split
from sklearn.cluster import KMeans
from sklearn.metrics import f1_score, accuracy_score
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
warnings.filterwarnings("ignore")
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 60); pd.set_option("display.max_rows", 400)

DATASET = os.environ.get("DATASET", "ciciomt")
CLFS = [c.strip() for c in os.environ.get("CLFS", "lgbm,et,mlp").split(",") if c.strip()]
OUT = os.environ.get("OUT_DIR10", f"/kaggle/working/run10_{DATASET}")
SEEDS = [0, 1, 2]
ALPHAS = [0.01, 0.025, 0.05, 0.10]
SCORES = ["LAC", "APS"]
GAMMA = 0.30
CAPS = {"lgbm": (200_000, 60_000), "et": (60_000, 20_000), "mlp": (60_000, 20_000)}   # (per family, per sub-type) fit caps
CAL_CAP = 30_000
os.makedirs(OUT, exist_ok=True)
T0 = time.time()
def log(m): print(f"[{time.time()-T0:7.1f}s] {m}", flush=True)
def save(df, name): df.to_csv(f"{OUT}/{name}", index=False); return df
def nmin_of(a): return int(np.ceil((1 - a) / a - 1e-9))

# ---------------- family maps and loaders (identical to Run 9) ----------------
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
def clean_split(tr, te, F):
    htr = pd.util.hash_pandas_object(tr[F], index=False).values; hte = pd.util.hash_pandas_object(te[F], index=False).values
    tr = tr.assign(_h=htr); te = te.assign(_h=hte)
    nun = tr.groupby("_h")["fam"].transform("nunique").values
    tr = tr[nun == 1].drop_duplicates(subset=["_h"]).reset_index(drop=True)
    te = te[~np.isin(hte, np.unique(htr))].drop_duplicates(subset=["_h"]).reset_index(drop=True)
    return tr.drop(columns="_h"), te.drop(columns="_h")

if DATASET == "ciciomt":
    TRP = os.environ.get("TRAIN_PATH", "/kaggle/input/datasets/amineipad/cic-iomt-dataset-2024/train_iomt.csv")
    TEP = os.environ.get("TEST_PATH", "/kaggle/input/datasets/amineipad/cic-iomt-dataset-2024/test_iomt.csv")
    if not os.path.exists(TRP):
        c = glob.glob("/kaggle/input/**/train_iomt.csv", recursive=True); TRP = c[0] if c else TRP
        c = glob.glob("/kaggle/input/**/test_iomt.csv", recursive=True); TEP = c[0] if c else TEP
    tr = pd.read_csv(TRP); te = pd.read_csv(TEP)
    for d in (tr, te):
        d.columns = norm_cols(d.columns); d["sub"] = d["label"].astype(str).str.strip(); d["fam"] = d["sub"].map(fam_iomt)
    FALL = [c for c in tr.columns if c not in ("label", "sub", "fam")]
    for d in (tr, te): d[FALL] = d[FALL].apply(pd.to_numeric, errors="coerce")
    TR, TE = clean_split(tr, te, FALL); del tr, te
    FEAT = [c for c in FALL if c not in CIC_DROP]; FAMF = fam_iomt; MERGE = {"DDoS": "Flood", "DoS": "Flood"}
elif DATASET == "ciciot":
    root = os.environ.get("CIOT_SEARCH_ROOT", "/kaggle/input"); files = []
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
            ch["sub"] = ch[lab].astype(str).str.strip(); r = np.random.RandomState(gid)
            idx = np.concatenate([g if len(g) <= 1500 else r.choice(g, 1500, replace=False) for g in ch.groupby("sub").indices.values()])
            s = ch.iloc[np.sort(idx)].drop(columns=[lab] if lab != "sub" else []).copy(); s["_split"] = split_of(f); parts.append(s); gid += 1
    D = pd.concat(parts, ignore_index=True); del parts
    D = D.drop(columns=[c for c in D.columns if c.lower().startswith("unnamed") or c.lower() in ("index", "id")]); D["fam"] = D["sub"].map(fam_iot)
    FALL = [c for c in D.columns if c not in ("sub", "fam", "_split")]
    D[FALL] = D[FALL].apply(pd.to_numeric, errors="coerce")
    TR, TE = clean_split(D[D._split == "train"].drop(columns="_split"), D[D._split == "test"].drop(columns="_split"), FALL); del D
    FEAT = [c for c in FALL if c not in CIC_DROP]; FAMF = fam_iot; MERGE = {"DDoS": "Flood", "DoS": "Flood"}
elif DATASET == "edge":
    root = os.environ.get("EDGE_SEARCH_ROOT", "/kaggle/input")
    c = [f for f in glob.glob(os.path.join(root, "**", "*.csv"), recursive=True) if "dnn" in os.path.basename(f).lower() and "edge" in f.lower()]
    path = os.environ.get("EDGE_FILE", c[0] if c else ""); assert path, "DNN-EdgeIIoT-dataset.csv not found; set EDGE_FILE"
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
    D["_h"] = pd.util.hash_pandas_object(D[FEAT], index=False).values
    nf = D.groupby("_h")["fam"].transform("nunique").values
    D = D[nf == 1].drop_duplicates(subset=["_h"]).drop(columns="_h").reset_index(drop=True)
    cnt = D["sub"].value_counts(); strat = D["sub"] if cnt.min() >= 2 else D["fam"]
    a, b = train_test_split(np.arange(len(D)), test_size=0.30, stratify=strat, random_state=0)
    TR, TE = D.iloc[a].reset_index(drop=True), D.iloc[b].reset_index(drop=True); del D
    FAMF = fam_edge; MERGE = {}
else:
    raise ValueError("DATASET must be ciciomt, ciciot or edge")

unk = sorted(set(TR.loc[TR.fam == "UNKNOWN", "sub"]) | set(TE.loc[TE.fam == "UNKNOWN", "sub"]))
assert not unk, f"Unmapped sub-types: {unk}"
for d in (TR, TE): d[FEAT] = d[FEAT].astype(np.float32)
log(f"{DATASET}: train {len(TR):,} / test {len(TE):,} unique rows, {len(FEAT)} features; classifiers {CLFS}")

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
MAIN_GROUPING = "merged" if MERGE else "family"

# ---------------- scores ----------------
def score_matrix(P, kind):
    """Non-conformity score of assigning each class: LAC = 1 - p; APS = total mass of classes at least as likely."""
    P = P.astype(np.float32)
    if kind == "LAC": return 1.0 - P
    order = np.argsort(-P, axis=1); cs = np.cumsum(np.take_along_axis(P, order, 1), axis=1)
    S = np.empty_like(P); np.put_along_axis(S, order, np.minimum(cs, 1.0), 1); return S

# ---------------- conformal thresholds (score vectors of the TRUE group) ----------------
EPS = 1e-9
def cpq(s, a):
    n = len(s)
    if n == 0: return np.inf
    lv = np.ceil((n + 1) * (1 - a)) / n
    return np.inf if lv > 1 else float(np.quantile(s, lv, method="higher"))
def q_marginal(st, G, a): return np.full(G, cpq(st, a))
def q_family(st, yc, G, a): return np.array([cpq(st[yc == g], a) for g in range(G)])
def q_submax(st, yc, sc, s2g, G, a, pooled):
    nmin = nmin_of(a); qf = q_family(st, yc, G, a); q = qf.copy()
    S = {s: st[sc == s] for s in np.unique(sc)}
    for g in range(G):
        subs = [s for s in S if s2g[s] == g]
        if not subs: continue
        if not pooled: q[g] = max(cpq(S[s], a) for s in subs); continue
        big = [s for s in subs if len(S[s]) >= nmin]; small = [s for s in subs if s not in big]
        vals = [cpq(S[s], a) for s in big]
        if small:
            pool = np.concatenate([S[s] for s in small]); vals.append(cpq(pool, a) if len(pool) >= nmin else qf[g])
        q[g] = max(vals)
    return q
def clustered_thresholds(S, rng, a):
    nmin = nmin_of(a); ql = [0.5, 0.6, 0.7, 0.8, 0.9, 1 - a]; clus, cal = {}, {}
    for s, v in S.items():
        v = rng.permutation(v); m = int(np.floor(GAMMA * len(v))); clus[s], cal[s] = v[:m], v[m:]
    elig = [s for s in S if len(clus[s]) >= 5 and len(cal[s]) >= nmin]
    q_null = cpq(np.concatenate(list(cal.values())), a) if cal else np.inf
    th = {s: q_null for s in S}
    if len(elig) >= 2:
        emb = np.array([np.quantile(clus[s], ql) for s in elig]); k = int(min(len(elig), max(2, round(np.sqrt(len(elig))))))
        lab = KMeans(n_clusters=k, n_init=10, random_state=0).fit_predict(emb)
        for c in range(k):
            mem = [s for s, l in zip(elig, lab) if l == c]; qc = cpq(np.concatenate([cal[s] for s in mem]), a)
            for s in mem: th[s] = qc
    elif len(elig) == 1: th[elig[0]] = cpq(cal[elig[0]], a)
    return th
def q_clustered_family(st, yc, sc, s2g, G, a, rng):
    q = q_family(st, yc, G, a); th = clustered_thresholds({s: st[sc == s] for s in np.unique(sc)}, rng, a)
    for g in range(G):
        vals = [th[s] for s in th if s2g[s] == g]
        if vals: q[g] = max(vals)
    return q
def label_q(slt, slc, a, rng=None, clustered=False):
    if clustered:
        th = clustered_thresholds({l: slt[slc == l] for l in np.unique(slc)}, rng, a)
        return np.array([th.get(l, np.inf) for l in range(KL)])
    return np.array([cpq(slt[slc == l], a) for l in range(KL)])

def evaluate(S, ye, se, pred, ncal_arr, nmin):
    size = S.sum(1); single = size == 1; cov = S[np.arange(len(ye)), ye].astype(float); err = pred != ye
    n_s = np.bincount(se, minlength=KL); c_s = np.bincount(se, weights=cov, minlength=KL)
    present = np.where(n_s > 0)[0]; scv = {LABS[s]: c_s[s] / n_s[s] for s in present}
    suff = [scv[LABS[s]] for s in present if ncal_arr[s] >= nmin]; rare = [scv[LABS[s]] for s in present if ncal_arr[s] < nmin]
    gcv = [cov[ye == g].mean() for g in np.unique(ye)]
    return ({"coverage": cov.mean(), "min_group_cov": min(gcv), "min_subtype_cov": min(scv.values()),
             "min_subtype_cov_sufficient": min(suff) if suff else np.nan, "mean_cov_rare_subtypes": np.mean(rare) if rare else np.nan,
             "n_rare_subtypes": len(rare), "n_subtypes_below_090": int(sum(v < 0.9 for v in scv.values())),
             "escalation": (~single).mean(), "empty": (size == 0).mean(), "avg_set_size": size.mean(),
             "errors_caught": (~single[err]).mean() if err.any() else np.nan}, scv)

# ---------------- classifiers ----------------
def sanitize(X):
    X = np.asarray(X, dtype=np.float64); X = np.nan_to_num(X, nan=0.0, posinf=1e12, neginf=-1e12)
    return np.sign(X) * np.log1p(np.abs(X))                        # signed log: tames heavy-tailed traffic features
class Model:
    def __init__(self, kind, seed): self.kind, self.seed = kind, seed
    def fit(self, X, y):
        if self.kind == "lgbm":
            a, b = train_test_split(np.arange(len(y)), test_size=0.1, stratify=y if np.bincount(y)[np.bincount(y) > 0].min() >= 2 else None,
                                    random_state=self.seed)
            self.m = lgb.LGBMClassifier(objective="multiclass", learning_rate=0.1, num_leaves=63, n_estimators=1000, subsample=0.8,
                                        subsample_freq=1, colsample_bytree=0.8, class_weight="balanced", n_jobs=-1, random_state=self.seed, verbose=-1)
            self.m.fit(X.iloc[a], y[a], eval_set=[(X.iloc[b], y[b])], callbacks=[lgb.early_stopping(50, verbose=False)])
        elif self.kind == "et":
            self.m = ExtraTreesClassifier(n_estimators=200, min_samples_leaf=2, max_features="sqrt", class_weight="balanced",
                                          n_jobs=-1, random_state=self.seed)
            self.m.fit(sanitize(X), y)
        elif self.kind == "mlp":
            Z = sanitize(X); self.sc = StandardScaler().fit(Z)
            self.m = MLPClassifier(hidden_layer_sizes=(128, 64), batch_size=512, learning_rate_init=1e-3, max_iter=60,
                                   early_stopping=True, n_iter_no_change=5, random_state=self.seed)
            self.m.fit(self.sc.transform(Z), y)
        else: raise ValueError(self.kind)
        return self
    def proba(self, X, K):
        out = np.zeros((len(X), K), dtype=np.float32)
        for i in range(0, len(X), 200_000):
            Xi = X.iloc[i:i + 200_000]
            if self.kind == "lgbm": p = self.m.predict_proba(Xi)
            elif self.kind == "et": p = self.m.predict_proba(sanitize(Xi))
            else: p = self.m.predict_proba(self.sc.transform(sanitize(Xi)))
            out[i:i + len(Xi)][:, self.m.classes_] = p
        return out

# ---------------- main loop ----------------
rows, subrows, clf_rows = [], [], []
def flush():
    if rows: save(pd.DataFrame(rows), "run10_methods_raw.csv")
    if subrows: save(pd.DataFrame(subrows), "run10_subtype_cov_raw.csv")
    if clf_rows: save(pd.DataFrame(clf_rows), "run10_classification.csv")

for kind in CLFS:
    fcap, lcap = CAPS[kind]
    try:
        for seed in SEEDS:
            log(f"===== {kind} / seed {seed} =====")
            st = yl_tr if np.bincount(yl_tr)[np.bincount(yl_tr) > 0].min() >= 2 else yf_tr
            fit_pos, cal_pos = train_test_split(np.arange(len(TR)), test_size=0.3, stratify=st, random_state=seed)   # same as Run 9
            fit_all = TR.iloc[fit_pos]; cal_df = capf(TR.iloc[cal_pos], "sub", CAL_CAP, seed + 100)
            yl_cal = cal_df["sub"].map(LI).values
            fd = capf(fit_all, "fam", fcap, seed); mf = Model(kind, seed).fit(fd[FEAT], fd.fam.map(FI).values)
            PF, PFc = mf.proba(TE[FEAT], KF), mf.proba(cal_df[FEAT], KF); del mf, fd; gc.collect()
            log("  family model done")
            ld = capf(fit_all, "sub", lcap, seed); ml = Model(kind, seed).fit(ld[FEAT], ld["sub"].map(LI).values)
            PL, PLc = ml.proba(TE[FEAT], KL), ml.proba(cal_df[FEAT], KL); del ml, ld; gc.collect()
            clf_rows.append({"dataset": DATASET, "classifier": kind, "seed": seed, "family_acc": accuracy_score(yf_te, PF.argmax(1)),
                             "family_macroF1": f1_score(yf_te, PF.argmax(1), average="macro"), "label_acc": accuracy_score(yl_te, PL.argmax(1)),
                             "label_macroF1": f1_score(yl_te, PL.argmax(1), average="macro")})
            log(f"  family acc {clf_rows[-1]['family_acc']:.4f} / F1 {clf_rows[-1]['family_macroF1']:.4f}; label acc {clf_rows[-1]['label_acc']:.4f}")
            st_te = yl_te if np.bincount(yl_te)[np.bincount(yl_te) > 0].min() >= 2 else yf_te
            rc, re_ = train_test_split(np.arange(len(TE)), train_size=0.2, stratify=st_te, random_state=seed); rc, re_ = np.sort(rc), np.sort(re_)
            for gname, Ag in GROUPINGS.items():
                ALg = np.eye(KF)[L2F] @ Ag; s2g = ALg.argmax(1); G = Ag.shape[1]
                Pt, Pcl = (PF @ Ag).astype(np.float32), (PFc @ Ag).astype(np.float32); yt, ycl = s2g[yl_te], s2g[yl_cal]
                predl_all = (PL @ ALg).argmax(1); predg_all = Pt.argmax(1)
                for score in SCORES:
                    St, Scl = score_matrix(Pt, score), score_matrix(Pcl, score)
                    SLt, SLc = score_matrix(PL, score), score_matrix(PLc, score)
                    for dn in ["train_cal", "random_test_cal_20"]:
                        if dn == "train_cal": Sc, yc, sc, SLcal = Scl, ycl, yl_cal, SLc
                        else: Sc, yc, sc, SLcal = St[rc], yt[rc], yl_te[rc], SLt[rc]
                        Se, ye, se, SLe = St[re_], yt[re_], yl_te[re_], SLt[re_]
                        stv = Sc[np.arange(len(yc)), yc]; slt = SLcal[np.arange(len(sc)), sc]
                        ncal_arr = np.bincount(sc, minlength=KL)
                        predg, predl = predg_all[re_], predl_all[re_]
                        for a in ALPHAS:
                            nm = nmin_of(a); grp = lambda q: Se <= (q[None, :] + EPS)
                            lab2g = lambda ql: ((SLe <= (ql[None, :] + EPS)).astype(np.float32) @ ALg) > 0
                            M = {"marginal": grp(q_marginal(stv, G, a)), "M1_family": grp(q_family(stv, yc, G, a)),
                                 "M2_subtype_max": grp(q_submax(stv, yc, sc, s2g, G, a, False)),
                                 "M2_pooled": grp(q_submax(stv, yc, sc, s2g, G, a, True)),
                                 "Clustered_family": grp(q_clustered_family(stv, yc, sc, s2g, G, a, np.random.RandomState(seed))),
                                 "M3_label_model": lab2g(label_q(slt, sc, a)),
                                 "Clustered_label": lab2g(label_q(slt, sc, a, np.random.RandomState(seed), True))}
                            for mn, S in M.items():
                                res, scv = evaluate(S, ye, se, predl if "label" in mn.lower() else predg, ncal_arr, nm)
                                rows.append({"dataset": DATASET, "classifier": kind, "score": score, "alpha": a, "n_min": nm, "seed": seed,
                                             "grouping": gname, "design": dn, "method": mn, **res})
                                for s, v in scv.items():
                                    subrows.append({"classifier": kind, "score": score, "alpha": a, "seed": seed, "grouping": gname, "design": dn,
                                                    "method": mn, "subtype": s, "family": FAMF(s), "n_cal": int(ncal_arr[LI[s]]), "coverage": round(v, 5)})
            del PF, PFc, PL, PLc; gc.collect(); flush()
    except Exception:
        log(f"!!! classifier {kind} failed; continuing with the others"); traceback.print_exc(); flush()

# ---------------- summaries ----------------
flush()
rz = pd.DataFrame(rows)
if len(rz):
    KEY = ["min_subtype_cov_sufficient", "escalation", "coverage", "n_subtypes_below_090", "mean_cov_rare_subtypes"]
    main = rz[(rz.grouping == MAIN_GROUPING) & (rz.design == "random_test_cal_20")]
    t1 = main[(main.alpha == 0.05)].groupby(["classifier", "score", "method"], sort=False)[KEY].mean().round(3)
    print(f"\n=== {DATASET} [{MAIN_GROUPING}, random_test_cal_20, alpha=0.05]: classifier x score ===\n{t1.to_string()}")
    t2 = main[main.score == "LAC"].pivot_table(index=["classifier", "method"], columns="alpha",
                                               values=["min_subtype_cov_sufficient", "escalation"], aggfunc="mean").round(3)
    print(f"\n=== {DATASET} [{MAIN_GROUPING}, random_test_cal_20, LAC]: across alpha ===\n{t2.to_string()}")
    t3 = rz.groupby(["grouping", "design", "classifier", "score", "alpha", "method"], sort=False)[KEY + ["avg_set_size", "empty"]].agg(["mean", "std"]).round(4)
    t3.columns = [f"{a}_{b}" for a, b in t3.columns]; t3.reset_index().to_csv(f"{OUT}/run10_methods_summary.csv", index=False)
    # target check: does each method reach 1 - alpha on every sufficient sub-type?
    rz["meets_target"] = rz.min_subtype_cov_sufficient >= (1 - rz.alpha) - 0.01
    t4 = rz[rz.design == "random_test_cal_20"].groupby(["grouping", "method"])["meets_target"].mean().unstack(0).round(3)
    print(f"\n=== {DATASET}: share of (classifier, score, alpha, seed) settings where min sufficient sub-type coverage >= 1-alpha-0.01 ===\n{t4.to_string()}")
if subrows:
    sz = pd.DataFrame(subrows)
    p = sz[(sz.grouping == MAIN_GROUPING) & (sz.design == "random_test_cal_20") & (sz.alpha == 0.05) & (sz.score == "LAC")]
    p = p.pivot_table(index=["family", "subtype"], columns=["classifier", "method"], values="coverage").round(3)
    print(f"\n=== {DATASET}: sub-type coverage, alpha=0.05, LAC ===\n{p.to_string()}")
with open(f"{OUT}/run10_config.json", "w") as fh:
    json.dump({"dataset": DATASET, "classifiers": CLFS, "caps": CAPS, "features": FEAT, "seeds": SEEDS, "alphas": ALPHAS,
               "scores": SCORES, "gamma": GAMMA, "cal_cap": CAL_CAP}, fh, indent=1)
log("Done.")
