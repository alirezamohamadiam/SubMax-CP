# ============================================================
# CICIoMT2024 — Run 4b: calibration in TRUE capture-time order (Kaggle CPU, one cell)
# Paste after Run 3/4/5 (reuses cleaned data in memory) or run alone (reloads data).
#
# Background: IAT in the published CSVs is (Unix capture time)/10 on non-flood files and
# /20 on flood files (window of 100 packets, 5 timestamp packets; the first window of each
# 10-MB sub-capture holds 6 -> IAT ~ time*6/100). Rows of a file are NOT in time order
# (sub-captures were merged in os.listdir order), so Run 4's "first rows of each file"
# was file order, not time. Here every row gets a decoded capture time and the designs
# are rebuilt in true time order.
#
#  (T0) decode a capture time for every test row; report how many rows got one
#  (T1) designs, F_noIAT model, 6-class and merged Flood, methods M1 (family Mondrian)
#       and M2p (sub-type Mondrian, sub-types with <19 calibration rows pooled):
#         random_label_20      : random 20% per label (reference)
#         time_first20_label   : earliest 20% of each label's rows -> evaluate on the rest
#         time_first10_last50  : earliest 10% -> latest 50%
#         train_cal            : training-side calibration (reference)
#  (T2) rolling recalibration in time: each label split into 10 time windows;
#       calibrate on window w-L, evaluate on window w (L=1,2,3,5,9); cumulative
#  (T3) Benign by local hour of day (ADT = UTC-3): error rate and coverage, to test a
#       day/night shift in the ~22-h Benign capture
# Expected run time: ~15-25 min (three LightGBM fits).
# ============================================================
import os, time, gc, json, zipfile, warnings
import numpy as np, pandas as pd
import lightgbm as lgb
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
warnings.filterwarnings("ignore")
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 60); pd.set_option("display.max_rows", 300)

B_TRAIN = os.environ.get("TRAIN_PATH", "/kaggle/input/datasets/amineipad/cic-iomt-dataset-2024/train_iomt.csv")
B_TEST  = os.environ.get("TEST_PATH",  "/kaggle/input/datasets/amineipad/cic-iomt-dataset-2024/test_iomt.csv")
B_OUT   = os.environ.get("OUT_DIR4B",  "/kaggle/working/run4b")
B_LABEL = "label"
B_SEEDS = [0, 1, 2]
B_FIT_CAP = int(os.environ.get("MAX_PER_CLASS_FIT", 300_000)); B_CAL_CAP = 50_000
B_ALPHA = 0.05; B_NMIN = int(np.ceil((1 - B_ALPHA) / B_ALPHA))
B_W = 10; B_LAGS = [1, 2, 3, 5, 9]
B_TZ = -3                                   # ADT offset used for hour-of-day
os.makedirs(B_OUT, exist_ok=True)
TB = time.time()
def logb(m): print(f"[{time.time()-TB:7.1f}s] {m}", flush=True)
def saveb(df, name, index=False): df.to_csv(f"{B_OUT}/{name}", index=index); return df

def famb(s):
    t = str(s).lower().replace("_", " ").replace("-", " ")
    if "benign" in t: return "Benign"
    if "mqtt" in t or "connect flood" in t or "publish flood" in t or "malformed" in t: return "MQTT"
    if "spoof" in t or "arp" in t: return "Spoofing"
    if "recon" in t or "scan" in t or "sweep" in t: return "Recon"
    if "ddos" in t: return "DDoS"
    if "dos" in t: return "DoS"
    return "UNKNOWN"

# ---------------- data (reuse or rebuild with the Run 3 rule; keep IAT in float64) ----------------
_c = [(globals().get(a), globals().get(b)) for a, b in [("TR5", "TE5"), ("TR", "TE"), ("train_c", "test_c")]]
_c = [x for x in _c if x[0] is not None and x[1] is not None and "_row" in x[1].columns]
if _c:
    TRB, TEB = _c[0]; logb("Reusing cleaned data from an earlier run (IAT stored as float32: ~3-min time resolution)")
else:
    logb("No earlier state -> loading and cleaning (Run 3 rule)")
    tr = pd.read_csv(B_TRAIN); te = pd.read_csv(B_TEST)
    for df in (tr, te): df.columns = [c.strip().replace(" ", "_") for c in df.columns]
    F_ = [c for c in tr.columns if c != B_LABEL]
    for df in (tr, te):
        df[F_] = df[F_].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
        df[B_LABEL] = df[B_LABEL].astype(str).str.strip(); df["family"] = df[B_LABEL].map(famb); df["_row"] = np.arange(len(df))
    htr = pd.util.hash_pandas_object(tr[F_], index=False).values; hte = pd.util.hash_pandas_object(te[F_], index=False).values
    tr["_h"] = htr; te["_h"] = hte
    nun = tr.groupby("_h")["family"].transform("nunique").values; tin = np.isin(hte, np.unique(htr))
    TRB = tr[nun == 1].drop_duplicates(subset=["_h", "family"]).reset_index(drop=True)
    TEB = te[~tin].drop_duplicates(subset=["_h"]).sort_values("_row").reset_index(drop=True)
    TEB["IAT64"] = TEB["IAT"].astype(np.float64)
    for df in (TRB, TEB): df[F_] = df[F_].astype(np.float32)
    del tr, te, htr, hte, nun, tin; gc.collect()
TEB = TEB.sort_values("_row").reset_index(drop=True)
FEB = [c for c in TRB.columns if c not in (B_LABEL, "family", "_row", "_h", "IAT64")]
F_NOIAT = [f for f in FEB if f not in ("Drate", "Srate", "LLC", "IAT")]

# ============================================================
# (T0) decode capture time per test row
# ============================================================
iat = (TEB["IAT64"] if "IAT64" in TEB.columns else TEB["IAT"]).astype(np.float64).values
labs_te = TEB[B_LABEL].values
t = np.full(len(TEB), np.nan)
dec_rows = []
for l in np.unique(labs_te):
    m = np.where(labs_te == l)[0]; v = iat[m]
    flood = (v > 1e6).mean() > 0.9
    tl = np.full(len(m), np.nan)
    MAX_DEV = 1.0e5                                                   # seconds (~28 h) around the label's typical time
    if flood:
        cand = v[(v > 7.0e7) & (v < 9.5e7)]
        T = np.median(cand) * 20 if len(cand) else np.nan             # typical capture time of this label
        a = np.abs(v * 20 - T) < MAX_DEV;      tl[a] = v[a] * 20      # window with 5 timestamp packets / 100
        b = np.abs(v * 100 / 6 - T) < MAX_DEV; tl[b] = v[b] * 100 / 6 # first window of a sub-capture (6 / 100)
    else:
        cand = v[v > 1e6]
        T = np.median(cand) * 10 if len(cand) else np.nan
        a = np.abs(v * 10 - T) < MAX_DEV;      tl[a] = v[a] * 10      # window with 1 timestamp packet / 10
    # rows left without a time (partial windows, other artefacts) take their neighbour's below
    s = pd.Series(tl).ffill().bfill().values                          # rows without a timestamp take their neighbour's
    t[m] = s
    dec_rows.append({"label": l, "family": famb(l), "flood_regime": bool(flood), "rows": len(m),
                     "rows_with_own_timestamp": float(np.mean(~np.isnan(tl))),
                     "start_UTC": pd.to_datetime(np.nanmin(s), unit="s"), "end_UTC": pd.to_datetime(np.nanmax(s), unit="s"),
                     "span_hours": (np.nanmax(s) - np.nanmin(s)) / 3600})
dec = saveb(pd.DataFrame(dec_rows).sort_values("start_UTC"), "run4b_T0_decoded_time_per_label.csv")
print("\n=== (T0) DECODED CAPTURE TIME PER LABEL (clean test set) ===")
print(dec.round(3).to_string(index=False))
TEB["_t"] = t
TEB["_hour_local"] = ((pd.to_datetime(TEB["_t"], unit="s") + pd.Timedelta(hours=B_TZ)).dt.hour).values

# time rank within label and time windows
r_time = np.zeros(len(TEB))
for l in np.unique(labs_te):
    m = np.where(labs_te == l)[0]
    order = np.lexsort((TEB["_row"].values[m], t[m]))                 # time, ties by file row
    rk = np.empty(len(m)); rk[order] = np.arange(len(m)) / len(m); r_time[m] = rk
win_t = np.minimum((r_time * B_W).astype(int), B_W - 1)

# ---------------- encodings ----------------
FAM = sorted(TRB.family.unique()); FI = {c: i for i, c in enumerate(FAM)}; KF = len(FAM)
LABS = sorted(set(TRB[B_LABEL]) | set(TEB[B_LABEL])); LI = {l: i for i, l in enumerate(LABS)}
L2F = np.array([FI[famb(l)] for l in LABS])
MG = {"DDoS": "Flood", "DoS": "Flood"}; MCL = sorted(set(MG.get(c, c) for c in FAM))
F2M = np.array([MCL.index(MG.get(c, c)) for c in FAM]); A_FM = np.zeros((KF, len(MCL))); A_FM[np.arange(KF), F2M] = 1.0
yf_tr, yf_te = TRB.family.map(FI).values, TEB.family.map(FI).values
yl_tr, yl_te = TRB[B_LABEL].map(LI).values, TEB[B_LABEL].map(LI).values
iBen = FI["Benign"]

def cpq(s, a):
    n = len(s)
    if n == 0: return 1.0
    lv = np.ceil((n + 1) * (1 - a)) / n
    return 1.0 if lv > 1 else float(np.quantile(s, lv, method="higher"))
def q_family(Pc, yc): return np.array([cpq(1 - Pc[yc == g, g], B_ALPHA) for g in range(Pc.shape[1])])
def q_subtype_pooled(Pc, yc, sc, s2g):
    G = Pc.shape[1]; qf = q_family(Pc, yc); q = qf.copy()
    for g in range(G):
        subs = [s for s in np.unique(sc) if s2g[s] == g]
        if not subs: continue
        big = [s for s in subs if (sc == s).sum() >= B_NMIN]; small = [s for s in subs if s not in big]
        vals = [cpq(1 - Pc[sc == s, g], B_ALPHA) for s in big]
        if small:
            m = np.isin(sc, small); vals.append(cpq(1 - Pc[m, g], B_ALPHA) if m.sum() >= B_NMIN else qf[g])
        q[g] = max(vals)
    return q
def evaluate(q, Pe, ye, se, names):
    S = (1 - Pe) <= q[None, :]; size = S.sum(1); single = size == 1
    cov = S[np.arange(len(ye)), ye]; err = Pe.argmax(1) != ye
    gc_ = {g: cov[ye == g].mean() for g in np.unique(ye)}
    sc_ = {LABS[s]: cov[se == s].mean() for s in np.unique(se)}
    ws = min(sc_, key=sc_.get); wg = min(gc_, key=gc_.get)
    return {"coverage": cov.mean(), "min_group_cov": gc_[wg], "worst_group": names[int(wg)], "min_subtype_cov": sc_[ws],
            "worst_subtype": ws, "n_subtypes_below_090": int(sum(v < 0.9 for v in sc_.values())),
            "escalation": (~single).mean(), "errors_caught": (~single[err]).mean() if err.any() else np.nan}, cov
def capc(df, col, n, seed):
    r = np.random.RandomState(seed); idx = []
    for _, g in df.groupby(col).indices.items(): idx.append(g if len(g) <= n else r.choice(g, n, replace=False))
    return df.iloc[np.concatenate(idx)].reset_index(drop=True)

# ============================================================
# (T1)-(T3) main loop (F_noIAT only: the deployable model)
# ============================================================
rows, roll, hour_rows = [], [], []
for seed in B_SEEDS:
    logb(f"===== seed {seed} =====")
    fit_pos, cal_pos = train_test_split(np.arange(len(TRB)), test_size=0.3, stratify=yl_tr, random_state=seed)
    fd = capc(TRB.iloc[fit_pos], "family", B_FIT_CAP, seed); cal_df = capc(TRB.iloc[cal_pos], B_LABEL, B_CAL_CAP, seed + 100)
    a, b = train_test_split(np.arange(len(fd)), test_size=0.1, stratify=fd.family.map(FI).values, random_state=seed)
    m = lgb.LGBMClassifier(objective="multiclass", learning_rate=0.1, num_leaves=63, n_estimators=1000, subsample=0.8, subsample_freq=1,
                           colsample_bytree=0.8, class_weight="balanced", n_jobs=-1, random_state=seed, verbose=-1)
    m.fit(fd[F_NOIAT].iloc[a], fd.family.map(FI).values[a], eval_set=[(fd[F_NOIAT].iloc[b], fd.family.map(FI).values[b])],
          callbacks=[lgb.early_stopping(50, verbose=False)])
    logb("  model fitted")
    PF, PFc = m.predict_proba(TEB[F_NOIAT]), m.predict_proba(cal_df[F_NOIAT]); del m, fd; gc.collect()
    yl_cal = cal_df[B_LABEL].map(LI).values
    rc, re_ = train_test_split(np.arange(len(TEB)), train_size=0.2, stratify=yl_te, random_state=seed)
    designs = {"random_label_20": (np.sort(rc), np.sort(re_)),
               "time_first20_label": (np.where(r_time < 0.2)[0], np.where(r_time >= 0.2)[0]),
               "time_first10_last50": (np.where(r_time < 0.1)[0], np.where(r_time >= 0.5)[0])}
    for labels in ["6-class", "merged"]:
        Ag = np.eye(KF) if labels == "6-class" else A_FM; names = FAM if labels == "6-class" else MCL
        s2g = (np.eye(KF)[L2F] @ Ag).argmax(1)
        Pt, Pc = PF @ Ag, PFc @ Ag; yt, yc = s2g[yl_te], s2g[yl_cal]
        base = {"seed": seed, "labels": labels}
        for dn, (ci, ei) in list(designs.items()) + [("train_cal", (None, designs["time_first20_label"][1]))]:
            Pcal, ycal, scal = (Pc, yc, yl_cal) if dn == "train_cal" else (Pt[ci], yt[ci], yl_te[ci])
            for mn, q in [("M1_family", q_family(Pcal, ycal)), ("M2p_subtype", q_subtype_pooled(Pcal, ycal, scal, s2g))]:
                res, cov = evaluate(q, Pt[ei], yt[ei], yl_te[ei], names)
                rows.append({**base, "design": dn, "method": mn, **res})
                if labels == "6-class" and dn in ("random_label_20", "time_first20_label"):
                    ben = yt[ei] == iBen
                    hh = TEB["_hour_local"].values[ei][ben]
                    errb = (Pt[ei].argmax(1) != yt[ei])[ben]
                    for h in np.unique(hh):
                        k = hh == h
                        hour_rows.append({"seed": seed, "design": dn, "method": mn, "hour_local": int(h), "n": int(k.sum()),
                                          "benign_error_rate": errb[k].mean(), "benign_coverage": cov[ben][k].mean()})
        for L in B_LAGS:
            for w in range(L, B_W):
                ci, ei = np.where(win_t == w - L)[0], np.where(win_t == w)[0]
                for mn, q in [("M1_family", q_family(Pt[ci], yt[ci])), ("M2p_subtype", q_subtype_pooled(Pt[ci], yt[ci], yl_te[ci], s2g))]:
                    res, _ = evaluate(q, Pt[ei], yt[ei], yl_te[ei], names)
                    roll.append({**base, "scheme": "rolling", "lag": L, "window": w, "method": mn, **res})
        for w in range(1, B_W):
            ci, ei = np.where(win_t < w)[0], np.where(win_t == w)[0]
            for mn, q in [("M1_family", q_family(Pt[ci], yt[ci])), ("M2p_subtype", q_subtype_pooled(Pt[ci], yt[ci], yl_te[ci], s2g))]:
                res, _ = evaluate(q, Pt[ei], yt[ei], yl_te[ei], names)
                roll.append({**base, "scheme": "cumulative", "lag": np.nan, "window": w, "method": mn, **res})
    del PF, PFc; gc.collect()

dz = saveb(pd.DataFrame(rows), "run4b_T1_designs_raw.csv")
rz = saveb(pd.DataFrame(roll), "run4b_T2_rolling_raw.csv")
hz = saveb(pd.DataFrame(hour_rows), "run4b_T3_benign_by_hour_raw.csv")

def ms(df, keys, cols):
    g = df.groupby(keys, sort=False)[cols]; mu, sd = g.mean(), g.std(); out = mu.copy().astype(object)
    for c in cols: out[c] = [f"{x:.4f} ± {s:.4f}" if pd.notna(x) else "" for x, s in zip(mu[c], sd[c])]
    return out.reset_index()
print("\n=== (T1) DESIGNS IN TRUE TIME ORDER (F_noIAT, alpha=0.05; mean ± std over seeds) ===")
t1 = ms(dz, ["labels", "design", "method"], ["coverage", "min_group_cov", "min_subtype_cov", "n_subtypes_below_090", "escalation", "errors_caught"])
print(t1.to_string(index=False)); saveb(t1, "run4b_T1_designs_summary.csv")
print("\nWorst family / sub-type per design (counts over seeds):")
print(dz.groupby(["labels", "design", "method"]).agg(worst_group=("worst_group", lambda s: ", ".join(f"{k} x{v}" for k, v in s.value_counts().items())),
                                                     worst_subtype=("worst_subtype", lambda s: ", ".join(f"{k} x{v}" for k, v in s.value_counts().items()))).to_string())
print("\n=== (T2) ROLLING / CUMULATIVE RECALIBRATION IN TIME (worst-family coverage over target windows) ===")
rs = rz.groupby(["labels", "scheme", "lag", "method"], dropna=False).agg(
    worst_cov_mean=("min_group_cov", "mean"), worst_cov_min=("min_group_cov", "min"), min_subtype_mean=("min_subtype_cov", "mean"),
    coverage_mean=("coverage", "mean"), escalation_mean=("escalation", "mean")).reset_index()
print(rs.round(4).to_string(index=False)); saveb(rs, "run4b_T2_rolling_summary.csv")
print("\n=== (T3) BENIGN BY LOCAL HOUR (ADT), random_label_20 vs time_first20_label, M1 (mean over seeds) ===")
hp = hz[hz.method == "M1_family"].groupby(["design", "hour_local"])[["n", "benign_error_rate", "benign_coverage"]].mean().round(3)
print(hp.unstack(0).to_string()); saveb(hp.reset_index(), "run4b_T3_benign_by_hour_summary.csv")

try:
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
    for d, ls in [("random_label_20", "-"), ("time_first20_label", "--")]:
        s = hz[(hz.method == "M1_family") & (hz.design == d)].groupby("hour_local")[["benign_error_rate", "benign_coverage"]].mean()
        axes[0].plot(s.index, s.benign_error_rate, ls, marker="o", ms=3, color="#1f4e79", label=d)
        axes[1].plot(s.index, s.benign_coverage, ls, marker="o", ms=3, color="#1f4e79", label=d)
    axes[1].axhline(1 - B_ALPHA, color="k", lw=0.8, ls=":")
    for ax, yl in [(axes[0], "Benign error rate (F_noIAT)"), (axes[1], "Benign coverage (Mondrian, family)")]:
        ax.set_xlabel("local hour of capture (ADT)", fontsize=8); ax.set_ylabel(yl, fontsize=8); ax.tick_params(labelsize=7)
    axes[1].legend(fontsize=7, frameon=False)
    plt.tight_layout(); plt.savefig(f"{B_OUT}/fig_benign_by_hour.png", dpi=300); plt.close(); print("Saved fig_benign_by_hour.png")
except Exception as e:
    print("Figure skipped:", e)

with open(f"{B_OUT}/run4b_config.json", "w") as fh:
    json.dump({"seeds": B_SEEDS, "alpha": B_ALPHA, "n_min": B_NMIN, "windows": B_W, "lags": B_LAGS, "tz_offset_hours": B_TZ}, fh, indent=1)
zpb = os.path.join(os.path.dirname(B_OUT.rstrip("/")), "results_run4b.zip")
with zipfile.ZipFile(zpb, "w", zipfile.ZIP_DEFLATED) as z:
    for f in sorted(os.listdir(B_OUT)): z.write(os.path.join(B_OUT, f), arcname=f)
logb(f"Done. Download {zpb}")
