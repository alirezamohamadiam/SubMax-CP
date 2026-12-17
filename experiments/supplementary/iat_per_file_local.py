# Run on your own computer (Windows/Linux/Mac, Python 3 with pandas):
#     python iat_per_file_local.py
# It reads every CSV under ROOT (train and test folders of the official CICIoMT2024 release),
# summarises the IAT column per capture file, and decodes the large IAT values into dates:
#   flood-type files (almost all rows large): IAT x 20 = Unix time
#   other files (about half the rows large):  IAT x 10 = Unix time
# Output: iat_per_file.csv next to this script. Send that file back.
import os, glob, datetime as dt
import numpy as np, pandas as pd

ROOT = r"E:\data\wifi\csv\CICIoMT2024"     # change if your folder is elsewhere

def to_date(x):
    try: return dt.datetime.fromtimestamp(float(x), dt.timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
    except Exception: return ""

rows = []
files = sorted(glob.glob(os.path.join(ROOT, "**", "*.csv"), recursive=True))
print(f"{len(files)} CSV files found under {ROOT}")
for f in files:
    d = pd.read_csv(f)
    d.columns = [c.strip() for c in d.columns]
    if "IAT" not in d.columns:
        print("  no IAT column, skipped:", f); continue
    v = pd.to_numeric(d["IAT"], errors="coerce").dropna()
    big = v[v > 1e6]
    frac_big = len(big) / max(len(v), 1)
    factor = 20 if frac_big > 0.9 else 10
    rel = os.path.relpath(f, ROOT)
    r = {"file": rel, "split": "test" if "test" in rel.lower() else ("train" if "train" in rel.lower() else ""),
         "rows": len(v), "frac_large": round(frac_big, 4), "factor": factor,
         "frac_80_86M": round(((v > 8e7) & (v < 8.6e7)).mean(), 4),
         "frac_160_172M": round(((v > 1.6e8) & (v < 1.72e8)).mean(), 4),
         "small_median": v[v <= 1e6].median() if (v <= 1e6).any() else np.nan}
    if len(big):
        q = big.quantile([0.005, 0.5, 0.995]).values
        first_big, last_big = big.iloc[0], big.iloc[-1]
        r.update({"large_p005": q[0], "large_median": q[1], "large_p995": q[2],
                  "first_large_row": first_big, "last_large_row": last_big,
                  "decoded_start_p005_UTC": to_date(q[0] * factor),
                  "decoded_median_UTC": to_date(q[1] * factor),
                  "decoded_end_p995_UTC": to_date(q[2] * factor),
                  "decoded_first_row_UTC": to_date(first_big * factor),
                  "decoded_last_row_UTC": to_date(last_big * factor),
                  "decoded_span_minutes": round((q[2] - q[0]) * factor / 60, 1)})
    rows.append(r)
    print("  done:", rel)

out = pd.DataFrame(rows).sort_values("decoded_start_p005_UTC" if rows and "decoded_start_p005_UTC" in rows[0] else "file")
dest = os.path.join(os.path.dirname(os.path.abspath(__file__)), "iat_per_file.csv")
out.to_csv(dest, index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
print(out[["file", "rows", "frac_large", "factor", "decoded_start_p005_UTC", "decoded_end_p995_UTC", "decoded_span_minutes"]].to_string(index=False))
print("\nSaved:", dest)
