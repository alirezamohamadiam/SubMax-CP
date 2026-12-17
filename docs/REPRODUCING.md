# Reproducing the paper

This guide shows how to reproduce every number, table and figure of the paper from the code in this repository. There are two ways to run the experiments: on **Kaggle**, exactly as they were run for the paper, or **locally** on Linux/macOS (Bash) or Windows (PowerShell).

All paths, file names and environment variables below are taken from the scripts themselves:

- `experiments/run10_robustness.py`
- `experiments/run9_baselines.py`
- `experiments/kaggle/*.ipynb`
- `experiments/supplementary/*.py`
- `analysis/*.py`

The experiment scripts are kept exactly as they were run for the paper, so their defaults point to Kaggle paths.

## Contents

- [0. Requirements](#0-requirements)
- [1. Get the datasets](#1-get-the-datasets)
- [2A. Option A: running on Kaggle](#option-a-running-on-kaggle)
- [2B. Option B: running locally](#option-b-running-locally)
- [Environment variables reference](#environment-variables-reference)
- [3. Supplementary and leakage-audit scripts](#3-supplementary-and-leakage-audit-scripts)
- [4. Tables and figures](#4-tables-and-figures)
- [5. Tests and equivalence check](#5-tests-and-equivalence-check)
- [Troubleshooting](#troubleshooting)

---

## 0. Requirements

| | |
|---|---|
| Python | 3.9 or newer |
| Hardware | CPU only. No GPU is used anywhere. |
| Memory | The paper's runs used a Kaggle CPU session. CICIoMT2024 is by far the largest input: the full training and test CSVs are loaded into memory. Plan for roughly 30 GB of RAM to run it as is. CICIoT2023 (sub-sampled while reading) and Edge-IIoTset need much less. These figures are estimates, not measurements. |
| Disk | Enough for the extracted CSVs of the three datasets (check the sizes on the dataset pages) plus a few hundred MB of results. |

Measured runtimes of `run10_robustness.py` on Kaggle CPU (from the run logs), all three classifiers and all settings:

| Dataset | Runtime |
|---|---|
| CICIoMT2024 | ≈ 40 min |
| CICIoT2023 | ≈ 26 min |
| Edge-IIoTset | ≈ 5 min |

Runtimes stated in the script headers:

| Script | Runtime |
|---|---|
| `run9_all_datasets.ipynb` (all three datasets) | ≈ 1.5–2.5 h |
| `run3_extension.py` | ≈ 40–60 min |
| `run4b_chronological.py` | ≈ 15–25 min |

### Installation

**Linux / macOS (Bash)**

```bash
git clone https://github.com/alirezamohamadiam/SubMax-CP.git
cd SubMax-CP
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[experiments,test]"     # package + experiment and test dependencies
# or, without installing the package:
# pip install -r requirements.txt
```

**Windows (PowerShell)**

```powershell
git clone https://github.com/alirezamohamadiam/SubMax-CP.git
cd SubMax-CP
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[experiments,test]"
# or: pip install -r requirements.txt
```

Which install to use:

- **`pip install -e ".[experiments,test]"`** installs the `submaxcp` package together with pandas, scikit-learn, LightGBM, matplotlib, tabulate and pytest.
- **`pip install -r requirements.txt`** installs the same third-party packages without installing `submaxcp`. The experiment scripts do not import `submaxcp`, so this is enough for them. For the tests and the quickstart, run from the repository root with `PYTHONPATH=.` set (PowerShell: `$env:PYTHONPATH = "."`).

---

## 1. Get the datasets

The paper uses three public benchmarks. The Kaggle copies below are the ones the paper's notebooks were run with. The slugs are taken from `experiments/kaggle/run9_all_datasets.ipynb`.

| Dataset | Reference | Kaggle dataset (slug) | Files the scripts read |
|---|---|---|---|
| CICIoMT2024 | Dadkhah et al., *Internet of Things* 28 (2024) 101351 | `amineipad/cic-iomt-dataset-2024` | `train_iomt.csv`, `test_iomt.csv` |
| CICIoT2023 | Neto et al., *Sensors* 23 (13) (2023) 5941 | `himadri07/ciciot2023` | every `*.csv` with columns `IAT` and `label` (training, validation and test files) |
| Edge-IIoTset | Ferrag et al., *IEEE Access* 10 (2022) 40281–40306 | `mohamedamineferrag/edgeiiotset-cyber-security-dataset-of-iot-iiot` | `DNN-EdgeIIoT-dataset.csv` |

A Kaggle dataset page is `https://www.kaggle.com/datasets/<slug>`. Download it with the **Download** button on that page, or with the Kaggle CLI (`kaggle datasets download -d <slug>`).

### CICIoMT2024

- **What run9, run10, run3 and run4b need.** One merged training file, `train_iomt.csv`, and one merged test file, `test_iomt.csv`. Both must have a column `label` holding the sub-type name. The Kaggle copy `amineipad/cic-iomt-dataset-2024` provides exactly these two files.
- **The official release** (Canadian Institute for Cybersecurity, CICIoMT2024 dataset page) stores the extracted features as one CSV per attack and capture. They are under `WiFi_and_MQTT/attacks/csv/`, split into `train` and `test` folders. This per-file release is what `experiments/supplementary/iat_per_file_local.py` reads (see [Section 3](#3-supplementary-and-leakage-audit-scripts)).
- **No merge script is provided.** The repository has no script that merges the per-file release into `train_iomt.csv` / `test_iomt.csv`. The sub-type labels of the merged Kaggle files follow that copy's own naming: for example, its `DoS Connect Flood` test label combines the MQTT DoS-Connect and DDoS-Connect files. To reproduce the paper's numbers exactly, use the Kaggle files.

### CICIoT2023

The scripts need a **pre-split** copy, with separate training, validation and test CSV files. They assign the split from the file name:

- A CSV whose **file name contains `test`** (case-insensitive) is test data.
- Every other matching CSV, including the validation file, is training data.

The search walks `CIOT_SEARCH_ROOT` recursively and keeps a CSV only if all of the following hold:

1. its **full path does not contain `iomt` or `edge`** (case-insensitive);
2. its header has a column `IAT` and a column named `label` (any case).

At least one training file and one test file must be found. Otherwise the script stops with `AssertionError: Expected train/test CSVs of CICIoT2023`.

The Kaggle copy `himadri07/ciciot2023` is pre-split. Make sure the test file's name contains `test`.

### Edge-IIoTset

The scripts read the **DNN** file `DNN-EdgeIIoT-dataset.csv` (2,219,201 rows, 15 classes). Do not use the smaller `ML-EdgeIIoT-dataset.csv`.

- In the authors' Kaggle release the file is at `Edge-IIoTset dataset/Selected dataset for ML and DL/DNN-EdgeIIoT-dataset.csv`.
- The script searches `EDGE_SEARCH_ROOT` recursively for a CSV whose **file name contains `dnn`** and whose **full path contains `edge`** (both case-insensitive).
- Alternatively, point `EDGE_FILE` directly at the file.

### Recommended local layout

```
SubMax-CP/
└── data/                                   # ignored by git
    ├── ciciomt2024/
    │   ├── train_iomt.csv
    │   └── test_iomt.csv
    ├── ciciot2023/                         # path must not contain "iomt" or "edge"
    │   ├── <training file>.csv
    │   ├── <validation file>.csv           # treated as training data
    │   └── <...test...>.csv                # file name must contain "test"
    └── edge_iiotset/                       # path contains "edge"
        └── DNN-EdgeIIoT-dataset.csv        # file name contains "dnn"
```

The official per-file CICIoMT2024 CSVs, needed only for `iat_per_file_local.py`, can go in a separate folder, for example `data/ciciomt2024_official/` holding the contents of `WiFi_and_MQTT/attacks/csv/`.

### Extracting the archives

The archive names below are placeholders. Use the names of the files you downloaded.

**Linux / macOS**

```bash
mkdir -p data/ciciomt2024 data/ciciot2023 data/edge_iiotset
unzip <ciciomt-archive>.zip -d data/ciciomt2024
unzip <ciciot-archive>.zip  -d data/ciciot2023
unzip <edge-archive>.zip    -d data/edge_iiotset
```

**Windows (PowerShell)**

```powershell
New-Item -ItemType Directory -Force data\ciciomt2024, data\ciciot2023, data\edge_iiotset | Out-Null
Expand-Archive <ciciomt-archive>.zip -DestinationPath data\ciciomt2024
Expand-Archive <ciciot-archive>.zip  -DestinationPath data\ciciot2023
Expand-Archive <edge-archive>.zip    -DestinationPath data\edge_iiotset
```

Sub-folders inside the archives are fine. Only CICIoMT2024 needs exact file paths (`TRAIN_PATH`, `TEST_PATH`); the other two datasets are found by recursive search.

---

<a id="option-a-running-on-kaggle"></a>
## 2A. Option A: running on Kaggle

This is the recommended way and the way the paper's results were produced.

**What the notebooks contain:**

- Each notebook carries its experiment script inside a `%%writefile` cell.
- It does **not** clone this repository or install anything. LightGBM, scikit-learn, pandas and matplotlib come with the Kaggle Python image.
- So **Internet access is not needed**.

### Run 10 (`experiments/kaggle/run10_all_datasets.ipynb`): main results

1. On Kaggle, go to **Code → New Notebook**, then **File → Import Notebook**, and upload `experiments/kaggle/run10_all_datasets.ipynb`.
2. In the right-hand panel, under **Session options**, set **Accelerator** to **None** (CPU).
3. Click **+ Add Input** and attach the three datasets:
   - `amineipad/cic-iomt-dataset-2024`
   - `himadri07/ciciot2023`
   - `mohamedamineferrag/edgeiiotset-cyber-security-dataset-of-iot-iiot`
4. Click **Save Version → Save & Run All (Commit)**. A committed run keeps going after you close the browser.
5. The notebook runs in three steps:
   - **Cell 1** writes `/kaggle/working/run10_robustness.py`.
   - **Cell 2** runs it for `ciciomt`, `ciciot` and `edge` in turn. For each dataset it writes a log to `/kaggle/working/run10_<dataset>_log.txt` and prints the exit code and the log's last 25 lines.
   - **Cell 3** builds a combined table and the zip.
6. When the version finishes, open its **Output** tab and download `results_run10_ALL.zip`. It contains:

   ```
   run10_ciciomt/   run10_ciciot/   run10_edge/       # one folder per dataset (see Step 4)
   run10_ciciomt_log.txt  run10_ciciot_log.txt  run10_edge_log.txt
   run10_ALL_methods_raw.csv  run10_ALL_main_table.csv
   ```

### Run 9 (`experiments/kaggle/run9_all_datasets.ipynb`): LightGBM baseline comparison

Same procedure, with the same three inputs. It writes:

- `/kaggle/working/run9_<dataset>/` for each dataset
- `results_run9_<dataset>.zip` and `run9_<dataset>_log.txt`
- `results_run9_ALL.zip`, which bundles the per-dataset zips and the logs

Download `results_run9_ALL.zip`.

> **Note.** The CICIoMT2024 default path in both scripts is `/kaggle/input/datasets/amineipad/cic-iomt-dataset-2024/`. If Kaggle mounts the dataset elsewhere, `run10_robustness.py` finds `train_iomt.csv` / `test_iomt.csv` anywhere under `/kaggle/input` on its own. `run9_baselines.py` does not: set `TRAIN_PATH` and `TEST_PATH` at the top of the notebook's second cell, for example `os.environ["TRAIN_PATH"] = "/kaggle/input/<...>/train_iomt.csv"`.

---

<a id="option-b-running-locally"></a>
## 2B. Option B: running locally

Run all commands from the repository root with the virtual environment active.

> **Always set the output folder** (`OUT_DIR10`, `OUT_DIR9`, `OUT_DIR`, `OUT_DIR4B`). Otherwise the scripts try to write to `/kaggle/working/...`.

### Smoke test first (fastest dataset, one classifier)

Edge-IIoTset is the fastest dataset (≈ 5 min for everything on Kaggle). This checks the setup in a few minutes.

**Bash**

```bash
mkdir -p results
DATASET=edge CLFS=lgbm EDGE_SEARCH_ROOT="$PWD/data/edge_iiotset" OUT_DIR10=results/smoke_edge \
  python experiments/run10_robustness.py
```

**PowerShell**

```powershell
New-Item -ItemType Directory -Force results | Out-Null
$env:DATASET = "edge"; $env:CLFS = "lgbm"
$env:EDGE_SEARCH_ROOT = "$PWD\data\edge_iiotset"; $env:OUT_DIR10 = "results\smoke_edge"
python experiments\run10_robustness.py
Remove-Item Env:CLFS     # back to the default lgbm,et,mlp
```

### Run 10 on all three datasets (main results)

**Bash**

```bash
export TRAIN_PATH="$PWD/data/ciciomt2024/train_iomt.csv"
export TEST_PATH="$PWD/data/ciciomt2024/test_iomt.csv"
export CIOT_SEARCH_ROOT="$PWD/data/ciciot2023"
export EDGE_SEARCH_ROOT="$PWD/data/edge_iiotset"
mkdir -p results
for ds in ciciomt ciciot edge; do
  DATASET=$ds OUT_DIR10="results/run10_$ds" \
    python experiments/run10_robustness.py 2>&1 | tee "results/run10_${ds}_log.txt"
done
```

**PowerShell**

```powershell
$env:TRAIN_PATH       = "$PWD\data\ciciomt2024\train_iomt.csv"
$env:TEST_PATH        = "$PWD\data\ciciomt2024\test_iomt.csv"
$env:CIOT_SEARCH_ROOT = "$PWD\data\ciciot2023"
$env:EDGE_SEARCH_ROOT = "$PWD\data\edge_iiotset"
New-Item -ItemType Directory -Force results | Out-Null
foreach ($ds in "ciciomt", "ciciot", "edge") {
    $env:DATASET   = $ds
    $env:OUT_DIR10 = "results\run10_$ds"
    python experiments\run10_robustness.py 2>&1 | Tee-Object -FilePath "results\run10_${ds}_log.txt"
}
```

**Options:**

- **Fewer classifiers:** set `CLFS` to a comma-separated subset, for example `CLFS=lgbm` or `CLFS=lgbm,et`. The paper uses all three.
- **Robust to crashes:** results are written after each classifier, so a failure in one classifier does not lose the others.

### Run 9 (LightGBM baseline comparison)

**Bash** (reuses the exports above)

```bash
for ds in ciciomt ciciot edge; do
  DATASET=$ds OUT_DIR9="results/run9_$ds" \
    python experiments/run9_baselines.py 2>&1 | tee "results/run9_${ds}_log.txt"
done
```

**PowerShell**

```powershell
foreach ($ds in "ciciomt", "ciciot", "edge") {
    $env:DATASET  = $ds
    $env:OUT_DIR9 = "results\run9_$ds"
    python experiments\run9_baselines.py 2>&1 | Tee-Object -FilePath "results\run9_${ds}_log.txt"
}
```

Each run writes the following into `results/run9_<dataset>/`:

- `run9_methods_raw.csv`
- `run9_methods_summary.csv`
- `run9_subtype_cov_raw.csv`
- `run9_classification.csv`

It also writes `results/results_run9_<dataset>.zip`, created next to the output folder.

### Environment variables reference

| Variable | Used by | Default | Meaning |
|---|---|---|---|
| `DATASET` | run10, run9 | `ciciomt` | Dataset to run: `ciciomt`, `ciciot` or `edge` |
| `CLFS` | run10 | `lgbm,et,mlp` | Comma-separated classifiers: LightGBM, ExtraTrees, MLP |
| `OUT_DIR10` | run10 | `/kaggle/working/run10_<DATASET>` | Output folder |
| `OUT_DIR9` | run9 | `/kaggle/working/run9_<DATASET>` | Output folder; zip is written to its parent |
| `OUT_DIR` | run3 | `/kaggle/working/run3` | Output folder; `results_run3.zip` is written to its parent |
| `OUT_DIR4B` | run4b | `/kaggle/working/run4b` | Output folder; `results_run4b.zip` is written to its parent |
| `TRAIN_PATH` | run10, run9, run3, run4b | `/kaggle/input/datasets/amineipad/cic-iomt-dataset-2024/train_iomt.csv` | CICIoMT2024 merged training CSV |
| `TEST_PATH` | run10, run9, run3, run4b | `/kaggle/input/datasets/amineipad/cic-iomt-dataset-2024/test_iomt.csv` | CICIoMT2024 merged test CSV. run10 alone falls back to searching `/kaggle/input/**/` if the default does not exist. |
| `CIOT_SEARCH_ROOT` | run10, run9 | `/kaggle/input` | Folder searched recursively for CICIoT2023 CSVs (see Section 1) |
| `EDGE_SEARCH_ROOT` | run10, run9 | `/kaggle/input` | Folder searched recursively for `DNN-EdgeIIoT-dataset.csv` |
| `EDGE_FILE` | run10, run9 | first match under `EDGE_SEARCH_ROOT` | Direct path to `DNN-EdgeIIoT-dataset.csv` (overrides the search) |
| `MAX_PER_CLASS_FIT` | run9, run3, run4b | run9: `200000`; run3, run4b: `300000` | Max training rows per family for the family classifier |
| `MAX_PER_LABEL_FIT` | run9 | `60000` | Max training rows per sub-type for the sub-type classifier |

**Not adjustable by environment variable in run10:**

- **Training caps** are fixed in the `CAPS` dictionary: LightGBM 200,000 per family and 60,000 per sub-type; ExtraTrees and MLP 60,000 and 20,000.
- **Calibration cap** is 30,000 per sub-type.
- **Seeds** are `[0, 1, 2]`.
- **α grid** is `[0.01, 0.025, 0.05, 0.10]`.

These are part of the paper's protocol. Changing them changes the results.

---

## 3. Supplementary and leakage-audit scripts

All three scripts work on CICIoMT2024.

### `run3_extension.py`: leakage audit and calibration designs

**What it does:**

- row-order check
- IAT audit per label
- exact twins and label conflicts without IAT
- conformal calibration designs, including weighted conformal prediction
- block-bootstrap confidence intervals

**Bash**

```bash
OUT_DIR=results/run3 python experiments/supplementary/run3_extension.py   # uses TRAIN_PATH / TEST_PATH
```

**PowerShell**

```powershell
$env:OUT_DIR = "results\run3"; python experiments\supplementary\run3_extension.py
```

**Outputs** in `results/run3/`:

- `run3_A_order_check.csv`
- `run3_B_iat_per_label.csv`, `run3_B_iat_label_overlap.csv`, `run3_B_iat_train_test_relation.csv`
- `run3_C_twins.csv`, `run3_C_within_train_conflict.csv`, `run3_C_error_floor.csv`
- `run3_D1_classification_summary.csv`, `run3_D2_designs_summary.csv` (weighted CP: design `weighted_train_cal`), `run3_D3_budget_summary.csv`, `run3_D4_alpha_summary.csv`, and the raw `run3_D_*` files
- `fig_calibration_budget.png` / `.pdf`, `run3_config.json`
- `results/results_run3.zip`

### `iat_per_file_local.py`: decoding the IAT capture clock per file

**What it reads:**

- The script has **no environment variables**. Its input folder is the variable `ROOT` near the top of the file, set by default to a Windows path (`E:\data\wifi\csv\CICIoMT2024`). **Edit `ROOT`** to point at the folder of the **official per-file** CICIoMT2024 CSVs, for example the contents of `WiFi_and_MQTT/attacks/csv/` with its `train` and `test` sub-folders.
- It reads every `*.csv` under `ROOT` recursively and skips files without an `IAT` column.
- It labels each file `train` or `test` from its relative path.

**What it computes for each file:**

- the share of rows with IAT > 10⁶;
- the decoding factor: 20 if more than 90% of rows are large (flood files), otherwise 10;
- the decoded capture times (UTC) of the large values.

**Run:**

```bash
python experiments/supplementary/iat_per_file_local.py      # Bash and PowerShell alike, after editing ROOT
```

**Output:** `iat_per_file.csv`, written **next to the script** (`experiments/supplementary/iat_per_file.csv`). A summary is printed to the console.

### `run4b_chronological.py`: calibration in true capture-time order

**What it does:**

- Decodes a capture time for every CICIoMT2024 test row from IAT.
- Compares random and time-ordered calibration designs.
- Runs a rolling recalibration.
- Reports benign error and coverage by local hour (ADT).
- When run on its own, it reloads and cleans the data itself.

**Bash**

```bash
OUT_DIR4B=results/run4b python experiments/supplementary/run4b_chronological.py
```

**PowerShell**

```powershell
$env:OUT_DIR4B = "results\run4b"; python experiments\supplementary\run4b_chronological.py
```

**Outputs** in `results/run4b/`:

- `run4b_T0_decoded_time_per_label.csv`
- `run4b_T1_designs_summary.csv` (Supplementary Table S5) and `run4b_T1_designs_raw.csv`
- `run4b_T2_rolling_summary.csv` and `run4b_T2_rolling_raw.csv`
- `run4b_T3_benign_by_hour_summary.csv` (Supplementary Table S6) and `run4b_T3_benign_by_hour_raw.csv`
- `fig_benign_by_hour.png`
- `results/results_run4b.zip`

> The supplementary scripts use LightGBM with an earlier feature configuration:
> - **run3 and run4b** drop IAT, Drate, Srate and LLC, but keep Number and Weight.
> - **run9 and run10** also drop Number and Weight.
>
> This is stated in the supplementary material of the paper.

---

## 4. Tables and figures

Collect the Run 10 outputs into one folder. Either unzip `results_run10_ALL.zip` from Kaggle into `results/`, or use the folders written by the local run. The analysis scripts expect:

```
results/
├── run10_ciciomt/
│   ├── run10_methods_raw.csv
│   ├── run10_subtype_cov_raw.csv
│   ├── run10_classification.csv
│   ├── run10_methods_summary.csv
│   └── run10_config.json
├── run10_ciciot/      (same files)
└── run10_edge/        (same files)
```

**Linux / macOS**

```bash
unzip results_run10_ALL.zip -d results        # only if you ran on Kaggle
cd analysis
python make_tables.py  --results ../results --out ../tables
python make_figures.py --results ../results --out ../figures
```

**Windows (PowerShell)**

```powershell
Expand-Archive results_run10_ALL.zip -DestinationPath results   # only if you ran on Kaggle
cd analysis
python make_tables.py  --results ..\results --out ..\tables
python make_figures.py --results ..\results --out ..\figures
```

| Generated file | In the paper |
|---|---|
| `tables/table3_classification.csv` | Table 3 (classification performance) |
| `tables/table4_main.csv` | Table 4 (main comparison, α = 0.05) |
| `tables/robustness_share.csv` | Fig. 5a (settings meeting the target) |
| `tables/alpha_sweep.csv` | Fig. 4 (effect of α) |
| `tables/calibration_designs.csv` | Fig. 5c (training-side vs test-side calibration) |
| `tables/aps_vs_lac.csv` | Section 6.5 (LAC vs APS) |
| `tables/tables.md` | Markdown summary of Tables 3, 4 and the robustness shares |
| `figures/fig1_flowchart.png` | Fig. 1 (method schematic; drawn without data) |
| `figures/fig2_subtype_coverage.png` | Fig. 2 |
| `figures/fig3_tradeoff.png` | Fig. 3 |
| `figures/fig4_alpha_sweep.png` | Fig. 4 |
| `figures/fig5_robustness.png` | Fig. 5 |

The figures of the paper are also stored in `docs/figures/`.

---

## 5. Tests and equivalence check

```bash
python -m pytest tests -q
python examples/quickstart.py
```

**`tests/test_submaxcp.py` checks:**

- **Equivalence with the paper's code.** It extracts `q_submax` and `q_family` from `experiments/run10_robustness.py`, without loading any data, and checks that `submaxcp.SubMaxCP` and `submaxcp.FamilyMondrianCP` give **identical thresholds** for α ∈ {0.01, 0.025, 0.05, 0.10}, with and without pooling.
- **`n_min` values** of 99, 39, 19 and 9.
- **Validity on synthetic hierarchical data.** Family-level Mondrian CP hides an under-covered sub-type, while SubMax-CP covers every sub-type.
- **Threshold source.** `threshold_source_` names the hard sub-type.
- **Triage output.**

**`examples/quickstart.py`** runs in under a second on synthetic data. It prints per-sub-type coverage and escalation for both methods, and which sub-type sets each family threshold.

---

## Troubleshooting

**`AssertionError: Expected train/test CSVs of CICIoT2023, found [...]`**

The printed list shows what was found. The usual causes:

- **The test file's name does not contain `test`.** Rename it.
- **The folder path contains `iomt` or `edge`.** Every such path is skipped, including your user or project folder names, because the whole absolute path is checked.
- **`CIOT_SEARCH_ROOT` points to the wrong folder.**
- **The CSVs lack the `IAT` or `label` column.**

**`AssertionError: DNN-EdgeIIoT-dataset.csv not found; set EDGE_FILE`**

Point `EDGE_FILE` at the file directly, or make sure that:

- its **file name** contains `dnn`;
- its **full path** contains `edge`;
- it lies under `EDGE_SEARCH_ROOT`.

**`FileNotFoundError` for `train_iomt.csv` / `test_iomt.csv`**

Set `TRAIN_PATH` and `TEST_PATH` to the two merged files. Locally there is no automatic search; on Kaggle only run10 searches.

**`PermissionError` or `FileNotFoundError` for `/kaggle/working/...`**

Set the output-folder variable of the script you are running: `OUT_DIR10`, `OUT_DIR9`, `OUT_DIR` or `OUT_DIR4B`.

**Out of memory**

- **CICIoMT2024 is loaded in full.** Run it on a machine with about 30 GB of RAM, or on Kaggle.
- **For run9, run3 and run4b,** lower `MAX_PER_CLASS_FIT`, and for run9 also `MAX_PER_LABEL_FIT`, for example `MAX_PER_CLASS_FIT=50000`. This reduces training memory and time but changes the numbers slightly.
- **For run10,** run one dataset and one classifier at a time (`CLFS=lgbm`). Its caps are fixed in the code.

**Setting environment variables**

| | Bash | PowerShell |
|---|---|---|
| Set for one command | `VAR=value python ...` | `$env:VAR = "value"; python ...` (stays set for the session) |
| Set for the session | `export VAR=value` | `$env:VAR = "value"` |
| Remove | `unset VAR` | `Remove-Item Env:VAR` |

**LightGBM fails to install or import**

- Upgrade pip first: `python -m pip install --upgrade pip`. Then install LightGBM on its own: `pip install lightgbm`.
- On macOS, LightGBM needs the OpenMP runtime: `brew install libomp`.
- On Windows, the official wheels need the Microsoft Visual C++ Redistributable.

**Results differ slightly from the paper**

- Use the Kaggle copies of the datasets listed in Section 1.
- Keep the default seeds and caps.
- Small differences can come from library versions (LightGBM, scikit-learn).
- The equivalence tests confirm that the calibration logic itself matches the paper's code.
