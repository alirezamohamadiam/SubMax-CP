<div align="center">

# SubMax-CP

### Per-attack coverage guarantees for conformal intrusion-detection triage

[*Hidden sub-type failures in conformal intrusion detection: Sub-type-max conformal triage with per-attack coverage guarantees for IoT networks*](https://arxiv.org/abs/2612.31686)

**[Read the Paper (PDF)](https://arxiv.org/pdf/2612.31686)** · **[arXiv:2612.31686](https://arxiv.org/abs/2612.31686)**

[![arXiv](https://img.shields.io/badge/arXiv-2612.31686-b31b1b)](https://arxiv.org/abs/2612.31686)
![Python](https://img.shields.io/badge/python-3.9%2B-1F4E9C)
![License: MIT](https://img.shields.io/badge/license-MIT-1F4E9C)
![Tests](https://img.shields.io/badge/tests-12%20passed-3C6E2F)
![Datasets](https://img.shields.io/badge/benchmarks-CICIoMT2024%20%7C%20CICIoT2023%20%7C%20Edge--IIoTset-8A8A8A)

</div>

---

> **TL;DR** - Conformal prediction promises that an IDS keeps the true attack family in its prediction set 95% of the time. With the standard class-conditional (Mondrian) calibration, that promise holds **only on average over attack sub-types**: ping sweeps, vulnerability scans or malformed MQTT packets can be covered as rarely as **1%** of the time. **SubMax-CP** fixes this with a few lines of calibration code. It guarantees 1 − α coverage for **every** sufficiently calibrated attack sub-type, while the deployed IDS still predicts families only.

<p align="center">
  <img src="docs/figures/fig2_subtype_coverage.png" width="82%" alt="Per-sub-type coverage: Family-Mondrian CP vs Clustered CP vs SubMax-CP">
</p>
<p align="center"><sub>Coverage of every attack sub-type at α = 0.05. Grey: the standard family-level guarantee. Blue: SubMax-CP.</sub></p>

## Why it matters

| | Family-Mondrian CP (standard) | Clustered CP (Ding et al., 2023) | Sub-type-model Mondrian CP | **SubMax-CP (ours)** |
|---|:---:|:---:|:---:|:---:|
| Worst sub-type coverage, α = 0.05 | 0.12 – 0.63 | 0.72 – 0.89 | 0.94 – 0.95 | **0.94 – 0.95** |
| Flows escalated to an analyst | 4.0 – 16.8% | 0.7 – 15.4% | 73 – 100% | **2.4 – 17.7%** |
| Settings meeting the per-sub-type target (of 72 per dataset) | 3 – 17% | 26 – 42% | 71 – 94% | **81 – 90%** |
| Needs sub-type inference at run time | no | no | yes | **no** |

<sub>Ranges over the three datasets (means over 3 classifiers × 3 seeds; LAC score; test-side calibration). The last-but-one row aggregates 3 classifiers × 2 scores × 4 α levels × 3 seeds.</sub>

## How it works

<p align="center">
  <img src="docs/figures/fig1_flowchart.png" width="78%" alt="SubMax-CP overview">
</p>

1. **Score.** For each labelled calibration flow, take the non-conformity score of its *true family*: `S = 1 − p̂(family | x)`.
2. **Calibrate per sub-type.** For every sub-type with at least `n_min = ⌈(1 − α)/α⌉` samples (19 at α = 0.05), compute the split-conformal quantile `q_s`.
3. **Pool the rare ones.** Sub-types below `n_min` are pooled within their family and share one quantile.
4. **Take the max.** Each family gets the most permissive threshold of its sub-types, `τ_g = max_s q_s`.

At run time, `C(x) = { g : 1 − p̂(g | x) ≤ τ_g }`. A singleton set is acted on automatically; an empty or multi-family set is escalated.

**Guarantee.** If calibration and test flows of a sub-type `s` are exchangeable and `n_s ≥ n_min`, then `P(true family ∈ C(X) | sub-type = s) ≥ 1 − α`.

## Quickstart

```bash
git clone https://github.com/alirezamohamadiam/SubMax-CP.git
cd SubMax-CP
pip install -e .                          # the method only (numpy)
python examples/quickstart.py
```

To run the experiments and tests, install the extras: `pip install -e ".[experiments,test]"`. Alternatively, `pip install -r requirements.txt` installs the same dependencies without installing the package.

```
                                      benign   port_scan  ping_sweep   vuln_scan   escalated
Family-Mondrian CP (standard)          0.948       1.000       0.582       0.782        5.2%
SubMax-CP (ours)                       0.948       1.000       0.948       0.987        2.5%
threshold of family 'Benign' is set by sub-type 'benign': tau = 0.266
threshold of family 'Recon' is set by sub-type 'ping_sweep': tau = 0.647
```

### Use it with your own IDS

```python
from submaxcp import SubMaxCP, coverage_report

# proba_cal : (n, n_families) family probabilities from any classifier, on held-out labelled data
# fam_cal   : integer family labels 0 .. n_families-1
# sub_cal   : sub-type labels (strings or ints); every sub-type must belong to one family
cp = SubMaxCP(alpha=0.05).fit(proba_cal, fam_cal, sub_cal)

decision, family = cp.triage(proba_new)        # "automate" / "escalate", predicted family (-1 if escalated)
sets = cp.predict_set(proba_new)               # boolean (n, n_families) prediction sets
print(cp.threshold_source_)                    # which sub-type sets each family threshold

report = coverage_report(sets, fam_true, sub_true)   # per-sub-type coverage, escalation, empty/ambiguous shares
```

The method is post-hoc and model-agnostic: it changes only the family thresholds, not the classifier.

## Reproducing the paper

Every number, table and figure of the paper comes from the scripts in `experiments/`, which are kept **exactly as they were run**. The `submaxcp` package re-implements the same calibration rule, and the tests check that it gives identical thresholds.

**Full step-by-step guide: [`docs/REPRODUCING.md`](docs/REPRODUCING.md)** · [Run on Kaggle](docs/REPRODUCING.md#option-a-running-on-kaggle) · [Run locally (Bash / PowerShell)](docs/REPRODUCING.md#option-b-running-locally)

**1. Get the datasets.** The paper's notebooks use these Kaggle copies:

| Dataset | Kaggle slug | Files read by the scripts |
|---|---|---|
| CICIoMT2024 | `amineipad/cic-iomt-dataset-2024` | `train_iomt.csv`, `test_iomt.csv` |
| CICIoT2023 | `himadri07/ciciot2023` | pre-split CSVs; the test file name must contain `test` |
| Edge-IIoTset | `mohamedamineferrag/edgeiiotset-cyber-security-dataset-of-iot-iiot` | `DNN-EdgeIIoT-dataset.csv` |

**2. Run the experiments** (CPU only), with either option:

- **Kaggle:** import `experiments/kaggle/run10_all_datasets.ipynb`, attach the three datasets, then *Save & Run All*. This takes about 40 / 26 / 5 minutes for CICIoMT2024 / CICIoT2023 / Edge-IIoTset. Download `results_run10_ALL.zip` at the end.
- **Locally:**

  ```bash
  DATASET=edge EDGE_SEARCH_ROOT=data/edge_iiotset OUT_DIR10=results/run10_edge python experiments/run10_robustness.py
  ```

  Repeat for `ciciomt` (set `TRAIN_PATH` / `TEST_PATH`) and `ciciot` (set `CIOT_SEARCH_ROOT`). PowerShell commands and the full list of environment variables are in the guide.

**3. Build the tables and figures:**

```bash
cd analysis
python make_tables.py  --results ../results --out ../tables
python make_figures.py --results ../results --out ../figures
```

| Script | Paper |
|---|---|
| `experiments/run10_robustness.py` | Tables 3–5, Figs. 2–5 |
| `experiments/run9_baselines.py` | first LightGBM comparison with clustered CP |
| `experiments/supplementary/run3_extension.py` | leakage audit, weighted CP (Section 5.2, Table S5 note) |
| `experiments/supplementary/iat_per_file_local.py` | IAT capture clock per official CSV file (Section 5.2) |
| `experiments/supplementary/run4b_chronological.py` | time-ordered calibration (Section 6.6, Tables S5–S6) |

## Leakage control

Reported accuracies on these benchmarks are often inflated by leakage. All experiments here apply the following controls:

- **IAT is removed** from CICIoMT2024 and CICIoT2023. In these releases it encodes the capture timestamp (÷10 or ÷20), not the inter-arrival time.
- **Processing constants and redundant fields** (`Number`, `Weight`, `Drate`, `Srate`, `LLC`) are removed.
- **Identifiers, timestamps, ports, payloads and URIs** are removed from Edge-IIoTset.
- **Rows are de-duplicated.** Feature vectors that occur with more than one family are dropped, and test vectors that also occur in training are removed.

## Repository structure

```
SubMax-CP/
├── submaxcp/                 # the method as a small library
│   └── core.py               #   SubMaxCP, FamilyMondrianCP, coverage_report, LAC / APS scores
├── examples/quickstart.py    # synthetic demo
├── experiments/
│   ├── run10_robustness.py   # main experiment (exactly as run for the paper)
│   ├── run9_baselines.py     # baseline comparison (exactly as run)
│   ├── kaggle/               # one-click notebooks for all three datasets
│   └── supplementary/        # leakage audit, IAT decoding, time-ordered analysis
├── analysis/                 # tables and figures from the experiment outputs
├── tests/                    # equivalence with the experiment code + validity checks
├── docs/
│   ├── REPRODUCING.md        # step-by-step reproduction guide (Kaggle and local)
│   └── figures/              # figures of the paper
├── pyproject.toml            # package metadata and optional dependencies
├── requirements.txt
├── CITATION.cff
└── LICENSE
```

## Tests

```bash
python -m pytest tests -q
```

The tests check (i) threshold equivalence with `experiments/run10_robustness.py` for α ∈ {0.01, 0.025, 0.05, 0.10}, with and without pooling, (ii) `n_min` values, and (iii) per-sub-type validity on synthetic hierarchical data, where family-level Mondrian CP hides an under-covered sub-type.

## Citation

```bibtex
@misc{mohammadi2026hiddensubtypefailuresconformal,
      title={Hidden sub-type failures in conformal intrusion detection: Sub-type-max conformal triage with per-attack coverage guarantees for IoT networks},
      author={Alireza Mohammadi and Ali Yavari},
      year={2026},
      eprint={2612.31686},
      archivePrefix={arXiv},
      primaryClass={cs.LG},
      url={https://arxiv.org/abs/2612.31686},
}
```

## License

Code: MIT (see `LICENSE`). The datasets remain under the licences of their providers and are not redistributed here.
