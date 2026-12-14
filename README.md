# SubMax-CP: Sub-type-Max Conformal Prediction for IoT Intrusion Detection

Official code repository for:

> **Hidden sub-type failures in conformal intrusion detection: Sub-type-max conformal triage with per-attack coverage guarantees for IoT networks**

## Overview

Family-level class-conditional (Mondrian) conformal prediction is widely used as a safeguard for rare attack classes in IoT intrusion detection systems (IDSs). However, attack families are mixtures of operationally distinct attack sub-types with widely varying difficulty and prevalence, allowing family-level guarantees to be satisfied by easy, abundant sub-types while hard, rare sub-types fail silently.

**Sub-type-Max Conformal Prediction (SubMax-CP)** is a simple, model-agnostic, post-hoc calibration rule that:
1. Computes a split-conformal quantile for every attack sub-type with at least $n_{\min} = \lceil(1-\alpha)/\alpha\rceil$ calibration samples.
2. Pools rare sub-types within each family when below $n_{\min}$.
3. Assigns each attack family the most permissive (maximum) threshold among its sub-types.

At run time, the IDS continues to predict only attack families with **zero additional inference overhead**, while provably guaranteeing $1 - \alpha$ finite-sample coverage for every sufficiently calibrated attack sub-type.

## Benchmarks & Leakage Control

Experiments cover **216 settings** (3 benchmarks × 3 classifier families × 2 non-conformity scores × 4 miscoverage levels × 3 seeds) on:
- **CICIoMT2024** (leakage-controlled; capture-clock `IAT` artefact removed)
- **CICIoT2023** (leakage-controlled; capture-clock `IAT` artefact removed)
- **Edge-IIoTset** (identifiers, timestamps, and leakage fields removed)

## Status

Code for preprocessing, leakage control, all conformal baselines, and experiments will be uploaded here and made publicly available upon publication.

## License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.
