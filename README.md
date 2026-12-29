<div align="center">

<h1>Explainable Tabular Benchmark</h1>

<p><strong>Can a tabular foundation model beat a tuned MLP on clinical data — and can we explain and trust its predictions?</strong></p>

<p>
A reproducible benchmark of <strong>TabTune / OrionMSP</strong>, a <strong>PyTorch MLP</strong>, and a <strong>Random Forest</strong> on the UCI Cleveland heart disease dataset, with SHAP explanations, calibration, uncertainty, and latency analysis.
</p>

[![Python](https://img.shields.io/badge/Python-3.11%20%7C%203.14-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.9.1-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![TabTune](https://img.shields.io/badge/TabTune-0.2.5-7C3AED?style=for-the-badge)](https://github.com/Lexsi-Labs/TabTune)
[![SHAP](https://img.shields.io/badge/SHAP-0.54.1-0EA5E9?style=for-the-badge)](https://shap.readthedocs.io/)
[![CI](https://img.shields.io/github/actions/workflow/status/hulamanisrinish-cpu/explainable-tabular-benchmark/ci.yml?style=for-the-badge&label=CI&logo=githubactions&logoColor=white)](https://github.com/hulamanisrinish-cpu/explainable-tabular-benchmark/actions/workflows/ci.yml)
[![Tests](https://img.shields.io/badge/tests-27%20passing-2EA44F?style=for-the-badge&logo=pytest&logoColor=white)](tests/)
[![License: MIT](https://img.shields.io/badge/License-MIT-F59E0B?style=for-the-badge)](LICENSE)

<sub>UCI Cleveland Heart Disease · 61 test rows · seed 42 · 4 model configurations · SHAP · calibration · uncertainty</sub>

</div>

> **All numbers in this README come from one run of `python -m src.evaluate` on 2026-12-29.** They are stored in [`results/metrics.csv`](results/metrics.csv), [`results/uncertainty.csv`](results/uncertainty.csv), [`results/shap_importance_base_features.csv`](results/shap_importance_base_features.csv), and [`results/run_status.json`](results/run_status.json). No number is hard-coded from another paper.

---

## Table of Contents

| Research | Project |
|---|---|
| [🎯 Key findings](#key-findings) | [🗂️ Repository structure](#repository-structure) |
| [📊 Dashboard](#dashboard) | [🚀 Quickstart](#quickstart) |
| [🏗️ Architecture](#architecture) | [🔁 Reproducibility](#reproducibility) |
| [🧪 Results](#results) | [⚠️ Limitations & fallbacks](#limitations-fallbacks) |
| [🔍 Explainability](#explainability) | [🗺️ Roadmap](#roadmap) |
| [📐 Uncertainty & calibration](#uncertainty-calibration) | [📚 References](#references) |
| | [👤 Author](#author) · [📄 License](#license) |

---

<a name="key-findings"></a>

## 🎯 Key Findings

> - **🏆 Best overall quality — PyTorch MLP.** Highest ROC-AUC (**0.9708**), accuracy (**0.8852**), and F1 (**0.8814**), and the lowest log loss (**0.2521**).
> - **🎯 Best calibration — OrionMSP zero-shot.** Lowest ECE (**0.0471**) of all four models, slightly ahead of the MLP (**0.0513**).
> - **📉 Short fine-tuning did not help.** OrionMSP accuracy fell from **0.8689** to **0.8525** and ROC-AUC fell from **0.9426** to **0.9297** after 1 epoch × 16 episodes.
> - **🔍 Explanations agree on the core signals.** Both SHAP analyses rank **`ca`, `cp`, and `thal`** in the top three; `slope` is also in both top fives.

---

<a name="dashboard"></a>

## 📊 Dashboard

The seven figures below are produced by `python -m src.evaluate` and stored in [`results/plots/`](results/plots/).

<table>
  <tr>
    <td align="center" width="50%">
      <img src="results/plots/reliability_diagram.png" alt="Reliability diagram comparing predicted probabilities with observed frequencies for all four models" width="100%">
      <br>
      <sub><strong>Calibration.</strong> Predicted probability vs observed frequency in 10 bins; OrionMSP zero-shot has the lowest ECE (0.0471), Random Forest the highest (0.1308).</sub>
    </td>
    <td align="center" width="50%">
      <img src="results/plots/roc_curves.png" alt="ROC curves for Random Forest, PyTorch MLP, and TabTune OrionMSP zero-shot and fine-tuned models" width="100%">
      <br>
      <sub><strong>Ranking quality.</strong> ROC curves on the 61-row test set; MLP reaches AUC 0.9708, OrionMSP zero-shot 0.9426, Random Forest 0.9416, and OrionMSP fine-tuned 0.9297.</sub>
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <img src="results/plots/shap_summary_rf.png" alt="SHAP beeswarm summary plot for the Random Forest model" width="100%">
      <br>
      <sub><strong>Random Forest explanations.</strong> TreeSHAP summary on the 61 test rows: direction and spread of each feature's impact.</sub>
    </td>
    <td align="center" width="50%">
      <img src="results/plots/shap_summary_mlp.png" alt="SHAP beeswarm summary plot for the PyTorch MLP model" width="100%">
      <br>
      <sub><strong>MLP explanations.</strong> Permutation SHAP summary on positive-class probability for the 61 test rows.</sub>
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <img src="results/plots/shap_global_importance.png" alt="Global SHAP feature importance comparison between Random Forest and PyTorch MLP" width="100%">
      <br>
      <sub><strong>Global SHAP importance.</strong> Mean |SHAP| per original feature for Random Forest and MLP; one-hot dummies are summed back to the raw feature.</sub>
    </td>
    <td align="center" width="50%">
      <img src="results/plots/predictive_entropy.png" alt="Predictive entropy distribution across the test set for each model" width="100%">
      <br>
      <sub><strong>Predictive uncertainty.</strong> Spread of mean predictive entropy across the test set; Random Forest is the most uncertain on average (0.6523 bits).</sub>
    </td>
  </tr>
  <tr>
    <td align="center" colspan="2" width="100%">
      <img src="results/plots/mlp_training_curves.png" alt="MLP training and validation loss and accuracy curves by epoch" width="72%">
      <br>
      <sub><strong>MLP training history.</strong> Per-epoch train and validation loss/accuracy; early stopping at epoch 46 restored the best validation checkpoint from epoch 31.</sub>
    </td>
  </tr>
</table>

---

<a name="architecture"></a>

## 🏗️ Architecture

The pipeline has one data path, four model configurations across three model families, and one shared evaluation layer for metrics, SHAP, calibration, and uncertainty.

```mermaid
flowchart TD
    RAW["UCI Cleveland Heart Disease<br/>303 patients | 13 raw features"]

    subgraph PRE["Preprocessing · src/data.py"]
        LOAD["Load raw data<br/>6 missing values"]
        IMPUTE["Median imputation (numeric)<br/>Mode imputation (categorical)"]
        ENCODE["StandardScaler + OneHotEncoder<br/>28 encoded features"]
        SPLIT["Stratified 80 / 20 split · seed 42<br/>242 train | 61 test"]
        LOAD --> IMPUTE --> ENCODE --> SPLIT
    end

    RAW --> LOAD

    subgraph MODELS["Model branches (3 families, 4 configurations)"]
        RF["Random Forest<br/>500 trees · Gini"]
        MLP["PyTorch MLP<br/>64 to 32 hidden units · dropout 0.2<br/>early stopping · MC dropout x100"]
        OZS["TabTune OrionMSP<br/>zero-shot inference"]
        OFT["TabTune OrionMSP<br/>fine-tuned<br/>1 epoch x 16 episodes"]
    end

    SPLIT --> RF
    SPLIT --> MLP
    SPLIT --> OZS
    SPLIT --> OFT

    subgraph EVAL["Evaluation · src/evaluate.py"]
        METRICS["Accuracy · F1 · ROC-AUC<br/>Log loss · Brier · ECE<br/>Latency · fit time"]
    end

    RF --> METRICS
    MLP --> METRICS
    OZS --> METRICS
    OFT --> METRICS

    subgraph TRUST["Explainability, calibration and uncertainty"]
        SHAP["SHAP<br/>TreeSHAP (RF)<br/>Permutation (MLP)"]
        CAL["Calibration<br/>ECE · reliability diagram"]
        UNC["Uncertainty<br/>predictive entropy<br/>MC dropout"]
    end

    METRICS --> SHAP
    METRICS --> CAL
    METRICS --> UNC

    subgraph OUT["Outputs · results/"]
        CSV1["metrics.csv"]
        CSV2["uncertainty.csv"]
        CSV3["shap_importance_*.csv"]
        CSV4["mlp_history.csv"]
        CSV5["test_probabilities.csv"]
        JSON["run_status.json"]
        PNG["plots/*.png"]
    end

    METRICS --> CSV1
    METRICS --> CSV4
    METRICS --> CSV5
    METRICS --> JSON
    METRICS --> PNG
    SHAP --> CSV3
    SHAP --> PNG
    CAL --> CSV1
    CAL --> PNG
    UNC --> CSV2
    UNC --> PNG

    classDef data fill:#0b1220,stroke:#38bdf8,color:#e5e7eb,stroke-width:2px;
    classDef prep fill:#0f172a,stroke:#60a5fa,color:#e5e7eb;
    classDef model fill:#1e1b4b,stroke:#a78bfa,color:#f5f3ff;
    classDef eval fill:#052e2b,stroke:#34d399,color:#ecfdf5;
    classDef trust fill:#2a1a0f,stroke:#fbbf24,color:#fffbeb;
    classDef out fill:#111827,stroke:#9ca3af,color:#f9fafb;
    class RAW data;
    class LOAD,IMPUTE,ENCODE,SPLIT prep;
    class RF,MLP,OZS,OFT model;
    class METRICS eval;
    class SHAP,CAL,UNC trust;
    class CSV1,CSV2,CSV3,CSV4,CSV5,JSON,PNG out;
    style PRE fill:#0b1220,stroke:#334155,color:#e5e7eb
    style MODELS fill:#0b1220,stroke:#334155,color:#e5e7eb
    style EVAL fill:#0b1220,stroke:#334155,color:#e5e7eb
    style TRUST fill:#0b1220,stroke:#334155,color:#e5e7eb
    style OUT fill:#0b1220,stroke:#334155,color:#e5e7eb
```

### Configuration at a Glance

| Branch | Configuration |
|---|---|
| **Data** | UCI Cleveland Heart Disease, 303 patients, 13 raw features, target `disease = (num > 0)`, 139 positive / 164 negative, 6 missing values (`ca`: 4, `thal`: 2). |
| **Preprocessing** | Fitted on the training split only: numeric features use median imputation + `StandardScaler`; categorical features use mode imputation + `OneHotEncoder`; 28 encoded columns for Random Forest and MLP. TabTune receives the raw 13-column frame and applies its own preprocessing. |
| **Split** | Stratified 80 / 20 split with seed 42: 242 train rows and 61 test rows. |
| **Random Forest** | `RandomForestClassifier`, 500 trees, Gini impurity, `random_state=42`; trained on the 28 encoded columns. |
| **PyTorch MLP** | Two hidden layers (64, 32), ReLU, dropout 0.2, Adam (lr 1e-3, weight decay 1e-4), batch size 32, max 200 epochs; early stopping on validation log loss with patience 15 on a stratified 15% validation split; best checkpoint restored. MC dropout uses 100 passes. |
| **OrionMSP zero-shot** | `tabtune` 0.2.5, `model_name="OrionMSP"`, `tuning_strategy="inference"`, `random_state=42`; pretrained checkpoint `Lexsi/Orion-MSP` (`Orion-MSP-v1.0.ckpt`, 517 MB) used as an in-context learner with no weight updates. |
| **OrionMSP fine-tuned** | `tuning_strategy="finetune"`, `finetune_mode="meta-learning"`; budget: 1 epoch × 16 episodes, support 48, query 32, lr 2e-6. |
| **Evaluation** | Accuracy, F1, ROC-AUC, log loss, Brier score, ECE (10 equal-width bins), mean predictive entropy, latency, and fit time on the 61-row test set. |

**Latency protocol.** Median wall-clock time of one full `predict_proba` call on all 61 test rows, measured on CPU: 30 calls after 3 warm-up calls for Random Forest and MLP; 5 calls after 1 warm-up for OrionMSP zero-shot; 3 calls after 1 warm-up for OrionMSP fine-tuned.

---

<a name="results"></a>

## 🧪 Results

All values are from [`results/metrics.csv`](results/metrics.csv) (test set, n = 61, seed 42). **Bold marks the best value in each column.** Lower is better for log loss, Brier, ECE, latency, and fit time.

**Table 1 — Predictive quality**

| Model | Accuracy ↑ | F1 ↑ | ROC-AUC ↑ | Log loss ↓ | ECE ↓ |
|---|---:|---:|---:|---:|---:|
| Random Forest | 0.8689 | 0.8667 | 0.9416 | 0.3419 | 0.1308 |
| PyTorch MLP | **0.8852** | **0.8814** | **0.9708** | **0.2521** | 0.0513 |
| TabTune OrionMSP (zero-shot) | 0.8689 | 0.8667 | 0.9426 | 0.3246 | **0.0471** |
| TabTune OrionMSP (fine-tuned) | 0.8525 | 0.8475 | 0.9297 | 0.3356 | 0.0526 |

**Table 2 — Cost and auxiliary metrics**

| Model | Brier ↓ | Latency (ms / call) ↓ | Latency (ms / sample) ↓ | Fit time (s) ↓ |
|---|---:|---:|---:|---:|
| Random Forest | 0.1018 | 232.07 | 3.804 | **1.96** |
| PyTorch MLP | **0.0775** | **0.75** | **0.012** | 5.44 |
| TabTune OrionMSP (zero-shot) | 0.0958 | 21,819.22 | 357.692 | 19.42 |
| TabTune OrionMSP (fine-tuned) | 0.1029 | 20,869.35 | 342.120 | 37.27 |

**Why the MLP wins on this small dataset.** With 242 training rows and 28 encoded features, the MLP has enough capacity to learn the signal, and early stopping at epoch 46 (best checkpoint epoch 31) limits overfitting. It leads every quality metric except ECE.

**Why zero-shot OrionMSP has the best calibration.** Its ECE is 0.0471, only 0.0042 below the MLP, so the two are close on 61 test rows. As an in-context learner, OrionMSP sees labelled support examples at prediction time and produces probabilistic outputs without weight updates; it pays about 21.8 s per prediction call on CPU.

**Why short fine-tuning hurt.** With 1 epoch × 16 episodes on 242 rows, OrionMSP accuracy drops from 0.8689 to 0.8525, ROC-AUC from 0.9426 to 0.9297, and log loss rises from 0.3246 to 0.3356. This is a tiny-budget adaptation, not a tuned fine-tune. On this small training set, it adds noise rather than useful signal; it is one run, not a general claim about fine-tuning.

> Fit time excludes the one-time 517 MB OrionMSP checkpoint download (the first fit took about 90 s including download and loading). Both TabTune rows use `tabtune` 0.2.5 with `model=OrionMSP`.

---

<a name="explainability"></a>

## 🔍 Explainability

SHAP values are computed for the two models that share the 28-column encoded feature space: **Random Forest** with exact TreeSHAP and the **MLP** with a permutation explainer on positive-class probability (50-row training background, seed 42), both on the 61 test rows. Global importance is the mean absolute SHAP value per encoded feature. One-hot dummies are summed back to the original feature before ranking, so both models are compared on the same 13 raw features.

**SHAP top-5 features**

| Rank | Random Forest feature | Mean \|SHAP\| | MLP feature | Mean \|SHAP\| |
|---:|---|---:|---|---:|
| 1 | `thal` | 0.1399 | `ca` | 0.1511 |
| 2 | `ca` | 0.1044 | `cp` | 0.1209 |
| 3 | `cp` | 0.0832 | `thal` | 0.1079 |
| 4 | `slope` | 0.0511 | `sex` | 0.0881 |
| 5 | `exang` | 0.0502 | `slope` | 0.0741 |

Source: [`results/shap_importance_base_features.csv`](results/shap_importance_base_features.csv); encoded top-5 values are in [`results/shap_importance_encoded.csv`](results/shap_importance_encoded.csv).

**Agreement analysis.** The two models share four of five top features: `ca`, `cp`, `thal`, and `slope`. Their top three contain the same set of features, with `thal` first for Random Forest and `ca` first for the MLP. The only rank-5 difference is `exang` for Random Forest vs `sex` for the MLP. `oldpeak` is rank 6 for both, and `thalach` is rank 8 for Random Forest and rank 7 for the MLP.

**Clinical plausibility.** `ca` (number of major vessels colored by fluoroscopy), `thal` (thalassemia / perfusion test result), and `cp` (chest pain type) are recognized cardiac risk markers in the Cleveland data. `slope` (exercise ST-segment slope), `exang` (exercise-induced angina), and `sex` are also plausible clinical features. These findings describe model behavior, not causal effects, and must not be read as clinical advice.

> **Scale note.** Random Forest values come from tree-path TreeSHAP and MLP values come from a probability-scale permutation explainer. The two explainers use different internal output scales. Compare **rankings**, not absolute magnitudes across models. See `shap_global_importance.png`, `shap_summary_rf.png`, and `shap_summary_mlp.png` in the dashboard.

---

<a name="uncertainty-calibration"></a>

## 📐 Uncertainty & Calibration

**What ECE means in plain language.** Expected Calibration Error (ECE) measures how far predicted probabilities are from observed outcomes. It groups predictions into 10 confidence bins and averages the gap between average predicted confidence and actual positive rate in each bin. ECE = 0 is perfect calibration; lower is better. A model that says "0.9" for 10 patients should be right about 9 times.

**Uncertainty summary** (source: [`results/uncertainty.csv`](results/uncertainty.csv))

| Model | Uncertainty method | Mean predictive entropy (bits) | Expected entropy (bits) | Epistemic MI (bits) | Mean confidence |
|---|---|---:|---:|---:|---:|
| Random Forest | Tree ensemble (500 trees) | 0.6523 | ~0.0000 | 0.6523 | 0.7904 |
| PyTorch MLP | Monte Carlo dropout (100 passes) | 0.4774 | 0.4550 | 0.0224 | 0.8643 |
| TabTune OrionMSP (zero-shot) | Single probabilistic prediction | 0.5251 | — | — | 0.8424 |
| TabTune OrionMSP (fine-tuned) | Single probabilistic prediction | 0.5210 | — | — | 0.8381 |

The MLP row uses the MC dropout predictive distribution (100 passes). The deterministic MLP entropy in [`results/metrics.csv`](results/metrics.csv) is 0.4401 bits.

- **Calibration ranking.** ECE is lowest for OrionMSP zero-shot (**0.0471**), then MLP (**0.0513**), OrionMSP fine-tuned (**0.0526**), and Random Forest (**0.1308**). The top three are close; ECE bins are noisy with only 61 test rows, so small gaps should not be over-read. Random Forest ranks patients well (ROC-AUC 0.9416) but is clearly the least calibrated.
- **Random Forest entropy is tree disagreement.** Each tree casts a hard 0/1 vote, so per-tree expected entropy is about 0 and the epistemic mutual information equals total entropy (0.6523 bits). Mean confidence is 0.7904 and mean probability standard deviation is 0.3645; these numbers measure disagreement across the 500 trees, not smooth within-tree uncertainty.
- **MC dropout findings for the MLP.** Across 100 stochastic forward passes, mean predictive entropy is 0.4774 bits, slightly above the deterministic 0.4401 bits in the main metrics table. Expected entropy is 0.4550 bits and epistemic mutual information is 0.0224 bits: the passes mostly agree, and dropout adds a small spread (mean probability standard deviation 0.0565) while keeping mean confidence at 0.8643.
- **OrionMSP uncertainty is single-prediction only.** TabTune returns one probabilistic output per input, so only the entropy of that prediction is reported: 0.5251 bits (zero-shot) and 0.5210 bits (fine-tuned), with mean confidence 0.8424 and 0.8381. No sampling-based epistemic score is computed.

---

<a name="repository-structure"></a>

## 🗂️ Repository Structure

```text
explainable-tabular-benchmark/
├── README.md
├── LICENSE
├── requirements.txt
├── .github/
│   └── workflows/
│       └── ci.yml                       # GitHub Actions: Python 3.11, pytest -q
├── data/
│   ├── processed.cleveland.data         # raw UCI Cleveland file, unmodified
│   └── README.md                        # source and attribution
├── notebooks/
│   ├── 01_eda.ipynb                     # descriptive analysis; imports src.data
│   └── 02_results.ipynb                 # reads results/; no training
├── src/
│   ├── __init__.py
│   ├── data.py                          # loading, cleaning, preprocessing, split
│   ├── models.py                        # Random Forest, PyTorch MLP, TabTune wrappers
│   ├── uncertainty.py                   # entropy, ECE, reliability curves, MC dropout
│   ├── explain.py                       # SHAP for RF and MLP, global importance
│   └── evaluate.py                      # benchmark runner: python -m src.evaluate
├── tests/
│   ├── conftest.py
│   ├── test_data.py                     # data loading, preprocessing, split tests
│   └── test_models.py                   # model interfaces, early stopping, metric tests
└── results/
    ├── metrics.csv                      # main metrics per model
    ├── uncertainty.csv                  # ensemble / MC dropout / single-prediction summaries
    ├── mlp_history.csv                  # per-epoch train/validation loss and accuracy
    ├── test_probabilities.csv           # test labels and predicted probability per model
    ├── shap_importance_base_features.csv  # mean |SHAP| per original feature
    ├── shap_importance_encoded.csv      # top-5 encoded features per model
    ├── run_status.json                  # versions, split sizes, TabTune attempts, DLBacktrace check
    └── plots/
        ├── reliability_diagram.png
        ├── roc_curves.png
        ├── shap_global_importance.png
        ├── shap_summary_rf.png
        ├── shap_summary_mlp.png
        ├── predictive_entropy.png
        └── mlp_training_curves.png
```

**Design choices.** `src.data` is the only module that knows the raw column layout, and preprocessing is fitted on the training split only. `src.evaluate` is the single benchmark entry point; notebooks only import from `src/` and read `results/`. TabTune and SHAP are imported lazily inside their functions, and a TabTune failure is caught per attempt, logged in `run_status.json`, and skipped so the remaining models still run.

---

<a name="quickstart"></a>

## 🚀 Quickstart

### 1. Clone and create a virtual environment

```bash
git clone https://github.com/hulamanisrinish-cpu/explainable-tabular-benchmark.git
cd explainable-tabular-benchmark
python -m venv .venv
```

Activate it:

```bash
# Linux / macOS
source .venv/bin/activate
```

```bash
# Windows (Git Bash)
source .venv/Scripts/activate
```

```powershell
# Windows (PowerShell)
.venv\Scripts\Activate.ps1
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Run the benchmark

```bash
python -m src.evaluate
```

**Expected output summary.** On the reference machine (Windows 10, 8 logical CPU cores, no GPU) this takes about six minutes. It writes `results/metrics.csv`, `results/uncertainty.csv`, `results/mlp_history.csv`, `results/test_probabilities.csv`, `results/shap_importance_base_features.csv`, `results/shap_importance_encoded.csv`, `results/run_status.json`, and the seven plots in `results/plots/`. The first run also downloads the 517 MB OrionMSP checkpoint. Without network access and without a cached checkpoint, TabTune is logged as failed and the Random Forest and MLP results are still produced.

### 4. Run the tests

```bash
pytest -q
```

**Expected output summary:** `27 passed`. The tests cover data loading, missing-value handling, preprocessing without leakage, split stratification, model interfaces, early stopping and checkpoint restoration, MC dropout determinism, and metric / calibration / entropy formulas. They do not download checkpoints or require TabTune.

---

<a name="reproducibility"></a>

## 🔁 Reproducibility

| Item | Value |
|---|---|
| **Seed** | **42** across the stratified split and stochastic components (`RANDOM_STATE = 42`). |
| **Dataset** | UCI Heart Disease, Cleveland subset: 303 patients, 13 raw features (5 numeric, 8 categorical), target `disease = (num > 0)`, 139 positive (45.9%) / 164 negative (54.1%), 6 missing values. |
| **Split** | Stratified 80 / 20: 242 train rows, 61 test rows. |
| **Raw data** | [`data/processed.cleveland.data`](data/processed.cleveland.data), bundled unmodified for offline runs; source: [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/45/heart+disease), originally from Detrano et al. (1989), *American Journal of Cardiology* 64(5), 304–310. See [`data/README.md`](data/README.md) for attribution. |
| **Preprocessing** | Median/mode imputation + standard scaling / one-hot encoding fitted on train only (28 encoded features). TabTune uses the raw 13-column frame and its own preprocessing. |
| **Environment used** | Python 3.14.8, Windows 10, numpy 2.5.3, pandas 2.3.3, scikit-learn 1.9.1, torch 2.14.1, matplotlib 3.11.2, shap 0.54.1, tabtune 0.2.5, CPU only. |
| **CI** | GitHub Actions workflow [`.github/workflows/ci.yml`](.github/workflows/ci.yml): push / pull request, Python 3.11, `pip install -r requirements.txt`, `pytest -q`. |
| **How `results/metrics.csv` is generated** | `python -m src.evaluate` trains each available model, computes test metrics with `src/evaluate.py`, and writes one row per model. No value is hand-entered. The run recorded in `results/run_status.json` has timestamp `2026-12-29T16:23:59+00:00`. |
| **Other outputs** | `uncertainty.csv`, `mlp_history.csv`, `test_probabilities.csv`, `shap_importance_*.csv`, `run_status.json`, and seven figures in `results/plots/`. |

**Determinism notes.** Random Forest uses `random_state=42`; TabTune uses `random_state=42`; the SHAP permutation background uses seed 42. The MLP is seeded through `set_global_seed`. Exact latency values depend on hardware and background load.

**Dataset attribution.** Detrano, R., Janosi, A., Steinbrunn, W., Pfisterer, M., Detrano, J., Burl, M., & Lee, S. (1989). International application of a new probability algorithm for the diagnosis of coronary artery disease. *American Journal of Cardiology*, 64(5), 304–310. UCI Machine Learning Repository, Heart Disease dataset. Check the [UCI dataset page](https://archive.ics.uci.edu/dataset/45/heart+disease) for its terms of use.

---

<a name="limitations-fallbacks"></a>

## ⚠️ Limitations & Fallbacks

- **Small test set and one split.** 303 patients, 61 test rows, and a single stratified split with seed 42. There are no confidence intervals, repeated splits, or significance tests. One misclassified patient changes accuracy by about 1.6 percentage points. ECE bins are small and noisy; small differences between the top three models should be read with caution.
- **TabPFN fails on Windows in TabTune 0.2.5.** Default TabPFN prediction raises `ModuleNotFoundError: No module named 'tabpfn'` in the vendored memory estimator (`from tabpfn.utils import get_total_memory_windows`). Setting `model_params={"memory_saving_mode": False}` lets inference run, but fine-tuning stalls in preprocessing and was stopped. The reported run therefore uses **OrionMSP** for both zero-shot and fine-tuned branches; no TabPFN metrics are reported.
- **Fine-tuning budget is very small.** The run uses 1 epoch × 16 episodes, support 48, query 32, lr 2e-6, far below TabTune's defaults of 5 epochs × 1000 episodes, which would take about an hour per epoch on the CPU used here. The fine-tuned row is a compute-bounded attempt, not the best achievable OrionMSP; no learning-rate, episode, or support-size search was done.
- **DLBacktrace is not available.** `pip install dlbacktrace` failed with `No matching distribution found for dlbacktrace` (PyPI, checked 2026-12-29). No relevance scores were computed or reported. DLBacktrace is listed as future work, not as a result.
- **Scope of latency and explainability.** Latency is single-machine, single-process, CPU-only, and depends on hardware and load; Random Forest and MLP use 30 measured calls, TabTune uses 5 (zero-shot) or 3 (fine-tuned) because each call is slow. Fit time excludes the checkpoint download. SHAP is computed only for Random Forest and MLP; MLP values use an approximate permutation explainer with a 50-row background; TreeSHAP and probability-scale SHAP values are not directly comparable. OrionMSP uncertainty is a single prediction with no sampling-based epistemic score.
- **Fixed decision threshold.** Accuracy and F1 use threshold 0.5 for all models. No class weighting, threshold optimization, cost analysis, or clinical validation was performed.

---

<a name="roadmap"></a>

## 🗺️ Roadmap

- [ ] Add **DLBacktrace** relevance scores for the MLP alongside SHAP.
- [ ] Evaluate on larger public tabular and clinical datasets with repeated seeds and confidence intervals.
- [ ] Run **TabPFN** through TabTune on Linux, where the Windows `tabpfn` import problem does not apply, and add it to the reported comparison.
- [ ] Fine-tune OrionMSP with TabTune's full default budget and a small hyperparameter search.
- [ ] Add **conformal prediction** for prediction sets with coverage guarantees.
- [ ] Compare TabTune's `ICLExplainer` with SHAP for in-context models, and add threshold / cost analysis for the clinical use case.

---

<a name="references"></a>

## 📚 References

1. **TabTune** — Tanna, A., Seth, P., Bouadi, M., Avaiya, U., & Sankarapu, V. K. (2025). *TabTune: A Unified Library for Inference and Fine-Tuning Tabular Foundation Models.* arXiv:2511.02802. <https://arxiv.org/abs/2511.02802> · <https://github.com/Lexsi-Labs/TabTune>
2. **Orion-MSP** — Bouadi, M., Seth, P., Tanna, A., & Sankarapu, V. K. (2025). *Orion-MSP: Multi-Scale Sparse Attention for Tabular In-Context Learning.* arXiv:2511.02818. <https://arxiv.org/abs/2511.02818>
3. **TabPFN** — Hollmann, N., Müller, S., Eggensperger, K., & Hutter, F. (2023). *TabPFN: A Transformer That Solves Small Tabular Classification Problems in a Second.* ICLR 2023. arXiv:2207.01848. <https://arxiv.org/abs/2207.01848>
4. **TabPFN v2** — Hollmann, N., Müller, S., Purucker, L., Krishnakumar, A., Körfer, M., Hoo, S. B., Gao, H. P., Orvieto, A., & Hutter, F. (2025). *Accurate predictions on small data with a tabular foundation model.* Nature, 637, 319–326. <https://doi.org/10.1038/s41586-024-08328-6>
5. **SHAP** — Lundberg, S. M., & Lee, S.-I. (2017). *A Unified Approach to Interpreting Model Predictions.* NeurIPS 2017. arXiv:1705.07874. <https://arxiv.org/abs/1705.07874>
6. **TreeSHAP** — Lundberg, S. M., Erion, G., Chen, H., DeGrave, A., Prutkin, J. M., Nair, B., Katz, R., Himmelfarb, J., Bansal, N., & Lee, S.-I. (2020). *From local explanations to global understanding with explainable AI for trees.* Nature Machine Intelligence, 2(1), 56–67. <https://doi.org/10.1038/s42256-019-0138-9>
7. **UCI Heart Disease dataset** — Detrano, R., Janosi, A., Steinbrunn, W., Pfisterer, M., Detrano, J., Burl, M., & Lee, S. (1989). *International application of a new probability algorithm for the diagnosis of coronary artery disease.* American Journal of Cardiology, 64(5), 304–310. UCI Machine Learning Repository: <https://archive.ics.uci.edu/dataset/45/heart+disease>. Raw file: <https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.cleveland.data>

---

<a name="author"></a>

## 👤 Author

**Srinish Hulamani**  
B.E. Electronics and Communication Engineering (ECE), KLE Institute of Technology, Hubballi — graduating July 2027.  
IEEE-published author · Founder of EPIDIA

He is open to **AI research internships**. Connect on GitHub or LinkedIn:

[![GitHub](https://img.shields.io/badge/GitHub-hulamanisrinish--cpu-181717?style=for-the-badge&logo=github&logoColor=white)](https://github.com/hulamanisrinish-cpu)
[![LinkedIn](https://img.shields.io/badge/LinkedIn-cipherbysrinish-0A66C2?style=for-the-badge&logo=linkedin&logoColor=white)](https://linkedin.com/in/cipherbysrinish)
[![Open to AI research internships](https://img.shields.io/badge/Open%20to-AI%20research%20internships-2EA44F?style=for-the-badge&logo=handshake&logoColor=white)](https://linkedin.com/in/cipherbysrinish)

---

<a name="license"></a>

## 📄 License

**MIT License** — see [`LICENSE`](LICENSE).

The UCI Heart Disease data in [`data/`](data/) is redistributed for reproducibility; see [`data/README.md`](data/README.md) for attribution and check the UCI dataset page for its terms of use. TabTune (MIT), OrionMSP weights (MIT per the Hugging Face model card), and TabPFN weights are governed by their own licenses.
