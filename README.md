<div align="center">

<img src="05_Code/assets/somaiya_logo.png" alt="K J Somaiya Institute of Technology" height="90">

# 🌊 HydroPulse-SVR

### El Niño-Based KRS Reservoir Inflow Deficit Prediction Using Support Vector Regression

*Machine Learning Approach for Predicting Hydropower Generation Deficits during El Niño Years*

[![Tests](https://github.com/Garvitkanani/HydroPulse/actions/workflows/tests.yml/badge.svg)](https://github.com/Garvitkanani/HydroPulse/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-SVR--RBF-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Plotly](https://img.shields.io/badge/Plotly-Charts-3F4F75?logo=plotly&logoColor=white)](https://plotly.com/)

**Project Based Learning (Minor Project Lab-1) · Department of Artificial Intelligence and Data Science**<br>
**K J Somaiya Institute of Technology, Mumbai · Academic Year 2026-27**

[📄 Report](03_Report/HydroPulse-Report.pdf) · [📝 Paper](06_Research_Paper/HydroPulse-IEEE-Paper.pdf) · [🖼️ Poster](07_Poster/HydroPulse-SVR_Poster.pdf) · [📊 Slides](04_PPT/HydroPulse-SVR_Presentation.pptx) · [🚀 Run it](#-getting-started)

<img src="docs/dashboard_demo.gif" alt="HydroPulse-SVR dashboard demo" width="90%">

</div>

---

## 👥 Team

<div align="center">

| Name | Roll No. | Class |
|:----:|:--------:|:-----:|
| **Kinjal Joshi** | 60 | T.Y. B.Tech, Division B |
| **Garvit Kanani** | 61 | T.Y. B.Tech, Division B |
| **Raj Vitmal** | 71 | T.Y. B.Tech, Division B |

**Project Guide:** Dr. Milind Nemade &nbsp;|&nbsp; **Project Coordinator:** Prof. Pravin Patil<br>
**Project No.:** 43 &nbsp;|&nbsp; **Group No.:** 21 &nbsp;|&nbsp; **Batch:** T8

</div>

---

## 📑 Table of Contents

- [Overview](#-overview)
- [Submission Documents](#-submission-documents)
- [Repository Structure](#-repository-structure)
- [Methodology](#-methodology)
- [Results](#-results)
- [Dashboard](#-dashboard)
- [Getting Started](#-getting-started)
- [Deploy Online](#-deploy-online)
- [Tech Stack](#-tech-stack)
- [Data Sources](#-data-sources)
- [Limitations](#-limitations)
- [Citation](#-citation)
- [License](#-license)
- [Acknowledgements](#-acknowledgements)

---

## 🔍 Overview

El Niño years can weaken the Indian monsoon and reduce river inflow to reservoirs. This affects irrigation, drinking water and hydropower. **HydroPulse-SVR** forecasts the **next-month inflow deficit (%)** of the **Krishna Raja Sagara (KRS)** reservoir on the Cauvery river. It uses ENSO climate indices (SST anomaly, SOI, ONI) and current reservoir hydrology as inputs.

**Highlights**

- ✅ **Leak-free pipeline:** monthly normals, clipping bounds and scaling are fitted on pre-test data only.
- ✅ **Fair benchmarking:** SVR-RBF is compared with Linear, Ridge, Random Forest, persistence and climatology baselines.
- ✅ **Rigorous evaluation:** bootstrap 95% confidence intervals, Diebold-Mariano tests, rolling-origin validation, lead-time and ENSO ablation studies, and conformal prediction intervals.
- ✅ **Interactive dashboard:** a six-page Streamlit console with light and dark themes and a built-in assistant.

---

## 📂 Submission Documents

| # | Document | File |
|:-:|----------|------|
| 1 | 📄 One Page Document | [PDF](01_One_Page_Document/HydroPulse-SVR_One_Page_Document.pdf) · [DOCX](01_One_Page_Document/HydroPulse-SVR_One_Page_Document.docx) |
| 2 | 📒 Logbook (scanned copy) | [PDF](02_Logbook/HydroPulse-LOG-Book.pdf) |
| 3 | 📘 Project Report | [PDF](03_Report/HydroPulse-Report.pdf) · [DOCX](03_Report/HydroPulse-Report.docx) |
| 4 | 📊 Presentation (PPT) | [PPTX](04_PPT/HydroPulse-SVR_Presentation.pptx) |
| 5 | 💻 Code with Datasets | [05_Code/](05_Code/) |
| 6 | 📝 Research Paper (IEEE format) | [PDF](06_Research_Paper/HydroPulse-IEEE-Paper.pdf) |
| 7 | 🖼️ Poster | [PDF](07_Poster/HydroPulse-SVR_Poster.pdf) |

---

## 🗂️ Repository Structure

```
HydroPulse/
├── 01_One_Page_Document/     One-page project summary
├── 02_Logbook/               Scanned PBL logbook
├── 03_Report/                Full project report
├── 04_PPT/                   Final presentation
├── 05_Code/                  Source code, datasets, trained model
│   ├── data/                 Input datasets (ENSO, KRS reservoir, rainfall) + SOURCES.md
│   ├── models/               Trained SVR, scaler, predictions, metrics, evaluation outputs
│   ├── figures/              Result plots used in the paper and poster
│   ├── tests/                Unit tests (leakage controls, helpers, output schemas)
│   ├── assets/               Logos used by the dashboard
│   ├── config.py             Paths, data splits, features, model settings
│   ├── data_pipeline.py      Load, clean, merge, feature engineering, target
│   ├── train_model.py        Hyperparameter tuning, baselines, ablation, saving
│   ├── evaluation.py         Confidence intervals, significance tests, lead time
│   ├── dashboard.py          Streamlit dashboard
│   ├── run_all.ps1 / .sh     One-click setup, train, evaluate, test
│   ├── README.md             Detailed technical documentation
│   └── MODEL_CARD.md         Model card
├── 06_Research_Paper/        IEEE-format research paper
├── 07_Poster/                Project poster
├── docs/                     Dashboard screenshots and demo GIF
├── .github/workflows/        Automated tests on every push (GitHub Actions)
├── CITATION.cff              Citation metadata
├── LICENSE                   MIT licence
└── README.md
```

---

## ⚙️ Methodology

```mermaid
flowchart LR
    A[ENSO indices<br/>SST anomaly, SOI] --> D[Data pipeline<br/>monthly merge, ONI rebuild]
    B[KRS reservoir<br/>inflow, storage, level] --> D
    C[Rainfall<br/>gauge and World Bank] --> D
    D --> E[Feature engineering<br/>lags, seasonality, deficit target]
    E --> F[Chronological split<br/>train / validation / test]
    F --> G[SVR-RBF<br/>GridSearchCV + TimeSeriesSplit]
    G --> H[Evaluation<br/>baselines, CIs, ablation]
    H --> I[Streamlit dashboard<br/>risk analysis]
```

| Step | Detail |
|------|--------|
| **Data window** | Jan 2011 to Dec 2020: 3,653 daily records aggregated to 116 usable months |
| **Split** | Train Apr 2011-Dec 2015 (57) · Validation 2016-2017 (24) · Test Jan 2018-Nov 2020 (35) |
| **Target** | Next-month inflow deficit (%) against the 2011-2015 monthly normal |
| **Model** | Support Vector Regression, RBF kernel (C = 200, ε = 10, γ = 0.002), 11 features |
| **Tuning** | `GridSearchCV` with `TimeSeriesSplit` (4 folds, 1-month gap), scaler inside the pipeline |

---

## 📈 Results

Held-out test set: **35 months (Jan 2018 - Nov 2020)**. Errors are in percentage points of deficit.

| Model | RMSE ↓ | MAE ↓ | R² ↑ |
|-------|:------:|:-----:|:----:|
| **SVR-RBF (ours)** | **49.56** | **37.68** | **0.329** |
| Linear Regression | 47.77 | 38.03 | 0.376 |
| Ridge Regression | 48.34 | 38.17 | 0.362 |
| Random Forest | 53.15 | 43.68 | 0.228 |
| Persistence (naive) | 66.95 | 43.71 | -0.225 |

<sub>Source: <a href="05_Code/models/metrics.csv">05_Code/models/metrics.csv</a>. Full analysis: <a href="05_Code/models/EVALUATION_SUMMARY.md">EVALUATION_SUMMARY.md</a>.</sub>

**Key findings**

- SVR, Linear and Ridge show positive skill over climatology at a 1-month lead.
- SVR has the lowest MAE. Its accuracy is statistically similar to Linear Regression (Diebold-Mariano p = 0.48).
- With only 35 test months the uncertainty is wide. Removing the ENSO features changes skill very little at a 1-month lead.

<div align="center">

<img src="05_Code/figures/model_comparison.png" alt="Model comparison" width="48%">
<img src="05_Code/figures/metrics_ci.png" alt="Metrics with 95% confidence intervals" width="48%">

<img src="05_Code/figures/oni_timeline.png" alt="ONI timeline" width="48%">
<img src="05_Code/figures/feature_importance.png" alt="Feature importance" width="48%">

</div>

---

## 🖥️ Dashboard

The **HydroPulse-SVR KRS Basin Risk Console** is built with Streamlit:

| Page | What it shows |
|------|---------------|
| 🏠 Overview | Current ENSO state, rainfall, inflow, storage and deficit |
| 🌐 ENSO Analysis | ONI, SOI and SST anomaly trends with El Niño / La Niña phases |
| 💧 Reservoir & Rainfall | KRS inflow, storage and rainfall history |
| 📊 Model Performance | Metrics, confidence intervals, lead time, feature importance |
| 🔮 Deficit Prediction | Next-month deficit forecast with 80% / 90% prediction ranges |
| ⚠️ Risk Analysis | Year-wise risk levels with CSV download |

It also includes light and dark themes and a built-in assistant that answers questions from the project's data.

<table>
<tr>
<td align="center"><img src="docs/screenshots/01_overview_light.png" alt="Overview"><br><b>Overview</b></td>
<td align="center"><img src="docs/screenshots/02_enso_analysis.png" alt="ENSO Analysis"><br><b>ENSO Analysis</b></td>
</tr>
<tr>
<td align="center"><img src="docs/screenshots/03_reservoir_rainfall.png" alt="Reservoir and Rainfall"><br><b>Reservoir &amp; Rainfall</b></td>
<td align="center"><img src="docs/screenshots/04_model_performance.png" alt="Model Performance"><br><b>Model Performance</b></td>
</tr>
<tr>
<td align="center"><img src="docs/screenshots/05_deficit_prediction.png" alt="Deficit Prediction"><br><b>Deficit Prediction</b></td>
<td align="center"><img src="docs/screenshots/06_risk_analysis.png" alt="Risk Analysis"><br><b>Risk Analysis</b></td>
</tr>
<tr>
<td align="center"><img src="docs/screenshots/07_overview_dark.png" alt="Dark theme"><br><b>Dark Theme</b></td>
<td align="center"><img src="docs/screenshots/08_ai_assistant_dark.png" alt="Built-in assistant"><br><b>Built-in Assistant</b></td>
</tr>
</table>

---

## 🚀 Getting Started

```bash
# 1. Clone the repository
git clone https://github.com/Garvitkanani/HydroPulse.git
cd HydroPulse/05_Code

# 2. Install dependencies
pip install -r requirements.txt

# 3. Launch the dashboard (trained model already included)
streamlit run dashboard.py
```

The dashboard opens at **http://localhost:8501**.

**Optional: reproduce everything from scratch**

```bash
python train_model.py                  # rebuild dataset, tune, train, evaluate
python evaluation.py                   # extended evaluation (about 1-2 minutes)
python -m unittest discover -s tests   # run the 14 unit tests
```

On Windows you can run all steps at once with `powershell -ExecutionPolicy Bypass -File .\run_all.ps1`.

---

## 🌐 Deploy Online

The dashboard can be hosted for free on **Streamlit Community Cloud**:

1. Sign in at [share.streamlit.io](https://share.streamlit.io) with your GitHub account.
2. Click **Create app**, then choose to deploy a public app from GitHub.
3. Set repository `Garvitkanani/HydroPulse`, branch `main`, main file path `05_Code/dashboard.py`.
4. Click **Deploy**. Dependencies are installed from `05_Code/requirements.txt`.

---

## 🛠️ Tech Stack

| Category | Tools |
|----------|-------|
| Language | Python |
| Data processing | pandas, NumPy |
| Machine learning | scikit-learn (SVR, Ridge, Random Forest, GridSearchCV) |
| Statistics | SciPy |
| Visualization | Plotly |
| Dashboard | Streamlit |
| Version control | Git, GitHub |

---

## 📊 Data Sources

| Dataset | Description |
|---------|-------------|
| ENSO indices | Monthly SST anomaly, SOI and ONI, 1982-2024 (from the ENSOcast project, NOAA-derived) |
| KRS reservoir data | Daily inflow, storage, level and rainfall, 2011-2020 (India-WRIS) |
| World Bank rainfall | Monthly rainfall at KRS, 1991-2020 (Climate Change Knowledge Portal) |

Details and licences: [05_Code/data/SOURCES.md](05_Code/data/SOURCES.md)

---

## ⚠️ Limitations

- Inflow deficit is a **surrogate** for hydropower risk. No generation (MWh) data was available.
- The dataset is small (116 months, 35 test months), so all confidence intervals are wide.
- This is an academic decision-support and teaching project, **not an operational forecasting system**.

---

## 📖 Citation

If you use this work, please cite it. GitHub also shows a **Cite this repository** button from [CITATION.cff](CITATION.cff).

```bibtex
@software{hydropulse_svr_2026,
  author  = {Joshi, Kinjal and Kanani, Garvit and Vitmal, Raj},
  title   = {HydroPulse-SVR: El Ni{\~n}o-Based KRS Reservoir Inflow Deficit Prediction Using Support Vector Regression},
  year    = {2026},
  version = {1.3.0},
  url     = {https://github.com/Garvitkanani/HydroPulse}
}
```

---

## 📜 License

The code is released under the [MIT License](LICENSE). Input datasets keep their original licences ([details](05_Code/data/SOURCES.md)).

---

## 🙏 Acknowledgements

We thank our Principal **Dr. Vivek Sunnapwar**, our guide and Head of Department **Dr. Milind Nemade**, and our Project Coordinator **Prof. Pravin Patil** for their guidance and support. We also thank **NOAA Climate Prediction Center**, the **World Bank Climate Change Knowledge Portal** and **India-WRIS** for open data.

---

<div align="center">

**K J Somaiya Institute of Technology** · An Autonomous Institute Permanently Affiliated to University of Mumbai

⭐ *If you find this project useful, consider giving it a star!*

</div>
