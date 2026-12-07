# ML Workbench

A no-code machine learning app that lets engineers and analysts build, compare, and explain predictive models on their own process data — without writing code.

Built with Python, Streamlit, and scikit-learn.

**[▶ Try the live demo](https://ml-workbench-issywn6gpcbywrsxdkqzbz.streamlit.app/)** · no install needed

![Model comparison](screenshots/03_run_models.png)

---

## Try it in 2 minutes

1. Download the demo dataset: **[process_demo.csv](https://raw.githubusercontent.com/emjuelbee/ml-workbench/main/data/process_demo.csv)** (right-click → Save link as)
2. Open the **[live app](https://ml-workbench-issywn6gpcbywrsxdkqzbz.streamlit.app/)** and upload the file on the **Upload Data** step
3. On **Configure**, choose `defect` as the response variable. The app detects the ~10% defect rate and offers class weighting.
4. Go to **Run Models** and click **Run all models**
5. Explore **Inspect & Refine** (variable importance, SHAP) and **Predict**

> The free hosted app sleeps when idle. If you see a wake-up screen, click the button and give it about 30 seconds.
>
> The live demo is for the synthetic sample data. To use the app with real or confidential data, run it locally (below), where nothing leaves your machine.

---

## Why I built it

In manufacturing, the people who understand the process best — quality, process, and production engineers — usually aren't the ones who write Python. Questions like *"what's driving this defect?"* end up waiting in an analytics queue, or never get asked.

ML Workbench puts a guided modeling workflow in their hands: upload a CSV, pick what to predict, and get cross-validated models, ranked drivers, and per-prediction explanations they can take into a root cause discussion. It was originally built for engineers on a manufacturing quality team; this public version is a generalized rebuild with synthetic demo data.

Protecting proprietary data was the other design driver. Many manufacturers are rightly cautious about sending process and quality data to cloud-based AI tools, because recipes, process windows, and defect history are core intellectual property. ML Workbench is built to run on a local machine or an internal server, so teams get advanced analytics — model comparison, driver analysis, explainable predictions — without that data ever leaving their network. (The hosted demo above is for synthetic sample data only.)

---

## Features

| Step | What it does |
|---|---|
| **Upload** | Loads any CSV and flags data quality issues: missing values, outliers (3×IQR), duplicates, low variance |
| **Configure** | Auto-detects regression vs. classification, silently excludes useless columns (IDs, constants, near-zero variance), and supports one-hot or drag-and-drop ordinal encoding for categorical predictors |
| **Run Models** | Trains five models with 5-fold cross-validation and ranks them side by side |
| **Inspect & Refine** | Permutation importance with an adjustable threshold, one-click removal of weak predictors and retrain, SHAP global and per-prediction explanations, hyperparameter tuning, and regression/classification diagnostics |
| **Predict** | Single-row prediction with sliders clamped to the training range (no extrapolation), batch CSV prediction, and saved models (`.joblib`) that can be reloaded later |
| **Report** | One-click PDF summary: model overview, variable importance, SHAP charts, and diagnostics |

### Models

| Regression | Classification |
|---|---|
| Linear Regression | Logistic Regression |
| Ridge Regression | Ridge Logistic Regression (C=0.1) |
| Lasso Regression | Random Forest |
| Random Forest | Gradient Boosting |
| Gradient Boosting | SVM (RBF kernel) |

---

## Design decisions

**Rare defects come first.** In quality data the important class is usually the rare one — missing a defect costs more than a false alarm. When the minority class falls below 20%, the app flags the imbalance, offers `class_weight="balanced"` with a plain-English explanation, lets users rank models by recall or F1 instead of accuracy, and orders SHAP charts minority-class first.

**Reweighting, not synthetic oversampling.** SMOTE was deliberately left out. Interpolating new "defect" rows between real ones can invent process conditions that never occurred, which is risky when the output feeds a root cause investigation. Class weighting changes how much real observations count without fabricating any.

**Explainability over raw accuracy.** Permutation importance (model-agnostic) and SHAP are front and center, because engineers need to know *why* a model predicts what it does before they act on it.

**Guardrails for non-specialists.** Predictions are clamped to the training range, useless columns are excluded automatically with the reason shown, and every model is scored with cross-validation rather than training accuracy.

---

## Screenshots

**Upload — data quality checks**

![Upload](screenshots/01_upload.png)

**Inspect & Refine — what drives the outcome**

![Variable importance](screenshots/04_inspect.png)

**Predict — clamped inputs and saved models**

![Predict](screenshots/05_predict.png)

---

## Run it locally

Requires Python 3.11 or newer. Running locally keeps all data on your machine.

```bash
git clone https://github.com/emjuelbee/ml-workbench.git
cd ml-workbench
pip install -r requirements.txt
streamlit run app.py
```

The app opens at http://localhost:8501.

By default the app trains in a single process to keep memory low (the hosted demo runs on a ~1 GB container). On a machine with plenty of RAM, use every CPU core for faster training:

```bash
ML_WORKBENCH_N_JOBS=-1 streamlit run app.py
```

### Try it with demo data

`data/process_demo.csv` is a synthetic manufacturing dataset (2,000 parts, about 10% defective). Upload it, choose `defect` as the response variable, and run the models. The file includes an ID column and a constant column so you can see the automatic exclusion at work.

To regenerate it:

```bash
python data/generate_demo_data.py --n 2000 --seed 42
```

---

## Project structure

```
ml-workbench/
├── app.py                     # Streamlit application
├── data/
│   ├── generate_demo_data.py  # Synthetic demo data generator
│   └── process_demo.csv       # Demo dataset
├── screenshots/
├── .streamlit/config.toml     # Port, upload size, telemetry off
├── launch.sh
├── requirements.txt
└── LICENSE
```

---

## Tech stack

Python · Streamlit · scikit-learn · pandas · NumPy · SHAP · matplotlib · ReportLab · joblib

---

## Author

Melanie Bryant
[linkedin.com/in/melanie-bryant-b59740190](https://www.linkedin.com/in/melanie-bryant-b59740190)

## License

MIT
