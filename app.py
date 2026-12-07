"""
ML Workbench — Streamlit App
A no-code machine learning tool for exploring models on CSV data.
All processing is local; no data leaves the machine.

Supports:
  - Numeric AND categorical predictor variables
  - Nominal categories → one-hot encoded (no implied order)
  - Ordinal categories → ordinal encoded with user-defined order
  - Numeric AND categorical response variables (auto-detects regression vs classification)
"""

# ── Lightweight imports only at module level ───────────────────────────────────
# Streamlit re-runs this entire file on every widget interaction.
# Heavy libraries (sklearn, matplotlib) are loaded once via @st.cache_resource
# so subsequent re-runs are near-instant.

import streamlit as st
import pandas as pd
import numpy as np
import warnings
import datetime
warnings.filterwarnings("ignore")

from io import BytesIO
import os

# Parallel workers for training, cross-validation and importance.
# Default 1 keeps memory low (each extra worker process loads its own copy of
# the data and models), which matters on memory-capped hosts like Streamlit
# Community Cloud. On a machine with plenty of RAM, set the environment
# variable ML_WORKBENCH_N_JOBS=-1 to use every CPU core.
try:
    N_JOBS = int(os.environ.get("ML_WORKBENCH_N_JOBS", "1"))
except ValueError:
    N_JOBS = 1


@st.cache_resource(show_spinner="Loading libraries...")
def _load_sklearn():
    """Import and return all sklearn objects once; cached for the server lifetime."""
    from sklearn.model_selection import cross_val_score, KFold, StratifiedKFold
    from sklearn.preprocessing import (StandardScaler, OrdinalEncoder,
                                        OneHotEncoder, LabelEncoder)
    from sklearn.pipeline import Pipeline
    from sklearn.compose import ColumnTransformer
    from sklearn.linear_model import LinearRegression, Ridge, Lasso, LogisticRegression
    from sklearn.ensemble import (RandomForestRegressor, RandomForestClassifier,
                                   GradientBoostingRegressor, GradientBoostingClassifier)
    from sklearn.svm import SVC
    from sklearn.metrics import (r2_score, mean_squared_error, mean_absolute_error,
                                  f1_score, classification_report, confusion_matrix,
                                  accuracy_score)
    from sklearn.inspection import permutation_importance
    from scipy.stats import loguniform
    import joblib
    return {
        "cross_val_score": cross_val_score,
        "KFold": KFold, "StratifiedKFold": StratifiedKFold,
        "StandardScaler": StandardScaler, "OrdinalEncoder": OrdinalEncoder,
        "OneHotEncoder": OneHotEncoder, "LabelEncoder": LabelEncoder,
        "Pipeline": Pipeline, "ColumnTransformer": ColumnTransformer,
        "LinearRegression": LinearRegression, "Ridge": Ridge,
        "Lasso": Lasso, "LogisticRegression": LogisticRegression,
        "RandomForestRegressor": RandomForestRegressor,
        "RandomForestClassifier": RandomForestClassifier,
        "GradientBoostingRegressor": GradientBoostingRegressor,
        "GradientBoostingClassifier": GradientBoostingClassifier,
        "SVC": SVC,
        "r2_score": r2_score, "mean_squared_error": mean_squared_error,
        "mean_absolute_error": mean_absolute_error, "f1_score": f1_score,
        "classification_report": classification_report,
        "confusion_matrix": confusion_matrix,
        "accuracy_score": accuracy_score,
        "permutation_importance": permutation_importance,
        "joblib": joblib,
        "loguniform": loguniform,
    }


@st.cache_resource(show_spinner=False)
def _load_matplotlib():
    """Import matplotlib once and apply global settings."""
    import matplotlib.pyplot as plt
    import matplotlib.ticker as mticker
    plt.rcParams["figure.dpi"] = 100
    plt.rcParams["savefig.dpi"] = 100
    return plt, mticker


# Resolve cached references — these calls are instant after first load
sk = _load_sklearn()
plt, mticker = _load_matplotlib()

# Convenience aliases so the rest of the file is unchanged
cross_val_score          = sk["cross_val_score"]
KFold                    = sk["KFold"]
StratifiedKFold          = sk["StratifiedKFold"]
StandardScaler           = sk["StandardScaler"]
OrdinalEncoder           = sk["OrdinalEncoder"]
OneHotEncoder            = sk["OneHotEncoder"]
LabelEncoder             = sk["LabelEncoder"]
Pipeline                 = sk["Pipeline"]
ColumnTransformer        = sk["ColumnTransformer"]
LinearRegression         = sk["LinearRegression"]
Ridge                    = sk["Ridge"]
Lasso                    = sk["Lasso"]
LogisticRegression       = sk["LogisticRegression"]
RandomForestRegressor    = sk["RandomForestRegressor"]
RandomForestClassifier   = sk["RandomForestClassifier"]
GradientBoostingRegressor  = sk["GradientBoostingRegressor"]
GradientBoostingClassifier = sk["GradientBoostingClassifier"]
SVC                      = sk["SVC"]
r2_score                 = sk["r2_score"]
mean_squared_error       = sk["mean_squared_error"]
mean_absolute_error      = sk["mean_absolute_error"]
f1_score                 = sk["f1_score"]
classification_report    = sk["classification_report"]
confusion_matrix         = sk["confusion_matrix"]
accuracy_score           = sk["accuracy_score"]
permutation_importance   = sk["permutation_importance"]
joblib                   = sk["joblib"]
loguniform               = sk["loguniform"]

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="ML Workbench",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    .stAlert { border-radius: 6px; }
    div[data-testid="metric-container"] {
        background: #f8f9fa; padding: 10px; border-radius: 6px; border: 1px solid #e9ecef;
    }
    .predict-result {
        background: #f0f7ff; border-left: 4px solid #1a73e8;
        padding: 16px 20px; border-radius: 0 6px 6px 0; margin-top: 12px;
    }
    /* Hide the stop button to prevent users accidentally freezing the server.
       The app is stopped by restarting the server process, not from the browser. */
    button[kind="header"][data-testid="stBaseButton-header"]:has(svg[data-testid="stIconMaterial-stop_circle"]) {
        display: none !important;
    }
    /* Also target by aria-label as a fallback across Streamlit versions */
    button[aria-label="Stop"] {
        display: none !important;
    }
</style>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# Helper utilities
# ══════════════════════════════════════════════════════════════════════════════

@st.cache_data(show_spinner=False, max_entries=10, ttl=3600)
def load_csv(file_bytes: bytes) -> pd.DataFrame:
    """Parse CSV bytes once; result is cached by content hash."""
    from io import BytesIO
    return pd.read_csv(BytesIO(file_bytes))


@st.cache_data(show_spinner=False, max_entries=20, ttl=7200)
def cached_classify_columns(col_names: tuple, dtypes: tuple,
                              nuniques: tuple, nrows: int,
                              is_numeric: tuple = ()):
    """
    Cache column classification — inputs are hashable primitives.
    Returns (num_cols, cat_cols, flagged_cols) where flagged_cols are
    numeric columns with low cardinality (≤15 unique values) that the
    user should verify — they default to numeric but can be overridden.
    """
    num_cols, cat_cols, flagged_cols = [], [], []
    for col, dtype, n_unique, numeric in zip(col_names, dtypes, nuniques, is_numeric):
        if not numeric:
            # Any non-numeric dtype → categorical, no exceptions
            cat_cols.append(col)
        elif n_unique <= 15 and n_unique / max(nrows, 1) <= 0.20:
            # Numeric but low cardinality — flag for user review, default to numeric
            flagged_cols.append(col)
            num_cols.append(col)
        else:
            num_cols.append(col)
    return num_cols, cat_cols, flagged_cols


def classify_columns(df: pd.DataFrame):
    """Thin wrapper around cached column classifier."""
    return cached_classify_columns(
        tuple(df.columns),
        tuple(str(df[c].dtype) for c in df.columns),
        tuple(int(df[c].nunique()) for c in df.columns),
        len(df),
        tuple(bool(pd.api.types.is_numeric_dtype(df[c])) for c in df.columns),
    )


def detect_task(series: pd.Series) -> str:
    """Auto-detect regression vs classification from the response column."""
    if not pd.api.types.is_numeric_dtype(series):
        return "classification"
    if series.nunique() <= 15:
        return "classification"
    return "regression"


def data_quality_report(df: pd.DataFrame) -> list:
    _, _, flagged_cols = classify_columns(df)
    issues = []
    for col in df.columns:
        s = df[col]
        miss = s.isna().sum()
        if miss > 0:
            issues.append({"level": "warning",
                           "msg": f"**{col}**: {miss} missing value(s) ({miss/len(df)*100:.1f}%)"})
        if pd.api.types.is_numeric_dtype(s):
            if col in flagged_cols:
                vals = sorted(s.dropna().unique().tolist())
                vals_str = ", ".join(str(int(v) if isinstance(v, (int, float)) and float(v) == int(float(v)) else v) for v in vals[:10])
                issues.append({"level": "info",
                               "msg": f"**{col}**: numeric but only {s.nunique()} unique value(s) "
                                      f"({vals_str}) — verify treatment as numeric or categorical in Configure"})
            q1, q3 = s.quantile(0.25), s.quantile(0.75)
            iqr = q3 - q1
            n_out = ((s < q1 - 3*iqr) | (s > q3 + 3*iqr)).sum()
            if n_out > 0:
                issues.append({"level": "warning",
                               "msg": f"**{col}**: {n_out} potential outlier(s) (3×IQR rule)"})
            if s.std() < 1e-8:
                issues.append({"level": "error",
                               "msg": f"**{col}**: near-zero variance — will not help any model"})
            if s.mean() != 0 and (s.std() / abs(s.mean())) > 2:
                cv = s.std() / abs(s.mean())
                issues.append({"level": "info",
                               "msg": f"**{col}**: high variance (CV={cv:.1f}) — consider log transform"})
        else:
            n_unique = s.nunique()
            if n_unique > 50:
                issues.append({"level": "warning",
                               "msg": f"**{col}**: {n_unique} unique categories — high cardinality may hurt model performance"})
            if n_unique == len(df.dropna(subset=[col])):
                issues.append({"level": "error",
                               "msg": f"**{col}**: every value is unique — likely an ID column, exclude it"})
    if len(df) < 30:
        issues.append({"level": "error",
                       "msg": f"Only {len(df)} rows — model results will be very uncertain"})
    n_dups = df.duplicated().sum()
    if n_dups > 0:
        issues.append({"level": "warning", "msg": f"{n_dups} duplicate row(s) found"})
    return issues


def build_preprocessor(X: pd.DataFrame, num_cols: list,
                        nominal_cols: list, ordinal_configs: dict):
    """
    Build a ColumnTransformer that:
      - StandardScales numeric columns
      - OneHotEncodes nominal categorical columns (no implied order)
      - OrdinalEncodes ordinal categorical columns using the user-specified category order

    ordinal_configs: dict of {col_name: [ordered_category_list]}
    """
    num_in_X     = [c for c in num_cols      if c in X.columns]
    nominal_in_X = [c for c in nominal_cols  if c in X.columns]
    ordinal_in_X = [c for c in ordinal_configs if c in X.columns]

    transformers = []
    if num_in_X:
        transformers.append(("num", StandardScaler(), num_in_X))
    if nominal_in_X:
        transformers.append((
            "nom",
            OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            nominal_in_X,
        ))
    # Each ordinal column gets its own transformer so order is preserved per-column
    for col in ordinal_in_X:
        categories = [ordinal_configs[col]]   # OrdinalEncoder expects list-of-lists
        transformers.append((
            f"ord_{col}",
            OrdinalEncoder(categories=categories,
                           handle_unknown="use_encoded_value", unknown_value=-1),
            [col],
        ))
    return ColumnTransformer(transformers=transformers, remainder="drop")


def get_estimators(task: str, class_weight: str = None) -> dict:
    """Return raw estimators (not pipelines — preprocessing is separate).
    class_weight: None or "balanced" — applies to classifiers only.
    """
    if task == "regression":
        return {
            "Linear Regression":  LinearRegression(),
            "Ridge Regression":   Ridge(alpha=1.0),
            "Lasso Regression":   Lasso(alpha=0.1, max_iter=5000),
            "Random Forest":      RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=N_JOBS),
            "Gradient Boosting":  GradientBoostingRegressor(n_estimators=200, random_state=42),
        }
    else:
        cw = class_weight  # "balanced" or None
        return {
            "Logistic Regression":  LogisticRegression(max_iter=1000, random_state=42,
                                                        class_weight=cw),
            "Ridge LogReg (C=0.1)": LogisticRegression(C=0.1, max_iter=1000, random_state=42,
                                                        class_weight=cw),
            "Random Forest":        RandomForestClassifier(n_estimators=200, random_state=42,
                                                            n_jobs=N_JOBS, class_weight=cw),
            "Gradient Boosting":    GradientBoostingClassifier(n_estimators=200, random_state=42),
            "SVM (RBF kernel)":     SVC(probability=True, random_state=42, class_weight=cw),
        }
        # Note: GradientBoosting doesn't support class_weight directly


def build_pipeline(preprocessor, estimator):
    return Pipeline([("pre", preprocessor), ("m", estimator)])


def cv_score(pipeline, X, y, task: str, n_splits: int = 5):
    scoring = "r2" if task == "regression" else "accuracy"
    if task == "regression":
        kf = KFold(n_splits=n_splits, shuffle=True, random_state=42)
    else:
        kf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    scores = cross_val_score(pipeline, X, y, cv=kf, scoring=scoring, n_jobs=N_JOBS)
    return scores.mean(), scores.std()


def cast_cat_cols(X: pd.DataFrame, cat_cols: list) -> pd.DataFrame:
    """
    Cast all categorical predictor columns to str so OneHotEncoder
    never receives a mixed int/str column regardless of original dtype.
    """
    X = X.copy()
    for c in cat_cols:
        if c in X.columns:
            X[c] = X[c].astype(str)
    return X


def stratified_sample(X: pd.DataFrame, y: pd.Series,
                      n: int, task: str, random_state: int = 42) -> tuple:
    """
    Return a stratified subsample of (X, y) with at most n rows.
    - Classification: uses StratifiedShuffleSplit so all classes are represented
      proportionally.
    - Regression: bins the response into deciles and samples proportionally,
      ensuring coverage across the full response range.
    If the dataset is already ≤ n rows, returns it unchanged.
    """
    if len(X) <= n:
        return X, y

    rng = np.random.default_rng(random_state)

    if task == "classification":
        from sklearn.model_selection import StratifiedShuffleSplit
        sss = StratifiedShuffleSplit(n_splits=1, train_size=n, random_state=random_state)
        idx, _ = next(sss.split(X, y))
    else:
        # Bin into 10 deciles and sample proportionally from each
        try:
            bins = pd.qcut(y, q=10, labels=False, duplicates="drop")
        except Exception:
            bins = pd.Series(np.zeros(len(y), dtype=int), index=y.index)
        idx = []
        for b in bins.unique():
            bin_idx = np.where(bins == b)[0]
            k = max(1, round(n * len(bin_idx) / len(y)))
            chosen = rng.choice(bin_idx, size=min(k, len(bin_idx)), replace=False)
            idx.extend(chosen.tolist())
        # Trim or pad to exactly n if rounding causes drift
        idx = list(set(idx))
        if len(idx) > n:
            idx = rng.choice(idx, size=n, replace=False).tolist()
        elif len(idx) < n:
            remaining = list(set(range(len(X))) - set(idx))
            extra = rng.choice(remaining, size=min(n - len(idx), len(remaining)),
                               replace=False)
            idx.extend(extra.tolist())

    X_s = X.iloc[idx].reset_index(drop=True)
    y_s = y.iloc[idx].reset_index(drop=True)
    return X_s, y_s


def compute_permutation_importance(pipeline, X: pd.DataFrame, y, task: str) -> pd.Series:
    """
    Compute permutation importance on the *original* X (pre-transform),
    so importance is mapped back to original column names.
    """
    scoring = "r2" if task == "regression" else "accuracy"
    result = permutation_importance(pipeline, X, y, n_repeats=10,
                                    random_state=42, n_jobs=N_JOBS, scoring=scoring)
    imp = pd.Series(result.importances_mean, index=X.columns)
    imp = imp.clip(lower=0)
    total = imp.sum()
    if total > 0:
        imp = imp / total * 100
    return imp.sort_values(ascending=False)


# ── Chart helpers ──────────────────────────────────────────────────────────────

def build_equation(pipeline, pred_num: list, pred_cat: list,
                   enc_config: dict, resp: str, le=None) -> str | None:
    """
    Extract and back-transform a linear equation from a fitted pipeline into
    original (unscaled) units. Returns a formatted string, or None if the
    model is not a linear type.

    Handles:
      - Numeric predictors (StandardScaler back-transform)
      - Nominal categoricals (one-hot: one term per category)
      - Ordinal categoricals (single integer coefficient, no scaler)
    """
    estimator = pipeline.named_steps["m"]
    # Only works for linear model families
    linear_types = ("LinearRegression", "Ridge", "Lasso", "LogisticRegression")
    if type(estimator).__name__ not in linear_types:
        return None

    pre = pipeline.named_steps["pre"]

    # ── Recover feature names and their coefficients ──────────────────────────
    # ColumnTransformer outputs features in transformer order:
    #   num → nom (one-hot expanded) → ord_<col> (one per ordinal col)
    feature_names = []
    transformers_dict = {t[0]: t for t in pre.transformers_}

    # Numeric features (StandardScaler)
    num_in = [c for c in pred_num if c in
              (transformers_dict["num"][2] if "num" in transformers_dict else [])]

    # Nominal features (OneHotEncoder — expands to multiple columns)
    nom_feature_names = []
    if "nom" in transformers_dict:
        nom_encoder  = transformers_dict["nom"][1]
        nom_cols_in  = transformers_dict["nom"][2]
        for col, cats in zip(nom_cols_in, nom_encoder.categories_):
            for cat in cats:
                nom_feature_names.append((col, str(cat)))

    # Ordinal features (one per column, named ord_<col>)
    ord_cols_in = []
    for tname, transformer, cols in pre.transformers_:
        if tname.startswith("ord_"):
            ord_cols_in.append(cols[0])

    # Full feature list in transformer output order
    feature_names = (
        [(c, None) for c in num_in] +   # (col, None) = numeric
        nom_feature_names +              # (col, category) = one-hot
        [(c, "ordinal") for c in ord_cols_in]
    )

    # ── Extract coefficients ──────────────────────────────────────────────────
    if not hasattr(estimator, "coef_"):
        return None

    coef_raw = np.array(estimator.coef_)          # (1, n_feat) binary or (n_classes, n_feat) multiclass
    intercept_raw = np.array(estimator.intercept_) if hasattr(estimator, "intercept_") \
                    else np.zeros(coef_raw.shape[0])

    # Normalise to 2D: always (n_classes, n_features)
    if coef_raw.ndim == 1:
        coef_raw = coef_raw.reshape(1, -1)
        intercept_raw = intercept_raw.reshape(1)

    n_classes, n_features = coef_raw.shape
    if n_features != len(feature_names):
        return None  # Unexpected pipeline shape

    # Recover class labels — prefer LabelEncoder (real names) over estimator.classes_ (integers)
    if le is not None and hasattr(le, "classes_"):
        class_labels = [str(c) for c in le.classes_]
    elif hasattr(estimator, "classes_"):
        class_labels = [str(c) for c in estimator.classes_]
    else:
        class_labels = [f"Class {i}" for i in range(n_classes)]

    # ── Build one equation per class ─────────────────────────────────────────
    equations = []
    for cls_idx in range(n_classes):
        coef      = coef_raw[cls_idx]
        intercept = float(intercept_raw[cls_idx])
        class_lbl = class_labels[cls_idx] if n_classes > 1 else ""

        # ── Back-transform numeric coefficients to original units ─────────────
        if "num" in transformers_dict:
            scaler        = transformers_dict["num"][1]
            means         = scaler.mean_
            stds          = scaler.scale_
            adj_intercept = intercept
            terms         = []
            num_idx       = 0
            for i, (col, cat) in enumerate(feature_names):
                if cat is None and col in num_in:
                    c_orig = coef[i] / stds[num_idx]
                    adj_intercept -= coef[i] * means[num_idx] / stds[num_idx]
                    terms.append((col, None, float(c_orig)))
                    num_idx += 1
                elif cat == "ordinal":
                    terms.append((col, "ordinal", float(coef[i])))
                else:
                    terms.append((col, cat, float(coef[i])))
            intercept = adj_intercept
        else:
            terms = [(col, cat, float(coef[i]))
                     for i, (col, cat) in enumerate(feature_names)]

        # ── Format ────────────────────────────────────────────────────────────
        eq_parts = []
        for col, cat, c in sorted(terms, key=lambda x: abs(x[2]), reverse=True):
            sign  = "+" if c >= 0 else "−"
            label = col if (cat is None or cat == "ordinal") else f"{col}={cat}"
            eq_parts.append(f"{sign} {abs(c):.4g}·{label}")

        intercept_sign = "+" if intercept >= 0 else "−"
        header = f"**log-odds({class_lbl})** = " if n_classes > 1 else f"**{resp}** = "
        eq_str = (
            header
            + "  \n&nbsp;&nbsp;&nbsp;&nbsp;".join(eq_parts)
            + f"  \n&nbsp;&nbsp;&nbsp;&nbsp;{intercept_sign} {abs(intercept):.4g}  *(intercept)*"
        )
        equations.append(eq_str)

    # Join multi-class equations with a divider, single class returns as-is
    return "\n\n---\n\n".join(equations)


def get_transformed_data_and_names(pipeline, X: pd.DataFrame):
    """
    Run X through the preprocessor and recover feature names in output order.
    Returns (X_transformed_df, feature_names_list).
    """
    pre = pipeline.named_steps["pre"]
    X_t = pre.transform(X)

    feature_names = []
    for tname, transformer, cols in pre.transformers_:
        if tname == "num":
            feature_names.extend(cols)
        elif tname == "nom":
            for col, cats in zip(cols, transformer.categories_):
                for cat in cats:
                    feature_names.append(f"{col}={cat}")
        elif tname.startswith("ord_"):
            feature_names.extend(cols)

    # Trim to actual output width (some transformers drop columns)
    feature_names = feature_names[:X_t.shape[1]]
    return pd.DataFrame(X_t, columns=feature_names), feature_names


@st.cache_resource(show_spinner=False)
def _load_shap():
    import shap
    return shap


def build_shap_explainer(pipeline, X_transformed: pd.DataFrame, task: str):
    """
    Select the appropriate SHAP explainer for the model type.
    Returns (explainer, explainer_type_str).
    """
    shap = _load_shap()
    estimator = pipeline.named_steps["m"]
    est_name = type(estimator).__name__

    tree_types = ("RandomForestRegressor", "RandomForestClassifier",
                  "GradientBoostingRegressor", "GradientBoostingClassifier")
    linear_types = ("LinearRegression", "Ridge", "Lasso",
                    "LogisticRegression")

    if est_name in tree_types:
        explainer = shap.TreeExplainer(estimator)
        return explainer, "tree"
    elif est_name in linear_types:
        explainer = shap.LinearExplainer(estimator, X_transformed)
        return explainer, "linear"
    else:
        # SVM and others — KernelExplainer on a small background sample
        background = shap.sample(X_transformed, min(50, len(X_transformed)))
        explainer = shap.KernelExplainer(
            estimator.predict_proba if task == "classification" else estimator.predict,
            background,
        )
        return explainer, "kernel"


def shap_global_plots(shap_values, X_transformed: pd.DataFrame,
                      task: str, class_names: list,
                      minority_first: bool = True) -> list:
    """
    Return a list of (title, fig) tuples for global SHAP plots.
    Handles binary classification, multiclass, and regression.
    minority_first: if True and classification, reorder so minority class
    (smallest class by count in class_names ordering) is shown first.
    """
    shap = _load_shap()
    figs = []

    # Normalise shap_values to a list of 2D (n_samples × n_features) arrays
    if isinstance(shap_values, list):
        sv_list = [np.array(s) for s in shap_values]
    elif hasattr(shap_values, "values"):
        arr = np.array(shap_values.values)
        if arr.ndim == 3:
            sv_list = [arr[:, :, i] for i in range(arr.shape[2])]
        else:
            sv_list = [arr if arr.ndim == 2 else arr.reshape(1, -1)]
    else:
        arr = np.array(shap_values)
        if arr.ndim == 3:
            sv_list = [arr[:, :, i] for i in range(arr.shape[2])]
        elif arr.ndim == 2:
            sv_list = [arr]
        else:
            sv_list = [arr.reshape(1, -1)]

    # Ensure every entry is truly 2D
    sv_list = [s if s.ndim == 2 else s.reshape(1, -1) for s in sv_list]

    # ── Minority-first reordering for classification ───────────────────────────
    # Move the minority class (fewest samples in training) to the front so it's
    # the first chart the user sees — this is almost always the interesting one
    # for defect detection and imbalanced classification tasks.
    if minority_first and task == "classification" and len(sv_list) > 1 and class_names:
        # Use session state minority_class_idx if available, otherwise
        # estimate from SHAP magnitude — the minority class tends to have
        # larger absolute SHAP values since the model has to work harder
        minority_idx = st.session_state.get("minority_class_idx")
        if minority_idx is None:
            # Fallback: pick class with highest mean absolute SHAP
            mean_abs_per_class = [np.abs(sv).mean() for sv in sv_list]
            minority_idx = int(np.argmax(mean_abs_per_class))
        minority_idx = int(minority_idx) % len(sv_list)
        if minority_idx != 0:
            sv_list = [sv_list[minority_idx]] + [sv for i, sv in enumerate(sv_list) if i != minority_idx]
            if class_names and len(class_names) == len(sv_list):
                class_names = [class_names[minority_idx]] + [c for i, c in enumerate(class_names) if i != minority_idx]

    feat_names = X_transformed.columns.tolist()

    for idx, sv in enumerate(sv_list):

        class_label = (f" — {class_names[idx]}" if class_names and
                       idx < len(class_names) else "")

        # ── Summary bar (mean |SHAP|) ─────────────────────────────────────────
        mean_abs = np.abs(sv).mean(axis=0)
        order = np.argsort(mean_abs)[::-1][:20]   # top 20
        fig_bar, ax_bar = plt.subplots(
            figsize=(7, max(3, len(order) * 0.38)), dpi=100)
        ax_bar.barh(
            [feat_names[i] for i in order[::-1]],
            mean_abs[order[::-1]],
            color="#378ADD", height=0.6,
        )
        ax_bar.set_xlabel("Mean |SHAP value|")
        ax_bar.set_title(f"SHAP Feature Importance{class_label}",
                         fontsize=11, fontweight="bold", pad=8)
        ax_bar.spines[["top", "right"]].set_visible(False)
        plt.tight_layout()
        figs.append((f"SHAP importance{class_label}", fig_bar))

        # ── Beeswarm ──────────────────────────────────────────────────────────
        top_idx = order[:15]   # limit to top 15 for readability
        sv_top = sv[:, top_idx]
        feat_top = [feat_names[i] for i in top_idx]
        data_top = X_transformed.iloc[:, top_idx].values

        fig_bee, ax_bee = plt.subplots(
            figsize=(8, max(3.5, len(top_idx) * 0.45)), dpi=100)

        for row_i, fname in enumerate(feat_top[::-1]):
            col_i = len(feat_top) - 1 - row_i
            sv_col = sv_top[:, col_i]
            data_col = data_top[:, col_i]

            # Colour by feature value (blue=low, red=high)
            data_norm = (data_col - data_col.min()) / \
                        (data_col.max() - data_col.min() + 1e-9)
            colors = plt.cm.RdBu_r(data_norm)

            # Jitter y position
            jitter = np.random.default_rng(42).uniform(
                -0.3, 0.3, size=len(sv_col))
            ax_bee.scatter(sv_col, row_i + jitter, c=colors,
                           alpha=0.5, s=12, linewidths=0)

        ax_bee.set_yticks(range(len(feat_top)))
        ax_bee.set_yticklabels(feat_top[::-1], fontsize=8)
        ax_bee.axvline(0, color="black", linewidth=0.8)
        ax_bee.set_xlabel("SHAP value  (negative ← | → positive effect on prediction)")
        ax_bee.set_title(f"SHAP Beeswarm{class_label}",
                         fontsize=11, fontweight="bold", pad=8)
        ax_bee.spines[["top", "right"]].set_visible(False)

        # Colorbar
        sm = plt.cm.ScalarMappable(cmap="RdBu_r",
                                   norm=plt.Normalize(vmin=0, vmax=1))
        sm.set_array([])
        cb = plt.colorbar(sm, ax=ax_bee, fraction=0.02, pad=0.02)
        cb.set_label("Feature value\n(low → high)", fontsize=8)
        cb.set_ticks([])
        plt.tight_layout()
        figs.append((f"SHAP beeswarm{class_label}", fig_bee))

    return figs


def collapse_onehot_shap(sv: np.ndarray, feature_names: list, pipeline) -> tuple:
    """
    Sum SHAP values for one-hot expanded columns back to their original
    column name. Returns (collapsed_sv, collapsed_names).

    e.g. furnace_type=Electric (0.4) + furnace_type=Gas (-0.1) + furnace_type=Hybrid (-0.3)
         → furnace_type (0.0)

    Numeric and ordinal columns are passed through unchanged.
    """
    pre = pipeline.named_steps["pre"]
    # Build a mapping: expanded_feature_name → original_col_name
    expand_map = {}
    for tname, transformer, cols in pre.transformers_:
        if tname == "nom":
            for col, cats in zip(cols, transformer.categories_):
                for cat in cats:
                    expand_map[f"{col}={cat}"] = col
        # numeric and ordinal map to themselves (identity)

    # Accumulate into ordered dict to preserve first-seen order
    from collections import OrderedDict
    grouped = OrderedDict()
    for name, val in zip(feature_names, sv):
        orig = expand_map.get(name, name)   # collapse or keep as-is
        grouped[orig] = grouped.get(orig, 0.0) + val

    collapsed_names = list(grouped.keys())
    collapsed_sv    = np.array(list(grouped.values()))
    return collapsed_sv, collapsed_names


def shap_waterfall_plot(shap_values, base_value: float,
                        feature_names: list, resp: str,
                        pipeline=None,
                        class_label: str = "") -> plt.Figure:
    """
    Waterfall chart for a single prediction.
    One-hot encoded categorical columns are summed back to their original
    variable name so the chart stays clean and readable.
    """
    sv = np.array(shap_values).flatten()

    # Collapse one-hot groups if pipeline is available
    if pipeline is not None:
        try:
            sv, feature_names = collapse_onehot_shap(sv, feature_names, pipeline)
        except Exception:
            pass   # fall back to expanded names if anything goes wrong

    order = np.argsort(np.abs(sv))[::-1][:15]   # top 15 contributors
    sv_ordered    = sv[order]
    names_ordered = [feature_names[i] for i in order]

    # Build cumulative bar positions
    running = base_value
    lefts, widths, colors = [], [], []
    for s in sv_ordered[::-1]:
        lefts.append(running if s >= 0 else running + s)
        widths.append(abs(s))
        colors.append("#E24B4A" if s >= 0 else "#378ADD")
        running += s

    n = len(sv_ordered)
    fig, ax = plt.subplots(figsize=(8, max(3.5, n * 0.45)), dpi=100)
    y_pos = range(n)
    ax.barh(list(y_pos), widths[::-1], left=lefts[::-1],
            color=colors[::-1], height=0.6)
    ax.set_yticks(list(y_pos))
    ax.set_yticklabels(names_ordered[::-1], fontsize=8)
    ax.axvline(base_value, color="black", linewidth=1,
               linestyle="--", alpha=0.5, label=f"Baseline: {base_value:.3g}")
    ax.axvline(running, color="#1a73e8", linewidth=1.5,
               label=f"Prediction: {running:.3g}")
    ax.set_xlabel(f"Predicted {resp}")
    ax.set_title(f"SHAP Waterfall — contribution to this prediction{class_label}",
                 fontsize=10, fontweight="bold", pad=8)
    ax.legend(fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    return fig



def bar_chart(series: pd.Series, title: str, color_thresh: float = 5.0) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(7, max(2.5, len(series) * 0.45)), dpi=100)
    colors = ["#E24B4A" if v < color_thresh else "#378ADD" for v in series.values]
    ax.barh(series.index[::-1], series.values[::-1], color=colors[::-1], height=0.6)
    ax.set_xlabel("Importance (%)")
    ax.set_title(title, fontsize=11, fontweight="bold", pad=8)
    ax.xaxis.set_major_formatter(mticker.FormatStrFormatter("%.0f%%"))
    ax.spines[["top", "right"]].set_visible(False)
    ax.axvline(color_thresh, color="#E24B4A", linewidth=0.8, linestyle="--", alpha=0.6)
    plt.tight_layout()
    return fig


def model_comparison_chart(results_df: pd.DataFrame, metric: str) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(7, 3.5), dpi=100)
    colors = ["#1a73e8" if i == results_df[metric].idxmax() else "#9db8d2"
              for i in results_df.index]
    bars = ax.barh(results_df["Model"], results_df[metric], color=colors, height=0.55)
    ax.set_xlabel(metric)
    ax.set_title(f"Model Comparison — {metric} (5-fold CV)", fontsize=11, fontweight="bold", pad=8)
    ax.spines[["top", "right"]].set_visible(False)

    min_val = results_df[metric].min()
    max_val = results_df[metric].max()
    has_negatives = min_val < 0

    # Zero reference line when negatives are present
    if has_negatives:
        ax.axvline(0, color="black", linewidth=0.8, linestyle="--", alpha=0.5)

    # Value labels — place to the right of positive bars, left of negative bars
    for bar, val in zip(bars, results_df[metric]):
        if val >= 0:
            x_pos  = bar.get_width() + (max_val - min_val) * 0.02
            ha     = "left"
        else:
            x_pos  = bar.get_width() - (max_val - min_val) * 0.02
            ha     = "right"
        ax.text(x_pos, bar.get_y() + bar.get_height() / 2,
                f"{val:.3f}", va="center", ha=ha, fontsize=9)

    # x-axis range: pad both sides so labels and bars fit cleanly
    pad = (max_val - min_val) * 0.18
    ax.set_xlim(min_val - pad, max_val + pad)
    plt.tight_layout()
    return fig


def residual_plot(y_true, y_pred) -> plt.Figure:
    resid = np.array(y_true, dtype=float) - np.array(y_pred, dtype=float)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.5), dpi=100)
    axes[0].scatter(y_pred, resid, alpha=0.5, s=18, color="#378ADD")
    axes[0].axhline(0, color="black", linewidth=0.8)
    axes[0].set_xlabel("Fitted values"); axes[0].set_ylabel("Residuals")
    axes[0].set_title("Residuals vs Fitted", fontsize=10)
    axes[0].spines[["top", "right"]].set_visible(False)
    axes[1].hist(resid, bins=25, color="#378ADD", edgecolor="white", linewidth=0.5)
    axes[1].set_xlabel("Residual"); axes[1].set_ylabel("Count")
    axes[1].set_title("Residual Distribution", fontsize=10)
    axes[1].spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    return fig


def class_distribution_chart(y: pd.Series, title: str) -> plt.Figure:
    counts = y.value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(max(4, len(counts) * 0.6), 3), dpi=100)
    ax.bar(counts.index.astype(str), counts.values, color="#378ADD", edgecolor="white")
    ax.set_xlabel("Class"); ax.set_ylabel("Count")
    ax.set_title(title, fontsize=10, fontweight="bold", pad=6)
    ax.spines[["top", "right"]].set_visible(False)
    for x, v in zip(range(len(counts)), counts.values):
        ax.text(x, v + 0.3, str(v), ha="center", fontsize=9)
    plt.tight_layout()
    return fig


def fig_to_image_buffer(fig: plt.Figure) -> BytesIO:
    """Render a matplotlib figure to a PNG buffer for embedding in a PDF."""
    buf = BytesIO()
    fig.savefig(buf, format="png", dpi=120, bbox_inches="tight")
    buf.seek(0)
    return buf


def generate_model_report(
    model_name: str,
    resp: str,
    preds: list,
    pred_num: list,
    pred_cat: list,
    enc_config: dict,
    task: str,
    n_rows: int,
    cv_score_val: float,
    cv_std_val: float,
    best_col_name: str,
    train_metrics: dict,
    fi: pd.Series,
    fig_importance: plt.Figure,
    fig_diagnostic,
    fig_shap_bar=None,
    fig_shap_beeswarm=None,
    equation_text: str = None,
    class_report_df: pd.DataFrame = None,
    overfitting_warning: str = None,
    df: pd.DataFrame = None,           # full training dataframe for stats
    removed_vars: list = None,         # variables removed for low importance
    imp_threshold: float = 5.0,        # threshold used for removal
) -> BytesIO:
    """
    Build a PDF summary report for the currently selected model.
    Returns a BytesIO buffer ready for st.download_button.
    """
    from reportlab.lib.pagesizes import letter
    from reportlab.lib.units import inch
    from reportlab.lib import colors as rl_colors
    from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Table,
                                     TableStyle, Image as RLImage, PageBreak)
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle

    buf = BytesIO()
    doc = SimpleDocTemplate(
        buf, pagesize=letter,
        topMargin=0.75 * inch, bottomMargin=0.75 * inch,
        leftMargin=0.75 * inch, rightMargin=0.75 * inch,
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "ReportTitle", parent=styles["Heading1"], fontSize=18, spaceAfter=4)
    subtitle_style = ParagraphStyle(
        "ReportSubtitle", parent=styles["Normal"], fontSize=10,
        textColor=rl_colors.HexColor("#666666"), spaceAfter=16)
    section_style = ParagraphStyle(
        "Section", parent=styles["Heading2"], fontSize=13,
        spaceBefore=14, spaceAfter=6, textColor=rl_colors.HexColor("#1a1a1a"))
    body_style = styles["Normal"]
    caption_style = ParagraphStyle(
        "Caption", parent=styles["Normal"], fontSize=8,
        textColor=rl_colors.HexColor("#666666"), spaceAfter=10)

    elements = []

    # ── Header ─────────────────────────────────────────────────────────────────
    elements.append(Paragraph("ML Workbench — Model Summary Report", title_style))
    elements.append(Paragraph(
        f"Generated {datetime.datetime.now().strftime('%B %d, %Y at %I:%M %p')}",
        subtitle_style))

    # ── Model overview table ─────────────────────────────────────────────────────
    elements.append(Paragraph("Model Overview", section_style))

    def pdf_safe(text: str) -> str:
        """Replace characters not in reportlab's default font set."""
        return (text
                .replace("R²", "R-squared")
                .replace("⚠", "[!]")
                .replace("–", "-")
                .replace("—", "-"))

    overview_data = [
        ["Model type", pdf_safe(model_name)],
        ["Task", task.capitalize()],
        ["Response variable", resp],
        ["Number of predictors", str(len(preds))],
        ["Numeric predictors", ", ".join(pred_num) if pred_num else "-"],
        ["Categorical predictors", ", ".join(pred_cat) if pred_cat else "-"],
        ["Training rows", str(n_rows)],
        [pdf_safe(f"{best_col_name} (5-fold CV)"), f"{cv_score_val:.4f}  (+/- {cv_std_val:.4f})"],
    ]
    for label, val in train_metrics.items():
        overview_data.append([pdf_safe(label), val])

    cell_style = ParagraphStyle("Cell", parent=body_style, fontSize=9,
                                 wordWrap="CJK", leading=12)
    bold_cell_style = ParagraphStyle("BoldCell", parent=cell_style,
                                      fontName="Helvetica-Bold",
                                      textColor=rl_colors.HexColor("#444444"))

    def make_row(label, value):
        """Create a table row with wrapping Paragraph cells."""
        return [Paragraph(pdf_safe(label), bold_cell_style),
                Paragraph(pdf_safe(str(value)), cell_style)]

    overview_data = [
        make_row("Model type", model_name),
        make_row("Task", task.capitalize()),
        make_row("Response variable", resp),
        make_row("Number of predictors", len(preds)),
        make_row("Numeric predictors", ", ".join(pred_num) if pred_num else "-"),
        make_row("Categorical predictors", ", ".join(pred_cat) if pred_cat else "-"),
        make_row("Training rows", n_rows),
        make_row(f"{best_col_name} (5-fold CV)", f"{cv_score_val:.4f}  (+/- {cv_std_val:.4f})"),
    ]
    for label, val in train_metrics.items():
        overview_data.append(make_row(label, val))

    overview_table = Table(overview_data, colWidths=[2.2 * inch, 4.3 * inch])
    overview_table.setStyle(TableStyle([
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("LINEBELOW", (0, 0), (-1, -1), 0.5, rl_colors.HexColor("#e0e0e0")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
    ]))
    elements.append(overview_table)

    if overfitting_warning:
        elements.append(Spacer(1, 8))
        warn_style = ParagraphStyle(
            "Warning", parent=body_style, fontSize=9,
            textColor=rl_colors.HexColor("#854F0B"),
            backColor=rl_colors.HexColor("#FAEEDA"),
            borderPadding=6)
        elements.append(Paragraph(f"[!] {pdf_safe(overfitting_warning)}", warn_style))

    # ── Descriptive statistics — numeric predictors ───────────────────────────
    if df is not None and pred_num:
        elements.append(Paragraph("Descriptive Statistics (Numeric Predictors)", section_style))
        num_in_df = [c for c in pred_num if c in df.columns]
        if num_in_df:
            desc = df[num_in_df].describe().T.round(4)
            stat_cols = ["count", "mean", "std", "min", "25%", "50%", "75%", "max"]
            stat_cols = [c for c in stat_cols if c in desc.columns]
            stat_rows = [["Variable"] + stat_cols]
            for var in desc.index:
                row = [var] + [f"{desc.loc[var, c]:.4g}" for c in stat_cols]
                stat_rows.append(row)
            col_w = (6.5 * inch) / (len(stat_cols) + 1)
            stat_table = Table(stat_rows,
                               colWidths=[max(1.2*inch, col_w)] + [col_w]*len(stat_cols))
            stat_table.setStyle(TableStyle([
                ("FONTSIZE", (0, 0), (-1, -1), 7),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
                ("BACKGROUND", (0, 0), (-1, 0), rl_colors.HexColor("#f0f2f6")),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
                ("TOPPADDING", (0, 0), (-1, -1), 3),
                ("GRID", (0, 0), (-1, -1), 0.5, rl_colors.HexColor("#e0e0e0")),
                ("ALIGN", (1, 0), (-1, -1), "RIGHT"),
            ]))
            elements.append(stat_table)

    # ── Categorical value counts — categorical predictors ─────────────────────
    if df is not None and pred_cat:
        elements.append(Paragraph("Categorical Predictor Value Counts", section_style))
        elements.append(Paragraph(
            "Only variables used in this model are shown.",
            caption_style))
        for c in pred_cat:
            if c not in df.columns:
                continue
            elements.append(Paragraph(f"<b>{c}</b>", body_style))
            vc = df[c].value_counts().reset_index()
            vc.columns = [c, "count"]
            vc_rows = [["Value", "Count", "%"]]
            total_c = vc["count"].sum()
            for _, row in vc.iterrows():
                pct = row["count"] / total_c * 100
                vc_rows.append([str(row[c]), str(int(row["count"])), f"{pct:.1f}%"])
            vc_table = Table(vc_rows, colWidths=[3.5*inch, 1.5*inch, 1.5*inch])
            vc_table.setStyle(TableStyle([
                ("FONTSIZE", (0, 0), (-1, -1), 8),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("BACKGROUND", (0, 0), (-1, 0), rl_colors.HexColor("#f0f2f6")),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
                ("TOPPADDING", (0, 0), (-1, -1), 3),
                ("LINEBELOW", (0, 0), (-1, -1), 0.5, rl_colors.HexColor("#e0e0e0")),
                ("ALIGN", (1, 0), (-1, -1), "RIGHT"),
            ]))
            elements.append(vc_table)
            elements.append(Spacer(1, 6))

    # ── Categorical encoding info ─────────────────────────────────────────────
    if pred_cat:
        elements.append(Paragraph("Categorical Encoding", section_style))
        enc_rows = [["Variable", "Encoding", "Details"]]
        for c in pred_cat:
            cfg = enc_config.get(c, {"type": "nominal"})
            if cfg.get("type") == "ordinal":
                enc_rows.append([c, "Ordinal", " < ".join(cfg.get("order", []))])
            else:
                enc_rows.append([c, "Nominal (one-hot)", "—"])
        enc_table = Table(enc_rows, colWidths=[1.5*inch, 1.5*inch, 3.5*inch])
        enc_table.setStyle(TableStyle([
            ("FONTSIZE", (0, 0), (-1, -1), 8),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("BACKGROUND", (0, 0), (-1, 0), rl_colors.HexColor("#f0f2f6")),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
            ("TOPPADDING", (0, 0), (-1, -1), 3),
            ("LINEBELOW", (0, 0), (-1, -1), 0.5, rl_colors.HexColor("#e0e0e0")),
            ("GRID", (0, 0), (-1, 0), 0.5, rl_colors.HexColor("#e0e0e0")),
        ]))
        elements.append(enc_table)

    # ── Linear equation ───────────────────────────────────────────────────────────
    if equation_text:
        elements.append(Paragraph("Model Equation", section_style))
        # Convert markdown-ish equation text to plain lines for PDF
        eq_clean = (equation_text
                    .replace("**", "")
                    .replace("&nbsp;", " ")
                    .replace("·", " x ")
                    .replace("−", "-")
                    .replace("*(intercept)*", "(intercept)"))
        for block in eq_clean.split("\n\n---\n\n"):
            for line in block.split("\n"):
                line = line.strip()
                if line:
                    elements.append(Paragraph(line, ParagraphStyle(
                        "Eq", parent=body_style, fontSize=9, fontName="Courier",
                        spaceAfter=2)))
            elements.append(Spacer(1, 6))

    # ── Variable importance chart ────────────────────────────────────────────────
    elements.append(PageBreak())
    elements.append(Paragraph("Variable Importance", section_style))
    elements.append(Paragraph(
        "Permutation importance — average drop in model score when each "
        "variable's values are randomly shuffled.", caption_style))
    img_buf = fig_to_image_buffer(fig_importance)
    elements.append(RLImage(img_buf, width=6.5*inch,
                            height=6.5*inch * fig_importance.get_size_inches()[1] / fig_importance.get_size_inches()[0]))

    # ── Top variables table ──────────────────────────────────────────────────────
    elements.append(Spacer(1, 10))
    elements.append(Paragraph("Top Variables", section_style))
    top_n = min(10, len(fi))
    fi_rows = [["Variable", "Importance (%)"]]
    for name, val in fi.sort_values(ascending=False).head(top_n).items():
        fi_rows.append([str(name), f"{val:.2f}%"])
    fi_table = Table(fi_rows, colWidths=[4*inch, 2.5*inch])
    fi_table.setStyle(TableStyle([
        ("FONTSIZE", (0, 0), (-1, -1), 9),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("BACKGROUND", (0, 0), (-1, 0), rl_colors.HexColor("#f0f2f6")),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("LINEBELOW", (0, 0), (-1, -1), 0.5, rl_colors.HexColor("#e0e0e0")),
        ("GRID", (0, 0), (-1, 0), 0.5, rl_colors.HexColor("#e0e0e0")),
    ]))
    elements.append(fi_table)

    # ── Removed variables note ────────────────────────────────────────────────
    if removed_vars:
        elements.append(Spacer(1, 10))
        removed_note_style = ParagraphStyle(
            "RemovedNote", parent=body_style, fontSize=8,
            textColor=rl_colors.HexColor("#854F0B"),
            backColor=rl_colors.HexColor("#FFF8F0"),
            borderPadding=5, leading=12)
        removed_str = ", ".join(removed_vars)
        elements.append(Paragraph(
            f"[!] The following variable(s) were removed during model refinement "
            f"for contributing less than {imp_threshold:.0f}% importance: {removed_str}.",
            removed_note_style))
    if fig_shap_bar is not None or fig_shap_beeswarm is not None:
        elements.append(PageBreak())
        elements.append(Paragraph("SHAP Analysis", section_style))
        if fig_shap_bar is not None:
            elements.append(Paragraph("Global SHAP importance:", body_style))
            img_buf = fig_to_image_buffer(fig_shap_bar)
            w, h = fig_shap_bar.get_size_inches()
            elements.append(RLImage(img_buf, width=6.5*inch, height=6.5*inch * h / w))
            elements.append(Spacer(1, 10))
        if fig_shap_beeswarm is not None:
            elements.append(Paragraph("SHAP beeswarm — direction and magnitude of effect "
                                      "(red = high feature value, blue = low):", body_style))
            img_buf = fig_to_image_buffer(fig_shap_beeswarm)
            w, h = fig_shap_beeswarm.get_size_inches()
            elements.append(RLImage(img_buf, width=6.5*inch, height=6.5*inch * h / w))

    # ── Diagnostics ──────────────────────────────────────────────────────────────
    elements.append(PageBreak())
    if task == "regression":
        elements.append(Paragraph("Residual Diagnostics", section_style))
        elements.append(Paragraph(
            "Residuals should be roughly centered on zero with no strong pattern.",
            caption_style))
    else:
        elements.append(Paragraph("Classification Diagnostics", section_style))
        if class_report_df is not None:
            cr_rows = [["Class"] + list(class_report_df.columns)]
            for idx, row in class_report_df.iterrows():
                formatted_row = []
                for col, v in zip(class_report_df.columns, row.values):
                    if col == "support":
                        formatted_row.append(str(int(v)))
                    elif isinstance(v, float):
                        formatted_row.append(f"{v:.3f}")
                    else:
                        formatted_row.append(str(v))
                cr_rows.append([str(idx)] + formatted_row)
            cr_table = Table(cr_rows, colWidths=[1.3*inch] + [1.0*inch]*(len(class_report_df.columns)))
            cr_table.setStyle(TableStyle([
                ("FONTSIZE", (0, 0), (-1, -1), 8),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("BACKGROUND", (0, 0), (-1, 0), rl_colors.HexColor("#f0f2f6")),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
                ("TOPPADDING", (0, 0), (-1, -1), 3),
                ("GRID", (0, 0), (-1, -1), 0.5, rl_colors.HexColor("#e0e0e0")),
            ]))
            elements.append(cr_table)
            elements.append(Spacer(1, 10))
            elements.append(Paragraph("Confusion Matrix:", body_style))

    if fig_diagnostic is not None:
        img_buf = fig_to_image_buffer(fig_diagnostic)
        w, h = fig_diagnostic.get_size_inches()
        elements.append(RLImage(img_buf, width=6.5*inch, height=6.5*inch * h / w))

    # ── Footer note ──────────────────────────────────────────────────────────────
    elements.append(Spacer(1, 20))
    elements.append(Paragraph(
        "Generated by ML Workbench. All processing performed locally — "
        "no data was transmitted externally.", caption_style))

    doc.build(elements)
    buf.seek(0)
    return buf


# ══════════════════════════════════════════════════════════════════════════════
# Session state
# ══════════════════════════════════════════════════════════════════════════════

defaults = {
    "df": None,
    "response": None,
    "predictors": [],          # list of selected predictor column names
    "pred_num_cols": [],       # numeric subset of predictors
    "pred_cat_cols": [],       # categorical subset of predictors
    # encoding config: {col: {"type": "nominal"}} or {col: {"type": "ordinal", "order": [...]}}
    "cat_encoding_config": {},
    "task": None,
    "label_encoder": None,     # LabelEncoder for categorical response
    "results_df": None,
    "fitted_models": {},
    "feature_importances": {},
    "selected_model": None,
    "baseline_scores": {},     # {model_name: cv_score} captured before any removal
    "removed_vars": [],        # vars removed this session — available for restoration
    "removed_vars_meta": {},   # {var: {num/cat, enc_config}} for clean restoration
    "_pending_op": None,       # name of pending operation for spinner-before-rerun pattern
    "_pending_data": {},       # data payload for the pending operation
    "_report_pdf": None,       # cached generated PDF report bytes
}
for k, v in defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v


# ══════════════════════════════════════════════════════════════════════════════
# Sidebar
# ══════════════════════════════════════════════════════════════════════════════

with st.sidebar:
    st.title("🔬 ML Workbench")
    st.divider()

    steps = ["📂 Upload Data", "⚙️ Configure", "📊 Run Models", "🔍 Inspect & Refine", "🎯 Predict"]
    step = st.radio("", steps, label_visibility="collapsed")
    st.divider()

    if st.session_state.df is not None:
        df_sb = st.session_state.df
        st.caption(f"**Dataset:** {df_sb.shape[0]} rows × {df_sb.shape[1]} cols")
    if st.session_state.response:
        st.caption(f"**Response:** {st.session_state.response}")
        st.caption(f"**Task:** {st.session_state.task}")
        n_num = len(st.session_state.pred_num_cols)
        n_cat = len(st.session_state.pred_cat_cols)
        st.caption(f"**Predictors:** {n_num} numeric, {n_cat} categorical")
    if st.session_state.selected_model:
        st.caption(f"**Model:** {st.session_state.selected_model}")
    st.divider()
    st.caption("scikit-learn · pandas · matplotlib · streamlit")

    # ── Admin section ──────────────────────────────────────────────────────────
    st.divider()
    with st.expander("🔧 Admin", expanded=False):
        import os, psutil, datetime
        try:
            proc = psutil.Process(os.getpid())
            mem_mb = proc.memory_info().rss / 1024 / 1024
            mem_color = "🔴" if mem_mb > 1500 else "🟡" if mem_mb > 800 else "🟢"
            st.caption(f"{mem_color} Memory: **{mem_mb:.0f} MB**")
            cpu = psutil.cpu_percent(interval=0.1)
            st.caption(f"CPU: **{cpu:.0f}%**")
        except Exception:
            st.caption("Memory stats unavailable (install psutil)")

        # Uptime
        if "_start_time" not in st.session_state:
            st.session_state._start_time = datetime.datetime.now()
        uptime = datetime.datetime.now() - st.session_state._start_time
        hours, rem = divmod(int(uptime.total_seconds()), 3600)
        mins = rem // 60
        st.caption(f"Session uptime: **{hours}h {mins}m**")

        st.markdown("---")

        # Cache stats
        try:
            csv_info  = load_csv.cache_info() if hasattr(load_csv, "cache_info") else None
        except Exception:
            csv_info = None

        st.caption("**Cache controls**")
        if st.button("🗑️ Clear data caches", key="btn_clear_cache",
                     help="Clears cached CSVs, column classifications, and chart renders. "
                          "Does not affect trained models in this session."):
            load_csv.clear()
            cached_classify_columns.clear()
            st.success("Data caches cleared.")

        if st.button("🧹 Clear session data", key="btn_clear_session",
                     help="Frees memory from fitted models, SHAP values, uploaded data, "
                          "and analysis results — without clearing the library caches. "
                          "Use this when finished with one dataset and starting a new one. "
                          "Much faster than 'Clear all caches' since sklearn/matplotlib "
                          "do not need to reload. Note: does not clear orphaned joblib "
                          "worker processes — those require a server restart."):
            # Keys to preserve — library caches and start time
            preserve = {"_start_time", "toggle_class_weight"}
            session_keys = [
                "df", "response", "predictors", "pred_num_cols", "pred_cat_cols",
                "cat_encoding_config", "col_type_overrides", "task", "label_encoder",
                "results_df", "fitted_models", "feature_importances", "selected_model",
                "baseline_scores", "removed_vars", "removed_vars_meta",
                "_pending_op", "_pending_data", "_report_pdf",
                "use_class_weight", "minority_class_idx", "display_metric",
                "tune_best_params", "tune_best_pipeline", "tune_best_score",
                "tune_cur_score", "tune_improvement",
            ]
            for key in session_keys:
                if key in st.session_state:
                    del st.session_state[key]
            st.success("Session data cleared. Upload a new dataset to continue.")
            st.rerun()

        if st.button("🔄 Clear all caches + session", key="btn_clear_all",
                     help="Nuclear option — clears everything including library caches. "
                          "sklearn and matplotlib will reload on next action which takes "
                          "10-20 seconds. Use only if memory is still high after "
                          "'Clear session data'. Does not clear orphaned worker processes."):
            st.cache_data.clear()
            st.cache_resource.clear()
            for key in list(st.session_state.keys()):
                if key != "_start_time":
                    del st.session_state[key]
            st.success("All caches and session state cleared. Expect a slow reload.")
            st.rerun()

        st.markdown("---")
        st.caption(
            "💡 **Normal use:** Clear session data between datasets.  \n"
            "**Slow after clear:** Libraries reloaded — wait 10-20s then retry.  \n"
            "**Still high memory:** Orphaned workers present — requires server restart."
        )


# ══════════════════════════════════════════════════════════════════════════════
# STEP 1 — Upload
# ══════════════════════════════════════════════════════════════════════════════

if step == steps[0]:
    st.header("Upload Data")
    st.write("Upload a CSV file.")

    uploaded = st.file_uploader("Choose a CSV file", type=["csv"])
    if uploaded:
        try:
            df = load_csv(uploaded.getvalue())
            st.session_state.df = df
            # Reset downstream state
            for k in ["response", "predictors", "pred_num_cols", "pred_cat_cols",
                      "cat_encoding_config", "col_type_overrides", "task", "label_encoder",
                      "results_df", "fitted_models", "feature_importances", "selected_model",
                      "baseline_scores", "removed_vars", "removed_vars_meta",
                      "_pending_op", "_pending_data",
                      "use_class_weight", "minority_class_idx", "display_metric",
                      "toggle_class_weight"]:
                st.session_state[k] = [] if k in ("predictors","pred_num_cols","pred_cat_cols",
                                                   "removed_vars") \
                                      else {} if k in ("fitted_models","feature_importances",
                                                       "cat_encoding_config","col_type_overrides",
                                                       "baseline_scores","removed_vars_meta",
                                                       "_pending_data") \
                                      else False if k in ("use_class_weight",
                                                          "toggle_class_weight") \
                                      else None

            num_cols, cat_cols, flagged_cols = classify_columns(df)
            flagged_note = f", {len(flagged_cols)} flagged for review" if flagged_cols else ""
            st.success(f"Loaded **{df.shape[0]} rows × {df.shape[1]} columns** "
                       f"— {len(num_cols)} numeric, {len(cat_cols)} categorical{flagged_note}")

            col1, col2 = st.columns([2, 1])
            with col1:
                st.subheader("Preview")
                st.dataframe(df.head(10), use_container_width=True)
            with col2:
                st.subheader("Column summary")
                def col_kind(c):
                    if c in flagged_cols: return "numeric (flagged)"
                    if c in cat_cols:     return "categorical"
                    return "numeric"
                type_df = pd.DataFrame({
                    "Column": df.columns,
                    "Kind": [col_kind(c) for c in df.columns],
                    "Dtype": [str(df[c].dtype) for c in df.columns],
                    "Non-null": [df[c].notna().sum() for c in df.columns],
                    "Unique": [df[c].nunique() for c in df.columns],
                })
                st.dataframe(type_df, use_container_width=True, hide_index=True)

            st.subheader("Data quality check")
            issues = data_quality_report(df)
            if not issues:
                st.success("No obvious data quality issues detected.")
            else:
                for iss in issues:
                    lvl = iss["level"]
                    if lvl == "error":   st.error(iss["msg"])
                    elif lvl == "warning": st.warning(iss["msg"])
                    else:                st.info(iss["msg"])

            st.subheader("Descriptive statistics (numeric columns)")
            st.dataframe(df[num_cols].describe().T.round(4), use_container_width=True)

            if cat_cols:
                st.subheader("Categorical column value counts")
                for cc in cat_cols[:8]:   # cap at 8 to avoid wall of tables
                    with st.expander(f"{cc}  ({df[cc].nunique()} unique values)"):
                        vc = df[cc].value_counts().reset_index()
                        vc.columns = [cc, "count"]
                        st.dataframe(vc, use_container_width=True, hide_index=True)

        except Exception as e:
            st.error(f"Could not parse file: {e}")
    else:
        st.info("Upload a CSV to get started. First row should be column headers.")


# ══════════════════════════════════════════════════════════════════════════════
# STEP 2 — Configure
# ══════════════════════════════════════════════════════════════════════════════

elif step == steps[1]:
    st.header("Configure Variables")
    if st.session_state.df is None:
        st.warning("Upload a dataset first.")
        st.stop()

    df = st.session_state.df
    num_cols, cat_cols, flagged_cols = classify_columns(df)
    all_cols = df.columns.tolist()

    # Define here so it's available for both flagged_pred_candidates and pred_candidates
    def _is_auto_excluded(col):
        s = df[col].dropna()
        if len(s) == 0:
            return True
        if s.nunique() == 1:                # all same value (numeric or categorical)
            return True
        if s.nunique() == len(s):           # every value unique (ID columns etc.)
            return True
        if pd.api.types.is_numeric_dtype(s) and s.std() < 1e-8:  # near-zero variance
            return True
        return False

    # ── Response variable ─────────────────────────────────────────────────────
    st.subheader("Response (target) variable")
    st.write("The column your models will predict. Can be numeric or categorical.")

    cur_resp = st.session_state.response
    resp_idx = all_cols.index(cur_resp) if cur_resp in all_cols else 0
    resp = st.selectbox("Select response variable", all_cols, index=resp_idx)

    if resp:
        task = detect_task(df[resp])
        if cur_resp is not None and resp != cur_resp:
            # New response variable: results from the previous one no longer apply
            for _k in ("label_encoder", "results_df", "fitted_models", "feature_importances",
                       "selected_model", "baseline_scores", "removed_vars",
                       "removed_vars_meta", "_report_pdf"):
                st.session_state[_k] = defaults[_k] if not isinstance(defaults[_k], (dict, list)) \
                    else type(defaults[_k])()
            for _k in ("minority_class_idx", "display_metric", "tune_best_params",
                       "tune_best_pipeline", "tune_best_score", "tune_cur_score",
                       "tune_improvement", "last_input_df"):
                st.session_state.pop(_k, None)
        st.session_state.response = resp
        st.session_state.task = task

        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Task type", task.capitalize())
        col2.metric("Kind", "categorical" if resp in cat_cols else "numeric")
        col3.metric("Unique values", df[resp].nunique())
        col4.metric("Missing", df[resp].isna().sum())

        if task == "classification":
            classes = sorted(df[resp].dropna().astype(str).unique().tolist())
            st.info(f"Detected **classification**. Classes ({len(classes)}): `{'`, `'.join(classes[:20])}`"
                    + (" ..." if len(classes) > 20 else ""))
            if len(classes) > 20:
                st.warning("More than 20 classes detected — consider whether this is truly categorical.")
            if len(classes) <= 50:
                fig_dist = class_distribution_chart(df[resp].dropna().astype(str),
                                                    f"Class distribution — {resp}")
                st.pyplot(fig_dist, use_container_width=True)
        else:
            st.info(f"Detected **regression** (continuous numeric). "
                    f"Range: {df[resp].min():.4g} – {df[resp].max():.4g}")

    # ── Imbalance detection + class weight toggle (classification only) ────────
    if resp and detect_task(df[resp]) == "classification":
        vc = df[resp].dropna().astype(str).value_counts()
        total = vc.sum()
        minority_pct = vc.min() / total * 100
        minority_cls = vc.idxmin()
        majority_cls = vc.idxmax()

        if minority_pct < 20:
            st.divider()
            st.subheader("⚖️ Class Imbalance Detected")
            imb_cols = st.columns(min(len(vc), 4))
            for i, (cls, cnt) in enumerate(vc.items()):
                imb_cols[i % 4].metric(str(cls), f"{cnt} rows ({cnt/total*100:.1f}%)")
            st.warning(
                f"The minority class **{minority_cls}** represents only "
                f"**{minority_pct:.1f}%** of the data. Without correction, models "
                f"may learn to ignore it and predict **{majority_cls}** most of the "
                f"time — appearing accurate while missing the cases that matter most."
            )
            if "toggle_class_weight" not in st.session_state:
                st.session_state["toggle_class_weight"] = False

            st.toggle(
                "Use balanced class weighting",
                key="toggle_class_weight",
                help=(
                    "When ON, the model is trained to pay more attention to rare classes "
                    "by penalising misclassification of minority samples more heavily, "
                    "proportional to how underrepresented they are. This does not change "
                    "or discard any data. Recommended when the minority class is what you "
                    "care most about predicting correctly."
                ),
            )
            use_balanced = st.session_state["toggle_class_weight"]
            st.session_state.use_class_weight = use_balanced
            if use_balanced:
                st.success(
                    "Balanced weighting enabled — all models will be trained with "
                    "class weights inversely proportional to class frequency."
                )
            else:
                st.info(
                    f"Balanced weighting is OFF. Turn it on above if predicting "
                    f"**{minority_cls}** correctly matters more than overall accuracy."
                )
        else:
            st.session_state.use_class_weight = False

    st.divider()

    # ── Flagged columns: low-cardinality numeric — let user decide ────────────
    if "col_type_overrides" not in st.session_state:
        st.session_state.col_type_overrides = {}

    # Exclude response variable from review list
    flagged_pred_candidates = [c for c in flagged_cols
                               if c != resp
                               and not _is_auto_excluded(c)]
    if flagged_pred_candidates:
        st.subheader("⚠️ Review these columns")
        st.write(
            "The following columns are **numeric but have very few unique values**. "
            "They have been kept as numeric by default. "
            "Toggle any that should be treated as categorical — for example, a diameter "
            "size that represents a discrete product class rather than a continuous measurement."
        )
        override_cols = st.columns(min(len(flagged_pred_candidates), 3))
        for i, col_name in enumerate(flagged_pred_candidates):
            vals = sorted(df[col_name].dropna().unique().tolist())
            vals_str = ", ".join(
                str(int(v) if isinstance(v, (int, float)) and float(v) == int(float(v)) else v) for v in vals[:8]
            )
            current_override = st.session_state.col_type_overrides.get(col_name, "numeric")
            treat_as_cat = override_cols[i % 3].toggle(
                f"**{col_name}** as categorical  \n`{vals_str}`",
                value=(current_override == "categorical"),
                key=f"override_{col_name}",
                help=f"{df[col_name].nunique()} unique values: {vals_str}",
            )
            st.session_state.col_type_overrides[col_name] = "categorical" if treat_as_cat else "numeric"

        # Apply overrides to working copies of num_cols / cat_cols
        for col_name, treatment in st.session_state.col_type_overrides.items():
            if col_name in flagged_pred_candidates:
                if treatment == "categorical" and col_name not in cat_cols:
                    cat_cols = cat_cols + [col_name]
                    num_cols = [c for c in num_cols if c != col_name]
                elif treatment == "numeric" and col_name not in num_cols:
                    num_cols = num_cols + [col_name]
                    cat_cols = [c for c in cat_cols if c != col_name]

        st.divider()

    # ── Predictor variables ───────────────────────────────────────────────────
    st.subheader("Predictor variables")
    st.write("Select columns to use as model inputs. Numeric and categorical columns are both supported.")

    pred_candidates = [c for c in all_cols if c != resp]

    # Silently exclude columns that can't contribute to any model:
    #  - All unique values (ID columns, timestamps) → would cause overfitting
    #  - Near-zero variance (all same value) → carries zero information
    # Users can see why on the Upload page data quality flags.
    pred_candidates = [c for c in pred_candidates if not _is_auto_excluded(c)]
    prev_preds = st.session_state.predictors if st.session_state.predictors else pred_candidates

    selected_preds = []
    # Group by type for readability
    cand_num = [c for c in pred_candidates if c in num_cols]
    cand_cat = [c for c in pred_candidates if c in cat_cols]

    if cand_num:
        st.markdown("**Numeric predictors**")
        cols_ui = st.columns(3)
        for i, col_name in enumerate(cand_num):
            s = df[col_name]
            label = f"**{col_name}**\n`{s.min():.3g} – {s.max():.3g}`"
            if cols_ui[i % 3].checkbox(label, value=(col_name in prev_preds), key=f"pred_{col_name}"):
                selected_preds.append(col_name)

    if cand_cat:
        st.markdown("**Categorical predictors**")
        cols_ui2 = st.columns(3)
        for i, col_name in enumerate(cand_cat):
            n_u = df[col_name].nunique()
            label = f"**{col_name}**\n`{n_u} categories`"
            if cols_ui2[i % 3].checkbox(label, value=(col_name in prev_preds), key=f"pred_{col_name}"):
                selected_preds.append(col_name)

    # Store split lists
    st.session_state.predictors = selected_preds
    st.session_state.pred_num_cols = [c for c in selected_preds if c in num_cols]
    st.session_state.pred_cat_cols = [c for c in selected_preds if c in cat_cols]

    # ── Categorical encoding configuration ───────────────────────────────────
    selected_cat_preds = [c for c in selected_preds if c in cat_cols]
    if selected_cat_preds:
        st.divider()
        st.subheader("Categorical encoding")
        st.write(
            "Choose how each categorical predictor is encoded before modelling. "
            "**Nominal** (one-hot) is correct for unordered categories like material type or shift. "
            "**Ordinal** should only be used when the categories have a genuine rank order "
            "(e.g. Low < Medium < High) — drag the items into order lowest → highest."
        )

        try:
            from streamlit_sortables import sort_items
            has_sortables = True
        except ImportError:
            has_sortables = False

        enc_config = st.session_state.cat_encoding_config.copy()

        for col_name in selected_cat_preds:
            cats = sorted(df[col_name].dropna().astype(str).unique().tolist())
            prev_cfg = enc_config.get(col_name, {"type": "nominal"})

            with st.expander(
                f"**{col_name}**  —  {len(cats)} categories: "
                f"`{chr(96)}{(chr(96)+', '+chr(96)).join(cats[:8])}{chr(96)}{'...' if len(cats)>8 else ''}",
                expanded=True,
            ):
                enc_type = st.radio(
                    "Encoding type",
                    ["Nominal (one-hot)", "Ordinal (ordered)"],
                    index=0 if prev_cfg.get("type", "nominal") == "nominal" else 1,
                    key=f"enc_type_{col_name}",
                    horizontal=True,
                    help="Nominal: no order assumed, safe default. "
                         "Ordinal: encodes as a single integer — only use when order is meaningful.",
                )

                if enc_type == "Ordinal (ordered)":
                    prev_order = prev_cfg.get("order", cats)
                    prev_order = [c for c in prev_order if c in cats]
                    prev_order += [c for c in cats if c not in prev_order]

                    if has_sortables:
                        st.caption("Drag items into order — **top = lowest, bottom = highest**.")
                        sorted_order = sort_items(
                            prev_order,
                            direction="vertical",
                            key=f"sort_{col_name}",
                        )
                    else:
                        st.caption(
                            "Assign a rank to each category (1 = lowest). "
                            "Install `streamlit-sortables` for drag-and-drop reordering."
                        )
                        rank_assignments = {}
                        rank_cols = st.columns(min(len(cats), 4))
                        for idx, cat in enumerate(cats):
                            prev_rank = prev_order.index(cat) + 1 if cat in prev_order else idx + 1
                            rank_assignments[cat] = rank_cols[idx % len(rank_cols)].number_input(
                                cat, min_value=1, max_value=len(cats),
                                value=prev_rank, step=1,
                                key=f"rank_{col_name}_{cat}",
                            )
                        sorted_order = sorted(cats, key=lambda c: rank_assignments[c])
                        ranks = list(rank_assignments.values())
                        if len(set(ranks)) < len(ranks):
                            st.warning("Duplicate ranks detected — tied items will be ordered arbitrarily.")

                    enc_config[col_name] = {"type": "ordinal", "order": sorted_order}
                    st.success("Order: " + " < ".join(sorted_order))

                else:
                    enc_config[col_name] = {"type": "nominal"}
                    st.caption(f"Will be one-hot encoded into {len(cats)} binary columns.")

        st.session_state.cat_encoding_config = enc_config

    st.divider()
    if len(selected_preds) < 1:
        st.error("Select at least one predictor variable.")
    else:
        n_num_sel = len(st.session_state.pred_num_cols)
        n_cat_sel = len(st.session_state.pred_cat_cols)
        st.success(f"{len(selected_preds)} predictor(s) selected — "
                   f"{n_num_sel} numeric, {n_cat_sel} categorical")

    # Correlation matrix for numeric predictors only
    num_for_corr = [c for c in selected_preds if c in num_cols]
    if resp and resp in num_cols:
        num_for_corr_with_resp = num_for_corr + [resp]
    else:
        num_for_corr_with_resp = num_for_corr

    if len(num_for_corr_with_resp) >= 2:
        with st.expander("📈 Correlation matrix (numeric columns only)"):
            corr_data = df[num_for_corr_with_resp].corr()
            sz = len(num_for_corr_with_resp)
            fig_corr, ax_corr = plt.subplots(figsize=(min(10, sz), min(8, sz * 0.7)), dpi=100)
            im = ax_corr.imshow(corr_data, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
            ax_corr.set_xticks(range(sz))
            ax_corr.set_xticklabels(num_for_corr_with_resp, rotation=45, ha="right", fontsize=8)
            ax_corr.set_yticks(range(sz))
            ax_corr.set_yticklabels(num_for_corr_with_resp, fontsize=8)
            for i in range(sz):
                for j in range(sz):
                    ax_corr.text(j, i, f"{corr_data.iloc[i, j]:.2f}", ha="center", va="center",
                                 fontsize=7, color="black" if abs(corr_data.iloc[i, j]) < 0.7 else "white")
            plt.colorbar(im, ax=ax_corr, fraction=0.03)
            plt.tight_layout()
            st.pyplot(fig_corr, use_container_width=True)

    if st.session_state.pred_cat_cols:
        with st.expander("📊 Categorical predictor summaries"):
            for cc in st.session_state.pred_cat_cols:
                st.write(f"**{cc}**")
                vc = df[cc].value_counts().reset_index()
                vc.columns = [cc, "count"]
                st.dataframe(vc, use_container_width=False, hide_index=True)


# ══════════════════════════════════════════════════════════════════════════════
# STEP 3 — Run Models
# ══════════════════════════════════════════════════════════════════════════════

elif step == steps[2]:
    st.header("Run & Compare Models")
    if st.session_state.df is None or not st.session_state.response or not st.session_state.predictors:
        st.warning("Complete the Configure step first.")
        st.stop()

    df = st.session_state.df
    resp = st.session_state.response
    preds = st.session_state.predictors
    pred_num = st.session_state.pred_num_cols
    pred_cat = st.session_state.pred_cat_cols
    enc_config = st.session_state.cat_encoding_config
    task = st.session_state.task

    # Derive nominal vs ordinal splits from encoding config
    nominal_cols  = [c for c in pred_cat if enc_config.get(c, {}).get("type", "nominal") == "nominal"]
    ordinal_configs = {c: enc_config[c]["order"] for c in pred_cat
                       if enc_config.get(c, {}).get("type") == "ordinal"}

    # Build X (drop rows missing any selected predictor or the response)
    X = df[preds].copy()
    y_raw = df[resp].copy()
    valid = X.notna().all(axis=1) & y_raw.notna()
    X, y_raw = X[valid], y_raw[valid]
    X = cast_cat_cols(X, pred_cat)

    # Encode response if classification
    if task == "classification":
        le = LabelEncoder()
        y = pd.Series(le.fit_transform(y_raw.astype(str)), index=y_raw.index)
        st.session_state.label_encoder = le
        class_names = le.classes_.tolist()
        # Identify minority class index for SHAP ordering
        class_counts = y_raw.astype(str).value_counts()
        minority_cls_name = class_counts.idxmin()
        # le.classes_ is sorted, find index of minority class
        minority_idx = list(le.classes_).index(minority_cls_name) \
                       if minority_cls_name in le.classes_ else 0
        st.session_state.minority_class_idx = minority_idx
    else:
        y = y_raw.astype(float)
        st.session_state.label_encoder = None
        st.session_state.minority_class_idx = None
        class_names = []

    st.write(f"Training on **{len(X)} rows** | **{len(preds)} predictors** "
             f"({len(pred_num)} numeric, {len(pred_cat)} categorical) | task: **{task}**")
    if nominal_cols:
        st.info(f"One-hot encoded (nominal): {', '.join(nominal_cols)}")
    if ordinal_configs:
        for col, order in ordinal_configs.items():
            st.info(f"Ordinal encoded: **{col}** — order: {' < '.join(order)}")

    if st.button("▶ Run all models (5-fold CV)", type="primary"):
        cw = "balanced" if st.session_state.get("use_class_weight") and task == "classification" else None
        estimators = get_estimators(task, class_weight=cw)
        best_col = "R² (CV)" if task == "regression" else "Accuracy (CV)"
        results, fitted, fi_store = [], {}, {}

        with st.status("Training models...", expanded=True) as run_status:
            for i, (name, est) in enumerate(estimators.items()):
                st.write(f"Training **{name}** ({i+1}/{len(estimators)})...")
                preprocessor = build_preprocessor(X, pred_num, nominal_cols, ordinal_configs)
                pipeline = build_pipeline(preprocessor, est)

                mean_score, std_score = cv_score(pipeline, X, y, task)
                pipeline.fit(X, y)
                fitted[name] = pipeline

                st.write(f"Computing importance for **{name}**...")
                fi = compute_permutation_importance(pipeline, X, y, task)
                fi_store[name] = fi

                if task == "regression":
                    y_pred = pipeline.predict(X)
                    rmse = np.sqrt(mean_squared_error(y, y_pred))
                    mae = mean_absolute_error(y, y_pred)
                    results.append({"Model": name, "R² (CV)": round(mean_score, 4),
                                     "CV Std": round(std_score, 4),
                                     "RMSE (train)": round(rmse, 4), "MAE (train)": round(mae, 4)})
                else:
                    y_pred = pipeline.predict(X)
                    f1 = f1_score(y, y_pred, average="weighted", zero_division=0)
                    results.append({"Model": name, "Accuracy (CV)": round(mean_score, 4),
                                     "CV Std": round(std_score, 4), "F1 (train)": round(f1, 4)})

                st.write(f"✅ **{name}** done — {best_col}: {mean_score:.4f}")

            run_status.update(label="✅ All models trained — expand to see scores", state="complete", expanded=False)

        results_df = pd.DataFrame(results)
        best_model = results_df.loc[results_df[best_col].idxmax(), "Model"]
        st.session_state.results_df = results_df
        st.session_state.fitted_models = fitted
        st.session_state.feature_importances = fi_store
        st.session_state.selected_model = best_model
        # Store baseline scores and clear any previous removals
        st.session_state.baseline_scores = dict(zip(results_df["Model"], results_df[best_col]))
        st.session_state.removed_vars = []
        st.session_state.removed_vars_meta = {}
        st.success(f"Done! Best model: **{best_model}** ({best_col}: {results_df[best_col].max():.4f})")

    if st.session_state.results_df is not None:
        results_df = st.session_state.results_df
        best_col = "R² (CV)" if task == "regression" else "Accuracy (CV)"

        st.subheader("Model comparison")

        # ── Metric selector (classification only — display preference, no rerun) ──
        if task == "classification":
            available_metrics = [best_col]  # always include primary CV metric
            if "F1 (train)" in results_df.columns:
                available_metrics += ["F1 (train)"]
            # Build per-class recall columns from label encoder if available
            le_temp = st.session_state.get("label_encoder")
            if le_temp is not None and len(le_temp.classes_) == 2:
                # Binary: show minority class recall specifically
                minority_idx = int(results_df.get("_minority_idx",
                    np.argmin([sum(1 for _ in [0]) for _ in le_temp.classes_])))
                minority_name = str(le_temp.classes_[
                    st.session_state.get("minority_class_idx", 0)
                    if st.session_state.get("minority_class_idx") is not None else 0])
            else:
                minority_name = None

            with st.expander("📊 Change display metric", expanded=False):
                st.caption(
                    "This changes how models are sorted in the table below — it does "
                    "**not** retrain anything. The CV score column is always shown. "
                    "For imbalanced data where the minority class matters most, sorting "
                    "by F1 (train) is more informative than accuracy alone."
                )
                display_metric_choice = st.radio(
                    "Sort comparison table by:",
                    available_metrics,
                    index=available_metrics.index(
                        st.session_state.get("display_metric") or best_col
                        if (st.session_state.get("display_metric") or best_col)
                        in available_metrics else best_col
                    ),
                    horizontal=True,
                    key="radio_display_metric",
                )
                st.session_state.display_metric = display_metric_choice

            sort_col = st.session_state.get("display_metric") or best_col
            if sort_col not in results_df.columns:
                sort_col = best_col
            display_df = results_df.sort_values(sort_col, ascending=False)
        else:
            sort_col = best_col
            display_df = results_df

        def highlight_best(row):
            best_val = display_df[sort_col].max()
            return ["background-color:#e8f5e9;font-weight:600" if row[sort_col] == best_val else ""
                    for _ in row]
        st.dataframe(display_df.style.apply(highlight_best, axis=1),
                     use_container_width=True, hide_index=True)

        fig_cmp = model_comparison_chart(display_df, sort_col)
        st.pyplot(fig_cmp, use_container_width=True)

        st.subheader("Select model to use")
        cur_sel = st.session_state.selected_model
        model_choice = st.selectbox(
            "Override best model selection (optional)",
            results_df["Model"].tolist(),
            index=results_df["Model"].tolist().index(cur_sel) if cur_sel in results_df["Model"].tolist() else 0,
        )
        st.session_state.selected_model = model_choice
        st.info(f"Selected: **{model_choice}** — proceed to Inspect & Refine.")


# ══════════════════════════════════════════════════════════════════════════════
# STEP 4 — Inspect & Refine
# ══════════════════════════════════════════════════════════════════════════════

elif step == steps[3]:
    st.header("Inspect & Refine")
    if not st.session_state.selected_model or not st.session_state.feature_importances:
        st.warning("Run models first.")
        st.stop()

    df = st.session_state.df
    resp = st.session_state.response
    preds = st.session_state.predictors
    pred_num = st.session_state.pred_num_cols
    pred_cat = st.session_state.pred_cat_cols
    enc_config = st.session_state.cat_encoding_config
    task = st.session_state.task
    model_name = st.session_state.selected_model
    fi = st.session_state.feature_importances[model_name]
    pipeline = st.session_state.fitted_models[model_name]
    le = st.session_state.label_encoder

    nominal_cols    = [c for c in pred_cat if enc_config.get(c, {}).get("type", "nominal") == "nominal"]
    ordinal_configs = {c: enc_config[c]["order"] for c in pred_cat
                       if enc_config.get(c, {}).get("type") == "ordinal"}

    X = df[preds].copy()
    y_raw = df[resp].copy()
    valid = X.notna().all(axis=1) & y_raw.notna()
    X, y_raw = X[valid], y_raw[valid]
    X = cast_cat_cols(X, pred_cat)
    if task == "classification":
        y = pd.Series(le.transform(y_raw.astype(str)), index=y_raw.index)
    else:
        y = y_raw.astype(float)

    # ── Feature importance ────────────────────────────────────────────────────
    st.subheader(f"Variable importance — {model_name}")

    est_type = type(pipeline.named_steps["m"]).__name__
    is_tree  = est_type in ("RandomForestRegressor","RandomForestClassifier",
                             "GradientBoostingRegressor","GradientBoostingClassifier")
    if is_tree:
        st.caption(
            "Permutation importance: drop in score when each variable is shuffled. "
            "⚠️ **Tree model:** a low average importance does not necessarily mean a variable "
            "is unimportant — it may contribute at critical nodes for specific conditions. "
            "Check the SHAP beeswarm below before removing variables."
        )
    else:
        st.caption(
            "Permutation importance: drop in score when each variable is shuffled. "
            "Red bars (below threshold) contribute little."
        )

    # Threshold slider
    imp_threshold = st.slider(
        "Importance threshold for removal (%)",
        min_value=1, max_value=20, value=5, step=1,
        help="Variables below this threshold are flagged. Lower = more conservative (keep more). "
             "Higher = more aggressive (remove more).",
        key="imp_threshold",
    )

    def enc_tag(n):
        if n in nominal_cols:    return f"{n}  [nominal]"
        if n in ordinal_configs: return f"{n}  [ordinal]"
        return n

    # Cache the chart render keyed on importance values + threshold so slider
    # moves only redraw when something actually changes
    @st.cache_data(show_spinner=False, max_entries=30, ttl=3600)
    def cached_importance_chart(fi_values: tuple, fi_names: tuple,
                                 model_name: str, threshold: int):
        fi_s = pd.Series(list(fi_values), index=list(fi_names))
        return bar_chart(fi_s, f"Permutation Importance — {model_name}",
                         color_thresh=float(threshold))

    fi_labeled = fi.copy()
    fi_labeled.index = [enc_tag(n) for n in fi.index]

    # Compute low importance list before spinner so it's always in scope
    low_imp_orig = fi[fi < imp_threshold].index.tolist()

    with st.spinner("Updating..."):
        fig_fi = cached_importance_chart(
            tuple(fi_labeled.values),
            tuple(fi_labeled.index),
            model_name,
            imp_threshold,
        )
        st.pyplot(fig_fi, use_container_width=True)

        # ── Before/after score comparison ─────────────────────────────────────
        best_col_name = "R² (CV)" if task == "regression" else "Accuracy (CV)"
        baseline_scores = st.session_state.get("baseline_scores", {})
        if baseline_scores and model_name in baseline_scores:
            current_score = None
            if st.session_state.results_df is not None:
                rdf = st.session_state.results_df
                row = rdf[rdf["Model"] == model_name]
                if not row.empty and best_col_name in row.columns:
                    current_score = row[best_col_name].values[0]
            if current_score is not None:
                baseline = baseline_scores[model_name]
                delta = current_score - baseline
                c1, c2, c3 = st.columns(3)
                c1.metric("Baseline score", f"{baseline:.4f}",
                          help="Score when all variables were included (from Run Models)")
                c2.metric("Current score", f"{current_score:.4f}",
                          delta=f"{delta:+.4f}",
                          delta_color="normal" if delta >= 0 else "inverse")
                c3.metric("Variables", len(preds),
                          delta=f"{len(preds) - len(st.session_state.get('baseline_scores',{}))} vs baseline"
                          if baseline_scores else None)
                if delta < -0.01:
                    st.warning(
                        f"Score dropped by {abs(delta):.4f} from baseline — some removed variables "
                        "may have been contributing. Consider restoring them below."
                    )
                elif delta >= 0:
                    st.success("Score maintained or improved after variable removal.")

    # ── Remove low-importance variables ──────────────────────────────────────
    if low_imp_orig:
        st.warning(
            f"**{len(low_imp_orig)} variable(s) below {imp_threshold}% threshold:** "
            f"{', '.join(low_imp_orig)}"
        )
        if is_tree:
            st.info(
                "💡 Tree model tip: check the SHAP beeswarm before removing. "
                "A variable with low average importance may still be critical "
                "for specific process conditions."
            )
        if st.button(f"Remove {len(low_imp_orig)} low-importance variable(s) and retrain selected model"):
            new_preds      = [p for p in preds if p not in low_imp_orig]
            new_num        = [p for p in pred_num if p not in low_imp_orig]
            new_cat        = [p for p in pred_cat if p not in low_imp_orig]
            new_enc_config = {c: v for c, v in enc_config.items() if c not in low_imp_orig}
            new_nominal    = [c for c in nominal_cols    if c not in low_imp_orig]
            new_ordinal    = {c: v for c, v in ordinal_configs.items() if c not in low_imp_orig}

            # Record removed vars for potential restoration
            existing_removed = st.session_state.get("removed_vars", [])
            existing_meta    = st.session_state.get("removed_vars_meta", {})
            for v in low_imp_orig:
                if v not in existing_removed:
                    existing_removed.append(v)
                    existing_meta[v] = {
                        "is_num": v in pred_num,
                        "is_cat": v in pred_cat,
                        "enc_config": enc_config.get(v, {"type": "nominal"}),
                    }
            st.session_state.removed_vars      = existing_removed
            st.session_state.removed_vars_meta = existing_meta
            st.session_state.predictors        = new_preds
            st.session_state.pred_num_cols     = new_num
            st.session_state.pred_cat_cols     = new_cat
            st.session_state.cat_encoding_config = new_enc_config
            st.session_state._pending_op   = "remove_retrain"
            st.session_state._pending_data = {
                "new_preds": new_preds, "new_num": new_num, "new_cat": new_cat,
                "new_nominal": new_nominal, "new_ordinal": new_ordinal,
            }
            st.rerun()

    # ── Execute pending remove-retrain op (runs at top of next rerun) ─────────
    if st.session_state.get("_pending_op") == "remove_retrain":
        d = st.session_state._pending_data
        with st.status(f"Retraining **{model_name}**...", expanded=True) as status:
            st.write("Preparing data...")
            X2 = df[d["new_preds"]].copy()
            y2_raw = df[resp].copy()
            valid2 = X2.notna().all(axis=1) & y2_raw.notna()
            X2, y2_raw = X2[valid2], y2_raw[valid2]
            X2 = cast_cat_cols(X2, d["new_cat"])
            if task == "classification":
                y2 = pd.Series(le.transform(y2_raw.astype(str)), index=y2_raw.index)
            else:
                y2 = y2_raw.astype(float)
            st.write("✅ Data ready — running cross-validation...")
            cw2 = "balanced" if st.session_state.get("use_class_weight") and task == "classification" else None
            est2  = get_estimators(task, class_weight=cw2)[model_name]
            pre2  = build_preprocessor(X2, d["new_num"], d["new_nominal"], d["new_ordinal"])
            pipe2 = build_pipeline(pre2, est2)
            new_score, new_std = cv_score(pipe2, X2, y2, task)
            st.write("✅ Cross-validation complete — fitting final model...")
            pipe2.fit(X2, y2)
            st.write("✅ Model fitted — computing feature importance...")
            fi2 = compute_permutation_importance(pipe2, X2, y2, task)
            st.write("✅ Feature importance computed.")
            status.update(label=f"✅ Done — CV score: {new_score:.4f}  |  Click to collapse", state="complete")

        rdf = st.session_state.results_df.copy()
        mask = rdf["Model"] == model_name
        rdf.loc[mask, best_col_name] = round(new_score, 4)
        rdf.loc[mask, "CV Std"]      = round(new_std, 4)
        if task == "regression" and "RMSE (train)" in rdf.columns:
            yp2 = pipe2.predict(X2)
            rdf.loc[mask, "RMSE (train)"] = round(
                float(np.sqrt(mean_squared_error(y2, yp2))), 4)
        st.session_state.results_df = rdf
        st.session_state.fitted_models[model_name]       = pipe2
        st.session_state.feature_importances[model_name] = fi2
        st.session_state._pending_op   = None
        st.session_state._pending_data = {}
        baseline = baseline_scores.get(model_name, new_score)
        delta    = new_score - baseline
        st.success(
            f"Retrained **{model_name}** with {len(d['new_preds'])} variables. "
            f"Score: {new_score:.4f} ({delta:+.4f} vs baseline)"
        )
        st.rerun()

    else:
        st.success(f"All variables are above the {imp_threshold}% threshold.")

    # ── Restore removed variables ─────────────────────────────────────────────
    removed_vars = st.session_state.get("removed_vars", [])
    if removed_vars:
        with st.expander(f"↩️ Restore removed variables ({len(removed_vars)} available)"):
            st.write("Select variables to add back, then click Restore.")
            to_restore = []
            rcols = st.columns(min(len(removed_vars), 3))
            for i, v in enumerate(removed_vars):
                meta = st.session_state.removed_vars_meta.get(v, {})
                kind = "categorical" if meta.get("is_cat") else "numeric"
                if rcols[i % 3].checkbox(f"**{v}** ({kind})", key=f"restore_{v}"):
                    to_restore.append(v)

            if to_restore and st.button("↩️ Restore selected and retrain"):
                rest_meta    = st.session_state.removed_vars_meta
                new_preds    = preds + to_restore
                new_num      = pred_num + [v for v in to_restore
                                           if rest_meta.get(v, {}).get("is_num")]
                new_cat      = pred_cat + [v for v in to_restore
                                           if rest_meta.get(v, {}).get("is_cat")]
                new_enc_cfg  = {**enc_config,
                                **{v: rest_meta[v]["enc_config"] for v in to_restore
                                   if v in rest_meta}}
                new_nominal  = [c for c in new_cat
                                if new_enc_cfg.get(c, {}).get("type", "nominal") == "nominal"]
                new_ordinal  = {c: new_enc_cfg[c]["order"] for c in new_cat
                                if new_enc_cfg.get(c, {}).get("type") == "ordinal"}

                st.session_state.predictors          = new_preds
                st.session_state.pred_num_cols       = new_num
                st.session_state.pred_cat_cols       = new_cat
                st.session_state.cat_encoding_config = new_enc_cfg
                st.session_state.removed_vars        = [v for v in removed_vars
                                                        if v not in to_restore]
                st.session_state.removed_vars_meta   = {v: rest_meta[v]
                                                        for v in rest_meta
                                                        if v not in to_restore}
                st.session_state._pending_op   = "restore_retrain"
                st.session_state._pending_data = {
                    "new_preds": new_preds, "new_num": new_num, "new_cat": new_cat,
                    "new_nominal": new_nominal, "new_ordinal": new_ordinal,
                    "to_restore": to_restore,
                }
                st.rerun()

    # ── Execute pending restore-retrain op ────────────────────────────────────
    if st.session_state.get("_pending_op") == "restore_retrain":
        d = st.session_state._pending_data
        with st.status(f"Restoring {d['to_restore']} and retraining **{model_name}**...",
                       expanded=True) as status:
            st.write("Preparing data...")
            X3 = df[d["new_preds"]].copy()
            y3_raw = df[resp].copy()
            valid3 = X3.notna().all(axis=1) & y3_raw.notna()
            X3, y3_raw = X3[valid3], y3_raw[valid3]
            X3 = cast_cat_cols(X3, d["new_cat"])
            if task == "classification":
                y3 = pd.Series(le.transform(y3_raw.astype(str)), index=y3_raw.index)
            else:
                y3 = y3_raw.astype(float)
            st.write("✅ Data ready — running cross-validation...")
            cw3 = "balanced" if st.session_state.get("use_class_weight") and task == "classification" else None
            est3  = get_estimators(task, class_weight=cw3)[model_name]
            pre3  = build_preprocessor(X3, d["new_num"], d["new_nominal"], d["new_ordinal"])
            pipe3 = build_pipeline(pre3, est3)
            new_score3, new_std3 = cv_score(pipe3, X3, y3, task)
            st.write("✅ Cross-validation complete — fitting final model...")
            pipe3.fit(X3, y3)
            st.write("✅ Model fitted — computing feature importance...")
            fi3 = compute_permutation_importance(pipe3, X3, y3, task)
            st.write("✅ Feature importance computed.")
            status.update(label=f"✅ Done — CV score: {new_score3:.4f}  |  Click to collapse", state="complete")

        rdf3 = st.session_state.results_df.copy()
        mask3 = rdf3["Model"] == model_name
        rdf3.loc[mask3, best_col_name] = round(new_score3, 4)
        rdf3.loc[mask3, "CV Std"]      = round(new_std3, 4)
        if task == "regression" and "RMSE (train)" in rdf3.columns:
            yp3 = pipe3.predict(X3)
            rdf3.loc[mask3, "RMSE (train)"] = round(
                float(np.sqrt(mean_squared_error(y3, yp3))), 4)
        st.session_state.results_df = rdf3
        st.session_state.fitted_models[model_name]       = pipe3
        st.session_state.feature_importances[model_name] = fi3
        st.session_state._pending_op   = None
        st.session_state._pending_data = {}
        baseline = baseline_scores.get(model_name, new_score3)
        delta3   = new_score3 - baseline
        st.success(
            f"Restored {d['to_restore']}. "
            f"Score: {new_score3:.4f} ({delta3:+.4f} vs baseline)"
        )
        st.rerun()

    # ── SHAP global analysis ──────────────────────────────────────────────────
    SHAP_GLOBAL_N = 500   # max rows for global SHAP
    SHAP_BG_N     = 100   # background rows for KernelExplainer

    report_fig_shap_bar, report_fig_shap_bee = None, None

    est_name = type(pipeline.named_steps["m"]).__name__
    is_svm = est_name in ("SVC", "SVR")
    shap_label = (
        "🔍 SHAP Analysis — global  ⚠️ SVM: this may take several minutes"
        if is_svm else
        "🔍 SHAP Analysis — global"
    )
    with st.expander(shap_label):
        try:
            # Stratified sample for performance
            X_shap, y_shap = stratified_sample(X, y, SHAP_GLOBAL_N, task)
            n_total, n_sample = len(X), len(X_shap)
            used_sample = n_total > SHAP_GLOBAL_N

            X_t_df, feat_names = get_transformed_data_and_names(pipeline, X_shap)
            class_names_shap = le.classes_.tolist() if le is not None else []

            if used_sample:
                st.info(
                    f"Computing SHAP on a stratified sample of **{n_sample} rows** "
                    f"from {n_total} total (stratified by response variable to preserve "
                    f"class/range proportions). Results are representative of the full dataset."
                )

            with st.spinner(f"Computing SHAP values on {n_sample} rows..."):
                explainer, exp_type = build_shap_explainer(pipeline, X_t_df, task)
                if exp_type == "tree":
                    sv = explainer.shap_values(X_t_df)
                elif exp_type == "linear":
                    sv = explainer.shap_values(X_t_df)
                else:
                    bg = X_t_df.sample(min(SHAP_BG_N, len(X_t_df)),
                                       random_state=42)
                    shap_lib = _load_shap()
                    explainer2 = shap_lib.KernelExplainer(
                        pipeline.named_steps["m"].predict_proba
                        if task == "classification"
                        else pipeline.named_steps["m"].predict,
                        bg,
                    )
                    sv = explainer2.shap_values(X_t_df, nsamples=100)

            figs = shap_global_plots(sv, X_t_df, task, class_names_shap)
            for title, fig in figs:
                st.pyplot(fig, use_container_width=True)
                if "importance" in title.lower() and report_fig_shap_bar is None:
                    report_fig_shap_bar = fig
                elif "beeswarm" in title.lower() and report_fig_shap_bee is None:
                    report_fig_shap_bee = fig

            st.caption(
                "**SHAP importance** — average absolute effect of each variable across "
                f"{'sampled ' if used_sample else ''}rows.  \n"
                "**Beeswarm** — each dot is one row. Position left/right = direction and "
                "magnitude of effect. Color = feature value (blue=low, red=high).  \n"
                "Note: categorical variables appear as their one-hot expanded columns "
                "(e.g. `furnace_type=Electric`)."
            )
        except Exception as e:
            st.error(f"SHAP computation failed: {e}")

    st.divider()

    st.divider()

    # ── Diagnostics ───────────────────────────────────────────────────────────
    overfit_warning_text = None
    if task == "regression":
        st.subheader("Regression diagnostics")
        y_pred = pipeline.predict(X)
        train_r2 = r2_score(y, y_pred)
        c1, c2, c3 = st.columns(3)
        c1.metric("R² (train)", f"{train_r2:.4f}")
        c2.metric("RMSE (train)", f"{np.sqrt(mean_squared_error(y, y_pred)):.4f}")
        c3.metric("MAE (train)", f"{mean_absolute_error(y, y_pred):.4f}")

        # Overfitting check
        if st.session_state.results_df is not None:
            rdf_check = st.session_state.results_df
            row_check = rdf_check[rdf_check["Model"] == model_name]
            if not row_check.empty and "R² (CV)" in row_check.columns:
                cv_r2 = row_check["R² (CV)"].values[0]
                gap   = train_r2 - cv_r2
                if gap > 0.2:
                    overfit_warning_text = (
                        f"Possible overfitting — training R² ({train_r2:.4f}) is "
                        f"{gap:.4f} higher than CV R² ({cv_r2:.4f})."
                    )
                    st.warning(
                        f"⚠️ **Possible overfitting detected** — training R² ({train_r2:.4f}) "
                        f"is {gap:.4f} higher than CV R² ({cv_r2:.4f}). "
                        f"The model is fitting the training data well but may not generalise "
                        f"to new data. Consider using the hyperparameter tuning below to "
                        f"reduce model complexity."
                    )

        fig_res = residual_plot(y, y_pred)
        st.pyplot(fig_res, use_container_width=True)
        st.caption("Residuals should be roughly centered on zero with no strong pattern.")
        report_fig_diag  = fig_res
        report_class_df  = None

    else:
        st.subheader("Classification report (training data)")
        y_pred = pipeline.predict(X)

        # Overfitting check for classification
        if st.session_state.results_df is not None:
            rdf_check = st.session_state.results_df
            row_check = rdf_check[rdf_check["Model"] == model_name]
            if not row_check.empty and "Accuracy (CV)" in row_check.columns:
                cv_acc    = row_check["Accuracy (CV)"].values[0]
                train_acc = accuracy_score(y, y_pred)
                gap       = train_acc - cv_acc
                if gap > 0.2:
                    overfit_warning_text = (
                        f"Possible overfitting — training accuracy ({train_acc:.4f}) is "
                        f"{gap:.4f} higher than CV accuracy ({cv_acc:.4f})."
                    )
                    st.warning(
                        f"⚠️ **Possible overfitting detected** — training accuracy ({train_acc:.4f}) "
                        f"is {gap:.4f} higher than CV accuracy ({cv_acc:.4f}). "
                        f"Consider using hyperparameter tuning below to reduce model complexity."
                    )

        report = classification_report(y, y_pred, target_names=le.classes_, output_dict=True, zero_division=0)
        report_df = pd.DataFrame(report).T.round(3)
        st.dataframe(report_df, use_container_width=True)

        # Confusion matrix
        cm = confusion_matrix(y, y_pred)
        fig_cm, ax_cm = plt.subplots(figsize=(max(4, len(le.classes_) * 0.7),
                                               max(3, len(le.classes_) * 0.6)), dpi=100)
        im_cm = ax_cm.imshow(cm, cmap="Blues")
        ax_cm.set_xticks(range(len(le.classes_)))
        ax_cm.set_xticklabels(le.classes_, rotation=45, ha="right", fontsize=8)
        ax_cm.set_yticks(range(len(le.classes_)))
        ax_cm.set_yticklabels(le.classes_, fontsize=8)
        ax_cm.set_xlabel("Predicted"); ax_cm.set_ylabel("Actual")
        ax_cm.set_title("Confusion Matrix (train)", fontsize=10, fontweight="bold")
        for ii in range(cm.shape[0]):
            for jj in range(cm.shape[1]):
                ax_cm.text(jj, ii, str(cm[ii, jj]), ha="center", va="center",
                           fontsize=8, color="white" if cm[ii, jj] > cm.max() / 2 else "black")
        plt.colorbar(im_cm, ax=ax_cm, fraction=0.03)
        plt.tight_layout()
        st.pyplot(fig_cm, use_container_width=True)

        report_fig_diag = fig_cm
        report_class_df = report_df

    st.divider()

    # ── PDF Summary Report ────────────────────────────────────────────────────
    st.subheader("📄 Model Summary Report")
    st.write(
        "Generate a PDF summary of this model — overview, variable importance, "
        "SHAP analysis (if computed above), and diagnostics. Useful for "
        "documenting your final model choice."
    )

    if st.button("📄 Generate PDF report", key="btn_generate_report"):
        with st.spinner("Building report..."):
            # CV score / std for selected model
            best_col_name_r = "R² (CV)" if task == "regression" else "Accuracy (CV)"
            rdf_r = st.session_state.results_df
            row_r = rdf_r[rdf_r["Model"] == model_name]
            cv_score_r = float(row_r[best_col_name_r].values[0]) if not row_r.empty else 0.0
            cv_std_r   = float(row_r["CV Std"].values[0]) if not row_r.empty and "CV Std" in row_r.columns else 0.0

            # Train metrics dict
            train_metrics_r = {}
            if task == "regression":
                train_metrics_r["R² (train)"]   = f"{train_r2:.4f}"
                train_metrics_r["RMSE (train)"] = f"{np.sqrt(mean_squared_error(y, y_pred)):.4f}"
                train_metrics_r["MAE (train)"]  = f"{mean_absolute_error(y, y_pred):.4f}"
            else:
                train_metrics_r["Accuracy (train)"] = f"{accuracy_score(y, y_pred):.4f}"

            # Equation (linear models only)
            equation_text_r = None
            linear_model_names_r = ("Linear Regression", "Ridge Regression", "Lasso Regression",
                                    "Logistic Regression", "Ridge LogReg (C=0.1)")
            if any(lm in model_name for lm in linear_model_names_r):
                try:
                    equation_text_r = build_equation(pipeline, pred_num, pred_cat, enc_config, resp, le=le)
                except Exception:
                    equation_text_r = None

            # Importance chart — use the cached figure
            fi_labeled_r = fi.copy()
            fi_labeled_r.index = [enc_tag(n) for n in fi.index]
            fig_importance_r = bar_chart(fi_labeled_r, f"Permutation Importance — {model_name}",
                                         color_thresh=float(imp_threshold))

            pdf_buf = generate_model_report(
                model_name=model_name,
                resp=resp,
                preds=preds,
                pred_num=pred_num,
                pred_cat=pred_cat,
                enc_config=enc_config,
                task=task,
                n_rows=len(X),
                cv_score_val=cv_score_r,
                cv_std_val=cv_std_r,
                best_col_name=best_col_name_r,
                train_metrics=train_metrics_r,
                fi=fi,
                fig_importance=fig_importance_r,
                fig_diagnostic=report_fig_diag,
                fig_shap_bar=report_fig_shap_bar,
                fig_shap_beeswarm=report_fig_shap_bee,
                equation_text=equation_text_r,
                class_report_df=report_class_df,
                overfitting_warning=overfit_warning_text,
                df=df,
                removed_vars=st.session_state.get("removed_vars") or [],
                imp_threshold=float(imp_threshold),
            )

        st.session_state["_report_pdf"] = pdf_buf
        st.success("Report generated.")

    if st.session_state.get("_report_pdf") is not None:
        fname = f"model_report_{model_name.replace(' ','_').lower()}_{resp}.pdf"
        st.download_button(
            "⬇ Download PDF report",
            data=st.session_state["_report_pdf"],
            file_name=fname,
            mime="application/pdf",
            key="btn_download_report",
        )
        if not report_fig_shap_bar and not report_fig_shap_bee:
            st.caption(
                "💡 Tip: open the SHAP Analysis expander above before generating "
                "the report to include SHAP charts."
            )

    # ── Hyperparameter tuning ─────────────────────────────────────────────────
    tunable_models = ("RandomForestRegressor", "RandomForestClassifier",
                      "GradientBoostingRegressor", "GradientBoostingClassifier",
                      "Ridge", "Lasso", "LogisticRegression")
    est_name_tune = type(pipeline.named_steps["m"]).__name__

    if est_name_tune in tunable_models:
        with st.expander("⚙️ Hyperparameter Tuning"):
            st.write(
                "Adjust parameters manually or use **Find best parameters** to search "
                "automatically. Auto search uses randomised cross-validation — it tries "
                "many combinations and finds the settings that give the best CV score."
            )

            is_tree_tune = est_name_tune in (
                "RandomForestRegressor","RandomForestClassifier",
                "GradientBoostingRegressor","GradientBoostingClassifier")
            is_linear_tune = est_name_tune in ("Ridge","Lasso","LogisticRegression")

            # ── Parameter sliders ─────────────────────────────────────────────
            st.markdown("**Adjust parameters manually:**")
            params = {}

            if is_tree_tune:
                col1t, col2t = st.columns(2)
                params["n_estimators"] = col1t.slider(
                    "Number of trees",
                    min_value=50, max_value=500,
                    value=int(pipeline.named_steps["m"].n_estimators),
                    step=50,
                    help="More trees = more stable but slower. Diminishing returns above ~300.",
                    key="tune_n_estimators",
                )
                cur_depth = pipeline.named_steps["m"].max_depth
                params["max_depth"] = col2t.slider(
                    "Max tree depth  (lower = simpler = less overfitting)",
                    min_value=2, max_value=30,
                    value=int(cur_depth) if cur_depth is not None else 10,
                    step=1,
                    help="Limits how deep each tree can grow. "
                         "Unconstrained trees memorise training data. "
                         "Try 5–10 if overfitting is detected.",
                    key="tune_max_depth",
                )
                col3t, col4t = st.columns(2)
                params["min_samples_leaf"] = col3t.slider(
                    "Min samples per leaf  (higher = simpler)",
                    min_value=1, max_value=50,
                    value=int(pipeline.named_steps["m"].min_samples_leaf),
                    step=1,
                    help="Minimum rows required at a leaf node. "
                         "Higher values prevent the model fitting tiny subgroups.",
                    key="tune_min_samples_leaf",
                )
                if "GradientBoosting" in est_name_tune:
                    params["learning_rate"] = col4t.slider(
                        "Learning rate  (lower = more conservative)",
                        min_value=0.01, max_value=0.5,
                        value=float(pipeline.named_steps["m"].learning_rate),
                        step=0.01,
                        help="How much each tree corrects the previous one. "
                             "Lower values need more trees but generalise better.",
                        key="tune_learning_rate",
                    )
                else:
                    params["max_features"] = col4t.select_slider(
                        "Max features per split",
                        options=["sqrt", "log2", 0.3, 0.5, 0.7, 1.0],
                        value="sqrt",
                        help="Fraction of features considered at each split. "
                             "'sqrt' is the standard default for Random Forest.",
                        key="tune_max_features",
                    )

            elif is_linear_tune:
                is_logistic = est_name_tune == "LogisticRegression"
                if is_logistic:
                    # LogisticRegression uses C (inverse regularisation — lower = stronger)
                    cur_C = float(getattr(pipeline.named_steps["m"], "C", 1.0))
                    params["C"] = st.slider(
                        "Regularisation — C value  (lower = stronger regularisation = simpler model)",
                        min_value=0.001, max_value=100.0,
                        value=cur_C,
                        step=0.1,
                        help="C is the inverse of regularisation strength. "
                             "Lower C = stronger penalty on large coefficients = simpler model. "
                             "Decrease if overfitting; increase if underfitting.",
                        key="tune_alpha",
                    )
                else:
                    # Ridge / Lasso use alpha (higher = stronger regularisation)
                    cur_alpha = float(getattr(pipeline.named_steps["m"], "alpha", 1.0))
                    params["alpha"] = st.slider(
                        "Regularisation strength (alpha)  — higher = simpler model",
                        min_value=0.001, max_value=100.0,
                        value=cur_alpha,
                        step=0.1,
                        help="Controls how strongly large coefficients are penalised. "
                             "Increase if overfitting; decrease if underfitting.",
                        key="tune_alpha",
                    )

            # ── Auto search ───────────────────────────────────────────────────
            st.markdown("**Or find best parameters automatically:**")
            n_iter_search = st.select_slider(
                "Search thoroughness",
                options=[10, 20, 50, 100],
                value=20,
                help="Number of parameter combinations to try. "
                     "More = better result but slower. 20 is a good starting point.",
                key="tune_n_iter",
            )

            col_auto1, col_auto2 = st.columns([1, 3])
            run_auto = col_auto1.button("🔍 Find best parameters", key="btn_auto_tune")

            if run_auto:
                from sklearn.model_selection import RandomizedSearchCV
                from scipy.stats import randint, uniform, loguniform

                if is_tree_tune:
                    if "GradientBoosting" in est_name_tune:
                        param_dist = {
                            "m__n_estimators":    randint(50, 400),
                            "m__max_depth":        randint(2, 15),
                            "m__min_samples_leaf": randint(1, 30),
                            "m__learning_rate":    loguniform(0.01, 0.3),
                        }
                    else:
                        param_dist = {
                            "m__n_estimators":    randint(50, 400),
                            "m__max_depth":        randint(2, 20),
                            "m__min_samples_leaf": randint(1, 30),
                            "m__max_features":     ["sqrt", "log2", 0.3, 0.5, 0.7],
                        }
                else:
                    # LogisticRegression uses C; Ridge/Lasso use alpha
                    if est_name_tune == "LogisticRegression":
                        param_dist = {"m__C": loguniform(0.001, 100)}
                    else:
                        param_dist = {"m__alpha": loguniform(0.001, 100)}

                scoring = "r2" if task == "regression" else "accuracy"
                kf_tune = (StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
                           if task == "classification"
                           else KFold(n_splits=3, shuffle=True, random_state=42))

                # Build a fresh pipeline with same preprocessor
                pre_tune = build_preprocessor(X, pred_num, nominal_cols, ordinal_configs)
                cw_t = "balanced" if st.session_state.get("use_class_weight") and task == "classification" else None
                est_tune = get_estimators(task, class_weight=cw_t)[model_name]
                pipe_tune = build_pipeline(pre_tune, est_tune)

                with st.spinner(f"Searching {n_iter_search} parameter combinations (3-fold CV)..."):
                    search = RandomizedSearchCV(
                        pipe_tune, param_dist,
                        n_iter=n_iter_search, cv=kf_tune,
                        scoring=scoring, n_jobs=N_JOBS, random_state=42,
                    )
                    search.fit(X, y)

                best = search.best_params_
                best_score = search.best_score_

                # Get current score for comparison
                cur_score_row = st.session_state.results_df[
                    st.session_state.results_df["Model"] == model_name]
                cur_score = cur_score_row[best_col_name].values[0] \
                            if not cur_score_row.empty else 0.0
                improvement = best_score - cur_score

                # Store results regardless of outcome
                st.session_state["tune_best_params"]    = best
                st.session_state["tune_best_pipeline"]  = search.best_estimator_
                st.session_state["tune_best_score"]     = best_score
                st.session_state["tune_cur_score"]      = cur_score
                st.session_state["tune_improvement"]    = improvement

            # ── Show results from last search ─────────────────────────────────
            if st.session_state.get("tune_best_params"):
                best        = st.session_state["tune_best_params"]
                best_score  = st.session_state.get("tune_best_score", 0.0)
                cur_score   = st.session_state.get("tune_cur_score", 0.0)
                improvement = st.session_state.get("tune_improvement", 0.0)

                param_labels = {
                    "m__n_estimators":    "Number of trees",
                    "m__max_depth":        "Max tree depth",
                    "m__min_samples_leaf": "Min samples per leaf",
                    "m__learning_rate":    "Learning rate",
                    "m__max_features":     "Max features",
                    "m__alpha":            "Regularisation strength (alpha)",
                    "m__C":                "Regularisation — C value",
                }

                st.markdown("**Parameters found by auto search:**")
                pcols = st.columns(min(len(best), 3))
                for i, (k, v) in enumerate(best.items()):
                    label   = param_labels.get(k, k.replace("m__", ""))
                    val_str = f"{v:.4f}" if isinstance(v, float) else str(v)
                    pcols[i % len(pcols)].metric(label, val_str)

                # Score comparison
                sc1, sc2, sc3 = st.columns(3)
                sc1.metric("Current CV score", f"{cur_score:.4f}")
                sc2.metric("Found CV score",   f"{best_score:.4f}",
                           delta=f"{improvement:+.4f}",
                           delta_color="normal" if improvement >= 0 else "inverse")
                sc3.metric("Improvement", f"{improvement:+.4f}",
                           delta_color="normal" if improvement >= 0 else "inverse")

                MARGINAL = 0.005
                if improvement <= 0:
                    st.error(
                        f"⚠️ Auto search did not improve on your current model "
                        f"({best_score:.4f} vs {cur_score:.4f}). "
                        f"**Do not apply these parameters.** Try one of the options below."
                    )
                    with st.expander("💡 What to try next"):
                        st.markdown(
                            "**1. Increase search thoroughness** — change the slider above "
                            "to 50 or 100 and search again. More combinations = better chance "
                            "of finding an improvement.\n\n"
                            "**2. Use the found parameters as a manual starting point** — "
                            "the values shown above may be close to optimal. Copy them into "
                            "the manual sliders and adjust from there.\n\n"
                            "**3. Accept the current model** — if the current CV score is "
                            "already satisfactory, overfitting may not actually be a problem "
                            "worth solving through tuning.\n\n"
                            "**4. Try a different model** — if Random Forest is overfitting "
                            "even with tuning, Gradient Boosting or a linear model may "
                            "generalise better on your data."
                        )
                elif improvement < MARGINAL:
                    st.warning(
                        f"Marginal improvement found ({improvement:+.4f}). "
                        f"This is unlikely to make a meaningful practical difference. "
                        f"You can apply it or keep your current model."
                    )
                    if st.button("✅ Apply anyway", key="btn_apply_tune"):
                        st.session_state._pending_op   = "apply_tune"
                        st.session_state._pending_data = {}
                        st.rerun()
                else:
                    st.success(
                        f"Improvement found: {improvement:+.4f}. "
                        f"Click Apply to use these parameters."
                    )
                    if st.button("✅ Apply best parameters and retrain", key="btn_apply_tune"):
                        st.session_state._pending_op   = "apply_tune"
                        st.session_state._pending_data = {}
                        st.rerun()

            # ── Execute pending apply-tune op ─────────────────────────────────
            if st.session_state.get("_pending_op") == "apply_tune":
                best_pipe = st.session_state.get("tune_best_pipeline")
                if best_pipe is not None:
                    with st.status(f"Applying tuned parameters to **{model_name}**...",
                                   expanded=True) as status:
                        st.write("Fitting model on full dataset...")
                        best_pipe.fit(X, y)
                        st.write("✅ Model fitted — running cross-validation...")
                        new_cv, new_std = cv_score(best_pipe, X, y, task)
                        st.write("✅ Cross-validation complete — computing feature importance...")
                        fi_new = compute_permutation_importance(best_pipe, X, y, task)
                        st.write("✅ Feature importance computed.")
                        status.update(label=f"✅ Done — new CV score: {new_cv:.4f}  |  "
                                            f"Click to collapse",
                                      state="complete")
                    rdf_t = st.session_state.results_df.copy()
                    mask_t = rdf_t["Model"] == model_name
                    rdf_t.loc[mask_t, best_col_name] = round(new_cv, 4)
                    rdf_t.loc[mask_t, "CV Std"] = round(new_std, 4)
                    if task == "regression" and "RMSE (train)" in rdf_t.columns:
                        yp_t = best_pipe.predict(X)
                        rdf_t.loc[mask_t, "RMSE (train)"] = round(
                            float(np.sqrt(mean_squared_error(y, yp_t))), 4)
                    st.session_state.results_df = rdf_t
                    st.session_state.fitted_models[model_name] = best_pipe
                    st.session_state.feature_importances[model_name] = fi_new
                    st.session_state.pop("tune_best_params", None)
                    st.session_state.pop("tune_best_pipeline", None)
                    st.session_state._pending_op   = None
                    st.session_state._pending_data = {}
                    baseline = baseline_scores.get(model_name, new_cv)
                    delta_t  = new_cv - baseline
                    st.success(
                        f"Applied tuned parameters. "
                        f"New CV score: {new_cv:.4f} ({delta_t:+.4f} vs baseline)"
                    )
                    st.rerun()

            # ── Manual retrain ────────────────────────────────────────────────
            if st.button("▶ Apply manual parameters and retrain", key="btn_manual_tune"):
                st.session_state._pending_op   = "manual_tune"
                st.session_state._pending_data = {"params": params}
                st.rerun()

            # ── Execute pending manual-tune op ────────────────────────────────
            if st.session_state.get("_pending_op") == "manual_tune":
                p = st.session_state._pending_data.get("params", {})
                with st.status(f"Retraining **{model_name}** with manual parameters...",
                               expanded=True) as status:
                    st.write("Configuring model...")
                    cw_m = "balanced" if st.session_state.get("use_class_weight") and task == "classification" else None
                    est_m = get_estimators(task, class_weight=cw_m)[model_name]
                    for k, v in p.items():
                        if hasattr(est_m, k):
                            setattr(est_m, k, v)
                    pre_m  = build_preprocessor(X, pred_num, nominal_cols, ordinal_configs)
                    pipe_m = build_pipeline(pre_m, est_m)
                    st.write("✅ Model configured — running cross-validation...")
                    new_cv_m, new_std_m = cv_score(pipe_m, X, y, task)
                    st.write("✅ Cross-validation complete — fitting final model...")
                    pipe_m.fit(X, y)
                    st.write("✅ Model fitted — computing feature importance...")
                    fi_m = compute_permutation_importance(pipe_m, X, y, task)
                    st.write("✅ Feature importance computed.")
                    status.update(label=f"✅ Done — CV score: {new_cv_m:.4f}  |  Click to collapse",
                                  state="complete")
                rdf_m = st.session_state.results_df.copy()
                mask_m = rdf_m["Model"] == model_name
                rdf_m.loc[mask_m, best_col_name] = round(new_cv_m, 4)
                rdf_m.loc[mask_m, "CV Std"]      = round(new_std_m, 4)
                if task == "regression" and "RMSE (train)" in rdf_m.columns:
                    yp_m = pipe_m.predict(X)
                    rdf_m.loc[mask_m, "RMSE (train)"] = round(
                        float(np.sqrt(mean_squared_error(y, yp_m))), 4)
                st.session_state.results_df = rdf_m
                st.session_state.fitted_models[model_name] = pipe_m
                st.session_state.feature_importances[model_name] = fi_m
                st.session_state._pending_op   = None
                st.session_state._pending_data = {}
                baseline = baseline_scores.get(model_name, new_cv_m)
                delta_m  = new_cv_m - baseline
                st.success(
                    f"Retrained with manual parameters. "
                    f"CV score: {new_cv_m:.4f} ({delta_m:+.4f} vs baseline)"
                )
                st.rerun()


    st.divider()
    st.subheader("Save model")
    model_bytes = BytesIO()
    joblib.dump({
        "pipeline": pipeline,
        "predictors": preds,
        "pred_num_cols": pred_num,
        "pred_cat_cols": pred_cat,
        "cat_encoding_config": enc_config,
        "response": resp,
        "task": task,
        "label_encoder": le,
        "feature_importance": fi.to_dict(),
        "minority_class_idx": st.session_state.get("minority_class_idx"),
    }, model_bytes)
    model_bytes.seek(0)
    st.download_button(
        "⬇ Download trained model (.joblib)",
        data=model_bytes,
        file_name=f"{model_name.replace(' ','_').lower()}_{resp}.joblib",
        mime="application/octet-stream",
    )


# ══════════════════════════════════════════════════════════════════════════════
# STEP 5 — Predict
# ══════════════════════════════════════════════════════════════════════════════

elif step == steps[4]:
    st.header("Predict")

    # ── Model source: session or uploaded .joblib ─────────────────────────────
    st.subheader("Model source")
    model_source = st.radio(
        "Use model from:",
        ["Current session (trained above)", "Upload a saved model (.joblib)"],
        horizontal=True,
    )

    # Resolve model artifacts depending on source
    pipeline, resp, preds, pred_num, pred_cat, task, le, model_name, df = \
        None, None, [], [], [], None, None, None, st.session_state.df

    if model_source == "Upload a saved model (.joblib)":
        uploaded_model = st.file_uploader(
            "Upload a previously saved .joblib model file",
            type=["joblib"],
            key="model_upload",
        )
        if uploaded_model:
            try:
                model_bytes_in = BytesIO(uploaded_model.read())
                saved = joblib.load(model_bytes_in)

                # Validate expected keys
                required_keys = {"pipeline", "predictors", "response", "task"}
                if not required_keys.issubset(saved.keys()):
                    st.error(f"This file is missing expected keys: {required_keys - saved.keys()}")
                    st.stop()

                pipeline   = saved["pipeline"]
                resp       = saved["response"]
                preds      = saved["predictors"]
                pred_num   = saved.get("pred_num_cols", [])
                pred_cat   = saved.get("pred_cat_cols", [])
                enc_config = saved.get("cat_encoding_config", {c: {"type": "nominal"} for c in saved.get("pred_cat_cols", [])})
                task       = saved["task"]
                le         = saved.get("label_encoder", None)
                model_name = uploaded_model.name.replace(".joblib", "")

                # Restore minority class index for SHAP ordering
                if le is not None and task == "classification":
                    min_idx = saved.get("minority_class_idx", None)
                    if min_idx is None and df is not None and resp in df.columns:
                        vc = df[resp].dropna().astype(str).value_counts()
                        min_cls = vc.idxmin()
                        min_idx = list(le.classes_).index(min_cls) if min_cls in le.classes_ else 0
                    st.session_state.minority_class_idx = min_idx
                else:
                    st.session_state.minority_class_idx = None

                fi_saved = saved.get("feature_importance", {})

                st.success(f"Loaded **{model_name}** — predicts **{resp}** ({task})")
                col1, col2, col3 = st.columns(3)
                col1.metric("Task", task.capitalize())
                col2.metric("Predictors", len(preds))
                col3.metric("Response", resp)
                st.caption(f"Numeric: {pred_num or '—'}   |   Categorical: {pred_cat or '—'}")

                if fi_saved:
                    with st.expander("Variable importance (from saved model)"):
                        fi_series = pd.Series(fi_saved).sort_values(ascending=False)
                        fig_fi2 = bar_chart(fi_series, f"Importance — {model_name}")
                        st.pyplot(fig_fi2, use_container_width=True)

                # If no training data is loaded, we can still predict but
                # sliders need range info — try to get it from saved metadata
                # or fall back to sensible defaults flagged to the user.
                if df is None:
                    st.info("No dataset is loaded in this session. "
                            "Numeric slider ranges will use the training ranges "
                            "stored in the model file if available, otherwise "
                            "you can enter values manually.")

            except Exception as e:
                st.error(f"Could not load model: {e}")
                st.stop()
        else:
            st.info("Upload a `.joblib` file saved from the Inspect & Refine step.")
            st.stop()

    else:
        # Use session model
        if not st.session_state.selected_model or not st.session_state.fitted_models:
            st.warning("No model in session yet — run models in the Run Models step first, "
                       "or switch to uploading a saved model above.")
            st.stop()
        pipeline   = st.session_state.fitted_models[st.session_state.selected_model]
        resp       = st.session_state.response
        preds      = st.session_state.predictors
        pred_num   = st.session_state.pred_num_cols
        pred_cat   = st.session_state.pred_cat_cols
        task       = st.session_state.task
        model_name = st.session_state.selected_model
        le         = st.session_state.label_encoder

    if pipeline is None:
        st.stop()

    st.divider()
    st.write(f"Using **{model_name}** to predict **{resp}**")
    if pred_num:
        st.caption("Numeric sliders are clamped to training min/max to prevent extrapolation.")

    # ── Linear equation expander (linear models only) ─────────────────────────
    linear_model_names = ("Linear Regression", "Ridge Regression", "Lasso Regression",
                          "Logistic Regression", "Ridge LogReg (C=0.1)")
    if any(lm in model_name for lm in linear_model_names):
        with st.expander("📐 Show model equation"):
            try:
                # enc_config may come from session or loaded model
                _enc_cfg = enc_config if "enc_config" in dir() else \
                           st.session_state.get("cat_encoding_config", {})
                eq = build_equation(pipeline, pred_num, pred_cat, _enc_cfg, resp, le=le)
                if eq:
                    st.markdown(eq)
                    if task == "classification" and le is not None and len(le.classes_) > 2:
                        st.caption(
                            "For multiclass logistic regression one equation is shown per class. "
                            "Each equation gives the **log-odds** of that class — higher value means "
                            "the model is more confident in predicting that class. "
                            "The class with the highest log-odds wins the prediction."
                        )
                    st.caption(
                        "Coefficients are in original (unscaled) units. "
                        "Terms are sorted largest → smallest absolute effect. "
                        "Nominal category terms show the additive effect of that "
                        "specific category relative to the model baseline."
                    )
                    if task == "regression":
                        st.caption(
                            "💡 Tip: check that the signs make physical sense for your process — "
                            "unexpected positive/negative coefficients can reveal data quality issues "
                            "or confounded variables."
                        )
                else:
                    st.info("Equation extraction not available for this model type.")
            except Exception as e:
                st.warning(f"Could not extract equation: {e}")

    input_vals = {}
    cols_ui = st.columns(2)
    col_idx = 0

    # Pull training ranges from the loaded df if available,
    # otherwise fall back to the OrdinalEncoder categories / a manual text input.
    for pred_col in preds:
        with cols_ui[col_idx % 2]:
            if pred_col in pred_num:
                if df is not None and pred_col in df.columns:
                    col_data = df[pred_col].dropna()
                    lo, hi = float(col_data.min()), float(col_data.max())
                    mid = float(col_data.mean())
                else:
                    # No training data — let the user type a value
                    val = st.number_input(
                        f"**{pred_col}** (numeric)",
                        value=0.0,
                        key=f"pred_input_{pred_col}",
                    )
                    input_vals[pred_col] = val
                    col_idx += 1
                    continue
                span = hi - lo
                if span == 0:       step_size = 0.001
                elif span > 1000:   step_size = round(span / 200, 1)
                elif span > 100:    step_size = round(span / 200, 2)
                else:               step_size = round(span / 200, 4)
                val = st.slider(
                    f"**{pred_col}** (numeric)  `[{lo:.4g} – {hi:.4g}]`",
                    min_value=lo, max_value=hi, value=mid, step=step_size,
                    key=f"pred_input_{pred_col}",
                )
                input_vals[pred_col] = val
            else:
                # Categorical — prefer live df, fall back to encoder categories
                if df is not None and pred_col in df.columns:
                    known_cats = sorted(df[pred_col].dropna().astype(str).unique().tolist())
                else:
                    # Try to recover categories from the OrdinalEncoder inside the pipeline
                    try:
                        pre_step = pipeline.named_steps["pre"]
                        cat_transformer = dict(pre_step.transformers_)["cat"]
                        cat_feat_names = pre_step.transformers_[
                            [t[0] for t in pre_step.transformers_].index("cat")][2]
                        col_pos = list(cat_feat_names).index(pred_col)
                        known_cats = sorted([str(c) for c in cat_transformer.categories_[col_pos]])
                    except Exception:
                        known_cats = []

                if known_cats:
                    val = st.selectbox(
                        f"**{pred_col}** (categorical)",
                        options=known_cats,
                        key=f"pred_input_{pred_col}",
                    )
                else:
                    val = st.text_input(
                        f"**{pred_col}** (categorical — type a value)",
                        key=f"pred_input_{pred_col}",
                    )
                input_vals[pred_col] = val
        col_idx += 1

    st.divider()
    if st.button("▶ Predict", type="primary"):
        input_df = pd.DataFrame([input_vals])
        # Ensure categorical columns stay as strings (matching training)
        for c in pred_cat:
            if c in input_df.columns:
                input_df[c] = input_df[c].astype(str)
        st.session_state["last_input_df"] = input_df   # persist for SHAP expander
        try:
            if task == "regression":
                pred_val = pipeline.predict(input_df)[0]
                st.markdown(f"""
                <div class="predict-result">
                  <div style="font-size:0.8rem;color:#555;text-transform:uppercase;letter-spacing:0.07em">Predicted {resp}</div>
                  <div style="font-size:2.6rem;font-weight:700;color:#1a73e8;margin:4px 0">{pred_val:.4g}</div>
                  <div style="font-size:0.85rem;color:#666">Model: {model_name}</div>
                </div>""", unsafe_allow_html=True)
            else:
                pred_enc = pipeline.predict(input_df)[0]
                pred_class = le.inverse_transform([pred_enc])[0]
                proba = pipeline.predict_proba(input_df)[0]
                st.markdown(f"""
                <div class="predict-result">
                  <div style="font-size:0.8rem;color:#555;text-transform:uppercase;letter-spacing:0.07em">Predicted class — {resp}</div>
                  <div style="font-size:2.6rem;font-weight:700;color:#1a73e8;margin:4px 0">{pred_class}</div>
                  <div style="font-size:0.85rem;color:#66">Model: {model_name}</div>
                </div>""", unsafe_allow_html=True)
                proba_df = pd.DataFrame({
                    "Class": le.inverse_transform(range(len(le.classes_))),
                    "Probability": [f"{p:.1%}" for p in proba],
                    "Bar": proba,
                })
                st.write("**Class probabilities:**")
                st.dataframe(proba_df[["Class", "Probability"]], hide_index=True, use_container_width=False)
        except Exception as e:
            st.error(f"Prediction error: {e}")

    # ── SHAP waterfall for this prediction ────────────────────────────────────
    last_input = st.session_state.get("last_input_df")
    if last_input is not None:
        est_name_p = type(pipeline.named_steps["m"]).__name__
        is_svm_p   = est_name_p in ("SVC", "SVR")
        wf_label   = (
            "🔍 Explain this prediction (SHAP)  ⚠️ SVM: this may take several minutes"
            if is_svm_p else
            "🔍 Explain this prediction (SHAP)"
        )
        with st.expander(wf_label):
            try:
                X_t_single, feat_names_single = get_transformed_data_and_names(
                    pipeline, last_input)
                class_names_p = le.classes_.tolist() if le is not None else []

                with st.spinner("Computing SHAP values..."):
                    # Background dataset for expected value — stratified sample
                    if df is not None:
                        X_bg_raw = df[preds].dropna()
                        y_bg_raw = df.loc[X_bg_raw.index, resp]
                        X_bg_raw = cast_cat_cols(X_bg_raw, pred_cat)
                        X_bg_s, _ = stratified_sample(
                            X_bg_raw, y_bg_raw, 100, task)
                        X_bg_t, _ = get_transformed_data_and_names(pipeline, X_bg_s)
                    else:
                        X_bg_t = X_t_single

                    explainer_p, exp_type_p = build_shap_explainer(
                        pipeline, X_bg_t, task)

                    if exp_type_p == "tree":
                        sv_single = explainer_p.shap_values(X_t_single)
                        base_val  = explainer_p.expected_value
                    elif exp_type_p == "linear":
                        sv_single = explainer_p.shap_values(X_t_single)
                        base_val  = explainer_p.expected_value
                    else:
                        sv_single = explainer_p.shap_values(X_t_single, nsamples=100)
                        base_val  = explainer_p.expected_value

                # ── Normalise sv_single and base_val for all cases ────────────
                # Tree multiclass:  sv_single = list of (1, n_feat) arrays
                #                   base_val  = list or 1-D array of floats
                # Tree binary/reg:  sv_single = (1, n_feat) array
                #                   base_val  = scalar or 1-element array
                # Linear:           same as tree binary/reg
                # Kernel multiclass: sv_single = (1, n_feat, n_classes) or list

                def _to_sv_list(sv, bv):
                    """
                    Return list of (sv_1d, base_float) tuples, one per class
                    (or one entry for regression/binary).
                    """
                    pairs = []
                    if isinstance(sv, list):
                        # One array per class
                        bv_arr = np.atleast_1d(np.array(bv, dtype=float))
                        for i, sv_i in enumerate(sv):
                            sv_flat = np.array(sv_i).flatten()
                            bv_i = float(bv_arr[i]) if i < len(bv_arr) else float(bv_arr[0])
                            pairs.append((sv_flat, bv_i))
                    elif isinstance(sv, np.ndarray) and sv.ndim == 3:
                        # (1, n_feat, n_classes)
                        bv_arr = np.atleast_1d(np.array(bv, dtype=float))
                        for i in range(sv.shape[2]):
                            sv_flat = sv[0, :, i].flatten()
                            bv_i = float(bv_arr[i]) if i < len(bv_arr) else float(bv_arr[0])
                            pairs.append((sv_flat, bv_i))
                    else:
                        # Regression / binary — single array
                        sv_flat = np.array(sv).flatten()
                        bv_scalar = float(np.atleast_1d(np.array(bv, dtype=float))[0])
                        pairs.append((sv_flat, bv_scalar))
                    return pairs

                sv_pairs = _to_sv_list(sv_single, base_val)

                # ── Minority-first reordering ─────────────────────────────────
                if len(sv_pairs) > 1:
                    minority_idx_wf = st.session_state.get("minority_class_idx")
                    if minority_idx_wf is None:
                        # Fallback: highest mean absolute SHAP
                        minority_idx_wf = int(np.argmax([np.abs(s).mean() for s, _ in sv_pairs]))
                    minority_idx_wf = int(minority_idx_wf) % len(sv_pairs)
                    if minority_idx_wf != 0:
                        sv_pairs = [sv_pairs[minority_idx_wf]] + \
                                   [p for i, p in enumerate(sv_pairs) if i != minority_idx_wf]
                        if class_names_p and len(class_names_p) == len(sv_pairs):
                            class_names_p = [class_names_p[minority_idx_wf]] + \
                                            [c for i, c in enumerate(class_names_p) if i != minority_idx_wf]

                if len(sv_pairs) > 1:
                    # Multiclass — one waterfall per class, minority first
                    for cls_i, (sv_row, bv) in enumerate(sv_pairs):
                        cls_name = (class_names_p[cls_i]
                                    if cls_i < len(class_names_p) else str(cls_i))
                        fig_wf = shap_waterfall_plot(
                            sv_row, bv, feat_names_single, resp,
                            pipeline=pipeline,
                            class_label=f" — {cls_name}")
                        st.pyplot(fig_wf, use_container_width=True)
                else:
                    sv_row, bv = sv_pairs[0]
                    fig_wf = shap_waterfall_plot(
                        sv_row, bv, feat_names_single, resp,
                        pipeline=pipeline)
                    st.pyplot(fig_wf, use_container_width=True)

                st.caption(
                    "Red bars push the prediction **above** the baseline average. "
                    "Blue bars push it **below**. "
                    "The dashed line is the baseline (average prediction across training data) "
                    "and the solid blue line is this specific prediction."
                )
            except Exception as e:
                st.error(f"SHAP waterfall failed: {e}")

    st.divider()
    st.subheader("Batch prediction")
    st.write("Upload a CSV with the same predictor columns to score an entire dataset.")
    batch_file = st.file_uploader("Upload batch CSV", type=["csv"], key="batch_upload")
    if batch_file:
        try:
            batch_df = pd.read_csv(batch_file)
            missing_cols = [p for p in preds if p not in batch_df.columns]
            if missing_cols:
                st.error(f"Batch file missing columns: {missing_cols}")
            else:
                # Clamp numeric columns if training df is available
                for p in pred_num:
                    if df is not None and p in df.columns:
                        lo, hi = float(df[p].min()), float(df[p].max())
                        n_clipped = ((batch_df[p] < lo) | (batch_df[p] > hi)).sum()
                        if n_clipped > 0:
                            st.warning(f"**{p}**: {n_clipped} row(s) outside training range — clamped")
                        batch_df[p] = batch_df[p].clip(lo, hi)
                for p in pred_cat:
                    batch_df[p] = batch_df[p].astype(str)

                preds_enc = pipeline.predict(batch_df[preds])
                if task == "classification":
                    batch_df[f"predicted_{resp}"] = le.inverse_transform(preds_enc)
                    proba_out = pipeline.predict_proba(batch_df[preds])
                    for j, cls in enumerate(le.classes_):
                        batch_df[f"prob_{cls}"] = proba_out[:, j].round(4)
                else:
                    batch_df[f"predicted_{resp}"] = preds_enc

                st.success(f"Predicted {len(batch_df)} rows.")
                st.dataframe(batch_df.head(20), use_container_width=True)
                csv_out = batch_df.to_csv(index=False).encode()
                st.download_button("⬇ Download predictions CSV", data=csv_out,
                                   file_name=f"predictions_{resp}.csv", mime="text/csv")
        except Exception as e:
            st.error(f"Batch prediction error: {e}")
