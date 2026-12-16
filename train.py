"""Telecom customer churn analysis.

Author: Elliot Cassem

Predict which customers will leave, using IBM's public Telco Customer Churn
sample. The script checks the bundled CSV (or downloads it), compares logistic
regression, random forest, and gradient boosting against a majority-class
baseline, and writes metrics.json plus the charts referenced in the README.

Run from the repository root:

    python train.py
"""

from __future__ import annotations

import hashlib
import json
import urllib.request
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import (
    StratifiedKFold,
    cross_val_predict,
    cross_val_score,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "Telco-Customer-Churn.csv"
FIGURES = ROOT / "figures"
METRICS_PATH = ROOT / "metrics.json"
SUMMARY_CHART = ROOT / "charts.png"

DATA_URL = (
    "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/"
    "master/data/Telco-Customer-Churn.csv"
)
DATA_SHA256 = "16320c9c1ec72448db59aa0a26a0b95401046bef5d02fd3aeb906448e3055e91"

RANDOM_STATE = 42
TEST_SIZE = 0.2
CV_FOLDS = 5
PERMUTATION_REPEATS = 20

NUMERIC = ["tenure", "MonthlyCharges", "TotalCharges"]
BINARY = ["SeniorCitizen"]
CATEGORICAL = [
    "gender",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
]
FEATURES = NUMERIC + BINARY + CATEGORICAL

TENURE_BINS = [-0.01, 12, 24, 48, 72]
TENURE_LABELS = ["0-12 months", "13-24 months", "25-48 months", "49-72 months"]

TEAL = "#0f6e6e"
CORAL = "#c4513c"
NAVY = "#1d4e89"
SLATE = "#334155"
MODEL_COLORS = {
    "logistic_regression": NAVY,
    "random_forest": TEAL,
    "gradient_boosting": CORAL,
}
MODEL_LABELS = {
    "logistic_regression": "Logistic regression",
    "random_forest": "Random forest",
    "gradient_boosting": "Gradient boosting",
}


def r4(value: float) -> float:
    rounded = round(float(value), 4)
    return 0.0 if rounded == 0 else rounded


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def ensure_data() -> Path:
    """Use the bundled CSV, or download IBM's copy when it is absent."""
    DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    if not DATA_PATH.exists():
        print(f"Downloading {DATA_URL}")
        urllib.request.urlretrieve(DATA_URL, DATA_PATH)
    digest = file_sha256(DATA_PATH)
    if digest != DATA_SHA256:
        raise SystemExit(
            f"Refusing to train: SHA-256 of {DATA_PATH} is {digest}, "
            f"expected {DATA_SHA256}."
        )
    return DATA_PATH


def load_raw() -> pd.DataFrame:
    raw = pd.read_csv(ensure_data())
    expected = {
        "customerID",
        "gender",
        "SeniorCitizen",
        "Partner",
        "Dependents",
        "tenure",
        "PhoneService",
        "MultipleLines",
        "InternetService",
        "OnlineSecurity",
        "OnlineBackup",
        "DeviceProtection",
        "TechSupport",
        "StreamingTV",
        "StreamingMovies",
        "Contract",
        "PaperlessBilling",
        "PaymentMethod",
        "MonthlyCharges",
        "TotalCharges",
        "Churn",
    }
    missing = expected.difference(raw.columns)
    if missing:
        raise SystemExit(f"Dataset is missing columns: {sorted(missing)}")
    return raw


def prepare(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Clean billing blanks and attach the binary target. The CSV is not rewritten."""
    df = raw.copy()
    total = pd.to_numeric(df["TotalCharges"], errors="coerce")
    blank = total.isna()
    cleaning = {
        "blank_total_charges": int(blank.sum()),
        "blank_total_charges_tenure_zero": int((blank & (df["tenure"] == 0)).sum()),
        "blank_total_charges_churn_yes": int((blank & (df["Churn"] == "Yes")).sum()),
        "blank_total_charges_treatment": (
            "TotalCharges is stored as text. 11 new accounts have a blank bill "
            "and tenure 0. Those blanks are filled with 0 because no charge has "
            "been billed yet. Rows are kept."
        ),
    }
    df["TotalCharges"] = total.fillna(0.0)
    df["churn"] = (df["Churn"] == "Yes").astype(int)
    df["tenure_band"] = pd.cut(
        df["tenure"], bins=TENURE_BINS, labels=TENURE_LABELS
    )
    df["senior_label"] = df["SeniorCitizen"].map({0: "Not senior", 1: "Senior"})
    if int(df["tenure_band"].isna().sum()) != 0:
        raise SystemExit("Tenure bands left some customers unassigned.")
    return df, cleaning


def rate_by(df: pd.DataFrame, column: str, order: list[str]) -> list[dict]:
    rows = []
    for level in order:
        part = df.loc[df[column].astype(str) == level]
        n = int(len(part))
        churned = int(part["churn"].sum()) if n else 0
        rows.append(
            {
                "level": level,
                "n": n,
                "churned": churned,
                "churn_rate": r4(churned / n) if n else None,
            }
        )
    return rows


def descriptive_statistics(df: pd.DataFrame) -> dict:
    profile = {}
    for label, flag in (("stayed", 0), ("churned", 1)):
        part = df.loc[df["churn"] == flag]
        profile[label] = {
            "n": int(len(part)),
            "tenure_mean": round(float(part["tenure"].mean()), 2),
            "tenure_median": round(float(part["tenure"].median()), 2),
            "monthly_charges_mean": round(float(part["MonthlyCharges"].mean()), 2),
            "monthly_charges_median": round(float(part["MonthlyCharges"].median()), 2),
        }

    internet_support = []
    for internet in ["Fiber optic", "DSL", "No"]:
        for support in ["No", "Yes", "No internet service"]:
            part = df.loc[
                (df["InternetService"] == internet) & (df["TechSupport"] == support)
            ]
            n = int(len(part))
            if n == 0:
                continue
            churned = int(part["churn"].sum())
            internet_support.append(
                {
                    "internet_service": internet,
                    "tech_support": support,
                    "n": n,
                    "churned": churned,
                    "churn_rate": r4(churned / n),
                }
            )

    profile_mask = (
        (df["Contract"] == "Month-to-month")
        & (df["InternetService"] == "Fiber optic")
        & (df["TechSupport"] == "No")
    )
    profile_n = int(profile_mask.sum())
    profile_churned = int(df.loc[profile_mask, "churn"].sum())

    return {
        "by_contract": rate_by(
            df, "Contract", ["Month-to-month", "One year", "Two year"]
        ),
        "by_tenure_band": rate_by(df, "tenure_band", TENURE_LABELS),
        "by_internet_service": rate_by(
            df, "InternetService", ["Fiber optic", "DSL", "No"]
        ),
        "by_tech_support": rate_by(
            df, "TechSupport", ["No", "Yes", "No internet service"]
        ),
        "by_payment_method": rate_by(
            df,
            "PaymentMethod",
            [
                "Electronic check",
                "Mailed check",
                "Bank transfer (automatic)",
                "Credit card (automatic)",
            ],
        ),
        "by_paperless_billing": rate_by(df, "PaperlessBilling", ["Yes", "No"]),
        "by_senior": rate_by(df, "senior_label", ["Senior", "Not senior"]),
        "by_gender": rate_by(df, "gender", ["Female", "Male"]),
        "by_partner": rate_by(df, "Partner", ["No", "Yes"]),
        "by_dependents": rate_by(df, "Dependents", ["No", "Yes"]),
        "internet_by_tech_support": internet_support,
        "month_to_month_fiber_without_tech_support": {
            "definition": (
                "Contract = Month-to-month, InternetService = Fiber optic, "
                "TechSupport = No"
            ),
            "n": profile_n,
            "churned": profile_churned,
            "churn_rate": r4(profile_churned / profile_n),
        },
        "tenure_and_charges_by_churn": profile,
    }


def make_preprocessor(drop_first: bool) -> ColumnTransformer:
    categorical = OneHotEncoder(
        drop="first" if drop_first else None,
        handle_unknown="error" if drop_first else "ignore",
        sparse_output=False,
    )
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC),
            ("bin", "passthrough", BINARY),
            ("cat", categorical, CATEGORICAL),
        ]
    )


def base_estimators() -> dict:
    return {
        "logistic_regression": LogisticRegression(
            C=1.0,
            class_weight="balanced",
            max_iter=2000,
            solver="lbfgs",
            random_state=RANDOM_STATE,
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=300,
            max_depth=8,
            min_samples_leaf=5,
            class_weight="balanced_subsample",
            random_state=RANDOM_STATE,
            n_jobs=1,
        ),
        "gradient_boosting": HistGradientBoostingClassifier(
            learning_rate=0.1,
            max_iter=200,
            max_depth=3,
            min_samples_leaf=20,
            l2_regularization=0.1,
            early_stopping=False,
            class_weight="balanced",
            random_state=RANDOM_STATE,
        ),
    }


def grids() -> dict[str, list[dict]]:
    """Short grids fixed before looking at the test set."""
    return {
        "logistic_regression": [
            {"clf__C": 0.1},
            {"clf__C": 1.0},
            {"clf__C": 3.0},
        ],
        "random_forest": [
            {"clf__max_depth": 8},
            {"clf__max_depth": 16},
            {"clf__max_depth": None},
        ],
        "gradient_boosting": [
            {"clf__max_depth": 3, "clf__learning_rate": 0.05},
            {"clf__max_depth": 3, "clf__learning_rate": 0.1},
            {"clf__max_depth": 5, "clf__learning_rate": 0.05},
            {"clf__max_depth": 5, "clf__learning_rate": 0.1},
        ],
    }


def build_pipeline(name: str, drop_first: bool = False) -> Pipeline:
    return Pipeline(
        steps=[
            ("prep", make_preprocessor(drop_first=drop_first)),
            ("clf", base_estimators()[name]),
        ]
    )


def cv_roc_auc(pipe: Pipeline, x: pd.DataFrame, y: pd.Series, cv: StratifiedKFold):
    scores = cross_val_score(pipe, x, y, cv=cv, scoring="roc_auc", n_jobs=1)
    return (
        float(scores.mean()),
        float(np.std(scores, ddof=1)),
        [r4(score) for score in scores],
    )


def choose_threshold(y_true: np.ndarray, proba: np.ndarray) -> dict:
    """Pick an operating point from training out-of-fold scores only."""
    best = None
    for threshold in np.linspace(0.05, 0.95, 91):
        threshold = round(float(threshold), 2)
        predicted = (proba >= threshold).astype(int)
        f1 = float(f1_score(y_true, predicted, zero_division=0))
        recall = float(recall_score(y_true, predicted, zero_division=0))
        # Higher F1 wins. Ties go to higher recall, then to the lower threshold.
        rank = (f1, recall, -threshold)
        if best is None or rank > best["rank"]:
            best = {"rank": rank, "threshold": threshold, "oof_f1": r4(f1)}
    return {"threshold": best["threshold"], "oof_f1": best["oof_f1"]}


def score_split(y_true, proba, threshold: float) -> dict:
    predicted = (np.asarray(proba) >= threshold).astype(int)
    matrix = confusion_matrix(y_true, predicted, labels=[0, 1])
    tn, fp, fn, tp = (int(value) for value in matrix.ravel())
    return {
        "threshold": threshold,
        "precision": r4(precision_score(y_true, predicted, zero_division=0)),
        "recall": r4(recall_score(y_true, predicted, zero_division=0)),
        "f1": r4(f1_score(y_true, predicted, zero_division=0)),
        "roc_auc": r4(roc_auc_score(y_true, proba)),
        "accuracy": r4(accuracy_score(y_true, predicted)),
        "confusion_matrix": {
            "labels": ["stayed", "churned"],
            "order": "[[tn, fp], [fn, tp]]",
            "matrix": [[tn, fp], [fn, tp]],
            "tn": tn,
            "fp": fp,
            "fn": fn,
            "tp": tp,
        },
    }


def public_params(params: dict) -> dict:
    cleaned = {}
    for key, value in params.items():
        name = key.split("__", 1)[1]
        cleaned[name] = value
    return cleaned


def fit_models(x_train, x_test, y_train, y_test) -> tuple[dict, str, dict, Pipeline]:
    cv = StratifiedKFold(
        n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE
    )
    y_train_arr = np.asarray(y_train)
    results = {}
    fitted = {}
    test_proba = {}
    family_rank = {}

    for name, grid in grids().items():
        leader = None
        grid_rows = []
        for index, params in enumerate(grid):
            pipe = build_pipeline(name)
            pipe.set_params(**params)
            mean, std, folds = cv_roc_auc(pipe, x_train, y_train, cv)
            row = {
                "params": public_params(params),
                "cv_roc_auc_mean": r4(mean),
                "cv_roc_auc_std": r4(std),
                "cv_roc_auc_folds": folds,
            }
            grid_rows.append(row)
            rank = (mean, -std, -index)
            if leader is None or rank > leader["rank"]:
                leader = {
                    "rank": rank,
                    "params": params,
                    "row": row,
                    "mean": mean,
                    "std": std,
                }

        chosen = build_pipeline(name)
        chosen.set_params(**leader["params"])
        oof = cross_val_predict(
            chosen, x_train, y_train, cv=cv, method="predict_proba", n_jobs=1
        )[:, 1]
        operating = choose_threshold(y_train_arr, oof)
        chosen.fit(x_train, y_train)
        classifier = chosen.named_steps["clf"]
        if isinstance(classifier, LogisticRegression):
            n_iter = int(np.max(classifier.n_iter_))
            if n_iter >= classifier.max_iter:
                raise RuntimeError("Logistic regression did not converge.")
        else:
            n_iter = None

        train_proba = chosen.predict_proba(x_train)[:, 1]
        held_out = chosen.predict_proba(x_test)[:, 1]
        test_metrics = score_split(y_test, held_out, operating["threshold"])
        default_metrics = score_split(y_test, held_out, 0.5)
        results[name] = {
            "label": MODEL_LABELS[name],
            "chosen_params": public_params(leader["params"]),
            "grid": grid_rows,
            "cv_roc_auc_mean": leader["row"]["cv_roc_auc_mean"],
            "cv_roc_auc_std": leader["row"]["cv_roc_auc_std"],
            "cv_roc_auc_folds": leader["row"]["cv_roc_auc_folds"],
            "threshold": operating["threshold"],
            "oof_f1": operating["oof_f1"],
            "train_roc_auc": r4(roc_auc_score(y_train, train_proba)),
            "n_iter": n_iter,
            "test": test_metrics,
            "test_at_threshold_0_5": default_metrics,
        }
        fitted[name] = chosen
        test_proba[name] = held_out
        family_rank[name] = (leader["mean"], -leader["std"])
        print(
            f"{name}: cv ROC-AUC {leader['row']['cv_roc_auc_mean']:.4f} "
            f"threshold {operating['threshold']:.2f} "
            f"test F1 {test_metrics['f1']:.4f} "
            f"test ROC-AUC {test_metrics['roc_auc']:.4f}"
        )

    selected = max(family_rank, key=family_rank.get)
    return results, selected, test_proba, fitted[selected]


def permutation_rows(model: Pipeline, x_test, y_test) -> list[dict]:
    importance = permutation_importance(
        model,
        x_test,
        y_test,
        scoring="roc_auc",
        n_repeats=PERMUTATION_REPEATS,
        random_state=RANDOM_STATE,
        n_jobs=1,
    )
    rows = [
        {
            "feature": column,
            "mean_roc_auc_drop": r4(mean),
            "std": r4(std),
        }
        for column, mean, std in zip(
            x_test.columns, importance.importances_mean, importance.importances_std
        )
    ]
    rows.sort(key=lambda row: (-row["mean_roc_auc_drop"], row["feature"]))
    return rows


def split_encoded_name(encoded: str, references: dict[str, str]) -> tuple[str, str]:
    for feature, _reference in references.items():
        prefix = feature + "_"
        if encoded.startswith(prefix):
            return feature, encoded[len(prefix) :]
    raise KeyError(encoded)


def logistic_coefficients(x_train, y_train, chosen_c: float) -> dict:
    """Reference-coded logistic model, for odds ratios of the evaluated C."""
    pipe = build_pipeline("logistic_regression", drop_first=True)
    pipe.set_params(clf__C=chosen_c)
    pipe.fit(x_train, y_train)
    classifier = pipe.named_steps["clf"]
    if int(np.max(classifier.n_iter_)) >= classifier.max_iter:
        raise RuntimeError("Interpretability logistic model did not converge.")

    preprocessor = pipe.named_steps["prep"]
    encoder = preprocessor.named_transformers_["cat"]
    references = {
        str(feature): str(categories[int(drop_index)])
        for feature, categories, drop_index in zip(
            encoder.feature_names_in_, encoder.categories_, encoder.drop_idx_
        )
    }
    scaler = preprocessor.named_transformers_["num"]
    scales = {
        feature: {
            "training_mean": r4(mean),
            "training_standard_deviation": r4(scale),
        }
        for feature, mean, scale in zip(NUMERIC, scaler.mean_, scaler.scale_)
    }

    rows = []
    for name, coef in zip(preprocessor.get_feature_names_out(), classifier.coef_.ravel()):
        coef = float(coef)
        if name.startswith("num__"):
            feature = name.split("__", 1)[1]
            scale = scales[feature]["training_standard_deviation"]
            display = feature
            unit = (
                f"per +1 training-set standard deviation "
                f"({scale:.4f} {feature} units)"
            )
        elif name.startswith("bin__"):
            feature = name.split("__", 1)[1]
            display = "SeniorCitizen = 1"
            unit = "versus SeniorCitizen = 0"
        else:
            feature, level = split_encoded_name(name.split("__", 1)[1], references)
            display = f"{feature} = {level}"
            unit = f"versus {feature} = {references[feature]}"
        rows.append(
            {
                "feature": display,
                "source_column": feature,
                "coefficient": r4(coef),
                "odds_ratio": r4(np.exp(coef)),
                "unit": unit,
            }
        )
    rows.sort(key=lambda row: (-abs(row["coefficient"]), row["feature"]))
    held_out_note = {
        "C": chosen_c,
        "class_weight": "balanced",
        "reference_categories": references,
        "numeric_scaling": scales,
        "coefficients": rows,
    }
    return held_out_note


def baseline_metrics(y_test) -> dict:
    proba = np.zeros(len(y_test))
    metrics = score_split(y_test, proba, 0.5)
    metrics["rule"] = "Predict stayed for every customer."
    return metrics


def style_axis(ax) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", color="#e2e8f0", zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(colors=SLATE)
    ax.yaxis.label.set_color(SLATE)
    ax.xaxis.label.set_color(SLATE)
    ax.title.set_color(SLATE)


def save_rate_bars(rows: list[dict], title: str, xlabel: str, path: Path) -> None:
    labels = [row["level"] for row in rows]
    rates = [100 * row["churned"] / row["n"] for row in rows]
    fig, ax = plt.subplots(figsize=(8.2, 4.6))
    bars = ax.bar(labels, rates, color=TEAL, zorder=2)
    ax.set_ylabel("Churn rate (%)")
    ax.set_xlabel(xlabel)
    ax.set_title(title)
    ax.set_ylim(0, max(rates) * 1.28 if rates else 1)
    for bar, row, rate in zip(bars, rows, rates):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + max(rates) * 0.03,
            f"{rate:.1f}%\nn={row['n']}",
            ha="center",
            va="bottom",
            fontsize=9,
            color=SLATE,
        )
    style_axis(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def save_service_chart(df: pd.DataFrame, path: Path) -> None:
    internet = descriptive_statistics(df)["by_internet_service"]
    wired = df.loc[df["InternetService"].isin(["Fiber optic", "DSL"])]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.6))

    labels = [row["level"] for row in internet]
    rates = [100 * row["churned"] / row["n"] for row in internet]
    bars = axes[0].bar(labels, rates, color=TEAL, zorder=2)
    axes[0].set_title("Churn rate by internet service")
    axes[0].set_ylabel("Churn rate (%)")
    axes[0].set_ylim(0, max(rates) * 1.3)
    for bar, row, rate in zip(bars, internet, rates):
        axes[0].text(
            bar.get_x() + bar.get_width() / 2,
            rate + max(rates) * 0.03,
            f"{rate:.1f}%\nn={row['n']}",
            ha="center",
            va="bottom",
            fontsize=8,
            color=SLATE,
        )

    services = ["Fiber optic", "DSL"]
    x = np.arange(len(services))
    width = 0.36
    for offset, support, color in ((-width / 2, "No", CORAL), (width / 2, "Yes", TEAL)):
        rates = []
        counts = []
        for service in services:
            part = wired.loc[
                (wired["InternetService"] == service) & (wired["TechSupport"] == support)
            ]
            counts.append(int(len(part)))
            rates.append(100 * part["churn"].mean())
        bars = axes[1].bar(x + offset, rates, width=width, color=color, label=f"Tech support {support}", zorder=2)
        for bar, rate, count in zip(bars, rates, counts):
            axes[1].text(
                bar.get_x() + bar.get_width() / 2,
                rate + 1.2,
                f"{rate:.1f}%\nn={count}",
                ha="center",
                va="bottom",
                fontsize=8,
                color=SLATE,
            )
    axes[1].set_xticks(x, services)
    axes[1].set_title("Tech support among internet customers")
    axes[1].set_ylabel("Churn rate (%)")
    axes[1].set_ylim(0, 70)
    axes[1].legend(frameon=False)
    for ax in axes:
        style_axis(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def save_roc_chart(y_test, test_proba: dict, results: dict, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 6.0))
    for name, proba in test_proba.items():
        fpr, tpr, _ = roc_curve(y_test, proba)
        auc = results[name]["test"]["roc_auc"]
        ax.plot(
            fpr,
            tpr,
            color=MODEL_COLORS[name],
            linewidth=2,
            label=f"{MODEL_LABELS[name]} ({auc:.4f})",
        )
    ax.plot([0, 1], [0, 1], linestyle="--", color="#94a3b8", label="Chance (0.5000)")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("Test-set ROC curves")
    ax.legend(frameon=False, loc="lower right")
    style_axis(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def save_confusion_chart(selected: str, results: dict, path: Path) -> None:
    matrix = np.array(results[selected]["test"]["confusion_matrix"]["matrix"])
    threshold = results[selected]["threshold"]
    fig, ax = plt.subplots(figsize=(5.6, 4.8))
    image = ax.imshow(matrix, cmap="Blues")
    ax.set_xticks([0, 1], ["Predicted stay", "Predicted churn"])
    ax.set_yticks([0, 1], ["Stayed", "Churned"])
    ax.set_title(f"{MODEL_LABELS[selected]} at threshold {threshold:.2f}")
    for row in range(2):
        for col in range(2):
            ax.text(
                col,
                row,
                f"{matrix[row, col]}",
                ha="center",
                va="center",
                color="white" if matrix[row, col] > matrix.max() / 2 else SLATE,
                fontsize=14,
            )
    ax.figure.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def save_importance_chart(rows: list[dict], selected: str, path: Path) -> None:
    top = list(reversed(rows[:10]))
    fig, ax = plt.subplots(figsize=(8.2, 5.2))
    y_pos = np.arange(len(top))
    means = [row["mean_roc_auc_drop"] for row in top]
    stds = [row["std"] for row in top]
    ax.barh(y_pos, means, xerr=stds, color=TEAL, zorder=2, capsize=3)
    ax.set_yticks(y_pos, [row["feature"] for row in top])
    ax.set_xlabel("Mean drop in test ROC-AUC")
    ax.set_title(f"Features the {MODEL_LABELS[selected].lower()} model uses")
    style_axis(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def save_summary(
    contract_rows: list[dict],
    tenure_rows: list[dict],
    y_test,
    test_proba: dict,
    results: dict,
    importance_rows: list[dict],
    selected: str,
    path: Path,
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    panels = (
        (axes[0, 0], contract_rows, "Churn rate by contract"),
        (axes[0, 1], tenure_rows, "Churn rate by tenure"),
    )
    for ax, rows, title in panels:
        labels = [row["level"].replace(" months", "") for row in rows]
        rates = [100 * row["churned"] / row["n"] for row in rows]
        ax.bar(labels, rates, color=TEAL, zorder=2)
        ax.set_ylabel("Churn rate (%)")
        ax.set_title(title)
        ax.set_ylim(0, max(rates) * 1.25)
        style_axis(ax)

    ax = axes[1, 0]
    for name, proba in test_proba.items():
        fpr, tpr, _ = roc_curve(y_test, proba)
        auc = results[name]["test"]["roc_auc"]
        ax.plot(fpr, tpr, color=MODEL_COLORS[name], label=f"{MODEL_LABELS[name]} {auc:.4f}")
    ax.plot([0, 1], [0, 1], linestyle="--", color="#94a3b8")
    ax.set_title("Test-set ROC")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.legend(frameon=False, fontsize=8)
    style_axis(ax)

    ax = axes[1, 1]
    top = list(reversed(importance_rows[:8]))
    ax.barh(
        np.arange(len(top)),
        [row["mean_roc_auc_drop"] for row in top],
        color=CORAL,
        zorder=2,
    )
    ax.set_yticks(np.arange(len(top)), [row["feature"] for row in top])
    ax.set_xlabel("Mean drop in test ROC-AUC")
    ax.set_title(f"{MODEL_LABELS[selected]} feature drivers")
    style_axis(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def run_analysis() -> dict:
    raw = load_raw()
    df, cleaning = prepare(raw)
    descriptive = descriptive_statistics(df)
    x = df[FEATURES]
    y = df["churn"]
    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )
    results, selected, test_proba, selected_model = fit_models(
        x_train, x_test, y_train, y_test
    )
    importance = permutation_rows(selected_model, x_test, y_test)
    coefficients = logistic_coefficients(
        x_train, y_train, results["logistic_regression"]["chosen_params"]["C"]
    )
    baseline = baseline_metrics(y_test)

    FIGURES.mkdir(parents=True, exist_ok=True)
    save_rate_bars(
        descriptive["by_contract"],
        "Churn rate by contract",
        "Contract",
        FIGURES / "churn_by_contract.png",
    )
    save_rate_bars(
        descriptive["by_tenure_band"],
        "Churn rate by tenure",
        "Tenure",
        FIGURES / "churn_by_tenure.png",
    )
    save_rate_bars(
        descriptive["by_payment_method"],
        "Churn rate by payment method",
        "Payment method",
        FIGURES / "churn_by_payment.png",
    )
    save_service_chart(df, FIGURES / "churn_by_service.png")
    save_roc_chart(y_test, test_proba, results, FIGURES / "roc_curves.png")
    save_confusion_chart(selected, results, FIGURES / "confusion_matrix.png")
    save_importance_chart(importance, selected, FIGURES / "feature_drivers.png")
    save_summary(
        descriptive["by_contract"],
        descriptive["by_tenure_band"],
        y_test,
        test_proba,
        results,
        importance,
        selected,
        SUMMARY_CHART,
    )

    churned = int(y.sum())
    metrics = {
        "author": "Elliot Cassem",
        "dataset": {
            "name": "IBM Telco Customer Churn",
            "description": (
                "Public sample of 7,043 customers from a fictional "
                "telecommunications company, published by IBM."
            ),
            "source_repository": "https://github.com/IBM/telco-customer-churn-on-icp4d",
            "source_url": DATA_URL,
            "license": "Apache-2.0",
            "sha256": DATA_SHA256,
            "rows_in_file": int(len(raw)),
            "columns_in_file": int(raw.shape[1]),
            "duplicate_customer_ids": int(raw["customerID"].duplicated().sum()),
            "positive_class": "Churn = Yes, the customer left within the last month",
            "churned": churned,
            "stayed": int((y == 0).sum()),
            "churn_rate": r4(churned / len(df)),
            "cleaning": cleaning,
        },
        "split": {
            "test_size": TEST_SIZE,
            "random_state": RANDOM_STATE,
            "stratified": True,
            "n_train": int(len(y_train)),
            "n_test": int(len(y_test)),
            "train_churned": int(y_train.sum()),
            "test_churned": int(y_test.sum()),
            "train_churn_rate": r4(float(y_train.mean())),
            "test_churn_rate": r4(float(y_test.mean())),
        },
        "protocol": {
            "cv_folds": CV_FOLDS,
            "cv_shuffle": True,
            "cv_random_state": RANDOM_STATE,
            "selection_metric": (
                "Highest mean ROC-AUC on stratified 5-fold cross-validation "
                "of the training set. Ties break toward the lower fold-score "
                "standard deviation."
            ),
            "threshold_rule": (
                "On out-of-fold training probabilities for the chosen settings, "
                "maximize F1 over thresholds 0.05 through 0.95 in steps of 0.01. "
                "Ties break toward higher recall, then toward the lower threshold."
            ),
            "class_weight": (
                "balanced for logistic regression and gradient boosting; "
                "balanced_subsample for random forest"
            ),
            "features": FEATURES,
            "excluded_columns": ["customerID", "Churn"],
            "permutation_importance": {
                "scoring": "roc_auc",
                "n_repeats": PERMUTATION_REPEATS,
                "random_state": RANDOM_STATE,
                "evaluated_on": "held-out test set, after the model was selected",
            },
        },
        "descriptive": descriptive,
        "baseline": baseline,
        "models": results,
        "selected_model": selected,
        "permutation_importance": importance,
        "logistic_regression_coefficients": coefficients,
    }
    METRICS_PATH.write_text(json.dumps(metrics, indent=2) + "\n")
    print(f"Selected model: {selected}")
    print(f"Wrote {METRICS_PATH}")
    return metrics


def main() -> None:
    run_analysis()


if __name__ == "__main__":
    main()
