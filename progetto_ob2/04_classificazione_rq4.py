"""
Fase 4 OB2: Valutazione dell'efficacia del bilanciamento in classificazione (RQ4).

Per ciascuno dei 5 dataset UCI, confronta 3 classificatori (LogisticRegression,
RandomForest, HistGradientBoosting) addestrati in 3 regimi sullo STESSO Test set reale:
  1. Originale sbilanciato
  2. Random Oversampling (baseline classica per confronto)
  3. Bilanciato con TabDiff (dati sintetici generati per la classe minoritaria)

Metriche sul Test set reale: Recall (minoritaria), Precision (minoritaria),
F1-score (minoritaria), Balanced Accuracy e ROC-AUC.

Uso da Anaconda Prompt:
    conda activate tabdiff_gpu
    cd C:\\SAD\\TabDiff\\progetto_ob2
    python 04_classificazione_rq4.py
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

BASE_DIR = Path(__file__).resolve().parent
SPLIT_DIR = BASE_DIR / "data_splits"
BAL_DIR = BASE_DIR / "data_balanced"
FIG_DIR = BASE_DIR / "figures" / "classification"
RES_DIR = BASE_DIR / "results"

FIG_DIR.mkdir(parents=True, exist_ok=True)
RES_DIR.mkdir(parents=True, exist_ok=True)
sns.set_theme(style="whitegrid", context="notebook")

DATASETS_META = {
    "adult": {"title": "Adult Income", "target": "income", "minority_label": ">50K"},
    "default": {"title": "Default Credit Card", "target": "default", "minority_label": "1"},
    "shoppers": {"title": "Online Shoppers", "target": "Revenue", "minority_label": "True"},
    "magic": {"title": "MAGIC Gamma", "target": "class", "minority_label": "h"},
    "bank": {"title": "Bank Marketing", "target": "y", "minority_label": "yes"},
}

KNOWN_CAT_COLS = {
    "default": ["SEX", "EDUCATION", "MARRIAGE", "PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6", "default"],
    "shoppers": ["Month", "OperatingSystems", "Browser", "Region", "TrafficType", "VisitorType", "Weekend", "Revenue"],
}


def enforce_dtypes(name: str, df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for c in KNOWN_CAT_COLS.get(name, []):
        if c in df.columns:
            df[c] = df[c].astype(str)
    target = DATASETS_META[name]["target"]
    if target in df.columns:
        df[target] = df[target].astype(str).str.strip()
    return df


def random_oversample(train_df: pd.DataFrame, target: str, minority_label: str, seed: int = 42) -> pd.DataFrame:
    min_df = train_df[train_df[target] == minority_label]
    maj_df = train_df[train_df[target] != minority_label]
    extra = min_df.sample(n=len(maj_df) - len(min_df), replace=True, random_state=seed)
    return pd.concat([train_df, extra], ignore_index=True).sample(frac=1.0, random_state=seed).reset_index(drop=True)


def build_models(num_cols: list, cat_cols: list) -> dict:
    pre_sparse = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=True), cat_cols),
        ],
        remainder="drop",
    )
    pre_dense = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
        ],
        remainder="drop",
    )
    return {
        "LogisticRegression": Pipeline([
            ("pre", pre_sparse),
            ("clf", LogisticRegression(max_iter=1000, random_state=42)),
        ]),
        "RandomForest": Pipeline([
            ("pre", pre_sparse),
            ("clf", RandomForestClassifier(n_estimators=200, max_depth=18, random_state=42, n_jobs=-1)),
        ]),
        "HistGradientBoosting": Pipeline([
            ("pre", pre_dense),
            ("clf", HistGradientBoostingClassifier(max_iter=200, random_state=42)),
        ]),
    }


def main():
    rows = []

    for name, meta in DATASETS_META.items():
        target = meta["target"]
        min_label = meta["minority_label"]

        train_path = SPLIT_DIR / f"{name}_train.csv"
        test_path = SPLIT_DIR / f"{name}_test.csv"
        bal_path = BAL_DIR / f"{name}_train_balanced.csv"
        if not bal_path.exists():
            print(f"[{name}] File bilanciato mancante ({bal_path}), salto.")
            continue

        train_orig = enforce_dtypes(name, pd.read_csv(train_path))
        test_df = enforce_dtypes(name, pd.read_csv(test_path))
        train_tabdiff = enforce_dtypes(name, pd.read_csv(bal_path))
        train_ros = random_oversample(train_orig, target, min_label)

        num_cols = [
            c for c in train_orig.columns
            if c != target and pd.api.types.is_numeric_dtype(train_orig[c]) and not pd.api.types.is_bool_dtype(train_orig[c])
        ]
        cat_cols = [c for c in train_orig.columns if c != target and c not in num_cols]

        X_test = test_df.drop(columns=[target])
        y_test = (test_df[target] == min_label).astype(int).to_numpy()

        regimes = {
            "Originale (sbilanciato)": train_orig,
            "Random Oversampling": train_ros,
            "TabDiff (bilanciato)": train_tabdiff,
        }

        print(f"\n=== [{name.upper()}] Valutazione RQ4 su Test reale (n={len(test_df)}) ===")
        for reg_name, tr_df in regimes.items():
            X_tr = tr_df.drop(columns=[target])
            y_tr = (tr_df[target] == min_label).astype(int).to_numpy()

            for model_name, pipe in build_models(num_cols, cat_cols).items():
                pipe.fit(X_tr, y_tr)
                y_pred = pipe.predict(X_test)
                y_prob = pipe.predict_proba(X_test)[:, 1]

                rec = recall_score(y_test, y_pred, zero_division=0)
                prec = precision_score(y_test, y_pred, zero_division=0)
                f1 = f1_score(y_test, y_pred, zero_division=0)
                bacc = balanced_accuracy_score(y_test, y_pred)
                auc = roc_auc_score(y_test, y_prob)

                rows.append({
                    "dataset": name,
                    "titolo": meta["title"],
                    "regime": reg_name,
                    "modello": model_name,
                    "recall_min": round(rec, 4),
                    "precision_min": round(prec, 4),
                    "f1_min": round(f1, 4),
                    "balanced_acc": round(bacc, 4),
                    "roc_auc": round(auc, 4),
                })
                print(
                    f"  {reg_name:24s} | {model_name:20s} | "
                    f"Recall={rec:.3f} | F1={f1:.3f} | BalAcc={bacc:.3f} | AUC={auc:.3f}"
                )

    df = pd.DataFrame(rows)
    df.to_csv(RES_DIR / "04_classification_results.csv", index=False)

    # Tabella media per dataset e regime (aggregando i 3 classificatori)
    avg_df = (
        df.groupby(["dataset", "titolo", "regime"], as_index=False)[
            ["recall_min", "precision_min", "f1_min", "balanced_acc", "roc_auc"]
        ]
        .mean()
        .round(4)
    )
    avg_df.to_csv(RES_DIR / "04_classification_avg_by_dataset.csv", index=False)
    print("\n=== Media sui 3 classificatori per dataset ===")
    print(avg_df.to_string(index=False))

    # Grafico 1: Recall & F1 classe minoritaria (media sui 3 classificatori)
    order_regimes = ["Originale (sbilanciato)", "Random Oversampling", "TabDiff (bilanciato)"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    sns.barplot(data=avg_df, x="titolo", y="recall_min", hue="regime", hue_order=order_regimes, ax=axes[0])
    axes[0].set_title("Recall classe minoritaria (↑)")
    axes[0].set_ylabel("Recall")
    axes[0].set_xlabel("")
    axes[0].tick_params(axis="x", rotation=20)

    sns.barplot(data=avg_df, x="titolo", y="f1_min", hue="regime", hue_order=order_regimes, ax=axes[1])
    axes[1].set_title("F1-score classe minoritaria (↑)")
    axes[1].set_ylabel("F1-score")
    axes[1].set_xlabel("")
    axes[1].tick_params(axis="x", rotation=20)

    fig.suptitle("RQ4 — Efficacia del bilanciamento con TabDiff (media su LR, RF, HGB)", fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "00_rq4_recall_f1.png", dpi=150)
    plt.close(fig)

    # Grafico 2: Balanced Accuracy & ROC-AUC
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    sns.barplot(data=avg_df, x="titolo", y="balanced_acc", hue="regime", hue_order=order_regimes, ax=axes[0])
    axes[0].set_title("Balanced Accuracy (↑)")
    axes[0].set_ylabel("Balanced Accuracy")
    axes[0].set_xlabel("")
    axes[0].tick_params(axis="x", rotation=20)

    sns.barplot(data=avg_df, x="titolo", y="roc_auc", hue="regime", hue_order=order_regimes, ax=axes[1])
    axes[1].set_title("ROC-AUC (↑)")
    axes[1].set_ylabel("ROC-AUC")
    axes[1].set_xlabel("")
    axes[1].tick_params(axis="x", rotation=20)

    fig.suptitle("RQ4 — Balanced Accuracy e ROC-AUC sul Test Set Reale", fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "01_rq4_bacc_auc.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
