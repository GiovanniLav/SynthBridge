"""
Fase 1 OB2: Download automatico dei 5 dataset UCI sbilanciati,
Esplorazione (EDA), Visualizzazioni (istogrammi, boxplot, scatter plot, correlazioni)
e Pulizia (valori mancanti NA, duplicati e outlier).

Dataset selezionati (tutti UCI Machine Learning Repository, classificazione binaria):
  1. adult    - Adult Income (UCI #2)
  2. default  - Default of Credit Card Clients (UCI #350)
  3. shoppers - Online Shoppers Purchasing Intention (UCI #468)
  4. magic    - MAGIC Gamma Telescope (UCI #159)
  5. bank     - Bank Marketing (UCI #222)
"""

import io
from pathlib import Path
from urllib import request
import zipfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

BASE_DIR = Path(__file__).resolve().parent
RAW_DIR = BASE_DIR / "data_raw"
CLEAN_DIR = BASE_DIR / "data_clean"
FIG_DIR = BASE_DIR / "figures" / "eda"
RES_DIR = BASE_DIR / "results"

for d in (RAW_DIR, CLEAN_DIR, FIG_DIR, RES_DIR):
    d.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid", context="notebook")

DATASETS_META = {
    "adult": {
        "title": "Adult Income",
        "url": "https://archive.ics.uci.edu/static/public/2/adult.zip",
        "target": "income",
        "minority_label": ">50K",
    },
    "default": {
        "title": "Default of Credit Card Clients",
        "url": "https://archive.ics.uci.edu/static/public/350/default+of+credit+card+clients.zip",
        "target": "default",
        "minority_label": "1",
    },
    "shoppers": {
        "title": "Online Shoppers Intention",
        "url": "https://archive.ics.uci.edu/static/public/468/online+shoppers+purchasing+intention+dataset.zip",
        "target": "Revenue",
        "minority_label": "True",
    },
    "magic": {
        "title": "MAGIC Gamma Telescope",
        "url": "https://archive.ics.uci.edu/static/public/159/magic+gamma+telescope.zip",
        "target": "class",
        "minority_label": "h",
    },
    "bank": {
        "title": "Bank Marketing",
        "url": "https://archive.ics.uci.edu/ml/machine-learning-databases/00222/bank.zip",
        "target": "y",
        "minority_label": "yes",
    },
}


def download_zip(name: str, url: str) -> Path:
    dest = RAW_DIR / f"{name}_zip"
    if not dest.exists():
        dest.mkdir(parents=True, exist_ok=True)
        zip_path = dest / f"{name}.zip"
        print(f"[{name}] Download da {url} ...")
        request.urlretrieve(url, zip_path)
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(dest)
    return dest


KNOWN_CAT_COLS = {
    "default": ["SEX", "EDUCATION", "MARRIAGE", "PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6", "default"],
    "shoppers": ["Month", "OperatingSystems", "Browser", "Region", "TrafficType", "VisitorType", "Weekend", "Revenue"],
}


def enforce_dtypes(name: str, df: pd.DataFrame) -> pd.DataFrame:
    for c in KNOWN_CAT_COLS.get(name, []):
        if c in df.columns:
            df[c] = df[c].astype(str)
    target = DATASETS_META[name]["target"]
    if target in df.columns:
        df[target] = df[target].astype(str).str.strip()
    return df


def load_raw_dataset(name: str) -> pd.DataFrame:
    csv_cache = RAW_DIR / f"{name}.csv"
    if csv_cache.exists():
        return enforce_dtypes(name, pd.read_csv(csv_cache))

    zdir = download_zip(name, DATASETS_META[name]["url"])

    if name == "adult":
        cols = [
            "age", "workclass", "fnlwgt", "education", "education_num",
            "marital_status", "occupation", "relationship", "race", "sex",
            "capital_gain", "capital_loss", "hours_per_week", "native_country", "income",
        ]
        df = pd.read_csv(
            zdir / "adult.data",
            names=cols,
            sep=",",
            skipinitialspace=True,
            na_values=["?"],
        )
        df["income"] = df["income"].astype(str).str.strip().str.replace(".", "", regex=False)

    elif name == "default":
        xls_files = list(zdir.glob("*.xls*"))
        df = pd.read_excel(xls_files[0], header=1)
        if "ID" in df.columns:
            df = df.drop(columns=["ID"])
        df = df.rename(columns={"default payment next month": "default"})
        for c in ["SEX", "EDUCATION", "MARRIAGE", "PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]:
            if c in df.columns:
                df[c] = df[c].astype(str)
        df["default"] = df["default"].astype(str)

    elif name == "shoppers":
        csv_files = list(zdir.glob("*.csv"))
        df = pd.read_csv(csv_files[0])
        for c in ["OperatingSystems", "Browser", "Region", "TrafficType", "Weekend", "Revenue"]:
            if c in df.columns:
                df[c] = df[c].astype(str)

    elif name == "magic":
        cols = [
            "fLength", "fWidth", "fSize", "fConc", "fConc1",
            "fAsym", "fM3Long", "fM3Trans", "fAlpha", "fDist", "class",
        ]
        df = pd.read_csv(zdir / "magic04.data", names=cols)
        df["class"] = df["class"].astype(str).str.strip()

    elif name == "bank":
        inner_zip = zdir / "bank.zip"
        if inner_zip.exists():
            with zipfile.ZipFile(inner_zip, "r") as zf:
                with zf.open("bank-full.csv") as f:
                    df = pd.read_csv(io.BytesIO(f.read()), sep=";")
        else:
            csv_files = list(zdir.rglob("bank-full.csv"))
            df = pd.read_csv(csv_files[0], sep=";")
        df = df.replace("unknown", np.nan)
        df["y"] = df["y"].astype(str).str.strip()

    else:
        raise ValueError(f"Dataset sconosciuto: {name}")

    df = enforce_dtypes(name, df)
    df.to_csv(csv_cache, index=False)
    return df


def split_feature_types(df: pd.DataFrame, target: str):
    num_cols = [
        c for c in df.columns
        if c != target and pd.api.types.is_numeric_dtype(df[c]) and not pd.api.types.is_bool_dtype(df[c])
    ]
    cat_cols = [c for c in df.columns if c != target and c not in num_cols]
    return num_cols, cat_cols


def count_iqr_outliers(df: pd.DataFrame, num_cols: list) -> dict:
    info = {}
    total_outliers = 0
    total_cells = 0
    for c in num_cols:
        s = df[c].dropna()
        q1, q3 = s.quantile(0.25), s.quantile(0.75)
        iqr = q3 - q1
        if iqr > 0:
            low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
            n_out = int(((s < low) | (s > high)).sum())
        else:
            n_out = 0
        info[c] = n_out
        total_outliers += n_out
        total_cells += len(s)
    pct = 100.0 * total_outliers / max(1, total_cells)
    return {"per_col": info, "total": total_outliers, "pct_cells": round(pct, 2)}


def clean_dataset(df: pd.DataFrame, num_cols: list, cat_cols: list, target: str) -> pd.DataFrame:
    """Pulizia: rimozione duplicati esatti, imputazione NA (mediana/Missing), winsorizing IQR outlier."""
    clean = df.copy()
    clean = clean.drop_duplicates().reset_index(drop=True)

    for c in num_cols:
        if clean[c].isna().any():
            clean[c] = clean[c].fillna(clean[c].median())
    for c in cat_cols:
        if clean[c].isna().any():
            clean[c] = clean[c].astype("object").fillna("Missing")

    for c in num_cols:
        s = clean[c].astype(float)
        q1, q3 = s.quantile(0.25), s.quantile(0.75)
        iqr = q3 - q1
        if iqr > 0:
            p01, p99 = s.quantile(0.01), s.quantile(0.99)
            low = min(q1 - 1.5 * iqr, p01)
            high = max(q3 + 1.5 * iqr, p99)
            clean[c] = s.clip(lower=low, upper=high)

    clean[target] = clean[target].astype(str)
    return clean


def plot_eda(name: str, df_raw: pd.DataFrame, df_clean: pd.DataFrame, num_cols: list, target: str):
    title = DATASETS_META[name]["title"]

    plot_cols = num_cols[:6]
    if plot_cols:
        # 1. Istogrammi delle prime 6 feature numeriche (Grezzo vs Pulito)
        ncols = 3
        nrows = int(np.ceil(len(plot_cols) / ncols))
        fig, axes = plt.subplots(nrows, ncols, figsize=(13, 3.6 * nrows))
        axes = np.atleast_1d(axes).flatten()
        for i, col in enumerate(plot_cols):
            ax = axes[i]
            ax.hist(df_raw[col].dropna(), bins=30, alpha=0.45, label="Grezzo", color="#4C72B0", density=True)
            ax.hist(df_clean[col].dropna(), bins=30, alpha=0.55, label="Pulito", color="#DD8452", density=True)
            ax.set_title(col, fontsize=10)
            ax.legend(fontsize=8)
        for j in range(len(plot_cols), len(axes)):
            axes[j].axis("off")
        fig.suptitle(f"{title} — Distribuzioni feature numeriche (Grezzo vs Pulito)", fontsize=12, fontweight="bold")
        fig.tight_layout()
        fig.savefig(FIG_DIR / f"{name}_histograms.png", dpi=150)
        plt.close(fig)

        # 2. Boxplot standardizzati (individuazione outlier nel grezzo)
        fig, ax = plt.subplots(figsize=(10, 4.2))
        sub = df_raw[plot_cols].copy()
        sub = (sub - sub.mean()) / sub.std().replace(0, 1)
        sns.boxplot(data=sub, ax=ax, fliersize=2)
        ax.set_title(f"{title} — Boxplot standardizzati (individuazione outlier)")
        ax.set_ylabel("Valore standardizzato (z-score)")
        ax.tick_params(axis="x", rotation=25)
        fig.tight_layout()
        fig.savefig(FIG_DIR / f"{name}_boxplots.png", dpi=150)
        plt.close(fig)

        # 3. Matrice di correlazione (feature numeriche sul dataset pulito)
        corr = df_clean[num_cols].corr()
        fig, ax = plt.subplots(figsize=(max(6, 0.65 * len(num_cols)), max(5, 0.55 * len(num_cols))))
        sns.heatmap(corr, cmap="coolwarm", center=0, vmin=-1, vmax=1, ax=ax, square=True)
        ax.set_title(f"{title} — Matrice di correlazione (feature numeriche)")
        fig.tight_layout()
        fig.savefig(FIG_DIR / f"{name}_corr.png", dpi=150)
        plt.close(fig)

        # 4. Scatter plot della coppia di feature numeriche piu' correlata (colorato per classe)
        if len(num_cols) >= 2:
            corr_abs = corr.abs().copy()
            np.fill_diagonal(corr_abs.values, -1.0)
            max_idx = np.unravel_index(np.nanargmax(corr_abs.values), corr_abs.shape)
            c1, c2 = num_cols[max_idx[0]], num_cols[max_idx[1]]
            sample_df = df_clean.sample(n=min(2500, len(df_clean)), random_state=42)
            fig, ax = plt.subplots(figsize=(7.5, 5.0))
            sns.scatterplot(
                data=sample_df,
                x=c1,
                y=c2,
                hue=target,
                alpha=0.55,
                s=22,
                ax=ax,
            )
            ax.set_title(f"{title} — Scatter plot ({c1} vs {c2}, |r|={corr_abs.iloc[max_idx]:.2f})")
            fig.tight_layout()
            fig.savefig(FIG_DIR / f"{name}_scatter.png", dpi=150)
            plt.close(fig)


def main():
    summary_rows = []
    imbalance_plot_data = []

    for name, meta in DATASETS_META.items():
        target = meta["target"]
        min_label = meta["minority_label"]

        df_raw = load_raw_dataset(name)
        num_cols, cat_cols = split_feature_types(df_raw, target)

        n_rows = len(df_raw)
        n_na_cells = int(df_raw.isna().sum().sum())
        pct_na_rows = 100.0 * df_raw.isna().any(axis=1).mean()
        n_dups_raw = int(df_raw.duplicated().sum())
        out_info = count_iqr_outliers(df_raw, num_cols)

        vc = df_raw[target].astype(str).value_counts()
        n_min = int(vc.get(min_label, vc.min()))
        n_maj = n_rows - n_min
        pct_min = 100.0 * n_min / n_rows
        ir = n_maj / max(1, n_min)

        df_clean = clean_dataset(df_raw, num_cols, cat_cols, target)
        df_clean.to_csv(CLEAN_DIR / f"{name}_clean.csv", index=False)

        plot_eda(name, df_raw, df_clean, num_cols, target)

        row = {
            "dataset": name,
            "titolo": meta["title"],
            "righe_raw": n_rows,
            "righe_clean": len(df_clean),
            "feature_tot": len(num_cols) + len(cat_cols),
            "num_feature": len(num_cols),
            "cat_feature": len(cat_cols),
            "target": target,
            "classe_min": min_label,
            "pct_minoritaria": round(pct_min, 2),
            "imbalance_ratio": round(ir, 2),
            "celle_NA": n_na_cells,
            "pct_righe_con_NA": round(pct_na_rows, 2),
            "duplicati_raw": n_dups_raw,
            "pct_outlier_IQR": out_info["pct_cells"],
        }
        summary_rows.append(row)
        imbalance_plot_data.append((meta["title"], 100.0 - pct_min, pct_min))
        print(
            f"[{name}] {n_rows} righe ({len(df_clean)} clean), {len(num_cols)} num + {len(cat_cols)} cat | "
            f"min={pct_min:.1f}% (IR={ir:.2f}:1) | NA_rows={pct_na_rows:.1f}% | outliers={out_info['pct_cells']:.1f}%"
        )

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(RES_DIR / "01_eda_summary.csv", index=False)
    print("\n=== Riepilogo salvato in results/01_eda_summary.csv ===")
    print(summary_df.to_string(index=False))

    # Grafico riassuntivo dello sbilanciamento sui 5 dataset
    fig, ax = plt.subplots(figsize=(9, 4.5))
    labels = [x[0] for x in imbalance_plot_data]
    maj = [x[1] for x in imbalance_plot_data]
    mins = [x[2] for x in imbalance_plot_data]
    x = np.arange(len(labels))
    ax.bar(x, maj, width=0.55, label="Classe maggioritaria (%)", color="#4C72B0")
    ax.bar(x, mins, width=0.55, bottom=maj, label="Classe minoritaria (%)", color="#C44E52")
    for i, m in enumerate(mins):
        ax.text(i, 100 - m / 2, f"{m:.1f}%", ha="center", va="center", color="white", fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=15, ha="right")
    ax.set_ylabel("Percentuale (%)")
    ax.set_title("Distribuzione delle classi nei 5 dataset sbilanciati (UCI)")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "00_imbalance_overview.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
