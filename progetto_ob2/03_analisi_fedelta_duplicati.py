"""
Fase 3 OB2: Analisi Statistica dei dati sintetici generati da TabDiff.
Risponde a:
  - RQ1: Fedelta' statistica — Shape (KST + TVD), Trend (Pearson + Contingency), Detection (C2ST), Diversita'
  - RQ2: Analisi dei duplicati (interni e verso reali) + Privacy DCR (Sez. E.2 del paper)
  - RQ3: Ablation Learnable vs Fixed schedule (adult, shoppers) e Pulito vs Grezzo (adult, default)

Uso da Anaconda Prompt:
    conda activate tabdiff_gpu
    cd C:\\SAD\\TabDiff\\progetto_ob2
    python 03_analisi_fedelta_duplicati.py
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import ks_2samp
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

BASE_DIR = Path(__file__).resolve().parent
RAW_DIR = BASE_DIR / "data_raw"
SPLIT_DIR = BASE_DIR / "data_splits"
BAL_DIR = BASE_DIR / "data_balanced"
FIG_DIR = BASE_DIR / "figures" / "fidelity"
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


def get_col_types(df: pd.DataFrame):
    num_cols = [
        c for c in df.columns
        if pd.api.types.is_numeric_dtype(df[c]) and not pd.api.types.is_bool_dtype(df[c])
    ]
    cat_cols = [c for c in df.columns if c not in num_cols]
    return num_cols, cat_cols


def compute_shape(real: pd.DataFrame, synth: pd.DataFrame, num_cols: list, cat_cols: list):
    """Eq. 17 (KST) per numeriche ed Eq. 19 (TVD) per categoriche (espressi in error rate %)."""
    details = []
    num_scores, cat_scores = [], []

    for c in num_cols:
        r = real[c].dropna().astype(float)
        s = synth[c].dropna().astype(float)
        stat = float(ks_2samp(r, s).statistic)
        num_scores.append(stat)
        details.append({"colonna": c, "tipo": "numerica", "metrica": "KST", "errore": stat})

    for c in cat_cols:
        r_freq = real[c].astype("string").fillna("<NA>").value_counts(normalize=True)
        s_freq = synth[c].astype("string").fillna("<NA>").value_counts(normalize=True)
        cats = r_freq.index.union(s_freq.index)
        tvd = 0.5 * float(np.abs(r_freq.reindex(cats, fill_value=0.0) - s_freq.reindex(cats, fill_value=0.0)).sum())
        cat_scores.append(tvd)
        details.append({"colonna": c, "tipo": "categorica", "metrica": "TVD", "errore": tvd})

    all_scores = num_scores + cat_scores
    return {
        "shape_err_pct": 100.0 * float(np.mean(all_scores)),
        "ks_mean_pct": 100.0 * float(np.mean(num_scores)) if num_scores else np.nan,
        "tvd_mean_pct": 100.0 * float(np.mean(cat_scores)) if cat_scores else np.nan,
        "details": pd.DataFrame(details),
    }


def compute_trend(real: pd.DataFrame, synth: pd.DataFrame, num_cols: list, cat_cols: list):
    """Eq. 21 (Pearson Score) su coppie numeriche + Eq. 22 (Contingency Score) su coppie categoriche."""
    pair_errors = []
    pearson_err_matrix = None

    # 1. Coppie numeriche: 0.5 * |rho_R - rho_S|
    if len(num_cols) >= 2:
        r_corr = real[num_cols].astype(float).corr().fillna(0.0)
        s_corr = synth[num_cols].astype(float).corr().fillna(0.0)
        diff = np.abs(r_corr - s_corr)
        pearson_err_matrix = diff
        iu = np.triu_indices(len(num_cols), k=1)
        num_pair_errs = (0.5 * diff.values[iu]).tolist()
        pair_errors.extend(num_pair_errs)
        pearson_mean_err = float(np.mean(diff.values[iu]))
    else:
        pearson_mean_err = np.nan

    # 2. Coppie categoriche: 0.5 * sum |R_{a,b} - S_{a,b}|
    cat_pair_errs = []
    for i in range(len(cat_cols)):
        for j in range(i + 1, len(cat_cols)):
            c1, c2 = cat_cols[i], cat_cols[j]
            r_ct = pd.crosstab(
                real[c1].astype("string").fillna("<NA>"),
                real[c2].astype("string").fillna("<NA>"),
                normalize="all",
            )
            s_ct = pd.crosstab(
                synth[c1].astype("string").fillna("<NA>"),
                synth[c2].astype("string").fillna("<NA>"),
                normalize="all",
            )
            idx = r_ct.index.union(s_ct.index)
            cols = r_ct.columns.union(s_ct.columns)
            r_ct = r_ct.reindex(index=idx, columns=cols, fill_value=0.0)
            s_ct = s_ct.reindex(index=idx, columns=cols, fill_value=0.0)
            err = 0.5 * float(np.abs(r_ct.values - s_ct.values).sum())
            cat_pair_errs.append(err)
            pair_errors.append(err)

    return {
        "trend_err_pct": 100.0 * float(np.mean(pair_errors)) if pair_errors else np.nan,
        "pearson_diff_mean": pearson_mean_err,
        "contingency_err_pct": 100.0 * float(np.mean(cat_pair_errs)) if cat_pair_errs else np.nan,
        "pearson_diff_matrix": pearson_err_matrix,
    }


def compute_c2st(real: pd.DataFrame, synth: pd.DataFrame, num_cols: list, cat_cols: list) -> float:
    """Detection score (C2ST, Appendice A.2.3): 1.0 = indistinguibili, 0.0 = perfettamente separabili."""
    n = min(len(real), len(synth), 5000)
    r_sub = real.sample(n=n, random_state=42).copy()
    s_sub = synth.sample(n=n, random_state=42).copy()
    X = pd.concat([r_sub, s_sub], ignore_index=True)
    y = np.array([0] * n + [1] * n)

    for c in num_cols:
        X[c] = X[c].astype(float).fillna(X[c].median())
    for c in cat_cols:
        X[c] = X[c].astype("string").fillna("<NA>").astype(str)

    pre = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=True), cat_cols),
        ],
        remainder="drop",
    )
    clf = Pipeline([("pre", pre), ("lr", LogisticRegression(max_iter=500, random_state=42))])
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    auc = float(np.mean(cross_val_score(clf, X, y, cv=cv, scoring="roc_auc")))
    # Trasformazione SDMetrics: AUC=0.5 -> score=1.0; AUC=1.0 -> score=0.0
    score = float(np.clip(1.0 - max(0.0, 2.0 * (auc - 0.5)), 0.0, 1.0))
    return score


def compute_diversity(real: pd.DataFrame, synth: pd.DataFrame, num_cols: list, cat_cols: list) -> dict:
    """Copertura dei range numerici (p05-p95) e copertura delle categorie reali."""
    range_covs = []
    for c in num_cols:
        r = real[c].dropna().astype(float)
        s = synth[c].dropna().astype(float)
        lo, hi = r.quantile(0.05), r.quantile(0.95)
        if hi > lo:
            s_lo, s_hi = max(lo, s.min()), min(hi, s.max())
            cov = max(0.0, (s_hi - s_lo) / (hi - lo))
            range_covs.append(min(1.0, cov))

    cat_covs = []
    for c in cat_cols:
        r_cats = set(real[c].astype("string").fillna("<NA>").unique())
        s_cats = set(synth[c].astype("string").fillna("<NA>").unique())
        cat_covs.append(len(r_cats & s_cats) / max(1, len(r_cats)))

    return {
        "num_range_cov_pct": 100.0 * float(np.mean(range_covs)) if range_covs else np.nan,
        "cat_cov_pct": 100.0 * float(np.mean(cat_covs)) if cat_covs else np.nan,
    }


def compute_duplicates_and_dcr(
    train: pd.DataFrame, test: pd.DataFrame, synth: pd.DataFrame, num_cols: list, cat_cols: list
) -> dict:
    """Duplicati esatti (interni + verso train) e DCR score (Sez. E.2: ideale vicino al 50%)."""
    # Normalizzazione stringa per confronto duplicati esatti (arrotondando float a 4 decimali)
    def row_hashes(df):
        tmp = df.copy()
        for c in num_cols:
            tmp[c] = tmp[c].astype(float).round(4)
        for c in cat_cols:
            tmp[c] = tmp[c].astype("string").fillna("<NA>").astype(str)
        return pd.util.hash_pandas_object(tmp, index=False)

    h_train = set(row_hashes(train).tolist())
    h_synth = row_hashes(synth)
    dup_internal = int(h_synth.duplicated().sum())
    dup_vs_real = int(h_synth.isin(h_train).sum())

    # DCR: campiona train e test alla stessa dimensione per confronto imparziale
    n_ref = min(len(train), len(test), 4000)
    n_syn = min(len(synth), 4000)
    tr_sub = train.sample(n=n_ref, random_state=42).copy()
    te_sub = test.sample(n=n_ref, random_state=42).copy()
    sy_sub = synth.sample(n=n_syn, random_state=42).copy()

    for df_ in (tr_sub, te_sub, sy_sub):
        for c in num_cols:
            df_[c] = df_[c].astype(float).fillna(tr_sub[c].astype(float).median())
        for c in cat_cols:
            df_[c] = df_[c].astype("string").fillna("<NA>").astype(str)

    pre = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
        ],
        remainder="drop",
    )
    X_tr = pre.fit_transform(tr_sub)
    X_te = pre.transform(te_sub)
    X_sy = pre.transform(sy_sub)

    nn_tr = NearestNeighbors(n_neighbors=1, metric="manhattan", n_jobs=-1).fit(X_tr)
    nn_te = NearestNeighbors(n_neighbors=1, metric="manhattan", n_jobs=-1).fit(X_te)
    d_tr, _ = nn_tr.kneighbors(X_sy)
    d_te, _ = nn_te.kneighbors(X_sy)

    dcr_prob_pct = 100.0 * float(np.mean(d_tr[:, 0] < d_te[:, 0]))
    return {
        "dup_interni_n": dup_internal,
        "dup_interni_pct": round(100.0 * dup_internal / max(1, len(synth)), 3),
        "dup_vs_reali_n": dup_vs_real,
        "dup_vs_reali_pct": round(100.0 * dup_vs_real / max(1, len(synth)), 3),
        "dcr_pct": round(dcr_prob_pct, 2),
        "median_dcr_dist": round(float(np.median(d_tr[:, 0])), 4),
    }


def plot_dataset_fidelity(name: str, train: pd.DataFrame, synth: pd.DataFrame, num_cols: list, cat_cols: list, diff_mat):
    title = DATASETS_META[name]["title"]

    # 1. Confronto distribuzioni marginali (prime 4 numeriche + prime 2 categoriche)
    sel_num = num_cols[:4]
    sel_cat = cat_cols[:2]
    total_plots = len(sel_num) + len(sel_cat)
    ncols = 3
    nrows = int(np.ceil(total_plots / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(13.5, 3.8 * nrows))
    axes = np.atleast_1d(axes).flatten()

    idx = 0
    for c in sel_num:
        ax = axes[idx]
        idx += 1
        sns.kdeplot(train[c].dropna().astype(float), ax=ax, label="Reale", color="#4C72B0", linewidth=2)
        sns.kdeplot(synth[c].dropna().astype(float), ax=ax, label="TabDiff", color="#DD8452", linewidth=2, linestyle="--")
        ax.set_title(f"{c} (numerica)", fontsize=10)
        ax.legend(fontsize=8)

    for c in sel_cat:
        ax = axes[idx]
        idx += 1
        r_f = train[c].astype("string").fillna("<NA>").value_counts(normalize=True).head(8)
        s_f = synth[c].astype("string").fillna("<NA>").value_counts(normalize=True)
        cats = list(r_f.index)
        x = np.arange(len(cats))
        w = 0.38
        ax.bar(x - w / 2, [r_f.get(k, 0.0) for k in cats], width=w, label="Reale", color="#4C72B0")
        ax.bar(x + w / 2, [s_f.get(k, 0.0) for k in cats], width=w, label="TabDiff", color="#DD8452")
        ax.set_xticks(x)
        ax.set_xticklabels([str(k)[:10] for k in cats], rotation=30, ha="right", fontsize=8)
        ax.set_title(f"{c} (categorica)", fontsize=10)
        ax.legend(fontsize=8)

    for j in range(idx, len(axes)):
        axes[j].axis("off")

    fig.suptitle(f"{title} — Fedelta' distribuzioni marginali (Reale vs TabDiff)", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG_DIR / f"{name}_marginal_comparison.png", dpi=150)
    plt.close(fig)

    # 2. Heatmap errore di correlazione |cor_reale - cor_sintetica|
    if diff_mat is not None:
        fig, ax = plt.subplots(figsize=(max(6, 0.65 * len(num_cols)), max(5, 0.55 * len(num_cols))))
        sns.heatmap(diff_mat, cmap="YlOrRd", vmin=0.0, vmax=0.30, ax=ax, square=True, annot=len(num_cols) <= 12, fmt=".2f")
        ax.set_title(f"{title} — Errore correlazioni |r_reale - r_sintetico|")
        fig.tight_layout()
        fig.savefig(FIG_DIR / f"{name}_corr_error_heatmap.png", dpi=150)
        plt.close(fig)


def main():
    main_rows = []
    rq3_sched_rows = []
    rq3_clean_rows = []

    for name, meta in DATASETS_META.items():
        train_path = SPLIT_DIR / f"{name}_train.csv"
        test_path = SPLIT_DIR / f"{name}_test.csv"
        synth_path = BAL_DIR / f"{name}_synth_full.csv"
        min_path = BAL_DIR / f"{name}_synth_minority.csv"
        if not synth_path.exists():
            print(f"[{name}] File sintetico mancante ({synth_path}), salto.")
            continue

        train = enforce_dtypes(name, pd.read_csv(train_path))
        test = enforce_dtypes(name, pd.read_csv(test_path))
        synth = enforce_dtypes(name, pd.read_csv(synth_path))
        synth_min = enforce_dtypes(name, pd.read_csv(min_path))
        num_cols, cat_cols = get_col_types(train)

        sh = compute_shape(train, synth, num_cols, cat_cols)
        tr = compute_trend(train, synth, num_cols, cat_cols)
        c2st = compute_c2st(train, synth, num_cols, cat_cols)
        div = compute_diversity(train, synth, num_cols, cat_cols)
        dup_full = compute_duplicates_and_dcr(train, test, synth, num_cols, cat_cols)
        dup_min = compute_duplicates_and_dcr(train, test, synth_min, num_cols, cat_cols)

        sh["details"].to_csv(RES_DIR / f"03_shape_cols_{name}.csv", index=False)
        plot_dataset_fidelity(name, train, synth, num_cols, cat_cols, tr["pearson_diff_matrix"])

        row = {
            "dataset": name,
            "titolo": meta["title"],
            "shape_err_pct": round(sh["shape_err_pct"], 2),
            "ks_err_pct": round(sh["ks_mean_pct"], 2),
            "tvd_err_pct": round(sh["tvd_mean_pct"], 2),
            "trend_err_pct": round(tr["trend_err_pct"], 2),
            "pearson_diff": round(tr["pearson_diff_mean"], 4),
            "c2st_score": round(c2st, 4),
            "num_range_cov_pct": round(div["num_range_cov_pct"], 2),
            "cat_cov_pct": round(div["cat_cov_pct"], 2),
            "dup_full_interni_pct": dup_full["dup_interni_pct"],
            "dup_full_vs_reali_pct": dup_full["dup_vs_reali_pct"],
            "dup_min_interni_pct": dup_min["dup_interni_pct"],
            "dup_min_vs_reali_pct": dup_min["dup_vs_reali_pct"],
            "dcr_pct": dup_full["dcr_pct"],
        }
        main_rows.append(row)
        print(
            f"[{name:8s}] Shape={row['shape_err_pct']:5.2f}% | Trend={row['trend_err_pct']:5.2f}% | "
            f"C2ST={row['c2st_score']:.3f} | DCR={row['dcr_pct']:5.2f}% | "
            f"Dup(real)={row['dup_full_vs_reali_pct']:.2f}% | RangeCov={row['num_range_cov_pct']:.1f}%"
        )

        # RQ3a: Learnable vs Fixed schedule
        fixed_path = BAL_DIR / f"{name}_synth_fixed.csv"
        if fixed_path.exists():
            synth_fix = enforce_dtypes(name, pd.read_csv(fixed_path))
            sh_f = compute_shape(train, synth_fix, num_cols, cat_cols)
            tr_f = compute_trend(train, synth_fix, num_cols, cat_cols)
            c2_f = compute_c2st(train, synth_fix, num_cols, cat_cols)
            rq3_sched_rows.append({
                "dataset": name, "variante": "TabDiff-Learnable",
                "shape_err_pct": round(sh["shape_err_pct"], 2),
                "trend_err_pct": round(tr["trend_err_pct"], 2),
                "c2st_score": round(c2st, 4),
            })
            rq3_sched_rows.append({
                "dataset": name, "variante": "TabDiff-Fixed",
                "shape_err_pct": round(sh_f["shape_err_pct"], 2),
                "trend_err_pct": round(tr_f["trend_err_pct"], 2),
                "c2st_score": round(c2_f, 4),
            })

        # RQ3b: Pulito vs Grezzo (NA/outlier)
        raw_synth_path = BAL_DIR / f"{name}_synth_raw.csv"
        if raw_synth_path.exists():
            from sklearn.model_selection import train_test_split
            df_raw = enforce_dtypes(name, pd.read_csv(RAW_DIR / f"{name}.csv"))
            raw_train, _ = train_test_split(df_raw, test_size=0.20, stratify=df_raw[meta["target"]], random_state=42)
            synth_raw = enforce_dtypes(name, pd.read_csv(raw_synth_path))
            r_num, r_cat = get_col_types(raw_train)
            sh_r = compute_shape(raw_train, synth_raw, r_num, r_cat)
            tr_r = compute_trend(raw_train, synth_raw, r_num, r_cat)
            c2_r = compute_c2st(raw_train, synth_raw, r_num, r_cat)
            rq3_clean_rows.append({
                "dataset": name, "preprocessing": "Pulito (NA+Outlier)",
                "shape_err_pct": round(sh["shape_err_pct"], 2),
                "trend_err_pct": round(tr["trend_err_pct"], 2),
                "c2st_score": round(c2st, 4),
            })
            rq3_clean_rows.append({
                "dataset": name, "preprocessing": "Grezzo (con NA/Outlier)",
                "shape_err_pct": round(sh_r["shape_err_pct"], 2),
                "trend_err_pct": round(tr_r["trend_err_pct"], 2),
                "c2st_score": round(c2_r, 4),
            })

    df_main = pd.DataFrame(main_rows)
    df_main.to_csv(RES_DIR / "03_fidelity_duplicates_summary.csv", index=False)
    print("\n=== RQ1 & RQ2 salvati in results/03_fidelity_duplicates_summary.csv ===")
    print(df_main.to_string(index=False))

    # Grafico riassuntivo Shape & Trend sui 5 dataset
    if len(df_main) > 0:
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
        x = np.arange(len(df_main))
        w = 0.36
        axes[0].bar(x - w / 2, df_main["shape_err_pct"], width=w, label="Shape Error % (↓)", color="#4C72B0")
        axes[0].bar(x + w / 2, df_main["trend_err_pct"], width=w, label="Trend Error % (↓)", color="#DD8452")
        axes[0].set_xticks(x)
        axes[0].set_xticklabels(df_main["titolo"], rotation=20, ha="right")
        axes[0].set_ylabel("Errore (%) — piu' basso e' meglio")
        axes[0].set_title("RQ1 — Fedelta' marginale (Shape) e correlazioni (Trend)")
        axes[0].legend()

        axes[1].bar(x, df_main["dcr_pct"], width=0.5, color="#55A868", label="DCR %")
        axes[1].axhline(50.0, color="#C44E52", linestyle="--", linewidth=1.5, label="Ideale (50%)")
        axes[1].set_xticks(x)
        axes[1].set_xticklabels(df_main["titolo"], rotation=20, ha="right")
        axes[1].set_ylim(0, 100)
        axes[1].set_ylabel("DCR Score (%)")
        axes[1].set_title("RQ2 — Privacy / Generalizzazione (DCR Score)")
        axes[1].legend()

        fig.tight_layout()
        fig.savefig(FIG_DIR / "00_rq1_rq2_overview.png", dpi=150)
        plt.close(fig)

    if rq3_sched_rows:
        df_s = pd.DataFrame(rq3_sched_rows)
        df_s.to_csv(RES_DIR / "03_rq3_learnable_vs_fixed.csv", index=False)
        print("\n=== RQ3a (Learnable vs Fixed) ===")
        print(df_s.to_string(index=False))
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        sns.barplot(data=df_s, x="dataset", y="shape_err_pct", hue="variante", ax=axes[0])
        axes[0].set_title("Shape Error % (↓)")
        sns.barplot(data=df_s, x="dataset", y="trend_err_pct", hue="variante", ax=axes[1])
        axes[1].set_title("Trend Error % (↓)")
        fig.suptitle("RQ3 — Ablation: Schedule Apprendibile vs Fisso (TabDiff)", fontweight="bold")
        fig.tight_layout()
        fig.savefig(FIG_DIR / "rq3_learnable_vs_fixed.png", dpi=150)
        plt.close(fig)

    if rq3_clean_rows:
        df_c = pd.DataFrame(rq3_clean_rows)
        df_c.to_csv(RES_DIR / "03_rq3_clean_vs_raw.csv", index=False)
        print("\n=== RQ3b (Pulito vs Grezzo) ===")
        print(df_c.to_string(index=False))
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        sns.barplot(data=df_c, x="dataset", y="shape_err_pct", hue="preprocessing", ax=axes[0])
        axes[0].set_title("Shape Error % (↓)")
        sns.barplot(data=df_c, x="dataset", y="trend_err_pct", hue="preprocessing", ax=axes[1])
        axes[1].set_title("Trend Error % (↓)")
        fig.suptitle("RQ3 — Impatto della pulizia (NA e Outlier) su TabDiff", fontweight="bold")
        fig.tight_layout()
        fig.savefig(FIG_DIR / "rq3_clean_vs_raw.png", dpi=150)
        plt.close(fig)


if __name__ == "__main__":
    main()
