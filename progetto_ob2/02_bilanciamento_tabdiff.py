"""
Fase 2 OB2: Addestramento di TabDiff (GPU/CUDA o CPU) e Bilanciamento dei 5 dataset UCI.

Per ciascuno dei 5 dataset puliti (adult, default, shoppers, magic, bank):
  1. Split stratificato Train (80%) / Test (20%) salvato in data_splits/.
  2. Addestramento di TabDiff sull'intero Train set (feature + target congiunti)
     per apprendere la distribuzione congiunta p(x, y).
  3. Generazione di:
     - <name>_synth_full.csv: campione sintetico della stessa dimensione del Train
       (per valutare fedelta' Shape/Trend/C2ST e privacy DCR come nel paper).
     - <name>_synth_minority.csv e <name>_train_balanced.csv: righe sintetiche
       della classe minoritaria fino a bilanciare esattamente 50/50 il Train set.
  4. Esperimenti mirati per RQ3:
     - Ablation schedule apprendibile (Learn.) vs fisso (Fix.) su adult e shoppers.
     - Confronto dati grezzi (con NA/outlier) vs puliti su adult e default.

Uso da Anaconda Prompt:
    conda activate tabdiff_gpu
    cd C:\\SAD\\TabDiff\\progetto_ob2
    python 02_bilanciamento_tabdiff.py
"""

import argparse
from copy import deepcopy
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OrdinalEncoder, QuantileTransformer
import torch
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

# Importa i moduli core di TabDiff sia se eseguito in TabDiff/ sia se eseguito in SynthBridge/
BASE_DIR = Path(__file__).resolve().parent
REPO_ROOT = BASE_DIR.parent
if (REPO_ROOT / "algorithms" / "tabdiff" / "tabdiff_core").exists():
    sys.path.insert(0, str(REPO_ROOT / "algorithms" / "tabdiff"))
    from tabdiff_core.main_modules import Model, UniModMLP
    from tabdiff_core.unified_ctime_diffusion import UnifiedCtimeDiffusion
else:
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    from tabdiff.modules.main_modules import Model, UniModMLP
    from tabdiff.models.unified_ctime_diffusion import UnifiedCtimeDiffusion

RAW_DIR = BASE_DIR / "data_raw"
CLEAN_DIR = BASE_DIR / "data_clean"
SPLIT_DIR = BASE_DIR / "data_splits"
BAL_DIR = BASE_DIR / "data_balanced"
RES_DIR = BASE_DIR / "results"

for d in (SPLIT_DIR, BAL_DIR, RES_DIR):
    d.mkdir(parents=True, exist_ok=True)

NA_TOKEN = "<TABDIFF_NA>"

DATASETS_META = {
    "adult": {"target": "income", "minority_label": ">50K"},
    "default": {"target": "default", "minority_label": "1"},
    "shoppers": {"target": "Revenue", "minority_label": "True"},
    "magic": {"target": "class", "minority_label": "h"},
    "bank": {"target": "y", "minority_label": "yes"},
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


def split_columns(df: pd.DataFrame):
    num_cols = [
        c for c in df.columns
        if pd.api.types.is_numeric_dtype(df[c]) and not pd.api.types.is_bool_dtype(df[c])
    ]
    cat_cols = [c for c in df.columns if c not in num_cols]
    int_cols = [c for c in num_cols if pd.api.types.is_integer_dtype(df[c].dropna())]
    return num_cols, cat_cols, set(int_cols)


def update_ema(target_params, source_params, rate: float) -> None:
    for target, source in zip(target_params, source_params):
        target.detach().mul_(rate).add_(source.detach(), alpha=1.0 - rate)


class TabDiffRunner:
    """Wrapper pulito attorno ai moduli ufficiali di TabDiff (Shi et al., ICLR 2025)."""

    def __init__(
        self,
        steps: int = 1000,
        batch_size: int = 2048,
        dim_t: int = 512,
        num_layers: int = 2,
        d_token: int = 4,
        num_timesteps: int = 50,
        lr: float = 1e-3,
        ema_decay: float = 0.997,
        learnable_schedule: bool = True,
        stochastic_sampler: bool = True,
        seed: int = 42,
        device: str = "auto",
    ):
        self.steps = steps
        self.batch_size = batch_size
        self.dim_t = dim_t
        self.num_layers = num_layers
        self.d_token = d_token
        self.num_timesteps = num_timesteps
        self.lr = lr
        self.ema_decay = ema_decay
        self.learnable_schedule = learnable_schedule
        self.stochastic_sampler = stochastic_sampler
        self.seed = seed
        if device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

    def fit(self, df: pd.DataFrame) -> dict:
        np.random.seed(self.seed)
        torch.manual_seed(self.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.seed)

        self.orig_cols = list(df.columns)
        self.num_cols, self.cat_cols, self.int_cols = split_columns(df)
        self.d_numerical = len(self.num_cols)

        # 1. Preprocessing numerico (media per eventuali NA + QuantileTransformer normale)
        if self.d_numerical > 0:
            num_df = df[self.num_cols].astype("float64").copy()
            num_df = num_df.fillna(num_df.mean().fillna(0.0))
            n_quantiles = max(2, min(len(num_df), 1000))
            self.qt = QuantileTransformer(
                n_quantiles=n_quantiles,
                output_distribution="normal",
                subsample=int(1e9),
                random_state=self.seed,
            )
            X_num = self.qt.fit_transform(num_df.to_numpy(dtype=np.float64)).astype(np.float32)
            X_num = np.nan_to_num(X_num, nan=0.0, posinf=5.0, neginf=-5.0)
        else:
            self.qt = None
            X_num = np.zeros((len(df), 0), dtype=np.float32)

        # 2. Preprocessing categorico (NA -> token dedicato + OrdinalEncoder)
        if len(self.cat_cols) > 0:
            cat_df = df[self.cat_cols].astype("string").fillna(NA_TOKEN).astype(str)
            self.oe = OrdinalEncoder(dtype=np.int64)
            X_cat = self.oe.fit_transform(cat_df.to_numpy())
            self.categories = np.array([len(c) for c in self.oe.categories_], dtype=np.int64)
        else:
            self.oe = None
            X_cat = np.zeros((len(df), 0), dtype=np.int64)
            self.categories = np.array([], dtype=np.int64)

        X_all = torch.cat(
            [torch.from_numpy(X_num).float(), torch.from_numpy(X_cat).float()],
            dim=1,
        )
        bs = min(self.batch_size, max(2, len(X_all)))
        loader = DataLoader(TensorDataset(X_all), batch_size=bs, shuffle=True, num_workers=0)

        # 3. Architettura TabDiff
        num_sched = "power_mean_per_column" if (self.learnable_schedule and self.d_numerical > 0) else "power_mean"
        cat_sched = "log_linear_per_column" if (self.learnable_schedule and len(self.categories) > 0) else "log_linear"

        backbone = UniModMLP(
            d_numerical=self.d_numerical,
            categories=(self.categories + 1).tolist(),
            num_layers=self.num_layers,
            d_token=self.d_token,
            n_head=1,
            factor=32,
            bias=True,
            dim_t=self.dim_t,
            use_mlp=True,
        )
        model = Model(backbone, precond=True, sigma_data=1.0, net_conditioning="sigma").to(self.device)
        self.diffusion = UnifiedCtimeDiffusion(
            num_classes=self.categories,
            num_numerical_features=self.d_numerical,
            denoise_fn=model,
            y_only_model=None,
            num_timesteps=self.num_timesteps,
            scheduler=num_sched,
            cat_scheduler=cat_sched,
            noise_dist="uniform_t",
            edm_params={"precond": True, "sigma_data": 1.0, "net_conditioning": "sigma"},
            noise_dist_params={"P_mean": -1.2, "P_std": 1.2},
            noise_schedule_params={
                "sigma_min": 0.002, "sigma_max": 80.0, "rho": 7.0,
                "eps_max": 1e-3, "eps_min": 1e-5,
                "rho_init": 7.0, "rho_offset": 5.0,
                "k_init": -6.0, "k_offset": 1.0,
            },
            sampler_params={
                "stochastic_sampler": self.stochastic_sampler,
                "second_order_correction": self.stochastic_sampler,
            },
            device=self.device,
        ).to(self.device)

        optimizer = torch.optim.AdamW(self.diffusion.parameters(), lr=self.lr, weight_decay=0.0)
        lr_scheduler = ReduceLROnPlateau(optimizer, mode="min", factor=0.9, patience=50)

        ema_model = deepcopy(self.diffusion._denoise_fn)
        ema_num = deepcopy(self.diffusion.num_schedule)
        ema_cat = deepcopy(self.diffusion.cat_schedule)
        for m in (ema_model, ema_num, ema_cat):
            for p in m.parameters():
                p.detach_()

        t0 = time.time()
        global_step = 0
        final_loss = 0.0
        n_params = sum(p.numel() for p in self.diffusion.parameters())
        print(f"    Modello pronto ({n_params:,} parametri su {self.device}) — avvio {self.steps} epoche...", flush=True)
        pbar = tqdm(range(self.steps), desc="    Training", unit="ep", ncols=95)
        for epoch in pbar:
            self.diffusion.train()
            ep_loss = 0.0
            cnt = 0
            for (bx,) in loader:
                if len(bx) < 2:
                    continue
                bx = bx.to(self.device)
                optimizer.zero_grad()
                dloss, closs = self.diffusion.mixed_loss(bx)
                loss = dloss.to(self.device) + closs.to(self.device)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.diffusion.parameters(), max_norm=5.0)
                optimizer.step()

                global_step += 1
                eff_decay = min(self.ema_decay, (1.0 + global_step) / (10.0 + global_step))
                update_ema(ema_model.parameters(), self.diffusion._denoise_fn.parameters(), eff_decay)
                update_ema(ema_num.parameters(), self.diffusion.num_schedule.parameters(), eff_decay)
                update_ema(ema_cat.parameters(), self.diffusion.cat_schedule.parameters(), eff_decay)

                ep_loss += float(loss.detach().cpu().item()) * len(bx)
                cnt += len(bx)

            avg_loss = ep_loss / max(1, cnt)
            final_loss = avg_loss
            lr_scheduler.step(avg_loss)
            pbar.set_postfix(loss=f"{avg_loss:.4f}", lr=f"{optimizer.param_groups[0]['lr']:.1e}")

        print(f"    Training completato in {time.time() - t0:.1f}s (loss finale={final_loss:.4f})", flush=True)

        # Carica pesi EMA nel modello per il campionamento
        self.diffusion._denoise_fn.load_state_dict(ema_model.state_dict())
        self.diffusion.num_schedule.load_state_dict(ema_num.state_dict())
        self.diffusion.cat_schedule.load_state_dict(ema_cat.state_dict())
        self.diffusion.eval()

        return {
            "train_seconds": round(time.time() - t0, 2),
            "final_loss": round(final_loss, 4),
            "n_params": sum(p.numel() for p in self.diffusion.parameters()),
        }

    def sample(self, n_rows: int, batch_size: int = 10000) -> pd.DataFrame:
        samples = []
        remaining = n_rows
        attempts = 0
        while remaining > 0 and attempts < 30:
            attempts += 1
            cur_b = min(batch_size, remaining)
            s = self.diffusion.sample(cur_b)
            mask_bad = torch.any(torch.isnan(s) | torch.isinf(s), dim=1)
            valid = s[~mask_bad]
            if valid.shape[0] > 0:
                samples.append(valid)
                remaining -= valid.shape[0]

        x_gen = torch.cat(samples, dim=0)[:n_rows].numpy()
        out = pd.DataFrame(index=range(len(x_gen)))

        if self.d_numerical > 0:
            x_num = np.clip(x_gen[:, :self.d_numerical].astype(np.float64), -5.2, 5.2)
            inv_num = self.qt.inverse_transform(x_num)
            for i, col in enumerate(self.num_cols):
                vals = inv_num[:, i]
                if col in self.int_cols:
                    out[col] = np.rint(vals).astype(np.int64)
                else:
                    out[col] = vals

        if len(self.cat_cols) > 0:
            x_cat = np.rint(x_gen[:, self.d_numerical:]).astype(np.int64)
            for i, k in enumerate(self.categories):
                x_cat[:, i] = np.clip(x_cat[:, i], 0, k - 1)
            inv_cat = self.oe.inverse_transform(x_cat)
            for i, col in enumerate(self.cat_cols):
                out[col] = pd.Series(inv_cat[:, i], dtype="object").replace(NA_TOKEN, np.nan)

        return out[self.orig_cols].reset_index(drop=True)

    def sample_minority(self, target: str, minority_label: str, n_needed: int) -> pd.DataFrame:
        """Campiona da TabDiff e filtra la classe minoritaria fino a raggiungere n_needed righe."""
        collected = []
        total = 0
        rounds = 0
        while total < n_needed and rounds < 40:
            rounds += 1
            # Stima adattiva del batch da campionare per minimizzare i round
            draw = min(max(n_needed * 3, 2000), 15000)
            batch = self.sample(draw)
            min_rows = batch[batch[target].astype(str) == str(minority_label)]
            if len(min_rows) > 0:
                collected.append(min_rows)
                total += len(min_rows)
        if not collected:
            raise RuntimeError(f"Nessuna riga della classe minoritaria '{minority_label}' generata.")
        return pd.concat(collected, ignore_index=True).iloc[:n_needed].reset_index(drop=True)


def run_all(datasets: list, steps: int, dim_t: int, batch_size: int, run_ablations: bool):
    device_str = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"=== TabDiff OB2 | device={device_str} | steps={steps} | dim_t={dim_t} | batch_size={batch_size} ===")
    if torch.cuda.is_available():
        print(f"GPU attiva: {torch.cuda.get_device_name(0)}")

    summary = []
    for name in datasets:
        meta = DATASETS_META[name]
        target = meta["target"]
        min_label = meta["minority_label"]

        print(f"\n==================== [{name.upper()}] ====================")
        df_clean = enforce_dtypes(name, pd.read_csv(CLEAN_DIR / f"{name}_clean.csv"))

        # Split stratificato 80/20 (salvato per riuso in Fase 3 e 4)
        train_df, test_df = train_test_split(
            df_clean,
            test_size=0.20,
            stratify=df_clean[target],
            random_state=42,
        )
        train_df = train_df.reset_index(drop=True)
        test_df = test_df.reset_index(drop=True)
        train_df.to_csv(SPLIT_DIR / f"{name}_train.csv", index=False)
        test_df.to_csv(SPLIT_DIR / f"{name}_test.csv", index=False)

        vc = train_df[target].value_counts()
        n_min = int(vc[min_label])
        n_maj = int(len(train_df) - n_min)
        n_to_add = max(0, n_maj - n_min)
        print(f"[{name}] Train={len(train_df)} (maj={n_maj}, min={n_min}) | Test={len(test_df)} | da generare per 50/50: +{n_to_add}")

        # 1. TabDiff principale (Learnable Schedule, dati puliti)
        runner = TabDiffRunner(
            steps=steps, batch_size=batch_size, dim_t=dim_t,
            learnable_schedule=True, seed=42,
        )
        fit_info = runner.fit(train_df)

        t_s = time.time()
        print(f"[{name}] Campionamento {len(train_df)} righe sintetiche (full)...", flush=True)
        synth_full = runner.sample(len(train_df))
        print(f"[{name}] Campionamento +{n_to_add} righe classe minoritaria ('{min_label}')...", flush=True)
        synth_min = runner.sample_minority(target, min_label, n_to_add)
        sample_sec = round(time.time() - t_s, 2)

        train_balanced = pd.concat([train_df, synth_min], ignore_index=True)
        train_balanced = train_balanced.sample(frac=1.0, random_state=42).reset_index(drop=True)

        synth_full.to_csv(BAL_DIR / f"{name}_synth_full.csv", index=False)
        synth_min.to_csv(BAL_DIR / f"{name}_synth_minority.csv", index=False)
        train_balanced.to_csv(BAL_DIR / f"{name}_train_balanced.csv", index=False)

        print(f"[{name}] Completato: train={fit_info['train_seconds']}s, sample={sample_sec}s | bilanciato={len(train_balanced)} righe")

        summary.append({
            "dataset": name,
            "device": device_str,
            "train_rows": len(train_df),
            "test_rows": len(test_df),
            "maj_train": n_maj,
            "min_train": n_min,
            "added_minority": len(synth_min),
            "balanced_train_rows": len(train_balanced),
            "steps": steps,
            "dim_t": dim_t,
            "n_params": fit_info["n_params"],
            "train_seconds": fit_info["train_seconds"],
            "sample_seconds": sample_sec,
            "final_loss": fit_info["final_loss"],
        })

        # 2. Ablation RQ3a: Schedule Fisso (non-learnable) su adult e shoppers
        if run_ablations and name in ("adult", "shoppers"):
            print(f"[{name}] Ablation RQ3 (Schedule Fisso, non-learnable)...")
            runner_fix = TabDiffRunner(
                steps=steps, batch_size=batch_size, dim_t=dim_t,
                learnable_schedule=False, seed=42,
            )
            runner_fix.fit(train_df)
            synth_fix = runner_fix.sample(len(train_df))
            synth_fix.to_csv(BAL_DIR / f"{name}_synth_fixed.csv", index=False)

        # 3. Ablation RQ3b: Dati grezzi (con NA/outlier non puliti) su adult e default
        if run_ablations and name in ("adult", "default"):
            print(f"[{name}] Ablation RQ3 (Dati grezzi con NA/outlier)...")
            df_raw = enforce_dtypes(name, pd.read_csv(RAW_DIR / f"{name}.csv"))
            raw_train, _ = train_test_split(
                df_raw, test_size=0.20, stratify=df_raw[target], random_state=42
            )
            runner_raw = TabDiffRunner(
                steps=steps, batch_size=batch_size, dim_t=dim_t,
                learnable_schedule=True, seed=42,
            )
            runner_raw.fit(raw_train.reset_index(drop=True))
            synth_raw = runner_raw.sample(len(raw_train))
            synth_raw.to_csv(BAL_DIR / f"{name}_synth_raw.csv", index=False)

    sum_df = pd.DataFrame(summary)
    sum_df.to_csv(RES_DIR / "02_training_summary.csv", index=False)
    print("\n=== Riepilogo addestramento salvato in results/02_training_summary.csv ===")
    print(sum_df.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fase 2 OB2: Addestramento TabDiff e bilanciamento")
    parser.add_argument(
        "--datasets", nargs="+",
        default=["adult", "default", "shoppers", "magic", "bank"],
        help="Lista di dataset da elaborare",
    )
    parser.add_argument("--steps", type=int, default=1000, help="Epoche di addestramento")
    parser.add_argument("--dim_t", type=int, default=512, help="Dimensione nascosta MLP")
    parser.add_argument("--batch_size", type=int, default=2048, help="Batch size")
    parser.add_argument("--no_ablations", action="store_true", help="Salta esperimenti RQ3 extra")
    args = parser.parse_args()

    run_all(
        datasets=args.datasets,
        steps=args.steps,
        dim_t=args.dim_t,
        batch_size=args.batch_size,
        run_ablations=not args.no_ablations,
    )
