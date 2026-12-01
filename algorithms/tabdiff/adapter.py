"""SynthBridge adapter for TabDiff (Shi et al., ICLR 2025).

Official reference repository (MIT License):
    https://github.com/MinkaiXu/TabDiff
"""

from copy import deepcopy
import time
import numpy as np
import pandas as pd
from sklearn.preprocessing import OrdinalEncoder, QuantileTransformer
import torch
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader, TensorDataset

from tabdiff_core.main_modules import Model, UniModMLP
from tabdiff_core.unified_ctime_diffusion import UnifiedCtimeDiffusion


NA_TOKEN = "<SYNTHBRIDGE_NA>"


def _update_ema(target_params, source_params, rate: float) -> None:
    for target, source in zip(target_params, source_params):
        target.detach().mul_(rate).add_(source.detach(), alpha=1.0 - rate)


def _safe_progress(info: dict, frac: float, msg: str) -> None:
    """Chiama info['progress'] gestendo eventuali lock transitori di progress.json su Windows."""
    fn = info.get("progress")
    if fn is None:
        return
    for _ in range(3):
        try:
            fn(frac, msg)
            return
        except PermissionError:
            time.sleep(0.05)


def generate(data: pd.DataFrame, n_rows: int, params: dict, info: dict) -> pd.DataFrame:
    seed = int(info.get("seed", 42))
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"TabDiff device: {device}")

    orig_cols = list(data.columns)
    num_cols = list(info["numeric_columns"])
    cat_cols = list(info["categorical_columns"])
    int_cols = set(info["integer_columns"])

    _safe_progress(info, 0.05, "preprocessing")

    # 1. Preprocessing numerico: imputazione NA con media + QuantileTransformer (normale)
    d_numerical = len(num_cols)
    qt = None
    if d_numerical > 0:
        num_df = data[num_cols].astype("float64").copy()
        means = num_df.mean().fillna(0.0)
        num_df = num_df.fillna(means)
        n_quantiles = max(2, min(len(num_df), 1000))
        qt = QuantileTransformer(
            n_quantiles=n_quantiles,
            output_distribution="normal",
            subsample=int(1e9),
            random_state=seed,
        )
        X_num = qt.fit_transform(num_df.to_numpy(dtype=np.float64)).astype(np.float32)
        X_num = np.nan_to_num(X_num, nan=0.0, posinf=5.0, neginf=-5.0)
    else:
        X_num = np.zeros((len(data), 0), dtype=np.float32)

    # 2. Preprocessing categorico: NA -> token dedicato + OrdinalEncoder
    oe = None
    if len(cat_cols) > 0:
        cat_df = data[cat_cols].astype("string").fillna(NA_TOKEN).astype(str)
        oe = OrdinalEncoder(dtype=np.int64)
        X_cat = oe.fit_transform(cat_df.to_numpy())
        categories = np.array([len(c) for c in oe.categories_], dtype=np.int64)
    else:
        X_cat = np.zeros((len(data), 0), dtype=np.int64)
        categories = np.array([], dtype=np.int64)

    X_all = torch.cat(
        [
            torch.from_numpy(X_num).float(),
            torch.from_numpy(X_cat).float(),
        ],
        dim=1,
    )

    batch_size = min(int(params["batch_size"]), max(1, len(X_all)))
    train_loader = DataLoader(
        TensorDataset(X_all),
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
    )

    # 3. Costruzione architettura TabDiff (UniModMLP + EDM Precond + UnifiedCtimeDiffusion)
    learnable = bool(params["learnable_schedule"])
    num_scheduler = (
        "power_mean_per_column" if (learnable and d_numerical > 0) else "power_mean"
    )
    cat_scheduler = (
        "log_linear_per_column" if (learnable and len(categories) > 0) else "log_linear"
    )

    backbone = UniModMLP(
        d_numerical=d_numerical,
        categories=(categories + 1).tolist(),
        num_layers=int(params["num_layers"]),
        d_token=int(params["d_token"]),
        n_head=1,
        factor=32,
        bias=True,
        dim_t=int(params["dim_t"]),
        use_mlp=True,
    )
    model = Model(
        backbone,
        precond=True,
        sigma_data=1.0,
        net_conditioning="sigma",
    ).to(device)

    diffusion = UnifiedCtimeDiffusion(
        num_classes=categories,
        num_numerical_features=d_numerical,
        denoise_fn=model,
        y_only_model=None,
        num_timesteps=int(params["num_timesteps"]),
        scheduler=num_scheduler,
        cat_scheduler=cat_scheduler,
        noise_dist="uniform_t",
        edm_params={"precond": True, "sigma_data": 1.0, "net_conditioning": "sigma"},
        noise_dist_params={"P_mean": -1.2, "P_std": 1.2},
        noise_schedule_params={
            "sigma_min": 0.002,
            "sigma_max": 80.0,
            "rho": 7.0,
            "eps_max": 1e-3,
            "eps_min": 1e-5,
            "rho_init": 7.0,
            "rho_offset": 5.0,
            "k_init": -6.0,
            "k_offset": 1.0,
        },
        sampler_params={
            "stochastic_sampler": bool(params["stochastic_sampler"]),
            "second_order_correction": bool(params["stochastic_sampler"]),
        },
        device=device,
    ).to(device)

    n_params = sum(p.numel() for p in diffusion.parameters())
    print(f"TabDiff parameters: {n_params:,}")

    # 4. Addestramento con AdamW + ReduceLROnPlateau + EMA
    steps = int(params["steps"])
    lr = float(params["lr"])
    ema_decay = float(params["ema_decay"])

    optimizer = torch.optim.AdamW(diffusion.parameters(), lr=lr, weight_decay=0.0)
    lr_scheduler = ReduceLROnPlateau(optimizer, mode="min", factor=0.9, patience=50)

    ema_model = deepcopy(diffusion._denoise_fn)
    ema_num_schedule = deepcopy(diffusion.num_schedule)
    ema_cat_schedule = deepcopy(diffusion.cat_schedule)
    for m in (ema_model, ema_num_schedule, ema_cat_schedule):
        for p in m.parameters():
            p.detach_()

    report_every = max(1, steps // 10)
    last_report_time = time.monotonic()
    global_step = 0
    _safe_progress(info, 0.10, f"addestramento TabDiff ({steps} epoche)")

    for epoch in range(steps):
        diffusion.train()
        closs_weight = 1.0
        dloss_weight = 1.0

        epoch_dloss = 0.0
        epoch_closs = 0.0
        count = 0

        for (batch_x,) in train_loader:
            batch_x = batch_x.to(device)
            optimizer.zero_grad()
            dloss, closs = diffusion.mixed_loss(batch_x)
            loss = dloss_weight * dloss + closs_weight * closs
            loss.backward()
            torch.nn.utils.clip_grad_norm_(diffusion.parameters(), max_norm=5.0)
            optimizer.step()

            global_step += 1
            eff_decay = min(ema_decay, (1.0 + global_step) / (10.0 + global_step))
            _update_ema(ema_model.parameters(), diffusion._denoise_fn.parameters(), eff_decay)
            _update_ema(
                ema_num_schedule.parameters(),
                diffusion.num_schedule.parameters(),
                eff_decay,
            )
            _update_ema(
                ema_cat_schedule.parameters(),
                diffusion.cat_schedule.parameters(),
                eff_decay,
            )

            bs = len(batch_x)
            epoch_dloss += float(dloss.detach().cpu().item()) * bs
            epoch_closs += float(closs.detach().cpu().item()) * bs
            count += bs

        avg_loss = (epoch_dloss + epoch_closs) / max(1, count)
        lr_scheduler.step(avg_loss)

        now = time.monotonic()
        if ((epoch + 1) % report_every == 0 and (now - last_report_time) >= 0.5) or (epoch + 1) == steps:
            frac = 0.10 + 0.70 * ((epoch + 1) / steps)
            _safe_progress(info, frac, f"epoca {epoch + 1}/{steps} (loss={avg_loss:.4f})")
            last_report_time = now

    # 5. Campionamento con pesi EMA
    _safe_progress(info, 0.85, f"campionamento ({n_rows} righe)")
    diffusion._denoise_fn.load_state_dict(ema_model.state_dict())
    diffusion.num_schedule.load_state_dict(ema_num_schedule.state_dict())
    diffusion.cat_schedule.load_state_dict(ema_cat_schedule.state_dict())
    diffusion.eval()

    sample_batch = min(max(n_rows, 1), 10000)
    samples = []
    remaining = n_rows
    attempts = 0
    while remaining > 0 and attempts < 20:
        attempts += 1
        cur_b = min(sample_batch, remaining)
        s = diffusion.sample(cur_b)
        mask_nan = torch.any(torch.isnan(s) | torch.isinf(s), dim=1)
        valid = s[~mask_nan]
        if valid.shape[0] > 0:
            samples.append(valid)
            remaining -= valid.shape[0]

    if not samples:
        raise RuntimeError("TabDiff ha generato solo valori NaN/Inf durante il campionamento.")

    x_gen = torch.cat(samples, dim=0)[:n_rows].numpy()

    # 6. Decodifica nello spazio originale
    _safe_progress(info, 0.95, "decodifica")
    out = pd.DataFrame(index=range(len(x_gen)))

    if d_numerical > 0:
        x_gen_num = x_gen[:, :d_numerical].astype(np.float64)
        x_gen_num = np.clip(x_gen_num, -5.2, 5.2)
        inv_num = qt.inverse_transform(x_gen_num)
        for i, col in enumerate(num_cols):
            vals = inv_num[:, i]
            if col in int_cols:
                out[col] = pd.Series(np.rint(vals), dtype="Int64")
            else:
                out[col] = vals

    if len(cat_cols) > 0:
        x_gen_cat = np.rint(x_gen[:, d_numerical:]).astype(np.int64)
        for i, k in enumerate(categories):
            x_gen_cat[:, i] = np.clip(x_gen_cat[:, i], 0, k - 1)
        inv_cat = oe.inverse_transform(x_gen_cat)
        for i, col in enumerate(cat_cols):
            s = pd.Series(inv_cat[:, i], dtype="object").replace(NA_TOKEN, pd.NA)
            out[col] = s

    return out[orig_cols].reset_index(drop=True)
