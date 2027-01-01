"""TP9 : entraînement des modèles probabilistes par pli."""
import argparse
import copy
import os
import time

import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter

from data import (
    L, H, QUANTILES, WORK_DIR,
    seed_everything, get_device, load_series,
    fit_scaler, load_windows, sample_windows,
)
from metrics import pinball_loss, save_preds
from models import build_model, count_parameters


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True,
                        choices=["dlinear", "lstm", "tcn", "patchtst"])
    parser.add_argument("--fold", type=int, required=True, choices=[1, 2, 3])
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--leak", choices=["none", "scaler", "windows"],
                        default="none")
    args = parser.parse_args()

    seed_everything(args.seed)
    device = get_device()
    y, timestamps, clients = load_series()
    w = load_windows(args.fold)

    # ------------------------------------------------------------
    # 1. Normalisation : par défaut, statistiques sur l'entraînement
    # ------------------------------------------------------------
    b = {
        "train_end": w["train_end"],
        "val_end": w["val_end"],
        "test_end": w["test_end"],
    }

    scaler_end = len(y) if args.leak == "scaler" else b["train_end"]
    mu, sd = fit_scaler(y, scaler_end)

    mu_t = torch.from_numpy(mu.astype(np.float32)).to(device)
    sd_t = torch.from_numpy(sd.astype(np.float32)).to(device)

    yn = torch.from_numpy(
        ((y - mu) / sd).astype(np.float32)
    ).to(device)

    sample_end = len(y) if args.leak == "windows" else b["train_end"]

    # ------------------------------------------------------------
    # 2. Modèle, optimiseur et loss
    # ------------------------------------------------------------
    model = build_model(args.model, L, H, len(QUANTILES)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    alphas = QUANTILES.to(device)

    n_params = count_parameters(model)
    print(f"Modèle : {args.model} | pli : {args.fold}")
    print(f"Device : {device} | paramètres : {n_params:,}")
    print(f"Étapes : {args.steps} | batch : {args.batch}")
    print(f"Fuite volontaire : {args.leak}")

    gen = torch.Generator(device="cpu")
    gen.manual_seed(args.seed)

    # ------------------------------------------------------------
    # 3. Préparation de la validation
    # ------------------------------------------------------------
    ctx_val = w["ctx_val"].to(device)
    y_val = w["y_val"].to(device)
    c_val = w["client_val"].to(device)

    def normalize(x, clients_idx):
        return (
            (x - mu_t[clients_idx, None])
            / sd_t[clients_idx, None]
        )

    ctx_val_n = normalize(ctx_val, c_val)
    y_val_n = normalize(y_val, c_val)

    # ------------------------------------------------------------
    # 4. Entraînement et sélection du meilleur checkpoint
    # ------------------------------------------------------------
    log_dir = os.path.join(
        "runs", f"{args.model}_fold{args.fold}_{args.leak}"
    )
    writer = SummaryWriter(log_dir)

    best_val = float("inf")
    best_step = 0
    best_state = None
    train_start = time.perf_counter()

    for step in range(1, args.steps + 1):
        model.train()
        x, tgt = sample_windows(yn, sample_end, args.batch, gen)

        optimizer.zero_grad(set_to_none=True)
        q_hat = model(x)
        loss = pinball_loss(q_hat, tgt, alphas).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        writer.add_scalar("train/pinball", loss.item(), step)

        if step % 200 == 0 or step == args.steps:
            model.eval()
            with torch.no_grad():
                q_val = model(ctx_val_n)
                val_loss = pinball_loss(
                    q_val, y_val_n, alphas
                ).mean().item()

            writer.add_scalar("validation/pinball", val_loss, step)
            print(
                f"step {step:4d}/{args.steps} | "
                f"train {loss.item():.5f} | "
                f"validation {val_loss:.5f}"
            )

            if val_loss < best_val:
                best_val = val_loss
                best_step = step
                best_state = copy.deepcopy(model.state_dict())

    train_s = time.perf_counter() - train_start
    writer.close()

    if best_state is None:
        raise RuntimeError("Aucun checkpoint de validation sauvegardé.")

    model.load_state_dict(best_state)
    print(
        f"Meilleur checkpoint : step {best_step}, "
        f"validation pinball = {best_val:.6f}"
    )

    # ------------------------------------------------------------
    # 5. Prédictions sur le test, reconversion en kW
    # ------------------------------------------------------------
    model.eval()
    ctx_test = w["ctx_test"].to(device)
    c_test = w["client_test"].to(device)
    ctx_test_n = normalize(ctx_test, c_test)

    infer_start = time.perf_counter()
    with torch.no_grad():
        q_n = model(ctx_test_n)
    infer_s = time.perf_counter() - infer_start

    q_hat = (
        q_n.cpu() * torch.from_numpy(sd.astype(np.float32))[c_test.cpu(), None, None]
        + torch.from_numpy(mu.astype(np.float32))[c_test.cpu(), None, None]
    )

    name = args.model if args.leak == "none" else f"{args.model}_{args.leak}"

    save_preds(
        name,
        w,
        q_hat,
        n_params=n_params,
        train_s=train_s,
        infer_s=infer_s,
        best_step=best_step,
        best_val=best_val,
        device=str(device),
        seed=args.seed,
        leak=args.leak,
    )

    print(
        f"Terminé : {args.model}, pli {args.fold} | "
        f"entraînement {train_s:.1f}s | "
        f"inférence {infer_s:.2f}s"
    )


if __name__ == "__main__":
    main()
