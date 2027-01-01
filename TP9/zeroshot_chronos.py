"""TP9 : prévisions zéro-shot avec Chronos-2."""

import argparse
import time

import numpy as np
import torch
from chronos import Chronos2Pipeline

from data import L, H, QUANTILES, load_series, load_windows
from metrics import save_preds


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--fold", type=int, choices=[1, 2, 3], required=True)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--context-length", type=int, default=L)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--cross-learning", action="store_true")
    parser.add_argument("--tag", default="")
    args = parser.parse_args()

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA demandé mais indisponible.")

    w = load_windows(args.fold)

    if args.context_length == L:
        ctx = w["ctx_test"]
    else:
        y, _, _ = load_series()
        t = w["origin_test"].numpy()
        c = w["client_test"].numpy()
        offsets = np.arange(-args.context_length, 0)
        ctx = torch.from_numpy(y[t[:, None] + offsets, c[:, None]])

    print(f"Modèle : {args.model_id}")
    print(f"Pli : {args.fold} | Device : {device}")
    print(f"Contexte : {args.context_length} | Fenêtres : {len(ctx)}")

    pipe = Chronos2Pipeline.from_pretrained(
        args.model_id,
        device_map=str(device)
    )
    n_params = sum(p.numel() for p in pipe.model.parameters())
    print(f"Paramètres : {n_params:,}")

    inputs = ctx.float().unsqueeze(1)

    sync = torch.cuda.synchronize if device.type == "cuda" else (lambda: None)
    sync()
    t0 = time.perf_counter()

    quantiles, _ = pipe.predict_quantiles(
        inputs,
        prediction_length=H,
        quantile_levels=QUANTILES.tolist(),
        batch_size=args.batch_size,
        cross_learning=args.cross_learning
    )

    sync()
    infer_s = time.perf_counter() - t0

    q_hat = torch.stack([q[0] for q in quantiles])

    name = args.model_id.split("/")[-1]
    if args.context_length != L:
        name += f"-ctx{args.context_length}"
    if args.cross_learning:
        name += "-xl"
    if args.tag:
        name += f"-{args.tag}"

    save_preds(
        name,
        w,
        q_hat,
        n_params=n_params,
        train_s=0.0,
        infer_s=infer_s,
        device=torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        seed=0
    )

    print(
        f"Inférence : {infer_s:.1f} s pour {len(q_hat)} fenêtres "
        f"({1000 * infer_s / len(q_hat):.1f} s / 1 000)"
    )


if __name__ == "__main__":
    main()
