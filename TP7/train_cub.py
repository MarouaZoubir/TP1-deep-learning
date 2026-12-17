"""TP7 : recherche d'images sur CUB-200-2011."""

import argparse
import copy
import os
import time

import torch
from torch.utils.tensorboard import SummaryWriter

from common import (
    CUBDataset, EmbeddingNet, PKSampler, append_csv,
    cub_test_transform, cub_train_transform, get_device,
    make_loader, recall_at_k, seed_everything
)
from losses import ArcFaceHead, batch_hard_triplet


p = argparse.ArgumentParser()
p.add_argument("--tag", required=True)
p.add_argument("--loss", required=True, choices=["none", "triplet", "arcface"])
p.add_argument("--epochs", type=int, default=15)
p.add_argument("--val-classes", type=int, default=20)
p.add_argument("--P", type=int, default=16)
p.add_argument("--K", type=int, default=4)
p.add_argument("--dim", type=int, default=128)
p.add_argument("--margin", type=float, default=0.2)
p.add_argument("--arc-s", type=float, default=30.0)
p.add_argument("--arc-m", type=float, default=0.3)
p.add_argument("--lr", type=float, default=1e-4)
p.add_argument("--lr-head", type=float, default=1e-3)
p.add_argument("--workers", type=int, default=3)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--out", default="checkpoints")
args = p.parse_args()


seed_everything(args.seed)
device = get_device()

os.makedirs(args.out, exist_ok=True)
writer = SummaryWriter(f"runs/cub_{args.tag}")

n_fit = 100 - args.val_classes

train_ds = CUBDataset(
    "train", cub_train_transform(), labels=range(n_fit)
)

fit_eval = make_loader(
    CUBDataset("train", cub_test_transform(), labels=range(n_fit)),
    128, workers=args.workers
)

val_loader = make_loader(
    CUBDataset(
        "train", cub_test_transform(),
        labels=range(n_fit, 100)
    ),
    128, workers=args.workers
) if args.val_classes else None

test_loader = make_loader(
    CUBDataset("test", cub_test_transform()),
    128, workers=args.workers
)

print(
    f"Entraînement : {len(train_ds)} images ({n_fit} classes), "
    f"validation : {len(val_loader.dataset) if val_loader else 0} images, "
    f"test : {len(test_loader.dataset)} images"
)

model = EmbeddingNet(args.dim).to(device)
model = model.to(memory_format=torch.channels_last)

raw = args.loss == "none"


@torch.no_grad()
def embed(loader):
    model.eval()
    E, Y = [], []

    for x, y in loader:
        x = x.to(device, non_blocking=True)
        x = x.to(memory_format=torch.channels_last)

        with torch.autocast(
            device.type,
            dtype=torch.bfloat16,
            enabled=device.type == "cuda"
        ):
            E.append(model(x, raw=raw).float().cpu())

        Y.append(y)

    return torch.cat(E), torch.cat(Y)


def evaluate(loader):
    e, y = embed(loader)
    return recall_at_k(e, y, device=device)


t_start = time.time()
best_epoch = 0
best_val = -1.0

if args.loss != "none":

    sampler = PKSampler(
        train_ds.labels, args.P, args.K, seed=args.seed
    )

    loader = make_loader(
        train_ds,
        workers=args.workers,
        seed=args.seed,
        batch_sampler=sampler
    )

    head = None

    groups = [
        {"params": model.backbone.parameters(), "lr": args.lr},
        {"params": model.proj.parameters(), "lr": args.lr_head}
    ]

    if args.loss == "arcface":
        head = ArcFaceHead(
            args.dim,
            n_classes=n_fit,
            s=args.arc_s,
            m=args.arc_m
        ).to(device)

        groups.append({
            "params": head.parameters(),
            "lr": 10 * args.lr_head
        })

    opt = torch.optim.AdamW(groups, weight_decay=1e-4)

    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=args.epochs * len(loader)
    )

    best_state = None

    for epoch in range(1, args.epochs + 1):

        model.train()
        if head is not None:
            head.train()

        t0 = time.time()
        run = 0.0
        active = 0.0

        for x, y in loader:

            x = x.to(device, non_blocking=True)
            x = x.to(memory_format=torch.channels_last)
            y = y.to(device)

            # Forward en bf16
            with torch.autocast(
                device.type,
                dtype=torch.bfloat16,
                enabled=device.type == "cuda"
            ):
                emb = model(x)

            # Pertes en FP32, hors autocast
            emb = emb.float()

            if args.loss == "triplet":
                loss, frac_active = batch_hard_triplet(
                    emb, y, args.margin
                )
                active += frac_active.item()

            else:
                loss = head(emb, y)

            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()

            run += loss.item()

        run /= len(loader)

        writer.add_scalar("train/loss", run, epoch)

        msg = f"époque {epoch:2d}  perte {run:.4f}"

        if args.loss == "triplet":
            active /= len(loader)
            writer.add_scalar("train/active", active, epoch)
            msg += f"  ancres actives {active:.3f}"

        if val_loader is not None:
            rec_val = evaluate(val_loader)

            for k, v in rec_val.items():
                writer.add_scalar(f"val/recall@{k}", v, epoch)

            if rec_val[1] > best_val:
                best_val = rec_val[1]
                best_epoch = epoch
                best_state = copy.deepcopy(model.state_dict())

            msg += f"  R@1 val {rec_val[1]:.4f}"

        print(f"{msg}  {time.time() - t0:.1f} s")

    if best_state is not None:
        model.load_state_dict(best_state)
    else:
        best_epoch = args.epochs

    torch.save(
        {
            "model": model.state_dict(),
            "epoch": best_epoch,
            "args": vars(args)
        },
        f"{args.out}/cub_{args.tag}.pt"
    )

elif val_loader is not None:
    best_val = evaluate(val_loader)[1]


# Évaluation finale : test mesuré une seule fois
rec = evaluate(test_loader)

# Mesure complémentaire sur les classes vues à l'entraînement
rec_fit = evaluate(fit_eval)

row = dict(
    tag=args.tag,
    loss=args.loss,
    epochs=0 if raw else args.epochs,
    best_epoch=best_epoch,
    seed=args.seed,
    margin=args.margin,
    arc_s=args.arc_s,
    arc_m=args.arc_m,
    R1_val=round(best_val, 4),
    **{f"R@{k}": round(v, 4) for k, v in rec.items()},
    R1_train_classes=round(rec_fit[1], 4),
    total_min=round((time.time() - t_start) / 60, 1)
)

append_csv("results_cub.csv", row)

print(row)
writer.close()
