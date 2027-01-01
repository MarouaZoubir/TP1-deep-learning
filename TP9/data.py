"""TP9 : données, plis du backtesting, normalisation par pli, fenêtres."""
import hashlib
import os
import random

import numpy as np
import torch

DATA_DIR = os.environ.get("TP9_DATA", "./data")
WORK_DIR = os.environ.get("TP9_WORK", "./work")

L, H = 336, 24
M = 24
VAL_DAYS = TEST_DAYS = 28
FOLDS = {
    1: "2014-04-07 00:00",
    2: "2014-08-04 00:00",
    3: "2014-12-01 00:00",
}
QUANTILES = torch.tensor([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9])
MEDIAN = 4


def seed_everything(seed: int = 0) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_series():
    """Renvoie y (T, C), les horodatages et les noms des clients."""
    d = np.load(os.path.join(DATA_DIR, "electricity_hourly.npz"), allow_pickle=True)
    return d["y"], d["timestamps"], d["clients"]


def fold_bounds(timestamps, fold: int) -> dict:
    """Indices des trois blocs du pli."""
    test_start = int(np.flatnonzero(timestamps == FOLDS[fold])[0])
    val_end = test_start
    train_end = val_end - 24 * VAL_DAYS
    test_end = test_start + 24 * TEST_DAYS
    return {
        "train_end": train_end,
        "val_end": val_end,
        "test_end": test_end,
    }


def fit_scaler(y: np.ndarray, train_end: int, eps: float = 1e-3):
    """Moyenne et écart-type calculés sur l'entraînement seulement."""
    past = y[:train_end]
    return past.mean(0), past.std(0) + eps


def mase_scale(y: np.ndarray, train_end: int, m: int = M, eps: float = 1e-3) -> np.ndarray:
    """Dénominateur de la MASE, calculé sur l'entraînement."""
    past = y[:train_end]
    return np.abs(past[m:] - past[:-m]).mean(0) + eps


def daily_origins(start: int, end: int) -> np.ndarray:
    """Origines à 00 h dont toute la cible tient dans le bloc."""
    return np.arange(start, end - H + 1, 24)


def windows_at(y: np.ndarray, origins: np.ndarray):
    """Construit les contextes et les cibles pour chaque client et origine."""
    C = y.shape[1]
    t = np.repeat(origins, C)
    c = np.tile(np.arange(C), len(origins))
    ctx = y[t[:, None] + np.arange(-L, 0), c[:, None]]
    tgt = y[t[:, None] + np.arange(0, H), c[:, None]]
    return ctx, tgt, c, t


def sample_windows(yn: torch.Tensor, end: int, batch: int, gen: torch.Generator):
    """Tire des fenêtres d'entraînement dont contexte et cible restent avant end."""
    T, C = yn.shape
    s = torch.randint(0, end - (L + H) + 1, (batch,), generator=gen).to(yn.device)
    c = torch.randint(0, C, (batch,), generator=gen).to(yn.device)
    idx = s[:, None] + torch.arange(L + H, device=yn.device)
    w = yn[idx, c[:, None]]
    return w[:, :L], w[:, L:]


def windows_path(fold: int) -> str:
    return os.path.join(WORK_DIR, f"windows_fold{fold}.pt")


def load_windows(fold: int) -> dict:
    return torch.load(windows_path(fold), weights_only=True)


def windows_sha(w: dict) -> str:
    """Empreinte des fenêtres de test."""
    h = hashlib.sha256()
    for k in ("ctx_test", "y_test", "client_test", "origin_test"):
        h.update(w[k].numpy().tobytes())
    return h.hexdigest()[:16]
