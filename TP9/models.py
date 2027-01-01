"""TP9 : modèles de prévision en PyTorch pur.

Tous les modèles sont univariés : ils reçoivent x (B, L, 1)
et renvoient (B, H, K). RevIN est appliqué par Forecaster.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------- RevIN
class RevIN(nn.Module):
    def __init__(self, C: int = 1, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.gamma = nn.Parameter(torch.ones(C))
        self.beta = nn.Parameter(torch.zeros(C))

    def norm(self, x):
        self.mu = x.mean(1, keepdim=True).detach()
        self.sigma = (x.var(1, keepdim=True, unbiased=False) + self.eps).sqrt().detach()
        return (x - self.mu) / self.sigma * self.gamma + self.beta

    def denorm(self, y):
        return (y - self.beta) / (self.gamma + self.eps) * self.sigma + self.mu


class Forecaster(nn.Module):
    """Enveloppe commune : x (B, L) -> RevIN -> modèle -> RevIN inverse."""

    def __init__(self, net: nn.Module, revin: bool = True):
        super().__init__()
        self.net = net
        self.revin = RevIN(1) if revin else None

    def forward(self, x):
        x = x.unsqueeze(-1)
        if self.revin is None:
            return self.net(x)
        return self.revin.denorm(self.net(self.revin.norm(x)))


# ---------------------------------------------------------------- DLinear
class DLinear(nn.Module):
    """Tendance et résidu projetés séparément vers H x K."""

    def __init__(self, L, H, K, k=25):
        super().__init__()
        self.H, self.K = H, K
        self.pad, self.avg = (k - 1) // 2, nn.AvgPool1d(k, stride=1)
        self.lin_trend = nn.Linear(L, H * K)
        self.lin_season = nn.Linear(L, H * K)

    def forward(self, x):
        x = x.transpose(1, 2)
        xp = torch.cat([x[..., :1].expand(-1, -1, self.pad), x,
                        x[..., -1:].expand(-1, -1, self.pad)], dim=-1)
        trend = self.avg(xp)
        season = x - trend
        out = self.lin_trend(trend) + self.lin_season(season)
        return out.view(-1, self.H, self.K)


# ---------------------------------------------------------------- LSTM
class LSTMForecaster(nn.Module):
    """Même squelette que MusicModel : projection -> LSTM -> fc."""

    def __init__(self, H, K, embedding_dim=64, hidden_size=256):
        super().__init__()
        self.H, self.K = H, K
        self.embedding = nn.Linear(1, embedding_dim)
        self.rnn = nn.LSTM(embedding_dim, hidden_size, batch_first=True)
        self.fc = nn.Linear(hidden_size, H * K)

    def forward(self, x):
        embeds = self.embedding(x)
        out, _ = self.rnn(embeds)
        return self.fc(out[:, -1, :]).view(-1, self.H, self.K)


# ---------------------------------------------------------------- TCN
class CausalConv1d(nn.Conv1d):
    """Convolution causale : padding uniquement à gauche."""

    def __init__(self, c_in, c_out, k, dilation):
        super().__init__(c_in, c_out, k, dilation=dilation)
        self.left = (k - 1) * dilation

    def forward(self, x):
        return super().forward(F.pad(x, (self.left, 0)))


class TemporalBlock(nn.Module):
    """Deux convolutions causales dilatées et une connexion résiduelle."""

    def __init__(self, c_in, c_out, k, dilation, dropout):
        super().__init__()
        self.conv1 = CausalConv1d(c_in, c_out, k, dilation)
        self.conv2 = CausalConv1d(c_out, c_out, k, dilation)
        self.drop = nn.Dropout(dropout)
        self.skip = nn.Conv1d(c_in, c_out, 1) if c_in != c_out else nn.Identity()

    def forward(self, x):
        h = self.drop(F.relu(self.conv1(x)))
        h = self.drop(F.relu(self.conv2(h)))
        return F.relu(h + self.skip(x))


class TCN(nn.Module):
    def __init__(self, H, K, channels=64, k=3, n_blocks=7, dropout=0.1):
        super().__init__()
        self.H, self.K = H, K
        self.dilations = [2 ** i for i in range(n_blocks)]
        self.k = k
        self.blocks = nn.Sequential(*[
            TemporalBlock(1 if i == 0 else channels, channels, k, d, dropout)
            for i, d in enumerate(self.dilations)
        ])
        self.fc = nn.Linear(channels, H * K)

    def receptive_field(self):
        """Champ réceptif : R = 1 + 2 (k - 1) somme des dilatations."""
        return 1 + 2 * (self.k - 1) * sum(self.dilations)

    def forward(self, x):
        h = self.blocks(x.transpose(1, 2))
        return self.fc(h[:, :, -1]).view(-1, self.H, self.K)


# ---------------------------------------------------------------- PatchTST
class PatchTST(nn.Module):
    """Patchs temporels -> encodeur Transformer -> tête de prévision."""

    def __init__(self, L, H, K, P=16, S=8, d_model=128,
                 n_heads=8, n_layers=3, d_ff=256, dropout=0.2):
        super().__init__()
        self.H, self.K, self.P, self.S = H, K, P, S
        self.n_patches = (L - P) // S + 1
        self.proj = nn.Linear(P, d_model)
        self.pos = nn.Parameter(0.02 * torch.randn(1, self.n_patches, d_model))
        layer = nn.TransformerEncoderLayer(
            d_model, n_heads, d_ff, dropout,
            activation="gelu", batch_first=True, norm_first=True
        )
        self.encoder = nn.TransformerEncoder(
            layer, n_layers, enable_nested_tensor=False
        )
        self.head = nn.Sequential(
            nn.Flatten(1),
            nn.Dropout(dropout),
            nn.Linear(self.n_patches * d_model, H * K)
        )

    def forward(self, x):
        patches = x[..., 0].unfold(-1, self.P, self.S)
        z = self.encoder(self.proj(patches) + self.pos)
        return self.head(z).view(-1, self.H, self.K)


# ---------------------------------------------------------------- Fabrique
def build_model(name: str, L: int, H: int, K: int, revin: bool = True) -> Forecaster:
    nets = {
        "dlinear": lambda: DLinear(L, H, K),
        "lstm": lambda: LSTMForecaster(H, K),
        "tcn": lambda: TCN(H, K),
        "patchtst": lambda: PatchTST(L, H, K)
    }
    return Forecaster(nets[name](), revin=revin)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
