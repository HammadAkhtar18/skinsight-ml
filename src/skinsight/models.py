"""PyTorch architectures for SkinSight AI (21-class screening).

Contains:
  - SEBlock: Squeeze-and-Excitation channel attention
  - ResidualBlock: Conv-BN-SiLU residual block with optional SE
  - SkinSightCustomCNN: Custom CNN trained from scratch with exposed
    L2-normalized embedding vector for feature fusion & Mahalanobis OOD
  - SkinSightFusionNet: Feature-level fusion head combining CNN embeddings
    and scaled handcrafted descriptors

Note: Full training is gated until dataset audit and manifest locking pass.
"""

from __future__ import annotations

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError as exc:  # pragma: no cover - deferred until GPU/ML venv is installed
    raise ImportError(
        "PyTorch is required for skinsight.models. Install dependencies from requirements.txt."
    ) from exc


class SEBlock(nn.Module):
    """Squeeze-and-Excitation channel recalibration."""

    def __init__(self, channels: int, reduction: int = 8) -> None:
        super().__init__()
        hidden = max(channels // reduction, 8)
        self.fc1 = nn.Linear(channels, hidden)
        self.fc2 = nn.Linear(hidden, channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, _, _ = x.shape
        s = x.mean(dim=(2, 3))
        s = F.silu(self.fc1(s))
        s = torch.sigmoid(self.fc2(s)).view(b, c, 1, 1)
        return x * s


class ResidualBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int = 1, use_se: bool = True) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.se = SEBlock(out_ch) if use_se else nn.Identity()

        if stride != 1 or in_ch != out_ch:
            self.skip = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_ch),
            )
        else:
            self.skip = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = self.skip(x)
        out = F.silu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = self.se(out)
        return F.silu(out + identity)


class SkinSightCustomCNN(nn.Module):
    """Lightweight residual-SE Custom CNN for 224x224 RGB clinical images."""

    def __init__(
        self,
        num_classes: int = 21,
        embedding_dim: int = 256,
        dropout: float = 0.3,
        use_se: bool = True,
    ) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.SiLU(inplace=True),
        )
        self.stage1 = nn.Sequential(ResidualBlock(32, 64, stride=2, use_se=use_se), ResidualBlock(64, 64, use_se=use_se))
        self.stage2 = nn.Sequential(ResidualBlock(64, 128, stride=2, use_se=use_se), ResidualBlock(128, 128, use_se=use_se))
        self.stage3 = nn.Sequential(ResidualBlock(128, 256, stride=2, use_se=use_se), ResidualBlock(256, 256, use_se=use_se))
        self.stage4 = nn.Sequential(ResidualBlock(256, 384, stride=2, use_se=use_se), ResidualBlock(384, 384, use_se=use_se))
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.proj = nn.Sequential(
            nn.Linear(384, embedding_dim),
            nn.LayerNorm(embedding_dim),
            nn.SiLU(inplace=True),
        )
        self.drop = nn.Dropout(dropout)
        self.classifier = nn.Linear(embedding_dim, num_classes)

    def extract_embedding(self, x: torch.Tensor, normalize: bool = True) -> torch.Tensor:
        h = self.stem(x)
        h = self.stage1(h)
        h = self.stage2(h)
        h = self.stage3(h)
        h = self.stage4(h)
        h = self.pool(h).flatten(1)
        emb = self.proj(h)
        return F.normalize(emb, dim=1) if normalize else emb

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        emb = self.extract_embedding(x, normalize=False)
        return self.classifier(self.drop(emb))


class SkinSightFusionNet(nn.Module):
    """Feature-level fusion classifier: CNN embedding + scaled handcrafted features."""

    def __init__(
        self,
        cnn_emb_dim: int = 256,
        handcrafted_dim: int = 57,
        hidden_dim: int = 256,
        num_classes: int = 21,
        dropout: float = 0.35,
    ) -> None:
        super().__init__()
        self.hc_norm = nn.LayerNorm(handcrafted_dim)
        self.cnn_norm = nn.LayerNorm(cnn_emb_dim)
        self.head = nn.Sequential(
            nn.Linear(cnn_emb_dim + handcrafted_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.SiLU(inplace=True),
            nn.Dropout(dropout * 0.5),
            nn.Linear(hidden_dim // 2, num_classes),
        )

    def forward(self, cnn_emb: torch.Tensor, handcrafted_feats: torch.Tensor) -> torch.Tensor:
        z = torch.cat([self.cnn_norm(cnn_emb), self.hc_norm(handcrafted_feats)], dim=1)
        return self.head(z)
