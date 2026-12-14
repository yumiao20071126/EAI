"""Multi-view RGB + proprio -> action-chunk policy network."""
from __future__ import annotations

import dataclasses
from typing import Dict, Literal, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclasses.dataclass
class ModelConfig:
    cameras: Tuple[str, ...] = ("front", "right_wrist")
    image_size: Tuple[int, int] = (96, 128)
    encoder: Literal["conv", "resnet18"] = "conv"
    channels: Tuple[int, ...] = (32, 32, 64, 64)     # conv encoder
    strides: Tuple[int, ...] = (2, 2, 1, 1)
    shared_encoder: bool = False                      # share conv weights across views (+ learned view embedding)
    pool: Literal["spatial_softmax", "avg", "both"] = "both"
    num_keypoints: int = 32
    feat_dim: int = 128                               # per-view feature size after projection
    resnet_pretrained: bool = True                    # ImageNet weights (if downloadable/cached)
    resnet_layers: int = 2                            # keep stem + layer1..layerN (2 -> stride 8, 128 ch)
    state_dim: int = 12
    action_dim: int = 12
    chunk: int = 10
    hidden: int = 512
    n_layers: int = 3
    dropout: float = 0.1
    use_state: bool = True
    task_cond: bool = False
    n_tasks: int = 3
    aux_dim: int = 0
    view_dropout: float = 0.0                         # prob. of zeroing a whole view's features (train only)


class SpatialSoftmax(nn.Module):
    def __init__(self, in_c: int, num_kp: int, h: int, w: int):
        super().__init__()
        self.proj = nn.Conv2d(in_c, num_kp, 1)
        self.log_temp = nn.Parameter(torch.zeros(1))
        ys, xs = torch.meshgrid(torch.linspace(-1, 1, h), torch.linspace(-1, 1, w), indexing="ij")
        self.register_buffer("pos", torch.stack([xs.reshape(-1), ys.reshape(-1)], 1), persistent=False)  # hw,2

    def forward(self, f):
        f = self.proj(f)
        B, K, h, w = f.shape
        att = torch.softmax(f.reshape(B, K, h * w) / self.log_temp.exp(), -1)
        kp = att @ self.pos  # B,K,2
        return kp.reshape(B, 2 * K)


def _conv_block(cin, cout, k, s):
    g = 8 if cout % 8 == 0 else 1
    return nn.Sequential(nn.Conv2d(cin, cout, k, s, k // 2), nn.GroupNorm(g, cout), nn.ReLU(inplace=True))


class ConvEncoder(nn.Module):
    def __init__(self, channels, strides):
        super().__init__()
        layers, c = [], 3
        for i, (ch, s) in enumerate(zip(channels, strides)):
            layers.append(_conv_block(c, ch, 5 if i == 0 else 3, s))
            c = ch
        self.net = nn.Sequential(*layers)
        self.out_channels = c
        self.register_buffer("mean", torch.tensor([0.5, 0.5, 0.5]).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor([0.25, 0.25, 0.25]).view(1, 3, 1, 1), persistent=False)

    def forward(self, x):
        return self.net((x - self.mean) / self.std)


class ResNetEncoder(nn.Module):
    """ResNet18 truncated after layer N; BatchNorm kept frozen (eval) when pretrained."""

    def __init__(self, layers: int = 2, pretrained: bool = True):
        super().__init__()
        import torchvision
        weights = None
        if pretrained:
            try:
                weights = torchvision.models.ResNet18_Weights.IMAGENET1K_V1
                m = torchvision.models.resnet18(weights=weights)
            except Exception as e:  # no network / cache
                print(f"[model] could not load pretrained ResNet18 ({e}); using random init", flush=True)
                weights = None
                m = torchvision.models.resnet18(weights=None)
        else:
            m = torchvision.models.resnet18(weights=None)
        mods = [m.conv1, m.bn1, m.relu, m.maxpool, m.layer1]
        ch = 64
        for i in range(2, layers + 1):
            mods.append(getattr(m, f"layer{i}"))
            ch *= 2
        self.net = nn.Sequential(*mods)
        self.out_channels = ch
        self.freeze_bn = weights is not None
        if not self.freeze_bn:  # random init -> GroupNorm is more robust for small batches
            self.net = _bn_to_gn(self.net)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1), persistent=False)

    def train(self, mode: bool = True):
        super().train(mode)
        if self.freeze_bn:
            for mod in self.modules():
                if isinstance(mod, nn.BatchNorm2d):
                    mod.eval()
        return self

    def forward(self, x):
        return self.net((x - self.mean) / self.std)


def _bn_to_gn(module: nn.Module) -> nn.Module:
    for name, child in module.named_children():
        if isinstance(child, nn.BatchNorm2d):
            c = child.num_features
            setattr(module, name, nn.GroupNorm(min(32, c // 4) if c >= 8 else 1, c))
        else:
            _bn_to_gn(child)
    return module


class ViewHead(nn.Module):
    """feature map -> per-view vector (spatial-softmax keypoints and/or global average pool)."""

    def __init__(self, cfg: ModelConfig, in_c: int, h: int, w: int):
        super().__init__()
        self.pool = cfg.pool
        d = 0
        if cfg.pool in ("spatial_softmax", "both"):
            self.ss = SpatialSoftmax(in_c, cfg.num_keypoints, h, w)
            d += 2 * cfg.num_keypoints
        if cfg.pool in ("avg", "both"):
            d += in_c
        self.proj = nn.Sequential(nn.Linear(d, cfg.feat_dim), nn.LayerNorm(cfg.feat_dim), nn.ReLU(inplace=True))

    def forward(self, f):
        outs = []
        if self.pool in ("spatial_softmax", "both"):
            outs.append(self.ss(f))
        if self.pool in ("avg", "both"):
            outs.append(f.mean(dim=(2, 3)))
        return self.proj(torch.cat(outs, -1))


class Policy(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        V = len(cfg.cameras)
        n_enc = 1 if cfg.shared_encoder else V

        def make_enc():
            if cfg.encoder == "resnet18":
                return ResNetEncoder(cfg.resnet_layers, cfg.resnet_pretrained)
            return ConvEncoder(cfg.channels, cfg.strides)

        self.encoders = nn.ModuleList([make_enc() for _ in range(n_enc)])
        with torch.no_grad():
            fh, fw = self.encoders[0](torch.zeros(1, 3, *cfg.image_size)).shape[-2:]
        c = self.encoders[0].out_channels
        self.heads = nn.ModuleList([ViewHead(cfg, c, fh, fw) for _ in range(V)])
        if cfg.shared_encoder:
            self.view_emb = nn.Parameter(torch.zeros(V, cfg.feat_dim))
        d = V * cfg.feat_dim
        if cfg.use_state:
            self.state_mlp = nn.Sequential(nn.Linear(cfg.state_dim, 128), nn.ReLU(inplace=True), nn.Linear(128, 128))
            d += 128
        if cfg.task_cond:
            d += cfg.n_tasks
        layers = []
        for i in range(cfg.n_layers):
            layers += [nn.Linear(d if i == 0 else cfg.hidden, cfg.hidden), nn.LayerNorm(cfg.hidden), nn.GELU()]
            if cfg.dropout > 0:
                layers.append(nn.Dropout(cfg.dropout))
        self.trunk = nn.Sequential(*layers)
        self.act_head = nn.Linear(cfg.hidden, cfg.chunk * cfg.action_dim)
        nn.init.zeros_(self.act_head.bias)
        nn.init.normal_(self.act_head.weight, std=1e-3)
        self.aux_head = nn.Linear(cfg.hidden, cfg.aux_dim) if cfg.aux_dim > 0 else None

    def forward(self, images: torch.Tensor, state: torch.Tensor, task: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        """images float [B,V,3,H,W] in [0,1]; state normalized [B,12]; task long [B]."""
        cfg = self.cfg
        B, V = images.shape[:2]
        feats = []
        if cfg.shared_encoder:
            fm = self.encoders[0](images.flatten(0, 1))
            fm = fm.reshape(B, V, *fm.shape[1:])
            for v in range(V):
                feats.append(self.heads[v](fm[:, v]) + self.view_emb[v])
        else:
            for v in range(V):
                feats.append(self.heads[v](self.encoders[v](images[:, v])))
        if self.training and cfg.view_dropout > 0:
            keep = (torch.rand(B, V, 1, device=images.device) >= cfg.view_dropout).float()
            feats = [f * keep[:, v] for v, f in enumerate(feats)]
        x = [torch.cat(feats, -1)]
        if cfg.use_state:
            x.append(self.state_mlp(state))
        if cfg.task_cond:
            t = task if task is not None else torch.zeros(B, dtype=torch.long, device=images.device)
            x.append(F.one_hot(t, cfg.n_tasks).float())
        h = self.trunk(torch.cat(x, -1))
        out = {"action": self.act_head(h).reshape(B, cfg.chunk, cfg.action_dim)}
        if self.aux_head is not None:
            out["aux"] = self.aux_head(h)
        return out


def count_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())
