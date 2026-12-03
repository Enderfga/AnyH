"""AnyH on the A2A backbone.

One policy, one set of weights, any integer execution horizon h in [2, H_max]:

    z   = E_hist(proprio history)                      source latent
    c   = obs projector(image + proprio features)      observation condition
    z_h = z + (h / H_max) * u(z, c, h)                 single-pass flow map (Eq. 1)
    a   = D(z_h, h)[:h]                                decoded chunk, first h actions executed

Training samples h uniformly from the menu {2, 4, 8, 16, 32}, encodes the zero-padded
h-step demonstration prefix as the target latent e_h = E_fut(a_pad, h), and supervises only
the first h actions (Eq. 3). The horizon enters E_fut, u and D through a sinusoidal embedding
of h / H_max followed by an MLP, so untrained integers between menu points are valid queries.
"""

import copy
import math
from typing import Dict, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

from anyh.normalizer import Normalizer


# --------------------------------------------------------------------------- building blocks


class SinusoidalEmb(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freq = torch.exp(torch.arange(half, device=x.device) * -(math.log(10000) / (half - 1)))
        arg = x[:, None] * freq[None, :]
        return torch.cat((arg.sin(), arg.cos()), dim=-1)


class Mlp(nn.Module):
    """Two linear layers with an activation in between (the timm ViT MLP)."""

    def __init__(self, dim_in: int, dim_hidden: int, dim_out: int, act=nn.GELU):
        super().__init__()
        self.fc1 = nn.Linear(dim_in, dim_hidden)
        self.act = act()
        self.fc2 = nn.Linear(dim_hidden, dim_out)

    def forward(self, x):
        return self.fc2(self.act(self.fc1(x)))


def horizon_embedding(emb_dim: int, hidden: int, out: int, act=nn.SiLU) -> nn.Sequential:
    """MLP on sinusoidal features of the normalized horizon h / H_max."""
    return nn.Sequential(SinusoidalEmb(emb_dim), nn.Linear(emb_dim, hidden), act(), nn.Linear(hidden, out))


def _tanh_gelu():
    return nn.GELU(approximate="tanh")


# --------------------------------------------------------------------------- encoders / decoder


class HistoryEncoder(nn.Module):
    """E_hist: 1-D convolutions over the proprioceptive history -> source latent z."""

    def __init__(self, n_obs_steps: int, state_dim: int, latent_dim: int, hidden_dim: int, num_layers: int = 3):
        super().__init__()
        assert n_obs_steps >= 2 ** num_layers, f"n_obs_steps must be >= {2 ** num_layers}"
        layers, dim = [], state_dim
        for _ in range(num_layers):
            layers += [nn.Conv1d(dim, hidden_dim, kernel_size=5, stride=2, padding=2), nn.ReLU()]
            dim = hidden_dim
        self.conv = nn.Sequential(*layers)
        self.proj = nn.Linear(hidden_dim * (n_obs_steps // 2 ** num_layers), latent_dim)
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Conv1d)):
                nn.init.orthogonal_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, states: torch.Tensor) -> torch.Tensor:  # (B, T, D) -> (B, latent)
        x = self.conv(states.transpose(1, 2))
        return self.proj(x.flatten(1))


class FutureEncoder(nn.Module):
    """E_fut: zero-padded h-step action prefix + horizon embedding -> target latent e_h."""

    def __init__(self, H_max: int, action_dim: int, latent_dim: int, hidden_dim: int, num_layers: int):
        super().__init__()
        self.H_max = H_max
        self.h_embed = horizon_embedding(64, hidden_dim, hidden_dim, nn.SiLU)
        layers = [nn.Linear(H_max * action_dim + hidden_dim, hidden_dim), nn.ReLU()]
        for _ in range(num_layers - 1):
            layers += [nn.Linear(hidden_dim, hidden_dim), nn.ReLU()]
        layers.append(nn.Linear(hidden_dim, latent_dim))
        self.net = nn.Sequential(*layers)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, actions_padded: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        flat = actions_padded.flatten(1)
        h_emb = self.h_embed(h.to(flat.dtype) / self.H_max)
        return self.net(torch.cat([flat, h_emb], dim=-1))


class ActionDecoder(nn.Module):
    """D: latent + horizon embedding -> H_max-step action tensor (only the first h are used)."""

    def __init__(self, H_max: int, action_dim: int, latent_dim: int, hidden_dim: int, num_layers: int):
        super().__init__()
        self.H_max, self.action_dim = H_max, action_dim
        self.input_proj = nn.Linear(latent_dim, hidden_dim)
        self.h_embed = horizon_embedding(64, hidden_dim, hidden_dim, nn.SiLU)
        self.layers = nn.Sequential(*[Mlp(hidden_dim, hidden_dim, hidden_dim) for _ in range(num_layers)])
        self.output_proj = nn.Linear(hidden_dim, H_max * action_dim)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, z: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        x = self.input_proj(z) + self.h_embed(h.to(z.dtype) / self.H_max)
        x = self.output_proj(self.layers(x))
        return x.view(-1, self.H_max, self.action_dim)


# --------------------------------------------------------------------------- flow network


class FlowNetLayer(nn.Module):
    """Residual MLP block modulated (scale, shift, gate) by the conditioning vector."""

    def __init__(self, dim: int, mlp_ratio: float):
        super().__init__()
        self.dim = dim
        self.norm = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.mlp = Mlp(dim, int(dim * mlp_ratio), dim, act=_tanh_gelu)
        self.modulation = nn.Sequential(nn.SiLU(), nn.Linear(dim, 3 * dim))

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        gate, scale, shift = self.modulation(cond).view(-1, 3, self.dim).unbind(1)
        return x + self.mlp(self.norm(x) * (1 + scale) + shift) * gate


class FlowNet(nn.Module):
    """u_theta(z, c, h): the flow network of A2A with an added horizon pathway.

    The modulation signal is the sum of a flow-time embedding, the observation condition and the
    horizon embedding. The single-pass map always evaluates the flow-time pathway at t = 0.
    """

    def __init__(self, latent_dim: int, cond_dim: int, hidden_dim: int, num_layers: int, mlp_ratio: float, H_max: int):
        super().__init__()
        self.H_max = H_max
        self.input_proj = nn.Linear(latent_dim, hidden_dim)
        self.time_embed = horizon_embedding(256, 1024, hidden_dim, nn.Mish)
        self.cond_embed = nn.Linear(cond_dim, hidden_dim)
        self.h_embed = horizon_embedding(256, 1024, hidden_dim, nn.Mish)
        self.layers = nn.ModuleList([FlowNetLayer(hidden_dim, mlp_ratio) for _ in range(num_layers)])
        self.norm = nn.LayerNorm(hidden_dim)
        self.out_proj = nn.Linear(hidden_dim, latent_dim)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)
        for emb in (self.time_embed, self.h_embed):
            nn.init.normal_(emb[1].weight, std=0.02)
            nn.init.normal_(emb[3].weight, std=0.02)

    def forward(self, z: torch.Tensor, cond: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        t = torch.zeros(z.shape[0], device=z.device, dtype=z.dtype)
        mod = self.time_embed(t) + self.cond_embed(cond) + self.h_embed(h.to(z.dtype) / self.H_max)
        x = self.input_proj(z)
        for layer in self.layers:
            x = layer(x, mod)
        return self.out_proj(self.norm(x))


# --------------------------------------------------------------------------- vision


class RandomCrop(nn.Module):
    """Independent random crop per image in training, center crop in evaluation."""

    def __init__(self, size: Sequence[int]):
        super().__init__()
        self.ch, self.cw = int(size[0]), int(size[1])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        N, C, H, W = x.shape
        if not self.training:
            top, left = (H - self.ch) // 2, (W - self.cw) // 2
            return x[:, :, top : top + self.ch, left : left + self.cw]
        top = torch.randint(0, H - self.ch + 1, (N,), device=x.device)
        left = torch.randint(0, W - self.cw + 1, (N,), device=x.device)
        rows = (top[:, None] + torch.arange(self.ch, device=x.device))[:, None, :, None]
        cols = (left[:, None] + torch.arange(self.cw, device=x.device))[:, None, None, :]
        n_idx = torch.arange(N, device=x.device)[:, None, None, None]
        c_idx = torch.arange(C, device=x.device)[None, :, None, None]
        return x[n_idx, c_idx, rows, cols]


def resnet18_groupnorm(pretrained: bool) -> nn.Module:
    weights = torchvision.models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    net = torchvision.models.resnet18(weights=weights)
    net.fc = nn.Identity()

    def swap(module: nn.Module):
        for name, child in module.named_children():
            if isinstance(child, nn.BatchNorm2d):
                setattr(module, name, nn.GroupNorm(child.num_features // 16, child.num_features))
            else:
                swap(child)

    swap(net)
    return net


class ObsEncoder(nn.Module):
    """One ResNet-18 per camera (GroupNorm, random crop, ImageNet statistics), plus proprioception."""

    def __init__(self, cameras: Sequence[str], crop: Sequence[int], pretrained: bool = True):
        super().__init__()
        self.cameras = sorted(cameras)
        self.crop = nn.ModuleDict({k: RandomCrop(crop) for k in self.cameras})
        self.backbones = nn.ModuleDict({k: resnet18_groupnorm(pretrained) for k in self.cameras})
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1), persistent=False)
        self.feature_dim_rgb = 512 * len(self.cameras)

    def forward(self, images: Dict[str, torch.Tensor], state: torch.Tensor) -> torch.Tensor:
        """images[k]: (N, 3, H, W) already range-normalized to [-1, 1]; state: (N, D)."""
        feats = []
        for k in self.cameras:
            x = (self.crop[k](images[k]) - self.mean) / self.std
            feats.append(self.backbones[k](x))
        feats.append(state)
        return torch.cat(feats, dim=-1)


# --------------------------------------------------------------------------- policy


class AnyHPolicy(nn.Module):
    def __init__(
        self,
        cameras: Sequence[str],
        state_dim: int,
        action_dim: int,
        n_obs_steps: int = 8,
        H_max: int = 32,
        horizon_menu: Sequence[int] = (2, 4, 8, 16, 32),
        latent_dim: int = 512,
        ae_hidden_dim: int = 512,
        ae_layers: int = 4,
        flow_hidden_dim: int = 512,
        flow_layers: int = 4,
        flow_mlp_ratio: float = 4.0,
        crop: Sequence[int] = (76, 76),
        pretrained_vision: bool = True,
        latent_weight: float = 2.0,
        recon_weight: float = 0.5,
    ):
        super().__init__()
        self.cameras = sorted(cameras)
        self.n_obs_steps, self.H_max = int(n_obs_steps), int(H_max)
        self.horizon_menu = sorted(int(h) for h in horizon_menu)
        assert 2 <= self.horizon_menu[0] and self.horizon_menu[-1] <= self.H_max
        self.latent_weight, self.recon_weight = float(latent_weight), float(recon_weight)

        self.obs_encoder = ObsEncoder(self.cameras, crop, pretrained_vision)
        obs_dim = self.obs_encoder.feature_dim_rgb + state_dim
        self.obs_projector = nn.Linear(obs_dim * self.n_obs_steps, latent_dim)
        self.history_encoder = HistoryEncoder(self.n_obs_steps, state_dim, latent_dim, ae_hidden_dim)
        self.future_encoder = FutureEncoder(self.H_max, action_dim, latent_dim, ae_hidden_dim, ae_layers)
        self.decoder = ActionDecoder(self.H_max, action_dim, latent_dim, ae_hidden_dim, ae_layers)
        self.flow_net = FlowNet(latent_dim, latent_dim, flow_hidden_dim, flow_layers, flow_mlp_ratio, self.H_max)
        self.normalizer = Normalizer()

    # ------------------------------------------------------------------ shared pieces

    def encode(self, nobs: Dict[str, torch.Tensor]):
        """nobs: normalized observations with a leading (B, T) layout. Returns (z, c)."""
        T = self.n_obs_steps
        state = nobs["state"][:, :T]
        B = state.shape[0]
        images = {k: nobs[k][:, :T].flatten(0, 1) for k in self.cameras}
        feats = self.obs_encoder(images, state.flatten(0, 1))
        c = self.obs_projector(feats.reshape(B, -1))
        z = self.history_encoder(state)
        return z, c

    def flow_map(self, z: torch.Tensor, c: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        """Eq. 1: z_h = z + (h / H_max) * u(z, c, h), one network evaluation."""
        scale = (h.to(z.dtype) / self.H_max).unsqueeze(-1)
        return z + scale * self.flow_net(z, c, h)

    def prefix_mask(self, h: torch.Tensor) -> torch.Tensor:
        steps = torch.arange(self.H_max, device=h.device)
        return (steps[None, :] < h[:, None]).float()  # (B, H_max)

    @staticmethod
    def masked_l1(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Mean absolute error over every supervised action entry in the batch."""
        err = (pred - target).abs() * mask.unsqueeze(-1)
        return err.sum() / (mask.sum() * pred.shape[-1] + 1e-8)

    # ------------------------------------------------------------------ training

    def compute_loss(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        nobs = self.normalizer.normalize(batch["obs"])
        nactions = self.normalizer["action"].normalize(batch["action"])
        B, device = nactions.shape[0], nactions.device

        z, c = self.encode(nobs)
        start = self.n_obs_steps - 1  # first action aligned with the current observation
        future = nactions[:, start : start + self.H_max]  # (B, H_max, A)

        menu = torch.tensor(self.horizon_menu, device=device)
        h = menu[torch.randint(0, len(menu), (B,), device=device)]  # Eq. 2
        mask = self.prefix_mask(h)
        e_h = self.future_encoder(future * mask.unsqueeze(-1), h)  # target latent
        z_h = self.flow_map(z, c, h)

        # A2A's objective contains the endpoint regression twice (its flow loss and its one-step
        # consistency loss); for a single-pass map both equal ||z_h - e_h||^2, hence latent_weight = 2.
        latent = F.mse_loss(z_h, e_h)
        recon_flow = self.masked_l1(self.decoder(z_h, h), future, mask)
        recon_enc = self.masked_l1(self.decoder(e_h, h), future, mask)
        loss = self.latent_weight * latent + self.recon_weight * (recon_flow + recon_enc)
        return {"loss": loss, "latent": latent.detach(), "recon_flow": recon_flow.detach(), "recon_enc": recon_enc.detach()}

    # ------------------------------------------------------------------ inference

    @torch.no_grad()
    def predict_action(self, obs: Dict[str, torch.Tensor], h: int) -> torch.Tensor:
        """obs: raw observations (B, n_obs_steps, ...). Returns the first h actions, (B, h, A)."""
        h = int(h)
        assert 2 <= h <= self.H_max, f"h={h} is outside [2, {self.H_max}]"
        nobs = self.normalizer.normalize(obs)
        z, c = self.encode(nobs)
        h_t = torch.full((z.shape[0],), h, device=z.device, dtype=torch.long)
        actions = self.decoder(self.flow_map(z, c, h_t), h_t)
        return self.normalizer["action"].unnormalize(actions)[:, :h]


def build_policy(cfg) -> AnyHPolicy:
    m = cfg.model
    return AnyHPolicy(
        cameras=list(cfg.task.cameras),
        state_dim=int(cfg.task.state_dim),
        action_dim=int(cfg.task.action_dim),
        n_obs_steps=int(m.n_obs_steps),
        H_max=int(m.H_max),
        horizon_menu=list(m.horizon_menu),
        latent_dim=int(m.latent_dim),
        ae_hidden_dim=int(m.ae_hidden_dim),
        ae_layers=int(m.ae_layers),
        flow_hidden_dim=int(m.flow_hidden_dim),
        flow_layers=int(m.flow_layers),
        flow_mlp_ratio=float(m.flow_mlp_ratio),
        crop=list(m.crop),
        pretrained_vision=bool(m.pretrained_vision),
        latent_weight=float(m.latent_weight),
        recon_weight=float(m.recon_weight),
    )


class EMA:
    """Exponential moving average with the warm-up decay 1 - (1 + step)^-power."""

    def __init__(self, model: nn.Module, power: float = 0.75, max_value: float = 0.9999):
        self.model = copy.deepcopy(model).eval().requires_grad_(False)
        self.power, self.max_value, self.step_count = power, max_value, 0

    def decay(self) -> float:
        step = max(0, self.step_count - 1)
        return 0.0 if step <= 0 else min(1 - (1 + step) ** -self.power, self.max_value)

    @torch.no_grad()
    def step(self, model: nn.Module):
        d = self.decay()
        for p_ema, p in zip(self.model.parameters(), model.parameters()):
            if p.requires_grad:
                p_ema.mul_(d).add_(p.detach(), alpha=1 - d)
            else:
                p_ema.copy_(p.detach())
        for b_ema, b in zip(self.model.buffers(), model.buffers()):
            b_ema.copy_(b)
        self.step_count += 1
