import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


_MODALITY_TO_ID = {"H": 0, "L": 1}


class _ModalityPatchEncoder(nn.Module):
    """Small modality-specific patch encoder."""

    def __init__(self, in_channels: int, hidden_channels: int, out_dim: int):
        super().__init__()
        hidden_channels = max(1, hidden_channels)
        self.trunk = nn.Sequential(
            nn.Conv2d(in_channels, hidden_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(hidden_channels),
            nn.GELU(),
            nn.Conv2d(hidden_channels, hidden_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(hidden_channels),
            nn.GELU(),
        )
        self.proj = nn.Sequential(
            nn.Linear(hidden_channels, out_dim),
            nn.LayerNorm(out_dim),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.trunk(x)
        pooled = F.adaptive_avg_pool2d(feat, 1).flatten(1)
        return self.proj(pooled)


class _TimeEmbedding(nn.Module):
    """Sinusoidal embedding for continuous Flow Matching time."""

    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        if t.dim() == 1:
            t = t.unsqueeze(-1)
        half = max(1, self.dim // 2)
        freqs = torch.exp(
            torch.linspace(0, math.log(10000), half, device=t.device, dtype=t.dtype) * -1
        )
        args = t * freqs.unsqueeze(0)
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        if emb.shape[-1] < self.dim:
            emb = F.pad(emb, (0, self.dim - emb.shape[-1]))
        return emb[:, : self.dim]


class _VelocityField(nn.Module):
    """Modality-conditioned velocity field v_theta(z_t, t, e_m)."""

    def __init__(self, semantic_dim: int, hidden_dim: int, time_dim: int, modality_dim: int):
        super().__init__()
        self.time_embed = _TimeEmbedding(time_dim)
        self.modality_embed = nn.Embedding(2, modality_dim)
        self.net = nn.Sequential(
            nn.Linear(semantic_dim + time_dim + modality_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, semantic_dim),
        )
        nn.init.normal_(self.net[-1].weight, mean=0.0, std=1e-3)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, z_t: torch.Tensor, t: torch.Tensor, modality: str) -> torch.Tensor:
        if t.dim() == 1:
            t = t.unsqueeze(-1)
        ids = torch.full(
            (z_t.shape[0],),
            _MODALITY_TO_ID[modality],
            device=z_t.device,
            dtype=torch.long,
        )
        inp = torch.cat([z_t, self.time_embed(t), self.modality_embed(ids)], dim=-1)
        return self.net(inp)


class _SharedSemanticGate(nn.Module):
    """Learnable alpha_i for dynamic shared semantic samples."""

    def __init__(self, semantic_dim: int, hidden_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(semantic_dim * 4, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, z_h: torch.Tensor, z_l: torch.Tensor) -> torch.Tensor:
        gate_input = torch.cat([z_h, z_l, (z_h - z_l).abs(), z_h * z_l], dim=-1)
        return torch.sigmoid(self.net(gate_input))


def _pairwise_sqdist(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    return torch.cdist(x, y, p=2).pow(2)


def _zero_like(x: torch.Tensor) -> torch.Tensor:
    return x.new_zeros(())


class SharedSpaceOTFlowClassifier(nn.Module):
    """Class-structured OT Flow Matching classifier with ODE refinement."""

    def __init__(
        self,
        hsi_channels: int,
        lidar_channels: int,
        num_classes: int,
        semantic_dim: int = 128,
        encoder_dim: int = 128,
        hidden_dim: int = 128,
        time_dim: int = 128,
        modality_dim: int = 32,
        classifier_hidden_dim: Optional[int] = None,
        ot_epsilon: float = 0.05,
        sinkhorn_iters: int = 30,
        lambda_p: float = 0.0,
        beta_margin: float = 0.1,
        margin_delta: float = 1.0,
        lambda0: float = 0.35,
        boundary_steps: int = 6,
        boundary_topk: int = 0,
        ode_steps: int = 3,
        t_min: float = 0.0,
        t_max: float = 1.0,
        use_dynamic_fusion: bool = True,
        use_ot_coupling: bool = True,
        use_spatial_cost: bool = True,
        use_interclass_margin: bool = True,
        **_unused_legacy_kwargs,
    ):
        super().__init__()
        self.num_classes = int(num_classes)
        self.semantic_dim = int(semantic_dim)
        self.ot_epsilon = float(ot_epsilon)
        self.sinkhorn_iters = int(sinkhorn_iters)
        self.lambda_p = float(lambda_p)
        self.beta_margin = float(beta_margin)
        self.margin_delta = float(margin_delta)
        self.lambda0 = float(lambda0)
        self.boundary_steps = int(boundary_steps)
        self.boundary_topk = int(boundary_topk)
        self.ode_steps = max(0, int(ode_steps))
        self.t_min = float(t_min)
        self.t_max = float(t_max)
        self.use_dynamic_fusion = bool(use_dynamic_fusion)
        self.use_ot_coupling = bool(use_ot_coupling)
        self.use_spatial_cost = bool(use_spatial_cost)
        self.use_interclass_margin = bool(use_interclass_margin)

        self.hsi_encoder = _ModalityPatchEncoder(hsi_channels, hidden_dim, encoder_dim)
        self.lidar_encoder = _ModalityPatchEncoder(lidar_channels, hidden_dim // 2, encoder_dim)
        self.hsi_projector = nn.Sequential(
            nn.Linear(encoder_dim, semantic_dim),
            nn.LayerNorm(semantic_dim),
            nn.GELU(),
        )
        self.lidar_projector = nn.Sequential(
            nn.Linear(encoder_dim, semantic_dim),
            nn.LayerNorm(semantic_dim),
            nn.GELU(),
        )
        self.shared_gate = _SharedSemanticGate(semantic_dim, hidden_dim)
        self.velocity = _VelocityField(semantic_dim, hidden_dim, time_dim, modality_dim)

        clf_hidden = classifier_hidden_dim or hidden_dim
        self.classifier = nn.Sequential(
            nn.Linear(semantic_dim, clf_hidden),
            nn.LayerNorm(clf_hidden),
            nn.GELU(),
            nn.Linear(clf_hidden, num_classes),
        )

    def encode_modalities(self, hsi: torch.Tensor, lidar: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        f_h = self.hsi_encoder(hsi)
        f_l = self.lidar_encoder(lidar)
        z_h = self.hsi_projector(f_h)
        z_l = self.lidar_projector(f_l)
        return z_h, z_l

    def shared_sample(self, z_h: torch.Tensor, z_l: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.use_dynamic_fusion:
            alpha = self.shared_gate(z_h, z_l)
        else:
            alpha = torch.full((z_h.shape[0], 1), 0.5, device=z_h.device, dtype=z_h.dtype)
        z_s = alpha * z_h + (1.0 - alpha) * z_l
        return z_s, alpha

    def integrate(self, z0: torch.Tensor, modality: str) -> torch.Tensor:
        """Integrate dz/dt = v_theta(z, t, e_m) with fixed-step midpoint RK2."""
        if self.ode_steps <= 0 or self.t_max == self.t_min:
            return z0

        dt = (self.t_max - self.t_min) / float(self.ode_steps)
        z = z0
        for step in range(self.ode_steps):
            t_value = self.t_min + step * dt
            t = z.new_full((z.shape[0], 1), t_value)
            k1 = self.velocity(z, t, modality)
            t_mid = z.new_full((z.shape[0], 1), t_value + 0.5 * dt)
            k2 = self.velocity(z + 0.5 * dt * k1, t_mid, modality)
            z = z + dt * k2
        return z

    def forward_features(self, hsi: torch.Tensor, lidar: torch.Tensor) -> Dict[str, torch.Tensor]:
        z_h, z_l = self.encode_modalities(hsi, lidar)
        z_target, alpha = self.shared_sample(z_h, z_l)
        z_h_ode = self.integrate(z_h, "H")
        z_l_ode = self.integrate(z_l, "L")
        z_s = alpha * z_h_ode + (1.0 - alpha) * z_l_ode
        logits = self.classifier(z_s)
        return {
            "z_h": z_h,
            "z_l": z_l,
            "z_h_ode": z_h_ode,
            "z_l_ode": z_l_ode,
            "z_target": z_target,
            "z_s": z_s,
            "alpha": alpha,
            "logits": logits,
        }

    def forward(self, hsi: torch.Tensor, lidar: torch.Tensor) -> torch.Tensor:
        return self.forward_features(hsi, lidar)["logits"]

    def _normalize_positions(self, positions: Optional[torch.Tensor], batch_size: int, device, dtype) -> torch.Tensor:
        if positions is None:
            return torch.zeros(batch_size, 2, device=device, dtype=dtype)
        pos = positions.to(device=device, dtype=dtype)
        if pos.numel() == 0:
            return torch.zeros(batch_size, 2, device=device, dtype=dtype)
        if pos.max().detach() > 1.0:
            denom = pos.max(dim=0).values.clamp_min(1.0)
            pos = pos / denom
        return pos

    @torch.no_grad()
    def _sinkhorn(self, cost: torch.Tensor) -> torch.Tensor:
        n, m = cost.shape
        if not self.use_ot_coupling:
            return torch.full_like(cost, 1.0 / max(1, n * m))
        eps = max(self.ot_epsilon, 1e-6)
        log_k = -cost / eps
        log_a = torch.full((n,), -math.log(max(1, n)), device=cost.device, dtype=cost.dtype)
        log_b = torch.full((m,), -math.log(max(1, m)), device=cost.device, dtype=cost.dtype)
        u = torch.zeros_like(log_a)
        v = torch.zeros_like(log_b)
        for _ in range(max(1, self.sinkhorn_iters)):
            u = log_a - torch.logsumexp(log_k + v.unsqueeze(0), dim=1)
            v = log_b - torch.logsumexp(log_k + u.unsqueeze(1), dim=0)
        pi = torch.exp(log_k + u.unsqueeze(1) + v.unsqueeze(0))
        return pi / pi.sum().clamp_min(1e-12)

    def _flow_matching_for_class(
        self,
        z_src: torch.Tensor,
        z_tgt: torch.Tensor,
        pos: torch.Tensor,
        modality: str,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        n = z_src.shape[0]
        cost = _pairwise_sqdist(z_src.detach(), z_tgt.detach())
        if self.use_spatial_cost and self.lambda_p > 0:
            cost = cost + self.lambda_p * _pairwise_sqdist(pos.detach(), pos.detach())
        pi = self._sinkhorn(cost)

        t = self.t_min + torch.rand(n, n, 1, device=z_src.device, dtype=z_src.dtype) * (self.t_max - self.t_min)
        z_path = (1.0 - t) * z_src[:, None, :] + t * z_tgt[None, :, :]
        target_velocity = z_tgt[None, :, :] - z_src[:, None, :]
        pred_velocity = self.velocity(
            z_path.reshape(n * n, -1),
            t.reshape(n * n, 1),
            modality,
        ).reshape(n, n, -1)
        pair_loss = (pred_velocity - target_velocity).pow(2).sum(dim=-1)
        return (pi * pair_loss).sum(), (pi * cost).sum().detach()

    def _interclass_wasserstein_margin(self, z_s: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        if (not self.use_interclass_margin) or self.beta_margin <= 0:
            return _zero_like(z_s)
        classes = labels.unique(sorted=True)
        if classes.numel() < 2:
            return _zero_like(z_s)
        losses = []
        for i, c in enumerate(classes):
            s_c = z_s[labels == c]
            for c2 in classes[i + 1:]:
                s_d = z_s[labels == c2]
                cost_detached = _pairwise_sqdist(s_c.detach(), s_d.detach())
                pi = self._sinkhorn(cost_detached)
                cost = _pairwise_sqdist(s_c, s_d)
                w2 = torch.sqrt((pi * cost).sum().clamp_min(1e-12))
                losses.append(F.relu(self.margin_delta - w2))
        if not losses:
            return _zero_like(z_s)
        return torch.stack(losses).mean()

    def cd_flow_loss(
        self,
        z_h: torch.Tensor,
        z_l: torch.Tensor,
        z_target: torch.Tensor,
        z_fused: torch.Tensor,
        labels: torch.Tensor,
        positions: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        pos = self._normalize_positions(
            positions,
            z_target.shape[0],
            z_target.device,
            z_target.dtype,
        )
        classes = labels.unique(sorted=True)
        fm_losses = []
        ot_costs = []
        for c in classes:
            mask = labels == c
            if mask.sum() == 0:
                continue
            pos_c = pos[mask]
            target_c = z_target[mask]
            for modality, z_all in (("H", z_h), ("L", z_l)):
                loss, ot_cost = self._flow_matching_for_class(
                    z_all[mask],
                    target_c,
                    pos_c,
                    modality,
                )
                fm_losses.append(loss)
                ot_costs.append(ot_cost)

        fm_loss = torch.stack(fm_losses).mean() if fm_losses else _zero_like(z_target)
        margin_loss = self._interclass_wasserstein_margin(z_fused, labels)
        cd_loss = fm_loss + self.beta_margin * margin_loss
        stats = {
            "cd_fm_loss": fm_loss.detach(),
            "cd_margin_loss": margin_loss.detach(),
            "ot_cost": (
                torch.stack(ot_costs).mean()
                if ot_costs
                else _zero_like(z_target).detach()
            ),
        }
        return cd_loss, stats

    def _neighbor_classes(
        self,
        z_i: torch.Tensor,
        y_i: torch.Tensor,
        z_s: torch.Tensor,
        labels: torch.Tensor,
        classes: torch.Tensor,
    ) -> torch.Tensor:
        others = classes[classes != y_i]
        if self.boundary_topk <= 0 or others.numel() <= self.boundary_topk:
            return others
        means = []
        for c in others:
            means.append(z_s[labels == c].mean(dim=0))
        means = torch.stack(means, dim=0)
        order = torch.cdist(z_i.view(1, -1).detach(), means.detach()).flatten().argsort()
        return others[order[: self.boundary_topk]]

    def _transition_moments(
        self,
        source_samples: torch.Tensor,
        target_samples: torch.Tensor,
        rho_grid: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Moments of the OT displacement interpolation in Eq. (11).

        For a Dirac source delta_z, Eq. (12) only requires the first moment
        E[X_rho] and the second raw moment E[||X_rho||^2] of each transition
        distribution.  Computing these moments is exactly equivalent to
        materializing all weighted Dirac atoms, but uses substantially less
        memory when evaluating every sample in a mini-batch.
        """
        ground_cost = _pairwise_sqdist(
            source_samples.detach(),
            target_samples.detach(),
        )
        gamma = self._sinkhorn(ground_cost)
        rho = rho_grid[:, None, None, None]
        atoms = (
            (1.0 - rho) * source_samples[None, :, None, :]
            + rho * target_samples[None, None, :, :]
        )
        weights = gamma[None, :, :, None]
        means = (weights * atoms).sum(dim=(1, 2))
        second_moments = (
            gamma[None, :, :]
            * atoms.pow(2).sum(dim=-1)
        ).sum(dim=(1, 2))
        ot_cost = (gamma * ground_cost).sum().detach()
        return means, second_moments, ot_cost

    def distribution_transition_loss(
        self,
        z_s: torch.Tensor,
        labels: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Implement the distributional transition objective in Eqs. (11)--(13)."""
        classes = labels.unique(sorted=True)
        if classes.numel() < 2:
            zero = _zero_like(z_s)
            return zero, {
                "dt_transition_loss": zero.detach(),
                "dt_rho": zero.detach(),
                "dt_pairs": zero.detach(),
                "dt_ot_cost": zero.detach(),
            }

        rho_grid = torch.linspace(
            0.0,
            max(self.lambda0, 1e-6),
            max(2, self.boundary_steps),
            device=z_s.device,
            dtype=z_s.dtype,
        )
        transition_losses = []
        rho_values = []
        transition_ot_costs = []
        pair_cache = {}

        for idx in range(z_s.shape[0]):
            y_i = labels[idx]
            z_i = z_s[idx]
            neighbor_classes = self._neighbor_classes(z_i, y_i, z_s, labels, classes)
            if neighbor_classes.numel() == 0:
                continue

            source_samples = z_s[labels == y_i]
            source_class = int(y_i.detach().item())
            for c2 in neighbor_classes:
                target_class = int(c2.detach().item())
                cache_key = (source_class, target_class)
                if cache_key not in pair_cache:
                    target_samples = z_s[labels == c2]
                    pair_cache[cache_key] = self._transition_moments(
                        source_samples,
                        target_samples,
                        rho_grid,
                    )

                means, second_moments, ot_cost = pair_cache[cache_key]
                # W_2^2(delta_z, D^rho) = E_{X~D^rho}[||z-X||_2^2].
                rho_costs = (
                    z_i.pow(2).sum()
                    - 2.0 * (means * z_i[None, :]).sum(dim=-1)
                    + second_moments
                ).clamp_min(0.0)
                best_idx = rho_costs.detach().argmin()
                rho_star = rho_grid[best_idx]
                transition_losses.append(rho_costs[best_idx])
                rho_values.append(rho_star.detach())
                transition_ot_costs.append(ot_cost)

        transition_loss = torch.stack(transition_losses).mean() if transition_losses else _zero_like(z_s)
        rho_mean = torch.stack(rho_values).mean() if rho_values else _zero_like(z_s).detach()
        pair_count = z_s.new_tensor(float(len(rho_values)))
        transition_ot_cost = (
            torch.stack(transition_ot_costs).mean()
            if transition_ot_costs
            else _zero_like(z_s).detach()
        )
        stats = {
            "dt_transition_loss": transition_loss.detach(),
            "dt_rho": rho_mean.detach(),
            "dt_pairs": pair_count.detach(),
            "dt_ot_cost": transition_ot_cost.detach(),
        }
        return transition_loss, stats

    def training_losses(
        self,
        hsi: torch.Tensor,
        lidar: torch.Tensor,
        labels: torch.Tensor,
        positions: Optional[torch.Tensor] = None,
        lambda_cd: float = 1.0,
        lambda_dt: float = 0.5,
        class_weights: Optional[torch.Tensor] = None,
        label_smoothing: float = 0.0,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        feats = self.forward_features(hsi, lidar)
        logits = feats["logits"]
        cls_loss = F.cross_entropy(
            logits,
            labels,
            weight=class_weights,
            label_smoothing=label_smoothing,
        )

        if lambda_cd > 0:
            cd_loss, cd_stats = self.cd_flow_loss(
                feats["z_h"],
                feats["z_l"],
                feats["z_target"],
                feats["z_s"],
                labels,
                positions=positions,
            )
        else:
            cd_loss = _zero_like(logits)
            cd_stats = {
                "cd_fm_loss": cd_loss.detach(),
                "cd_margin_loss": cd_loss.detach(),
                "ot_cost": cd_loss.detach(),
            }

        if lambda_dt > 0:
            dt_loss, dt_stats = self.distribution_transition_loss(
                feats["z_s"],
                labels,
            )
        else:
            dt_loss = _zero_like(logits)
            dt_stats = {
                "dt_transition_loss": dt_loss.detach(),
                "dt_rho": dt_loss.detach(),
                "dt_pairs": dt_loss.detach(),
                "dt_ot_cost": dt_loss.detach(),
            }

        total = cls_loss + float(lambda_cd) * cd_loss + float(lambda_dt) * dt_loss
        pred = logits.detach().argmax(dim=1)
        stats = {
            "loss": total.detach(),
            "cls_loss": cls_loss.detach(),
            "cd_loss": cd_loss.detach(),
            "dt_loss": dt_loss.detach(),
            "alpha_mean": feats["alpha"].detach().mean(),
            "flow_disp": (feats["z_s"] - feats["z_target"]).detach().norm(dim=-1).mean(),
            "train_acc": (pred == labels).float().mean(),
            "logits": logits.detach(),
        }
        stats.update(cd_stats)
        stats.update(dt_stats)
        return total, stats

    @torch.no_grad()
    def update_ema_teacher(self, *_args, **_kwargs) -> None:
        """Backward-compatible no-op; this model has no consistency teacher."""
        return None


# Backward-compatible aliases for older scripts/checkpoints.
MarginCalibratedConsistencyClassifier = SharedSpaceOTFlowClassifier
FisherGeodesicFlowClassifier = SharedSpaceOTFlowClassifier

__all__ = [
    "SharedSpaceOTFlowClassifier",
    "MarginCalibratedConsistencyClassifier",
    "FisherGeodesicFlowClassifier",
]
