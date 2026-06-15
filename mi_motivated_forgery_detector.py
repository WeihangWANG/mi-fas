from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class CenterPriorWeight(nn.Module):
    """Fixed spatial prior that gives larger weights to central patch tokens."""

    def __init__(self, grid_size: Tuple[int, int], mode: str = "piecewise", alpha: float = 3.0, beta: float = 1.0):
        super().__init__()
        self.grid_size = grid_size
        weight = self._build_weight(grid_size, mode, alpha, beta)
        self.register_buffer("weight", weight, persistent=False)

    @staticmethod
    def _build_weight(grid_size: Tuple[int, int], mode: str, alpha: float, beta: float) -> torch.Tensor:
        hp, wp = grid_size
        ys = torch.arange(hp, dtype=torch.float32)
        xs = torch.arange(wp, dtype=torch.float32)
        yy, xx = torch.meshgrid(ys, xs, indexing="ij")

        cy = (hp - 1) / 2.0
        cx = (wp - 1) / 2.0
        ny = (yy - cy) / max(hp / 2.0, 1.0)
        nx = (xx - cx) / max(wp / 2.0, 1.0)
        distance = torch.sqrt(nx * nx + ny * ny)

        if mode == "gaussian":
            weight = torch.exp(-alpha * distance * distance)
        elif mode == "linear":
            weight = torch.clamp(1.0 - beta * distance, min=0.0, max=1.0)
        elif mode == "piecewise":
            weight = torch.full((hp, wp), 0.3, dtype=torch.float32)
            weight[distance <= 0.75] = 0.6
            weight[distance <= 0.40] = 1.0
        else:
            raise ValueError(f"Unsupported center prior mode: {mode}")

        return weight.unsqueeze(0).unsqueeze(-1)

    def forward(self, batch_size: int) -> torch.Tensor:
        return self.weight.expand(batch_size, -1, -1, -1)


class LocalContextAggregator(nn.Module):
    """Depthwise average pooling on the patch grid."""

    def __init__(self, dim: int, kernel_size: int = 3):
        super().__init__()
        assert kernel_size % 2 == 1, "kernel_size should be odd."
        avg_kernel = torch.ones(dim, 1, kernel_size, kernel_size, dtype=torch.float32)
        avg_kernel = avg_kernel / float(kernel_size * kernel_size)
        self.dim = dim
        self.kernel_size = kernel_size
        self.register_buffer("avg_kernel", avg_kernel, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, hp, wp, channels = x.shape
        assert channels == self.dim
        x_2d = x.permute(0, 3, 1, 2).contiguous()
        local_ctx = F.conv2d(
            x_2d,
            self.avg_kernel,
            bias=None,
            stride=1,
            padding=self.kernel_size // 2,
            groups=self.dim,
        )
        return local_ctx.permute(0, 2, 3, 1).contiguous()


class BottleneckProj(nn.Module):
    """Residual bottleneck projection for token consistency maps."""

    def __init__(self, dim: int, mid_dim: int = None, dropout: float = 0.0):
        super().__init__()
        if mid_dim is None:
            mid_dim = dim // 4
        self.net = nn.Sequential(
            nn.Linear(dim, mid_dim),
            nn.GELU(),
            nn.Linear(mid_dim, dim),
            nn.Dropout(dropout) if dropout > 0 else nn.Identity(),
        )
        self.norm = nn.LayerNorm(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm(x + self.net(x))


class RelationHead(nn.Module):
    """Build local and global semantic consistency maps, then classify them."""

    def __init__(
        self,
        dim: int,
        grid_size: Tuple[int, int],
        local_kernel_size: int = 3,
        center_prior_mode: str = "piecewise",
        use_center_prior: bool = False,
    ):
        super().__init__()
        self.grid_size = grid_size
        self.local_context = LocalContextAggregator(dim, kernel_size=local_kernel_size)
        self.local_proj_patch = BottleneckProj(dim)
        self.local_proj_ctx = BottleneckProj(dim)
        self.sem_proj_patch = BottleneckProj(dim)
        self.sem_proj_ctx = BottleneckProj(dim)
        self.center_prior = CenterPriorWeight(grid_size=grid_size, mode=center_prior_mode)
        self.use_center_prior = use_center_prior
        self.rel_classifier = nn.Sequential(
            nn.Conv2d(2, 16, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.GELU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(32, 2),
        )

    def forward(self, patch_tokens: torch.Tensor, global_feature: torch.Tensor) -> Dict[str, torch.Tensor]:
        batch_size, num_tokens, channels = patch_tokens.shape
        hp, wp = self.grid_size
        assert num_tokens == hp * wp, f"Patch count {num_tokens} does not match grid size {self.grid_size}"

        x = patch_tokens.view(batch_size, hp, wp, channels)
        local_ctx = self.local_context(x)
        local_patch = F.normalize(self.local_proj_patch(x), dim=-1)
        local_ctx_proj = F.normalize(self.local_proj_ctx(local_ctx), dim=-1)
        local_map = (local_patch * local_ctx_proj).sum(dim=-1, keepdim=True)

        global_ctx = global_feature[:, None, None, :].expand(-1, hp, wp, -1)
        sem_patch = F.normalize(self.sem_proj_patch(x), dim=-1)
        sem_ctx = F.normalize(self.sem_proj_ctx(global_ctx), dim=-1)
        semantic_map = (sem_patch * sem_ctx).sum(dim=-1, keepdim=True)

        relation_map = torch.cat([local_map, semantic_map], dim=-1)
        center_weight = self.center_prior(batch_size)
        classifier_map = relation_map * center_weight if self.use_center_prior else relation_map
        rel_logits = self.rel_classifier(classifier_map.permute(0, 3, 1, 2).contiguous())

        return {
            "local_map": local_map,
            "semantic_map": semantic_map,
            "relation_map": relation_map,
            "center_weight": center_weight,
            "rel_logits": rel_logits,
        }


class GlobalHead(nn.Module):
    """Residual bottleneck classifier over the ViT global feature."""

    def __init__(self, dim: int, num_bottlenecks: int = 2, bottleneck_ratio: int = 4, dropout: float = 0.2):
        super().__init__()
        hidden_dim = dim // bottleneck_ratio
        layers = []
        for _ in range(num_bottlenecks):
            layers.extend(
                [
                    nn.LayerNorm(dim),
                    nn.Linear(dim, hidden_dim),
                    nn.GELU(),
                    nn.Dropout(dropout),
                    nn.Linear(hidden_dim, dim),
                    nn.Dropout(dropout),
                ]
            )
        self.bottlenecks = nn.Sequential(*layers)
        self.final_classifier = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim // 2, 2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.bottlenecks(x)
        return self.final_classifier(x)


class MIMotivatedForgeryDetector(nn.Module):
    """ViT forgery detector using local relation and global semantic heads."""

    def __init__(
        self,
        backbone: nn.Module,
        image_size: int = 224,
        patch_size: int = 16,
        embed_dim: int = 768,
        local_kernel_size: int = 3,
        center_prior_mode: str = "piecewise",
        global_loss_weight: float = 0.7,
        use_cls_token: bool = True,
        use_center_prior: bool = False,
    ):
        super().__init__()
        assert image_size % patch_size == 0, "image_size must be divisible by patch_size"
        self.backbone = backbone
        self.grid_size = (image_size // patch_size, image_size // patch_size)
        self.global_loss_weight = global_loss_weight
        self.use_cls_token = use_cls_token
        self.relation_head = RelationHead(
            dim=embed_dim,
            grid_size=self.grid_size,
            local_kernel_size=local_kernel_size,
            center_prior_mode=center_prior_mode,
            use_center_prior=use_center_prior,
        )
        self.global_head = GlobalHead(embed_dim)

    def _parse_backbone_output(self, feats) -> Tuple[torch.Tensor, torch.Tensor]:
        if isinstance(feats, dict):
            if "patch_tokens" not in feats:
                raise KeyError("Backbone dict output must contain 'patch_tokens'.")
            patch_tokens = feats["patch_tokens"]
            if self.use_cls_token and feats.get("cls_token") is not None:
                return patch_tokens, feats["cls_token"]
            return patch_tokens, patch_tokens.mean(dim=1)

        if not torch.is_tensor(feats):
            raise TypeError("Backbone output must be a Tensor or a dict.")

        batch_size, num_tokens, _channels = feats.shape
        num_patches = self.grid_size[0] * self.grid_size[1]
        if num_tokens == num_patches + 1 and self.use_cls_token:
            return feats[:, 1:], feats[:, 0]
        if num_tokens == num_patches:
            return feats, feats.mean(dim=1)
        raise ValueError(f"Unexpected token shape {feats.shape}; expected N={num_patches} or N+1={num_patches + 1}.")

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        patch_tokens, global_feature = self._parse_backbone_output(self.backbone(x))
        rel_out = self.relation_head(patch_tokens=patch_tokens, global_feature=global_feature)
        glob_logits = self.global_head(global_feature)
        logits = rel_out["rel_logits"] + self.global_loss_weight * glob_logits
        return {
            "logits": logits,
            "rel_logits": rel_out["rel_logits"],
            "glob_logits": glob_logits,
            "local_map": rel_out["local_map"].squeeze(-1),
            "semantic_map": rel_out["semantic_map"].squeeze(-1),
            "relation_map": rel_out["relation_map"],
            "center_weight": rel_out["center_weight"],
            "global_feature": global_feature,
        }

    def compute_loss(
        self,
        output: Dict[str, torch.Tensor],
        target: torch.Tensor,
        rel_weight: float = 0.3,
        glob_weight: float = None,
    ) -> Dict[str, torch.Tensor]:
        if glob_weight is None:
            glob_weight = self.global_loss_weight
        rel_loss = F.cross_entropy(output["rel_logits"], target)
        glob_loss = F.cross_entropy(output["glob_logits"], target)
        total_loss = rel_weight * rel_loss + glob_weight * glob_loss
        return {
            "loss": total_loss,
            "rel_loss": rel_loss.detach(),
            "glob_loss": glob_loss.detach(),
        }
