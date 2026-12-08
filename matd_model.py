import torch
import torch.nn as nn
import torch.nn.functional as F


class DATdetector(nn.Module):
    def __init__(
        self,
        mode,
        n_class,
        input_channels=2048,
        fusion_mode="conv",
        attention_quality_power=0.0,
        rank_attention_weight=0.0,
        scale_refine_affect_features=False,
        scale_refine_strength=1.0,
        stage2_temporal_mode="legacy",
        stage2_temporal_kernel=3,
        stage2_temporal_pool="weighted_mean_max",
        paper_attention=False,
    ):
        super().__init__()
        self.mode = mode
        self.n_class = n_class
        self.input_channels = int(input_channels)
        self.fusion_mode = str(fusion_mode).lower()
        self.attention_quality_power = max(0.0, float(attention_quality_power))
        self.paper_attention = bool(paper_attention)
        self.rank_attention_weight = max(0.0, min(1.0, float(rank_attention_weight)))
        self.scale_refine_affect_features = bool(scale_refine_affect_features)
        self.scale_refine_strength = max(0.0, float(scale_refine_strength))
        self.stage2_temporal_mode = str(stage2_temporal_mode).lower()
        self.stage2_temporal_kernel = max(1, int(stage2_temporal_kernel))
        self.stage2_temporal_pool = str(stage2_temporal_pool).lower()
        if self.fusion_mode not in {"conv", "paper", "class_only"}:
            raise ValueError(f"Unsupported fusion_mode: {fusion_mode}")
        if self.stage2_temporal_mode not in {"legacy", "temporal_conv"}:
            raise ValueError(f"Unsupported stage2_temporal_mode: {stage2_temporal_mode}")
        if self.stage2_temporal_pool not in {"weighted_mean", "weighted_mean_max"}:
            raise ValueError(f"Unsupported stage2_temporal_pool: {stage2_temporal_pool}")

        if self.fusion_mode == "paper":
            # Paper-style two-stream fusion:
            # h = FCfus(GAP(Concat(U_rgb, U_flow))).
            # LayerNorm keeps RGB/flow feature scales comparable under weak supervision.
            self.actor_fusion = nn.Sequential(
                nn.Linear(self.input_channels, 1024),
                nn.ReLU(inplace=True),
                nn.LayerNorm(1024),
                nn.Linear(1024, 256),
                nn.ReLU(inplace=True),
                nn.LayerNorm(256),
            )
            self.tube_fusion = nn.Sequential(
                nn.Linear(self.input_channels, 1024),
                nn.ReLU(inplace=True),
                nn.LayerNorm(1024),
                nn.Linear(1024, 256),
                nn.ReLU(inplace=True),
                nn.LayerNorm(256),
            )
            self.actor_conv = None
            self.tube_conv = None
            # Predict the tubelet boundary refinement from the fused RoI
            # descriptor, then apply it to the concatenated RoI feature map.
            # This keeps the paper-style Concat->GAP->FCfus representation while
            # restoring the Stage-2 refinement path used at inference.
            self.scale_head = self._make_paper_scale_head()
            self.frame_fusion = nn.Identity()
            self.class_fusion = None
        elif self.fusion_mode == "class_only":
            if self.input_channels % 2 != 0:
                raise ValueError("class_only fusion requires concatenated RGB/flow channels.")
            self.stream_channels = self.input_channels // 2
            # RGB keeps localization/actionness/attention behavior close to the RGB baseline.
            self.actor_conv = self._make_roi_conv(self.stream_channels)
            self.tube_conv = self._make_roi_conv(self.stream_channels)
            self.scale_head = self._make_scale_head()
            self.frame_fusion = nn.Linear(256, 256)
            # Flow only enters the action classification representation.
            self.class_fusion = nn.Sequential(
                nn.Linear(self.input_channels, 1024),
                nn.ReLU(inplace=True),
                nn.LayerNorm(1024),
                nn.Linear(1024, 256),
                nn.ReLU(inplace=True),
                nn.LayerNorm(256),
            )
        else:
            self.actor_conv = self._make_roi_conv(self.input_channels)
            self.tube_conv = self._make_roi_conv(self.input_channels)
            self.scale_head = self._make_scale_head()
            self.frame_fusion = nn.Linear(256, 256)
            self.class_fusion = None

        self.actor_fc = nn.Linear(256, 1)
        self.frame_actionness = nn.Linear(256, 1)
        self.frame_uncertainty = nn.Linear(256, 1)
        self.tube_attention = nn.Linear(256, 1)
        self.tubelet_quality = nn.Linear(256, 1)
        self.tubelet_rank = nn.Linear(256, 1)
        self.classifier = nn.Linear(256, n_class)

        if self.mode == 2 and self.stage2_temporal_mode == "temporal_conv":
            self.temporal_encoder = self._make_temporal_encoder(256, self.stage2_temporal_kernel)
            self.temporal_norm = nn.LayerNorm(256)
            if self.stage2_temporal_pool == "weighted_mean_max":
                self.temporal_pool_proj = self._make_temporal_pool_proj(512)
            else:
                self.temporal_pool_proj = None

            if self.fusion_mode == "class_only":
                self.class_temporal_encoder = self._make_temporal_encoder(256, self.stage2_temporal_kernel)
                self.class_temporal_norm = nn.LayerNorm(256)
                if self.stage2_temporal_pool == "weighted_mean_max":
                    self.class_temporal_pool_proj = self._make_temporal_pool_proj(512)
                else:
                    self.class_temporal_pool_proj = None
            else:
                self.class_temporal_encoder = None
                self.class_temporal_norm = None
                self.class_temporal_pool_proj = None
        else:
            self.temporal_encoder = None
            self.temporal_norm = None
            self.temporal_pool_proj = None
            self.class_temporal_encoder = None
            self.class_temporal_norm = None
            self.class_temporal_pool_proj = None

        if self.scale_head is not None:
            nn.init.zeros_(self.scale_head[-1].weight)
            nn.init.zeros_(self.scale_head[-1].bias)

    @staticmethod
    def _make_roi_conv(input_channels: int):
        return nn.Sequential(
            nn.Conv2d(input_channels, 256, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
        )

    @staticmethod
    def _make_scale_head():
        return nn.Sequential(
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 2, kernel_size=1),
        )

    @staticmethod
    def _make_temporal_encoder(channels: int, kernel_size: int):
        padding = kernel_size // 2
        return nn.Sequential(
            nn.Conv1d(channels, channels, kernel_size=kernel_size, padding=padding),
            nn.ReLU(inplace=True),
            nn.Conv1d(channels, channels, kernel_size=kernel_size, padding=padding),
            nn.ReLU(inplace=True),
        )

    @staticmethod
    def _make_temporal_pool_proj(input_dim: int):
        return nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.ReLU(inplace=True),
            nn.LayerNorm(256),
        )

    @staticmethod
    def _make_paper_scale_head():
        return nn.Sequential(
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, 2),
        )

    def _aggregate_stage1(self, logits: torch.Tensor, batch_size: int, tau: float = 0.5) -> torch.Tensor:
        logits = logits.view(batch_size, -1)
        tau = max(float(tau), 1e-6)
        return tau * torch.logsumexp(logits / tau, dim=1, keepdim=True)

    def _compute_scale(self, scale_delta: torch.Tensor) -> torch.Tensor:
        return 1.0 + torch.tanh(scale_delta)

    def _build_scale_theta(self, scale_delta: torch.Tensor) -> torch.Tensor:
        raw_scale = self._compute_scale(scale_delta)
        scale = 1.0 + self.scale_refine_strength * (raw_scale - 1.0)
        theta = torch.zeros(scale.size(0), 2, 3, device=scale.device, dtype=scale.dtype)
        theta[:, 0, 0] = 1.0 / scale[:, 0].clamp_min(1e-6)
        theta[:, 1, 1] = 1.0 / scale[:, 1].clamp_min(1e-6)
        return theta

    def _infer_stage2_dims(self, total_roi: int, batch_size: int, n_frame, n_tubelet):
        if n_frame is None and n_tubelet is None:
            raise ValueError("Stage 2 forward requires n_frame and/or n_tubelet.")

        per_batch = total_roi // max(batch_size, 1)
        if n_frame is None:
            if per_batch % max(n_tubelet, 1) != 0:
                raise ValueError("Cannot infer n_frame from roi count.")
            n_frame = per_batch // n_tubelet
        if n_tubelet is None:
            if per_batch % max(n_frame, 1) != 0:
                raise ValueError("Cannot infer n_tubelet from roi count.")
            n_tubelet = per_batch // n_frame
        if batch_size * int(n_frame) * int(n_tubelet) != total_roi:
            raise ValueError("Stage 2 roi tensor shape is inconsistent.")
        return int(n_frame), int(n_tubelet)

    def _temporal_regularization(self, frame_weight: torch.Tensor) -> torch.Tensor:
        if frame_weight.size(-1) <= 1:
            return frame_weight.new_zeros(())
        return torch.mean(torch.abs(frame_weight[..., 1:] - frame_weight[..., :-1]))

    def _apply_temporal_encoder(self, frame_feat: torch.Tensor, encoder: nn.Module, norm: nn.Module) -> torch.Tensor:
        if encoder is None or norm is None:
            return frame_feat
        b, n_tubelet, n_frame, channels = frame_feat.shape
        temporal = frame_feat.view(b * n_tubelet, n_frame, channels).transpose(1, 2).contiguous()
        encoded = encoder(temporal).transpose(1, 2).contiguous()
        encoded = norm(encoded + frame_feat.view(b * n_tubelet, n_frame, channels))
        return encoded.view(b, n_tubelet, n_frame, channels)

    def _pool_tube_features(self, frame_feat: torch.Tensor, frame_weight: torch.Tensor, proj: nn.Module = None):
        weight_norm = frame_weight.sum(dim=2, keepdim=True).clamp_min(1e-6)
        mean_feat = torch.sum(frame_feat * frame_weight.unsqueeze(-1), dim=2) / weight_norm
        if self.stage2_temporal_mode == "legacy" or self.stage2_temporal_pool == "weighted_mean":
            return mean_feat, weight_norm

        weighted_feat = frame_feat * frame_weight.unsqueeze(-1)
        max_feat = weighted_feat.amax(dim=2)
        pooled = torch.cat([mean_feat, max_feat], dim=-1)
        if proj is not None:
            pooled = proj(pooled)
        return pooled, weight_norm

    def _fuse_actor_roi(self, x: torch.Tensor) -> torch.Tensor:
        if self.fusion_mode == "paper":
            pooled = F.adaptive_avg_pool2d(x, 1).flatten(1)
            return self.actor_fusion(pooled)
        if self.fusion_mode == "class_only":
            x = x[:, : self.stream_channels]
        feat = self.actor_conv(x)
        return F.adaptive_avg_pool2d(feat, 1).flatten(1)

    def _fuse_tube_roi(self, x: torch.Tensor, enable_scale_refine: bool = True):
        if self.fusion_mode == "paper":
            pooled = F.adaptive_avg_pool2d(x, 1).flatten(1)
            fused = self.tube_fusion(pooled)
            if enable_scale_refine:
                scale_delta = self.scale_head(fused)
            else:
                scale_delta = fused.new_zeros((fused.size(0), 2))
            if enable_scale_refine and self.scale_refine_affect_features:
                theta = self._build_scale_theta(scale_delta)
                grid = F.affine_grid(theta, x.size(), align_corners=False)
                refined = F.grid_sample(x, grid, align_corners=False)
                refined_pooled = F.adaptive_avg_pool2d(refined, 1).flatten(1)
                fused = self.tube_fusion(refined_pooled)
            return fused, scale_delta

        if self.fusion_mode == "class_only":
            x = x[:, : self.stream_channels]
        feat = self.tube_conv(x)
        if enable_scale_refine:
            scale_delta = F.adaptive_avg_pool2d(self.scale_head(feat), 1).flatten(1)
            theta = self._build_scale_theta(scale_delta)
            grid = F.affine_grid(theta, feat.size(), align_corners=False)
            refined = F.grid_sample(feat, grid, align_corners=False)
        else:
            scale_delta = feat.new_zeros((feat.size(0), 2))
            refined = feat
        pooled = F.adaptive_avg_pool2d(refined, 1).flatten(1)
        return pooled, scale_delta

    def _fuse_class_roi(self, x: torch.Tensor) -> torch.Tensor:
        if self.fusion_mode == "class_only":
            pooled = F.adaptive_avg_pool2d(x, 1).flatten(1)
            return self.class_fusion(pooled)
        return None

    def extract_actor_embedding(self, x: torch.Tensor) -> torch.Tensor:
        pooled = self._fuse_actor_roi(x)
        return F.normalize(pooled, dim=1)

    def infer_actor(self, x: torch.Tensor):
        pooled = self._fuse_actor_roi(x)
        logits = self.actor_fc(pooled)
        return {
            "score": torch.sigmoid(logits),
            "embedding": F.normalize(pooled, dim=1),
        }

    def forward(self, x, train=True, b=1, n_frame=None, n_tubelet=None, enable_scale_refine: bool = True):
        if self.mode == 1:
            pooled = self._fuse_actor_roi(x)
            logits = self.actor_fc(pooled)
            if train:
                roi_logits = logits.view(b, -1)
                bag_logit = self._aggregate_stage1(logits, b)
                return {
                    "bag_logit": bag_logit,
                    "roi_logits": roi_logits,
                }
            return torch.sigmoid(logits)

        pooled, scale_delta = self._fuse_tube_roi(x, enable_scale_refine=enable_scale_refine)

        n_frame, n_tubelet = self._infer_stage2_dims(pooled.size(0), b, n_frame, n_tubelet)
        frame_feat = self.frame_fusion(pooled)
        frame_feat = frame_feat.view(b, n_frame, n_tubelet, 256).permute(0, 2, 1, 3).contiguous()
        frame_feat = self._apply_temporal_encoder(frame_feat, self.temporal_encoder, self.temporal_norm)

        actionness = torch.sigmoid(self.frame_actionness(frame_feat).squeeze(-1))
        uncertainty = torch.sigmoid(self.frame_uncertainty(frame_feat).squeeze(-1))
        frame_weight = actionness * (1.0 - uncertainty)
        tube_embed, weight_norm = self._pool_tube_features(frame_feat, frame_weight, self.temporal_pool_proj)

        cls_tube_embed = tube_embed
        if self.fusion_mode == "class_only":
            cls_pooled = self._fuse_class_roi(x)
            cls_frame_feat = cls_pooled.view(b, n_frame, n_tubelet, 256).permute(0, 2, 1, 3).contiguous()
            cls_frame_feat = self._apply_temporal_encoder(
                cls_frame_feat,
                self.class_temporal_encoder,
                self.class_temporal_norm,
            )
            cls_tube_embed, _ = self._pool_tube_features(
                cls_frame_feat,
                frame_weight,
                self.class_temporal_pool_proj,
            )

        tubelet_logits = self.classifier(cls_tube_embed)
        tubelet_quality = torch.sigmoid(self.tubelet_quality(tube_embed).squeeze(-1))
        tubelet_rank = torch.sigmoid(self.tubelet_rank(cls_tube_embed).squeeze(-1))
        tubelet_attention_raw = torch.softmax(self.tube_attention(tube_embed).squeeze(-1), dim=1)
        temporal_loss = self._temporal_regularization(frame_weight)
        tubelet_actionness = torch.sum(actionness * frame_weight, dim=2) / weight_norm.squeeze(-1)
        tubelet_uncertainty = torch.sum(uncertainty * frame_weight, dim=2) / weight_norm.squeeze(-1)
        actionness_weight = 1.0 - self.rank_attention_weight
        attention_quality = actionness_weight * tubelet_actionness + self.rank_attention_weight * tubelet_rank
        if self.attention_quality_power > 0.0:
            uncertainty_gate = (1.0 - tubelet_uncertainty).clamp_min(1e-4).pow(self.attention_quality_power)
            attention_quality = attention_quality * uncertainty_gate
        rank_gate = (1.0 - self.rank_attention_weight) + self.rank_attention_weight * tubelet_rank
        tubelet_attention = tubelet_attention_raw * attention_quality
        tubelet_attention = tubelet_attention / tubelet_attention.sum(dim=1, keepdim=True).clamp_min(1e-6)
        if self.paper_attention:
            tubelet_attention = tubelet_attention_raw
        video_logits = torch.sum(tubelet_logits * tubelet_attention.unsqueeze(-1), dim=1)
        scale = self._compute_scale(scale_delta).view(b, n_frame, n_tubelet, 2).permute(0, 2, 1, 3).contiguous()

        if train:
            return {
                "video_logits": video_logits,
                "tubelet_logits": tubelet_logits,
                "tubelet_embed": tube_embed,
                "tubelet_attention_raw": tubelet_attention_raw,
                "tubelet_attention": tubelet_attention,
                "tubelet_attention_quality": attention_quality,
                "tubelet_rank_gate": rank_gate,
                "tubelet_quality": tubelet_quality,
                "tubelet_rank": tubelet_rank,
                "tubelet_actionness": tubelet_actionness,
                "tubelet_uncertainty": tubelet_uncertainty,
                "frame_weight": frame_weight,
                "frame_actionness": actionness,
                "frame_uncertainty": uncertainty,
                "scale": scale,
                "temporal_loss": temporal_loss,
            }

        return {
            "tubelet_logits": tubelet_logits,
            "tubelet_embed": tube_embed,
            "tubelet_attention_raw": tubelet_attention_raw,
            "tubelet_attention": tubelet_attention,
            "tubelet_attention_quality": attention_quality,
            "tubelet_rank_gate": rank_gate,
            "tubelet_quality": tubelet_quality,
            "tubelet_rank": tubelet_rank,
            "tubelet_actionness": tubelet_actionness,
            "tubelet_uncertainty": tubelet_uncertainty,
            "frame_weight": frame_weight,
            "frame_actionness": actionness,
            "frame_uncertainty": uncertainty,
            "scale": scale,
        }
