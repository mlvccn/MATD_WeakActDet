"""Stage-2 box refinement and TFD as described in MATD Eqs. (15)–(25)."""

import math

import torch
from torch import nn
from torch.nn import functional as F
from torchvision.ops import roi_align


def roi_inputs(boxes):
    """Build fixed-order RoIAlign inputs, including placeholders for missing frames."""
    batch = torch.arange(boxes.size(0), device=boxes.device, dtype=boxes.dtype)
    return torch.cat((batch[:, None, None].expand(-1, boxes.size(1), 1), boxes), dim=-1).flatten(0, 1)


def pooled_refined_rois(features, boxes):
    """Compute GAP(RoIAlign) with gradients for boxes on the 7×7 backbone maps."""
    height, width = features.shape[-2:]
    if (height, width) != (7, 7):
        raise ValueError("The paper's 224-pixel RoIAlign path expects 7×7 backbone maps.")
    # With 7 bins over a box in a 7×7 map, adaptive aligned RoIAlign
    # takes one sample per bin. The separable weights also perform GAP.
    xy = boxes * (7.0 / 224.0) - 0.5
    bins = (torch.arange(7, device=boxes.device, dtype=boxes.dtype) + 0.5) / 7.0
    samples = xy[..., None, :2] + (xy[..., None, 2:] - xy[..., None, :2]) * bins[:, None]
    grid = torch.arange(7, device=boxes.device, dtype=boxes.dtype)
    weights = (1 - (samples.clamp(0, 6).unsqueeze(-1) - grid).abs()).clamp_min(0).mean(dim=-3)
    spatial_weights = weights[..., 1, :, None] * weights[..., 0, None, :]
    return torch.bmm(spatial_weights.flatten(-2), features.flatten(-2).transpose(1, 2))


class PaperStage2(nn.Module):
    def __init__(self, n_class, channels=2048, stabilize_heads=False):
        super().__init__()
        self.stabilize_heads = stabilize_heads
        self.scale_head = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.BatchNorm2d(channels),
            nn.ReLU(),
            nn.Conv2d(channels, 2, 1),
            nn.AdaptiveAvgPool2d(1),
        )
        self.fusion = nn.Linear(2 * channels, channels)
        self.frame_actionness = nn.Linear(channels, 1)
        self.frame_uncertainty = nn.Linear(channels, 1)
        self.tube_attention = nn.Linear(channels, 1)
        self.classifier = nn.Linear(channels, n_class)
        if stabilize_heads:
            nn.init.zeros_(self.scale_head[-2].weight)
            nn.init.zeros_(self.scale_head[-2].bias)

    def _box_scale(self, coarse):
        delta = self.scale_head(coarse).flatten(1).tanh()
        if self.stabilize_heads:
            # Symmetric changes in log size start at 1 and stay in [0.8, 1.25].
            return (math.log(1.25) * delta).exp()
        return 1 + delta

    def forward(self, features, boxes, n_frame):
        rgb, flow = features["rgb"], features["flow"]
        valid = ((boxes[..., 2:] - boxes[..., :2]) >= 1).all(dim=-1)
        scale = boxes.new_ones(boxes.shape[:-1] + (2,))
        if valid.any():
            rows = roi_inputs(boxes)[valid.flatten()]
            coarse = roi_align(rgb, rows, (7, 7), spatial_scale=7 / 224, aligned=True)
            scale[valid] = self._box_scale(coarse)
        centers = (boxes[..., :2] + boxes[..., 2:]) * 0.5
        half_size = (boxes[..., 2:] - boxes[..., :2]) * scale * 0.5
        refined = torch.cat((centers - half_size, centers + half_size), dim=-1).clamp(0, 223)
        rgb_pooled = pooled_refined_rois(rgb, refined)
        frame_features = self.fusion(torch.cat((rgb_pooled, pooled_refined_rois(flow, refined)), dim=-1))
        frame = frame_features.reshape(-1, n_frame, boxes.size(1), frame_features.size(-1)).transpose(1, 2)
        mask = valid.reshape(-1, n_frame, boxes.size(1)).transpose(1, 2)
        action_logits = self.frame_actionness(frame).squeeze(-1)
        uncertainty_logits = self.frame_uncertainty(frame).squeeze(-1)
        actionness = action_logits.sigmoid()
        uncertainty = uncertainty_logits.sigmoid()
        if self.stabilize_heads:
            # Compute a * (1 - d) without subtracting a rounded sigmoid from 1.
            log_weight = F.logsigmoid(action_logits) + F.logsigmoid(-uncertainty_logits)
            weight = log_weight.exp() * mask
            normalized = log_weight.masked_fill(~mask, torch.finfo(frame.dtype).min).softmax(dim=-1) * mask
        else:
            weight = actionness * (1 - uncertainty) * mask
            normalized = weight / weight.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        tube = (frame * normalized.unsqueeze(-1)).sum(dim=-2)
        attention = self.tube_attention(tube).squeeze(-1)
        attention = attention.masked_fill(~mask.any(dim=-1), torch.finfo(attention.dtype).min).softmax(dim=-1)
        neighboring = mask[..., 1:] & mask[..., :-1]
        difference = (weight[..., 1:] - weight[..., :-1]).abs() * neighboring
        temporal = difference.sum(dim=-1) / neighboring.sum(dim=-1).clamp_min(1)
        logits = self.classifier(tube)
        return {
            "video_logits": (logits * attention.unsqueeze(-1)).sum(dim=1),
            "tubelet_logits": logits, "tubelet_embed": tube, "tubelet_attention": attention,
            "tubelet_rank": torch.ones_like(attention), "tubelet_quality": torch.ones_like(attention),
            "tubelet_actionness": (actionness * normalized).sum(dim=-1),
            "tubelet_uncertainty": (uncertainty * normalized).sum(dim=-1),
            "frame_actionness": actionness, "frame_uncertainty": uncertainty,
            "temporal_loss": (temporal * mask.any(dim=-1)).sum() / mask.any(dim=-1).sum().clamp_min(1),
            "refined_boxes": refined,
            "rgb_appearance": (rgb_pooled.reshape(-1, n_frame, boxes.size(1), rgb.size(1)).transpose(1, 2)
                               * mask.unsqueeze(-1)).sum(dim=-2) / mask.sum(dim=-1, keepdim=True).clamp_min(1),
        }
