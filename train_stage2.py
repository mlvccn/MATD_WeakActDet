from __future__ import absolute_import

import argparse
import json
import logging
import os
import random
import socket
import sys
from datetime import datetime
from types import SimpleNamespace
from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.optim as optim
import torchvision.ops
from detectron2 import model_zoo
from detectron2.checkpoint import DetectionCheckpointer
from detectron2.config import get_cfg
from detectron2.layers import batched_nms, cat
from detectron2.modeling import build_model
from detectron2.structures import Boxes
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from tqdm import tqdm

import link_tubelets as tubelet_linker
from video_dataset import ImageDataset, VideoDataset
from matd_model import DATdetector
from paper_model import PaperStage2
from torch.utils.data.dataloader import default_collate
from backbone.network import resnet101


class RankFilter(logging.Filter):
    def __init__(self, rank):
        super().__init__()
        self.rank = rank

    def filter(self, record):
        record.rank = self.rank
        return True


def is_dist_ready():
    return dist.is_available() and dist.is_initialized()


def get_rank():
    return dist.get_rank() if is_dist_ready() else 0


def get_world_size():
    return dist.get_world_size() if is_dist_ready() else 1


def is_main_process():
    return get_rank() == 0


def setup_distributed(opt):
    opt.local_rank = int(os.environ.get("LOCAL_RANK", -1))
    opt.rank = int(os.environ.get("RANK", 0))
    opt.world_size = int(os.environ.get("WORLD_SIZE", 1))
    opt.distributed = opt.world_size > 1

    if opt.distributed:
        if not torch.cuda.is_available():
            raise RuntimeError("Distributed training requires CUDA in the current implementation.")
        torch.cuda.set_device(opt.local_rank)
        dist.init_process_group(backend="nccl", init_method="env://")
        device = torch.device("cuda", opt.local_rank)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    return device


def set_random_seed(seed: int, deterministic: bool):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    if deterministic:
        if hasattr(torch.backends, "cudnn"):
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
        if hasattr(torch, "use_deterministic_algorithms"):
            torch.use_deterministic_algorithms(True, warn_only=True)
    else:
        if hasattr(torch.backends, "cudnn"):
            torch.backends.cudnn.benchmark = True


def configure_deterministic_runtime(opt):
    deterministic = bool(getattr(opt, "deterministic", 0))
    if deterministic and not os.environ.get("CUBLAS_WORKSPACE_CONFIG"):
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    return os.environ.get("CUBLAS_WORKSPACE_CONFIG", "")


def seed_worker(worker_id: int):
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def cleanup_distributed():
    if is_dist_ready():
        dist.barrier()
        dist.destroy_process_group()


def setup_logger(save_dir, stage, dataset="dataset", rank=0, enabled=True):
    logger = logging.getLogger("DATdetector")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    logger.filters.clear()
    logger.propagate = False
    logger.addFilter(RankFilter(rank))

    if not enabled:
        logger.addHandler(logging.NullHandler())
        return logger, None

    os.makedirs(save_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = os.path.join(save_dir, f"train_stage{stage}_{dataset}_rank{rank}_{timestamp}.log")

    formatter = logging.Formatter("%(asctime)s - [rank %(rank)s] - %(levelname)s - %(message)s")

    file_handler = logging.FileHandler(log_file)
    file_handler.setFormatter(formatter)
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)

    logger.addHandler(file_handler)
    logger.addHandler(console_handler)
    return logger, log_file


def safe_abspath(path):
    if not path:
        return ""
    return os.path.abspath(path)


def module_requires_grad(module) -> bool:
    return any(param.requires_grad for param in module.parameters())


def summarize_path(path):
    abs_path = safe_abspath(path)
    summary = {
        "path": abs_path,
        "exists": bool(abs_path) and os.path.exists(abs_path),
    }
    if not abs_path or not os.path.exists(abs_path):
        return summary

    summary["is_file"] = os.path.isfile(abs_path)
    summary["is_dir"] = os.path.isdir(abs_path)
    stat = os.stat(abs_path)
    summary["size"] = stat.st_size
    summary["mtime"] = stat.st_mtime
    summary["mtime_iso"] = datetime.fromtimestamp(stat.st_mtime).isoformat()
    return summary


def build_train_config_path(log_file):
    if not log_file:
        return ""
    root, _ = os.path.splitext(safe_abspath(log_file))
    return f"{root}_config.json"


def export_train_config(opt, log_file, device):
    config_path = build_train_config_path(log_file)
    payload = {
        "created_at": datetime.now().isoformat(),
        "hostname": socket.gethostname(),
        "cwd": os.getcwd(),
        "argv": sys.argv,
        "rank": get_rank(),
        "world_size": get_world_size(),
        "device": str(device),
        "log_file": safe_abspath(log_file),
        "args": vars(opt),
        "resolved_flags": {
            "use_init_stage2_ckpt": bool(opt.init_stage2_ckpt),
            "deterministic": bool(opt.deterministic),
        },
        "paths": {
            "dataroot_dir": summarize_path(opt.dataroot_dir),
            "dataroot_dir_neg": summarize_path(opt.dataroot_dir_neg),
            "tubelet_dir": summarize_path(opt.tubelet_dir),
            "spatial_ckpt": summarize_path(opt.spatial_ckpt),
            "motion_ckpt": summarize_path(opt.motion_ckpt),
            "init_stage2_ckpt": summarize_path(opt.init_stage2_ckpt),
            "save_dir": summarize_path(opt.save_dir),
            "log_dir": summarize_path(opt.log_dir),
        },
        "key_settings": {
            "stage": opt.stage,
            "dataset": opt.dataset,
            "d_type": opt.d_type,
            "twostream_fusion": opt.twostream_fusion,
            "flow_flat_mode": opt.flow_flat_mode,
            "flow_norm_mode": opt.flow_norm_mode,
            "rank_attention_weight": opt.rank_attention_weight,
            "n_epoch": opt.n_epoch,
            "n_batch": opt.n_batch,
            "lr": opt.lr,
            "seed": opt.seed,
            "deterministic": bool(opt.deterministic),
            "lambda_ctr": opt.lambda_ctr,
            "lambda_stage2_pseudo": opt.lambda_stage2_pseudo,
            "lambda_stage2_rank": opt.lambda_stage2_rank,
            "lambda_stage2_quality": opt.lambda_stage2_quality,
            "lambda_stage2_rank_score": opt.lambda_stage2_rank_score,
            "stage2_rank_margin": opt.stage2_rank_margin,
            "stage2_support_topk": opt.stage2_support_topk,
            "stage2_support_bottomk": opt.stage2_support_bottomk,
            "stage2_support_hardneg_topk": opt.stage2_support_hardneg_topk,
            "stage2_support_score_weight": opt.stage2_support_score_weight,
            "stage2_support_attention_weight": opt.stage2_support_attention_weight,
            "stage2_pseudo_pos_weight": opt.stage2_pseudo_pos_weight,
            "stage2_hardneg_stability_weight": opt.stage2_hardneg_stability_weight,
            "stage2_hardneg_actionness_weight": opt.stage2_hardneg_actionness_weight,
            "stage2_hardneg_uncertainty_weight": opt.stage2_hardneg_uncertainty_weight,
            "stage2_hardneg_low_quality_weight": opt.stage2_hardneg_low_quality_weight,
            "stage2_quality_score_weight": opt.stage2_quality_score_weight,
            "scale_refine_affect_features": opt.scale_refine_affect_features,
            "scale_refine_reextract": opt.scale_refine_reextract,
            "scale_refine_strength": opt.scale_refine_strength,
            "scale_refine_aux_weight": opt.scale_refine_aux_weight,
            "scale_refine_train_start_epoch": opt.scale_refine_train_start_epoch,
            "attention_quality_power": opt.attention_quality_power,
            "stage2_temporal_mode": opt.stage2_temporal_mode,
            "stage2_temporal_kernel": opt.stage2_temporal_kernel,
            "stage2_temporal_pool": opt.stage2_temporal_pool,
        },
    }
    with open(config_path, "w", encoding="utf-8") as file:
        json.dump(payload, file, ensure_ascii=False, indent=2)
    return config_path


def image_collate_fn(batch):
    rgbs, paths = [], []
    for rgb, path in batch:
        rgbs.append(rgb.float())
        paths.append(path)
    return rgbs, paths


def sanitize_boxes(boxes: torch.Tensor, width: int, height: int) -> torch.Tensor:
    boxes = boxes.clone()
    boxes[:, 0::2] = boxes[:, 0::2].clamp_(0, width - 1)
    boxes[:, 1::2] = boxes[:, 1::2].clamp_(0, height - 1)

    x1 = torch.minimum(boxes[:, 0], boxes[:, 2])
    y1 = torch.minimum(boxes[:, 1], boxes[:, 3])
    x2 = torch.maximum(boxes[:, 0], boxes[:, 2])
    y2 = torch.maximum(boxes[:, 1], boxes[:, 3])

    x2 = torch.maximum(x2, x1 + 1.0)
    y2 = torch.maximum(y2, y1 + 1.0)
    return torch.stack([x1, y1, x2, y2], dim=1)


def extract_roi_features_single(backbone, clip, roi):
    b, n, c, h, w = clip.shape
    clip = clip.reshape(b * n, c, h, w)
    roi = roi.reshape(b * n, roi.size(2), 4)

    if module_requires_grad(backbone):
        feat = backbone(clip)
    else:
        with torch.no_grad():
            feat = backbone(clip)

    spatial_scale = feat.shape[-1] / float(w)
    roi_list = [sanitize_boxes(roi[i], w, h) for i in range(b * n)]
    x_roi = torchvision.ops.roi_align(
        feat,
        roi_list,
        output_size=(7, 7),
        spatial_scale=spatial_scale,
        aligned=True,
    )
    return x_roi


def extract_roi_features(backbone, clip, roi):
    if isinstance(backbone, dict):
        rgb_clip, flow_clip = clip
        rgb_roi = extract_roi_features_single(backbone["rgb"], rgb_clip, roi)
        flow_roi = extract_roi_features_single(backbone["flow"], flow_clip, roi)
        return torch.cat([rgb_roi, flow_roi], dim=1)
    return extract_roi_features_single(backbone, clip, roi)


def refine_roi_boxes(roi: torch.Tensor, scale: torch.Tensor, strength: float = 1.0) -> torch.Tensor:
    scale_by_frame = scale.permute(0, 2, 1, 3).contiguous()
    effective_scale = 1.0 + float(strength) * (scale_by_frame - 1.0)
    effective_scale = effective_scale.clamp_min(1e-6)

    centers = 0.5 * (roi[..., :2] + roi[..., 2:4])
    sizes = (roi[..., 2:4] - roi[..., :2]).clamp_min(1.0)
    refined_sizes = sizes / effective_scale
    top_left = centers - 0.5 * refined_sizes
    bottom_right = centers + 0.5 * refined_sizes
    x1 = top_left[..., 0].clamp(0.0, 223.0)
    y1 = top_left[..., 1].clamp(0.0, 223.0)
    x2 = bottom_right[..., 0].clamp(0.0, 223.0)
    y2 = bottom_right[..., 1].clamp(0.0, 223.0)
    return torch.stack([x1, y1, x2, y2], dim=-1)


def collate_paper_clips(batch):
    max_paths = max(sample[2].size(1) for sample in batch)
    return default_collate([
        (rgb, flow, torch.nn.functional.pad(roi, (0, 0, 0, max_paths - roi.size(1))), label, name)
        for rgb, flow, roi, label, name in batch
    ])


def forward_stage2_with_optional_reextract(
    model,
    backbone,
    clip,
    roi,
    batch_size: int,
    n_frame: int,
    n_tubelet: int,
    enable_scale_refine: bool,
    opt,
):
    if opt.paper_architecture:
        rgb, flow = clip
        features = {
            name: backbone[name](stream.flatten(0, 1))
            for name, stream in (("rgb", rgb), ("flow", flow))
        }
        return model(features, roi.flatten(0, 1), n_frame), None

    x_roi = extract_roi_features(backbone, clip, roi)
    if not (
        enable_scale_refine
        and int(getattr(opt, "scale_refine_reextract", 0)) != 0
    ):
        output = model(
            x_roi,
            train=True,
            b=batch_size,
            n_frame=n_frame,
            n_tubelet=n_tubelet,
            enable_scale_refine=enable_scale_refine,
        )
        return output, None

    coarse_output = model(
        x_roi,
        train=True,
        b=batch_size,
        n_frame=n_frame,
        n_tubelet=n_tubelet,
        enable_scale_refine=True,
    )
    refined_roi = refine_roi_boxes(
        roi,
        coarse_output["scale"],
        float(getattr(opt, "scale_refine_strength", 1.0)),
    )
    x_roi_refined = extract_roi_features(backbone, clip, refined_roi)
    output = model(
        x_roi_refined,
        train=True,
        b=batch_size,
        n_frame=n_frame,
        n_tubelet=n_tubelet,
        enable_scale_refine=False,
    )
    output["scale"] = coarse_output["scale"]
    return output, coarse_output


def compute_batch_metrics(output, target, stage):
    if isinstance(output, dict):
        output = output["bag_logit"] if stage == 1 else output["video_logits"]
    if stage == 1:
        prob = torch.sigmoid(output)
        pred = (prob >= 0.5).float()
        correct = (pred == target).sum().item()
        total = target.numel()
    else:
        pred = output.argmax(dim=1)
        correct = (pred == target).sum().item()
        total = target.size(0)
    return correct, total


STAGE2_MONITOR_KEYS = (
    "top_class_score",
    "tubelet_attention",
    "tubelet_quality",
    "tubelet_rank",
    "tubelet_actionness",
    "tubelet_uncertainty",
    "frame_actionness",
    "frame_uncertainty",
)


def init_stage2_monitor(device):
    monitor = {"hist_bins": 100}
    zero = lambda: torch.zeros((), dtype=torch.float64, device=device)
    hist_zero = lambda: torch.zeros(monitor["hist_bins"], dtype=torch.float64, device=device)
    for key in STAGE2_MONITOR_KEYS:
        monitor[f"{key}_sum"] = zero()
        monitor[f"{key}_count"] = zero()
        monitor[f"{key}_max"] = zero()
        monitor[f"{key}_hist"] = hist_zero()
    monitor["temporal_loss_sum"] = zero()
    monitor["temporal_loss_count"] = zero()
    return monitor


def _update_stage2_hist(hist: torch.Tensor, values: torch.Tensor):
    if values.numel() == 0:
        return hist
    clipped = values.detach().float().clamp(0.0, 1.0)
    return hist + torch.histc(clipped, bins=hist.numel(), min=0.0, max=1.0).to(hist.dtype)


def update_stage2_monitor(monitor, output):
    if monitor is None or output is None:
        return

    tubelet_logits = output["tubelet_logits"].detach()
    top_class_score = torch.softmax(tubelet_logits, dim=-1).amax(dim=-1).reshape(-1)
    tensors = {
        "top_class_score": top_class_score,
        "tubelet_attention": output["tubelet_attention"].detach().reshape(-1),
        "tubelet_quality": output["tubelet_quality"].detach().reshape(-1),
        "tubelet_rank": output["tubelet_rank"].detach().reshape(-1),
        "tubelet_actionness": output["tubelet_actionness"].detach().reshape(-1),
        "tubelet_uncertainty": output["tubelet_uncertainty"].detach().reshape(-1),
        "frame_actionness": output["frame_actionness"].detach().reshape(-1),
        "frame_uncertainty": output["frame_uncertainty"].detach().reshape(-1),
    }

    for key, values in tensors.items():
        if values.numel() == 0:
            continue
        values64 = values.to(dtype=torch.float64)
        monitor[f"{key}_sum"] += values64.sum()
        monitor[f"{key}_count"] += torch.tensor(float(values.numel()), dtype=torch.float64, device=values.device)
        monitor[f"{key}_max"] = torch.maximum(monitor[f"{key}_max"], values64.max())
        monitor[f"{key}_hist"] = _update_stage2_hist(monitor[f"{key}_hist"], values)

    temporal_loss = output["temporal_loss"].detach().to(dtype=torch.float64)
    monitor["temporal_loss_sum"] += temporal_loss
    monitor["temporal_loss_count"] += torch.ones((), dtype=torch.float64, device=temporal_loss.device)


def _histogram_quantile(hist: torch.Tensor, q: float) -> float:
    total = float(hist.sum().item())
    if total <= 0.0:
        return 0.0
    target = total * float(q)
    cdf = torch.cumsum(hist, dim=0)
    idx = int(torch.searchsorted(cdf, torch.tensor(target, dtype=hist.dtype, device=hist.device), right=False).item())
    idx = max(0, min(idx, hist.numel() - 1))
    return float((idx + 0.5) / hist.numel())


def finalize_stage2_monitor(monitor):
    if monitor is None:
        return None

    if is_dist_ready():
        for key in STAGE2_MONITOR_KEYS:
            dist.all_reduce(monitor[f"{key}_sum"], op=dist.ReduceOp.SUM)
            dist.all_reduce(monitor[f"{key}_count"], op=dist.ReduceOp.SUM)
            dist.all_reduce(monitor[f"{key}_max"], op=dist.ReduceOp.MAX)
            dist.all_reduce(monitor[f"{key}_hist"], op=dist.ReduceOp.SUM)
        dist.all_reduce(monitor["temporal_loss_sum"], op=dist.ReduceOp.SUM)
        dist.all_reduce(monitor["temporal_loss_count"], op=dist.ReduceOp.SUM)

    summary = {}
    for key in STAGE2_MONITOR_KEYS:
        count = float(monitor[f"{key}_count"].item())
        mean = float((monitor[f"{key}_sum"] / max(count, 1.0)).item()) if count > 0 else 0.0
        summary[f"{key}_mean"] = mean
        summary[f"{key}_max"] = float(monitor[f"{key}_max"].item()) if count > 0 else 0.0
        summary[f"{key}_p95"] = _histogram_quantile(monitor[f"{key}_hist"], 0.95)

    temporal_count = float(monitor["temporal_loss_count"].item())
    summary["temporal_loss_mean"] = (
        float((monitor["temporal_loss_sum"] / max(temporal_count, 1.0)).item()) if temporal_count > 0 else 0.0
    )
    return summary


def compute_stage1_negative_loss(roi_logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    neg_mask = target.view(-1) < 0.5
    if not neg_mask.any():
        return roi_logits.new_zeros(())
    neg_logits = roi_logits[neg_mask]
    neg_target = torch.zeros_like(neg_logits)
    return nn.functional.binary_cross_entropy_with_logits(neg_logits, neg_target)


def compute_stage1_temporal_support(roi: torch.Tensor, support_pool: int, hit_iou_thresh: float):
    b, t, p, _ = roi.shape
    pool = min(max(1, int(support_pool)), p)
    roi_use = roi[:, :, :pool]
    valid = ((roi_use[..., 2] - roi_use[..., 0]) >= 1.0) & ((roi_use[..., 3] - roi_use[..., 1]) >= 1.0)
    support = roi_use.new_zeros((b, t, pool))
    counts = roi_use.new_zeros((b, t, pool))
    hit_counts = roi_use.new_zeros((b, t, pool))

    for sample_idx in range(b):
        for frame_idx in range(t - 1):
            valid_a = valid[sample_idx, frame_idx]
            valid_b = valid[sample_idx, frame_idx + 1]
            if not valid_a.any() or not valid_b.any():
                continue
            boxes_a = roi_use[sample_idx, frame_idx][valid_a]
            boxes_b = roi_use[sample_idx, frame_idx + 1][valid_b]
            iou = torchvision.ops.box_iou(boxes_a, boxes_b)
            best_a = iou.max(dim=1).values
            best_b = iou.max(dim=0).values
            support[sample_idx, frame_idx, valid_a] += best_a
            support[sample_idx, frame_idx + 1, valid_b] += best_b
            counts[sample_idx, frame_idx, valid_a] += 1.0
            counts[sample_idx, frame_idx + 1, valid_b] += 1.0
            hit_counts[sample_idx, frame_idx, valid_a] += (best_a >= float(hit_iou_thresh)).float()
            hit_counts[sample_idx, frame_idx + 1, valid_b] += (best_b >= float(hit_iou_thresh)).float()

    support = support / counts.clamp_min(1.0)
    persistence = hit_counts / counts.clamp_min(1.0)
    return support, persistence, valid, pool


def compute_stage1_pseudo_scores(roi_logits: torch.Tensor, roi: torch.Tensor, opt):
    support, persistence, valid, pool = compute_stage1_temporal_support(
        roi,
        opt.stage1_support_pool,
        opt.stage1_support_hit_iou,
    )
    logits = roi_logits[:, :, :pool]
    probs = torch.sigmoid(logits)
    score_weight = float(opt.stage1_support_score_weight)
    persist_weight = float(opt.stage1_support_persistence_weight)
    support_weight = max(0.0, 1.0 - score_weight - persist_weight)
    pseudo_score = support_weight * support + persist_weight * persistence + score_weight * probs
    return pseudo_score, support, persistence, valid, pool


def compute_stage1_support_losses(roi_logits: torch.Tensor, roi: torch.Tensor, target: torch.Tensor, opt):
    pos_mask = target.view(-1) > 0.5
    if not pos_mask.any():
        zero = roi_logits.new_zeros(())
        return zero, zero

    roi_logits = roi_logits.view(roi.size(0), roi.size(1), roi.size(2))
    roi_pos = roi[pos_mask]
    logits_pos = roi_logits[pos_mask]
    pseudo_score, support, persistence, valid, pool = compute_stage1_pseudo_scores(logits_pos, roi_pos, opt)
    logits_pos = logits_pos[:, :, :pool]

    pseudo_losses = []
    rank_losses = []
    for sample_idx in range(roi_pos.size(0)):
        valid_flat = valid[sample_idx].reshape(-1)
        if int(valid_flat.sum().item()) < 2:
            continue
        logits_flat = logits_pos[sample_idx].reshape(-1)
        score_flat = pseudo_score[sample_idx].reshape(-1)
        support_flat = support[sample_idx].reshape(-1)
        persistence_flat = persistence[sample_idx].reshape(-1)

        valid_idx = valid_flat.nonzero(as_tuple=False).flatten()
        valid_logits = logits_flat.index_select(0, valid_idx)
        valid_score = score_flat.index_select(0, valid_idx)
        valid_support = support_flat.index_select(0, valid_idx)
        valid_persistence = persistence_flat.index_select(0, valid_idx)

        pos_k = min(max(1, int(opt.stage1_support_topk)), valid_idx.numel())
        easy_neg_k = min(max(1, int(opt.stage1_support_bottomk)), valid_idx.numel())
        hard_neg_k = min(max(1, int(opt.stage1_support_hardneg_topk)), valid_idx.numel())

        pos_order = torch.topk(valid_score, pos_k).indices
        pos_logits = valid_logits.index_select(0, pos_order)
        pos_mask_local = torch.zeros(valid_idx.numel(), dtype=torch.bool, device=valid_idx.device)
        pos_mask_local[pos_order] = True

        easy_neg_order = torch.topk(valid_score, easy_neg_k, largest=False).indices
        easy_neg_mask = ~pos_mask_local.index_select(0, easy_neg_order)
        easy_neg_order = easy_neg_order[easy_neg_mask]

        hard_priority = torch.sigmoid(valid_logits) * (1.0 - valid_support) * (1.0 - 0.5 * valid_persistence)
        hard_priority = hard_priority.masked_fill(pos_mask_local, -1.0)
        hard_neg_order = torch.topk(hard_priority, hard_neg_k).indices
        hard_neg_mask = hard_priority.index_select(0, hard_neg_order) > 0
        hard_neg_order = hard_neg_order[hard_neg_mask]

        neg_parts = []
        if easy_neg_order.numel() > 0:
            neg_parts.append(valid_logits.index_select(0, easy_neg_order))
        if hard_neg_order.numel() > 0:
            neg_parts.append(valid_logits.index_select(0, hard_neg_order))
        if not neg_parts:
            continue

        neg_logits = torch.cat(neg_parts, dim=0)
        pseudo_preds = torch.cat([pos_logits, neg_logits], dim=0)
        pseudo_targets = torch.cat([torch.ones_like(pos_logits), torch.zeros_like(neg_logits)], dim=0)
        pos_weight = torch.full_like(pos_logits, float(opt.stage1_pseudo_pos_weight))
        neg_weight = torch.ones_like(neg_logits)
        pseudo_weight = torch.cat([pos_weight, neg_weight], dim=0)
        pseudo_losses.append(
            nn.functional.binary_cross_entropy_with_logits(
                pseudo_preds,
                pseudo_targets,
                weight=pseudo_weight,
            )
        )

        rank_margin = float(opt.stage1_rank_margin)
        pairwise = torch.relu(rank_margin - pos_logits.unsqueeze(1) + neg_logits.unsqueeze(0))
        rank_losses.append(pairwise.mean())

    if not pseudo_losses:
        zero = roi_logits.new_zeros(())
        return zero, zero
    return torch.stack(pseudo_losses).mean(), torch.stack(rank_losses).mean()


def compute_stage1_temporal_loss(
    roi_logits: torch.Tensor,
    roi: torch.Tensor,
    target: torch.Tensor,
    iou_thresh: float,
    topk: int,
) -> torch.Tensor:
    pos_mask = target.view(-1) > 0.5
    if not pos_mask.any():
        return roi_logits.new_zeros(())

    probs = torch.sigmoid(roi_logits)
    roi_pos = roi[pos_mask]
    probs_pos = probs[pos_mask]
    losses = []

    for sample_idx in range(roi_pos.size(0)):
        for frame_idx in range(roi_pos.size(1) - 1):
            boxes_a = roi_pos[sample_idx, frame_idx]
            boxes_b = roi_pos[sample_idx, frame_idx + 1]
            valid_a = ((boxes_a[:, 2] - boxes_a[:, 0]) >= 1.0) & ((boxes_a[:, 3] - boxes_a[:, 1]) >= 1.0)
            valid_b = ((boxes_b[:, 2] - boxes_b[:, 0]) >= 1.0) & ((boxes_b[:, 3] - boxes_b[:, 1]) >= 1.0)
            if not valid_a.any() or not valid_b.any():
                continue

            boxes_a = boxes_a[valid_a]
            boxes_b = boxes_b[valid_b]
            scores_a = probs_pos[sample_idx, frame_idx][valid_a]
            scores_b = probs_pos[sample_idx, frame_idx + 1][valid_b]

            keep_a = min(max(1, int(topk)), scores_a.numel())
            keep_b = min(max(1, int(topk)), scores_b.numel())
            idx_a = scores_a.topk(keep_a).indices
            idx_b = scores_b.topk(keep_b).indices
            boxes_a = boxes_a.index_select(0, idx_a)
            boxes_b = boxes_b.index_select(0, idx_b)
            scores_a = scores_a.index_select(0, idx_a)
            scores_b = scores_b.index_select(0, idx_b)

            iou = torchvision.ops.box_iou(boxes_a, boxes_b)
            best_iou, best_idx = iou.max(dim=1)
            matched = best_iou >= float(iou_thresh)
            if matched.any():
                losses.append(torch.abs(scores_a[matched] - scores_b.index_select(0, best_idx[matched])).mean())

    if not losses:
        return roi_logits.new_zeros(())
    return torch.stack(losses).mean()


def compute_stage1_compactness_loss(roi_logits: torch.Tensor, roi: torch.Tensor, target: torch.Tensor, opt) -> torch.Tensor:
    pos_mask = target.view(-1) > 0.5
    if not pos_mask.any():
        return roi_logits.new_zeros(())

    roi_logits = roi_logits.view(roi.size(0), roi.size(1), roi.size(2))
    roi_pos = roi[pos_mask]
    logits_pos = roi_logits[pos_mask]
    pseudo_score, _, _, valid, pool = compute_stage1_pseudo_scores(logits_pos, roi_pos, opt)
    logits_pos = logits_pos[:, :, :pool]
    losses = []

    for sample_idx in range(roi_pos.size(0)):
        for frame_idx in range(roi_pos.size(1)):
            valid_frame = valid[sample_idx, frame_idx]
            if int(valid_frame.sum().item()) < 2:
                continue

            boxes = roi_pos[sample_idx, frame_idx, :pool][valid_frame]
            logits = logits_pos[sample_idx, frame_idx][valid_frame]
            score = pseudo_score[sample_idx, frame_idx][valid_frame]

            keep = min(max(2, int(opt.stage1_compact_topk)), boxes.size(0))
            keep_idx = torch.topk(score, keep).indices
            boxes = boxes.index_select(0, keep_idx)
            logits = logits.index_select(0, keep_idx)
            score = score.index_select(0, keep_idx)

            areas = (boxes[:, 2] - boxes[:, 0]).clamp_min(1.0) * (boxes[:, 3] - boxes[:, 1]).clamp_min(1.0)
            iou = torchvision.ops.box_iou(boxes, boxes)
            area_ratio = areas.unsqueeze(1) / areas.unsqueeze(0).clamp_min(1.0)
            score_gap = score.unsqueeze(0) - score.unsqueeze(1)

            # Pair (large, small): same person region but the small box should outrank the large one.
            pair_mask = (
                (iou >= float(opt.stage1_compact_iou))
                & (area_ratio >= float(opt.stage1_compact_area_ratio))
                & (score_gap >= -float(opt.stage1_compact_support_slack))
            )
            pair_mask.fill_diagonal_(False)
            if not pair_mask.any():
                continue

            large_idx, small_idx = pair_mask.nonzero(as_tuple=True)
            large_logits = logits.index_select(0, large_idx)
            small_logits = logits.index_select(0, small_idx)
            losses.append(torch.relu(float(opt.stage1_compact_margin) - small_logits + large_logits).mean())

    if not losses:
        return roi_logits.new_zeros(())
    return torch.stack(losses).mean()


def compute_stage2_tubelet_stability(roi: torch.Tensor):
    if roi.size(1) <= 1:
        stability = roi.new_zeros((roi.size(0), roi.size(2)))
        valid = torch.zeros_like(stability, dtype=torch.bool)
        return stability, valid

    boxes_a = roi[:, :-1]
    boxes_b = roi[:, 1:]

    valid_a = ((boxes_a[..., 2] - boxes_a[..., 0]) >= 1.0) & ((boxes_a[..., 3] - boxes_a[..., 1]) >= 1.0)
    valid_b = ((boxes_b[..., 2] - boxes_b[..., 0]) >= 1.0) & ((boxes_b[..., 3] - boxes_b[..., 1]) >= 1.0)
    valid_pair = valid_a & valid_b

    x1 = torch.maximum(boxes_a[..., 0], boxes_b[..., 0])
    y1 = torch.maximum(boxes_a[..., 1], boxes_b[..., 1])
    x2 = torch.minimum(boxes_a[..., 2], boxes_b[..., 2])
    y2 = torch.minimum(boxes_a[..., 3], boxes_b[..., 3])
    inter_w = (x2 - x1).clamp_min(0.0)
    inter_h = (y2 - y1).clamp_min(0.0)
    inter = inter_w * inter_h

    area_a = (boxes_a[..., 2] - boxes_a[..., 0]).clamp_min(0.0) * (boxes_a[..., 3] - boxes_a[..., 1]).clamp_min(0.0)
    area_b = (boxes_b[..., 2] - boxes_b[..., 0]).clamp_min(0.0) * (boxes_b[..., 3] - boxes_b[..., 1]).clamp_min(0.0)
    union = (area_a + area_b - inter).clamp_min(1e-6)
    iou = inter / union
    iou = iou * valid_pair.float()

    pair_count = valid_pair.sum(dim=1)
    stability = iou.sum(dim=1) / pair_count.clamp_min(1).float()
    valid = pair_count > 0
    return stability, valid


def compute_stage2_support_losses(output, roi: torch.Tensor, target: torch.Tensor, opt):
    if roi is None:
        zero = output["video_logits"].new_zeros(())
        return zero, zero, zero, zero

    tubelet_logits = output["tubelet_logits"]
    batch_size, num_tubelet, _ = tubelet_logits.shape
    if batch_size == 0 or num_tubelet == 0:
        zero = tubelet_logits.new_zeros(())
        return zero, zero, zero, zero

    target_index = target.view(-1, 1, 1).expand(-1, num_tubelet, 1)
    target_logits = tubelet_logits.gather(dim=2, index=target_index).squeeze(-1)
    target_probs = torch.softmax(tubelet_logits, dim=-1).gather(dim=2, index=target_index).squeeze(-1).detach()
    tubelet_attention = output["tubelet_attention"].detach()
    tubelet_quality_raw = output["tubelet_quality"]
    tubelet_quality = tubelet_quality_raw.detach()
    tubelet_rank_raw = output["tubelet_rank"]
    tubelet_actionness_raw = output["tubelet_actionness"]
    tubelet_uncertainty_raw = output["tubelet_uncertainty"]
    tubelet_actionness = tubelet_actionness_raw.detach()
    tubelet_uncertainty = tubelet_uncertainty_raw.detach()
    stability, valid = compute_stage2_tubelet_stability(roi)

    score_weight = float(opt.stage2_support_score_weight)
    pseudo_score = (1.0 - score_weight) * stability + score_weight * target_probs
    attention_weight = float(getattr(opt, "stage2_support_attention_weight", 0.0))
    attention_weight = max(0.0, min(attention_weight, 1.0))
    actionness_weight = max(0.0, float(getattr(opt, "stage2_hardneg_actionness_weight", 0.0)))
    uncertainty_weight = max(0.0, float(getattr(opt, "stage2_hardneg_uncertainty_weight", 0.0)))
    stability_weight = max(0.0, float(getattr(opt, "stage2_hardneg_stability_weight", 1.0)))
    low_quality_weight = max(0.0, float(getattr(opt, "stage2_hardneg_low_quality_weight", 0.0)))
    quality_score_weight = max(0.0, float(getattr(opt, "stage2_quality_score_weight", 1.0)))
    low_actionness_thresh = float(getattr(opt, "stage2_hardneg_low_actionness_thresh", 0.035))
    high_uncertainty_thresh = float(getattr(opt, "stage2_hardneg_high_uncertainty_thresh", 0.94))

    pseudo_losses = []
    rank_losses = []
    quality_losses = []
    rank_score_losses = []

    for sample_idx in range(batch_size):
        valid_idx = valid[sample_idx].nonzero(as_tuple=False).flatten()
        if valid_idx.numel() < 2:
            continue

        logits_valid = target_logits[sample_idx].index_select(0, valid_idx)
        probs_valid = target_probs[sample_idx].index_select(0, valid_idx)
        score_valid = pseudo_score[sample_idx].index_select(0, valid_idx)
        stability_valid = stability[sample_idx].index_select(0, valid_idx)
        attention_valid = tubelet_attention[sample_idx].index_select(0, valid_idx)
        quality_valid = tubelet_quality[sample_idx].index_select(0, valid_idx)
        quality_train_valid = tubelet_quality_raw[sample_idx].index_select(0, valid_idx)
        rank_train_valid = tubelet_rank_raw[sample_idx].index_select(0, valid_idx)
        actionness_valid = tubelet_actionness[sample_idx].index_select(0, valid_idx)
        uncertainty_valid = tubelet_uncertainty[sample_idx].index_select(0, valid_idx)
        actionness_train_valid = tubelet_actionness_raw[sample_idx].index_select(0, valid_idx)
        uncertainty_train_valid = tubelet_uncertainty_raw[sample_idx].index_select(0, valid_idx)

        pos_k = min(max(1, int(opt.stage2_support_topk)), valid_idx.numel())
        bottom_k = min(max(1, int(opt.stage2_support_bottomk)), valid_idx.numel())
        hardneg_k = min(max(1, int(opt.stage2_support_hardneg_topk)), valid_idx.numel())

        pos_order = torch.topk(score_valid, pos_k).indices
        pos_logits = logits_valid.index_select(0, pos_order)
        pos_mask_local = torch.zeros(valid_idx.numel(), dtype=torch.bool, device=valid_idx.device)
        pos_mask_local[pos_order] = True

        easy_neg_order = torch.topk(score_valid, bottom_k, largest=False).indices
        easy_neg_mask = ~pos_mask_local.index_select(0, easy_neg_order)
        easy_neg_order = easy_neg_order[easy_neg_mask]

        attention_factor = (1.0 - attention_weight) + attention_weight * attention_valid
        stability_badness = 1.0 - stability_valid
        actionness_badness = 1.0 - actionness_valid
        uncertainty_badness = uncertainty_valid
        quality_badness = (
            stability_weight * stability_badness
            + actionness_weight * actionness_badness
            + uncertainty_weight * uncertainty_badness
        ) / max(stability_weight + actionness_weight + uncertainty_weight, 1e-6)
        extreme_low_quality = (
            (actionness_valid <= low_actionness_thresh) & (uncertainty_valid >= high_uncertainty_thresh)
        ).float()
        quality_badness = quality_badness * (1.0 + low_quality_weight * extreme_low_quality)
        quality_confidence = ((1.0 - min(quality_score_weight, 1.0)) + min(quality_score_weight, 1.0) * quality_valid)
        hard_priority = probs_valid * quality_badness * attention_factor * quality_confidence
        hard_priority = hard_priority.masked_fill(pos_mask_local, -1.0)
        hard_neg_order = torch.topk(hard_priority, hardneg_k).indices
        hard_neg_mask = hard_priority.index_select(0, hard_neg_order) > 0
        hard_neg_order = hard_neg_order[hard_neg_mask]

        neg_parts = []
        neg_orders = []
        if easy_neg_order.numel() > 0:
            neg_parts.append(logits_valid.index_select(0, easy_neg_order))
            neg_orders.append(easy_neg_order)
        if hard_neg_order.numel() > 0:
            neg_parts.append(logits_valid.index_select(0, hard_neg_order))
            neg_orders.append(hard_neg_order)
        if not neg_parts:
            continue

        neg_logits = torch.cat(neg_parts, dim=0)
        neg_order = torch.cat(neg_orders, dim=0)
        pseudo_preds = torch.cat([pos_logits, neg_logits], dim=0)
        pseudo_targets = torch.cat([torch.ones_like(pos_logits), torch.zeros_like(neg_logits)], dim=0)
        pos_weight = torch.full_like(pos_logits, float(opt.stage2_pseudo_pos_weight))
        neg_weight = torch.ones_like(neg_logits)
        pseudo_weight = torch.cat([pos_weight, neg_weight], dim=0)
        pseudo_losses.append(
            nn.functional.binary_cross_entropy_with_logits(
                pseudo_preds,
                pseudo_targets,
                weight=pseudo_weight,
            )
        )

        rank_margin = float(opt.stage2_rank_margin)
        pairwise = torch.relu(rank_margin - pos_logits.unsqueeze(1) + neg_logits.unsqueeze(0))
        rank_losses.append(pairwise.mean())

        pos_rank = rank_train_valid.index_select(0, pos_order)
        neg_rank = rank_train_valid.index_select(0, neg_order)
        rank_preds = torch.cat([pos_rank, neg_rank], dim=0)
        rank_targets = torch.cat([torch.ones_like(pos_rank), torch.zeros_like(neg_rank)], dim=0)
        rank_weight = torch.cat([pos_weight, neg_weight], dim=0)
        rank_score_bce = nn.functional.binary_cross_entropy(
            rank_preds.clamp(1e-4, 1.0 - 1e-4),
            rank_targets,
            weight=rank_weight,
        )
        rank_score_pairwise = torch.relu(rank_margin - pos_rank.unsqueeze(1) + neg_rank.unsqueeze(0)).mean()
        rank_score_losses.append(rank_score_bce + rank_score_pairwise)

        pos_actionness = actionness_train_valid.index_select(0, pos_order)
        neg_actionness = actionness_train_valid.index_select(0, neg_order)
        pos_uncertainty = uncertainty_train_valid.index_select(0, pos_order)
        neg_uncertainty = uncertainty_train_valid.index_select(0, neg_order)
        quality_preds = torch.cat([pos_actionness, neg_actionness, pos_uncertainty, neg_uncertainty], dim=0)
        quality_targets = torch.cat(
            [
                torch.ones_like(pos_actionness),
                torch.zeros_like(neg_actionness),
                torch.zeros_like(pos_uncertainty),
                torch.ones_like(neg_uncertainty),
            ],
            dim=0,
        )
        quality_losses.append(nn.functional.binary_cross_entropy(quality_preds.clamp(1e-4, 1.0 - 1e-4), quality_targets))

        if quality_score_weight > 0.0:
            pos_quality = quality_train_valid.index_select(0, pos_order)
            neg_quality = quality_train_valid.index_select(0, neg_order)
            score_targets = torch.cat([torch.ones_like(pos_quality), torch.zeros_like(neg_quality)], dim=0)
            score_preds = torch.cat([pos_quality, neg_quality], dim=0)
            quality_losses.append(
                quality_score_weight
                * nn.functional.binary_cross_entropy(score_preds.clamp(1e-4, 1.0 - 1e-4), score_targets)
            )

    if not pseudo_losses:
        zero = tubelet_logits.new_zeros(())
        return zero, zero, zero, zero
    quality_loss = torch.stack(quality_losses).mean() if quality_losses else tubelet_logits.new_zeros(())
    rank_score_loss = torch.stack(rank_score_losses).mean() if rank_score_losses else tubelet_logits.new_zeros(())
    return torch.stack(pseudo_losses).mean(), torch.stack(rank_losses).mean(), quality_loss, rank_score_loss


def compute_stage_loss(output, target, criterion, stage, lambda_ctr: float, roi=None, opt=None):
    if not isinstance(output, dict):
        return criterion(output, target), output

    if stage == 1:
        bag_logit = output["bag_logit"]
        roi_logits = output["roi_logits"]
        bag_loss = criterion(bag_logit, target)
        neg_loss = compute_stage1_negative_loss(roi_logits, target)
        pseudo_loss, rank_loss = compute_stage1_support_losses(roi_logits, roi, target, opt)
        temp_loss = compute_stage1_temporal_loss(
            roi_logits.view(roi.size(0), roi.size(1), roi.size(2)),
            roi,
            target,
            opt.stage1_temp_iou,
            opt.stage1_temp_topk,
        )
        compact_loss = compute_stage1_compactness_loss(roi_logits, roi, target, opt)
        loss = (
            float(opt.lambda_stage1_bag) * bag_loss
            + float(opt.lambda_stage1_neg) * neg_loss
            + float(opt.lambda_stage1_pseudo) * pseudo_loss
            + float(opt.lambda_stage1_rank) * rank_loss
            + float(opt.lambda_stage1_temp) * temp_loss
            + float(opt.lambda_stage1_compact) * compact_loss
        )
        return loss, bag_logit

    logits = output["video_logits"]
    classification_target = target
    if isinstance(criterion, nn.BCEWithLogitsLoss):
        classification_target = torch.nn.functional.one_hot(target, logits.size(-1)).to(logits.dtype)
    loss = criterion(logits, classification_target)
    if stage == 2:
        loss = loss + float(lambda_ctr) * output["temporal_loss"]
        weights = (
            opt.lambda_stage2_pseudo, opt.lambda_stage2_rank,
            opt.lambda_stage2_quality, opt.lambda_stage2_rank_score,
        )
        if any(weights):
            support = compute_stage2_support_losses(output, roi, target, opt)
            loss = loss + sum(float(weight) * term for weight, term in zip(weights, support))
    return loss, logits


def reduce_scalar_triplet(loss_sum, correct, total, device):
    stats = torch.tensor([loss_sum, correct, total], dtype=torch.float64, device=device)
    if is_dist_ready():
        dist.all_reduce(stats, op=dist.ReduceOp.SUM)
    return stats.tolist()


class NullProgress:
    def set_postfix(self, **kwargs):
        return None

    def close(self):
        return None


def build_progress(loader, desc):
    if is_main_process():
        return tqdm(loader, desc=desc, leave=False)
    return NullProgress(), loader


def extract_state_dict(checkpoint):
    if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        return checkpoint["state_dict"]
    return checkpoint


def strip_state_prefix(state_dict, prefix: str):
    return {
        key[len(prefix) :] if key.startswith(prefix) else key: value
        for key, value in state_dict.items()
    }


def load_state_dict_flexible(module, checkpoint, name: str, logger=None):
    state_dict = extract_state_dict(checkpoint)
    if not isinstance(state_dict, dict):
        raise TypeError(f"{name} checkpoint does not contain a state dict.")

    candidates = [state_dict]
    for prefix in ("module.", "model.", "backbone."):
        if any(key.startswith(prefix) for key in state_dict.keys()):
            candidates.append(strip_state_prefix(state_dict, prefix))

    target_keys = set(module.state_dict().keys())
    module_state = module.state_dict()

    def count_shape_matches(candidate):
        return sum(
            1
            for key, value in candidate.items()
            if key in module_state and tuple(value.shape) == tuple(module_state[key].shape)
        )

    best_state = max(candidates, key=count_shape_matches)
    shape_matched_state = {
        key: value
        for key, value in best_state.items()
        if key in module_state and tuple(value.shape) == tuple(module_state[key].shape)
    }
    skipped_shape = sum(
        1
        for key, value in best_state.items()
        if key in module_state and tuple(value.shape) != tuple(module_state[key].shape)
    )
    incompatible = module.load_state_dict(shape_matched_state, strict=False)
    loaded = len(target_keys) - len(incompatible.missing_keys)
    message = (
        f"Loaded {name}: matched={loaded}/{len(target_keys)} "
        f"missing={len(incompatible.missing_keys)} unexpected={len(incompatible.unexpected_keys)} "
        f"skipped_shape={skipped_shape}"
    )
    if logger is not None:
        logger.info(message)
        if loaded == 0 or loaded < max(1, len(target_keys) // 2):
            logger.warning("%s may not match the model architecture/checkpoint keys.", name)
    else:
        print(message)
    return incompatible


def build_online_linker(opt, device, logger):
    if not bool(getattr(opt, "online_linking", False)):
        return None
    if int(opt.stage) != 2:
        raise ValueError("--online-linking is only supported for Stage-2 training/evaluation.")
    if not opt.online_linking_stage1_ckpt:
        raise ValueError("--online-linking-stage1-ckpt is required when --online-linking is enabled.")

    link_d_type = str(opt.online_linking_d_type).lower()
    if link_d_type not in {"rgb", "flow"}:
        raise ValueError(f"Unsupported --online-linking-d-type: {opt.online_linking_d_type}")

    if link_d_type == "rgb":
        ckpt = torch.load(opt.spatial_ckpt, map_location=device)
        backbone = resnet101(pretrained=True, channel=3).to(device)
        load_state_dict_flexible(backbone, ckpt, "online_link_rgb_backbone", logger)
    else:
        ckpt = torch.load(opt.motion_ckpt, map_location=device)
        backbone = resnet101(pretrained=True, channel=20).to(device)
        load_state_dict_flexible(backbone, ckpt, "online_link_flow_backbone", logger)
    backbone.eval()
    for param in backbone.parameters():
        param.requires_grad = False

    actor_model = DATdetector(mode=1, n_class=1).to(device)
    actor_state = torch.load(opt.online_linking_stage1_ckpt, map_location=device)
    load_state_dict_flexible(actor_model, actor_state, "online_link_stage1_detector", logger)
    actor_model.eval()
    for param in actor_model.parameters():
        param.requires_grad = False

    link_opt = SimpleNamespace(
        d_type=link_d_type,
        n_frame=int(opt.n_frame),
        select_n=int(opt.online_linking_select_n),
        topk_proposal=int(opt.online_linking_topk_proposal),
        gamma=float(opt.online_linking_gamma),
        alpha_beta1=float(opt.online_linking_alpha_beta1),
        alpha_beta2=float(opt.online_linking_alpha_beta2),
        alpha_bias=float(opt.online_linking_alpha_bias),
        actor_thresh=float(opt.online_linking_actor_thresh),
        assignment_mode=str(opt.online_linking_assignment_mode),
        seed_nms_iou=float(opt.online_linking_seed_nms_iou),
        window_stride=int(opt.n_frame),
        roi_chunk_size=int(opt.online_linking_roi_chunk_size),
    )
    logger.info(
        "Online linking enabled: d_type=%s select_n=%s topk_proposal=%s actor_thresh=%s assignment=%s roi_chunk=%s stage1_ckpt=%s",
        link_opt.d_type,
        link_opt.select_n,
        link_opt.topk_proposal,
        link_opt.actor_thresh,
        link_opt.assignment_mode,
        link_opt.roi_chunk_size,
        opt.online_linking_stage1_ckpt,
    )
    return {"backbone": backbone, "model": actor_model, "opt": link_opt}


def iter_backbone_modules(backbone):
    if isinstance(backbone, dict):
        for name, module in backbone.items():
            yield name, module
    else:
        yield str(getattr(backbone, "_matd_name", "backbone")), backbone


def set_backbone_train_mode(backbone, training: bool):
    for _, module in iter_backbone_modules(backbone):
        if module_requires_grad(module):
            module.train(training)
        else:
            module.eval()


def collect_backbone_optimizer_groups(backbone, lr: float):
    groups = []
    for name, module in iter_backbone_modules(backbone):
        params = [param for param in module.parameters() if param.requires_grad]
        if params:
            groups.append({"params": params, "lr": float(lr), "name": f"{name}_backbone"})
    return groups


def save_backbone_checkpoints(backbone, save_dir: str, stage: int, epoch: int = None, best: bool = False):
    saved_paths = []
    for name, module in iter_backbone_modules(backbone):
        state_dict = module.state_dict()
        if epoch is not None:
            path = os.path.join(save_dir, f"stage{stage}_epoch_{epoch}_{name}_backbone.pt")
        elif best:
            path = os.path.join(save_dir, f"stage{stage}_best_{name}_backbone.pt")
        else:
            path = os.path.join(save_dir, f"stage{stage}_{name}_backbone.pt")
        torch.save(state_dict, path)
        saved_paths.append(path)
    return saved_paths


@torch.no_grad()
def build_online_tubelet_rois(rgb, flow, roi, online_linker):
    link_backbone = online_linker["backbone"]
    link_model = online_linker["model"]
    link_opt = online_linker["opt"]

    batch_size = rgb.size(0)
    linked_batch = []
    for sample_idx in range(batch_size):
        rgb_sample = rgb[sample_idx : sample_idx + 1]
        flow_sample = flow[sample_idx : sample_idx + 1]
        roi_sample = roi[sample_idx : sample_idx + 1]
        tubelets_np, _ = tubelet_linker.link_tubelets(
            (rgb_sample, flow_sample, roi_sample, None, f"online_sample_{sample_idx}"),
            link_model,
            link_backbone,
            link_opt,
            rgb.device,
            logger=None,
            video_name=f"online_sample_{sample_idx}",
        )

        window = torch.as_tensor(tubelets_np[0], dtype=torch.long, device=roi.device)
        selected_frames = []
        for frame_idx in range(roi_sample.size(1)):
            frame_rois = roi_sample[0, frame_idx]
            selected = frame_rois.new_zeros((window.size(0), 4))
            valid_mask = window[:, frame_idx] >= 0
            if valid_mask.any() and frame_rois.size(0) > 0:
                indices = window[valid_mask, frame_idx].clamp_(0, frame_rois.size(0) - 1)
                selected[valid_mask] = frame_rois.index_select(0, indices)
            selected_frames.append(selected)
        linked_batch.append(torch.stack(selected_frames, dim=0))
    return torch.stack(linked_batch, dim=0)


def train_epoch(
    model,
    backbone,
    d_type,
    loader,
    criterion,
    optimizer,
    epoch,
    stage,
    device,
    logger,
    opt,
    lambda_ctr=1.0,
    sampler=None,
    online_linker=None,
):
    model.train()
    set_backbone_train_mode(backbone, training=True)

    if sampler is not None:
        sampler.set_epoch(epoch)

    local_loss_sum = 0.0
    local_correct = 0.0
    local_total = 0.0
    stage2_monitor = init_stage2_monitor(device) if stage == 2 else None
    enable_scale_refine = stage != 2 or epoch >= int(getattr(opt, "scale_refine_train_start_epoch", 0))

    iterator = tqdm(loader, desc=f"Epoch {epoch} Train", leave=False) if is_main_process() else loader
    accumulation = opt.grad_accum_steps
    sample_count = len(loader.sampler)
    batch_count = len(loader)
    if loader.drop_last:
        sample_count = batch_count * loader.batch_size
    for batch_idx, (rgb, flow, roi, target, _) in enumerate(iterator):
        rgb = rgb.to(device, non_blocking=True).float()
        flow = flow.to(device, non_blocking=True).float()
        roi = roi.to(device, non_blocking=True).float()
        if stage == 2 and online_linker is not None:
            roi = build_online_tubelet_rois(rgb, flow, roi, online_linker)
        clip = (rgb, flow) if d_type == "twostream" else (rgb if d_type == "rgb" else flow)

        if stage == 1:
            target = target.to(device, non_blocking=True).float()
        else:
            target = target.to(device, non_blocking=True).long()

        if batch_idx % accumulation == 0:
            optimizer.zero_grad(set_to_none=True)
        if stage == 2:
            output, coarse_output = forward_stage2_with_optional_reextract(
                model,
                backbone,
                clip,
                roi,
                rgb.size(0),
                rgb.size(1),
                roi.size(2),
                enable_scale_refine,
                opt,
            )
        else:
            x_roi = extract_roi_features(backbone, clip, roi)
            output = model(
                x_roi,
                train=True,
                b=rgb.size(0),
                n_frame=rgb.size(1),
                n_tubelet=roi.size(2),
                enable_scale_refine=enable_scale_refine,
            )
            coarse_output = None
        update_stage2_monitor(stage2_monitor, output if isinstance(output, dict) and stage == 2 else None)
        loss, logits = compute_stage_loss(output, target, criterion, stage, lambda_ctr, roi=roi, opt=opt)
        if coarse_output is not None and float(getattr(opt, "scale_refine_aux_weight", 0.0)) > 0.0:
            aux_loss, _ = compute_stage_loss(coarse_output, target, criterion, stage, lambda_ctr, roi=roi, opt=opt)
            loss = loss + float(opt.scale_refine_aux_weight) * aux_loss
        group_start = (batch_idx // accumulation) * accumulation * loader.batch_size
        group_samples = min(accumulation * loader.batch_size, sample_count - group_start)
        (loss * (target.size(0) / group_samples)).backward()
        if (batch_idx + 1) % accumulation == 0 or batch_idx + 1 == batch_count:
            optimizer.step()

        batch_correct, batch_total = compute_batch_metrics(logits.detach(), target, stage)
        local_correct += batch_correct
        local_total += batch_total
        local_loss_sum += loss.item() * rgb.size(0)

        if is_main_process():
            iterator.set_postfix(
                loss=f"{loss.item():.4f}",
                acc=f"{100.0 * local_correct / max(local_total, 1):.2f}%",
            )

    if is_main_process() and hasattr(iterator, "close"):
        iterator.close()

    loss_sum, correct, total = reduce_scalar_triplet(local_loss_sum, local_correct, local_total, device)
    avg_loss = loss_sum / max(total, 1.0)
    accuracy = 100.0 * correct / max(total, 1.0)
    return avg_loss, accuracy, finalize_stage2_monitor(stage2_monitor)


@torch.no_grad()
def eval_epoch(model, backbone, d_type, loader, criterion, epoch, stage, device, logger, opt, lambda_ctr=1.0, online_linker=None):
    model.eval()
    set_backbone_train_mode(backbone, training=False)

    local_loss_sum = 0.0
    local_correct = 0.0
    local_total = 0.0
    stage2_monitor = init_stage2_monitor(device) if stage == 2 else None
    enable_scale_refine = stage != 2 or epoch >= int(getattr(opt, "scale_refine_train_start_epoch", 0))

    iterator = tqdm(loader, desc=f"Epoch {epoch} Eval", leave=False) if is_main_process() else loader
    for rgb, flow, roi, target, _ in iterator:
        rgb = rgb.to(device, non_blocking=True).float()
        flow = flow.to(device, non_blocking=True).float()
        roi = roi.to(device, non_blocking=True).float()
        if stage == 2 and online_linker is not None:
            roi = build_online_tubelet_rois(rgb, flow, roi, online_linker)
        clip = (rgb, flow) if d_type == "twostream" else (rgb if d_type == "rgb" else flow)

        if stage == 1:
            target = target.to(device, non_blocking=True).float()
        else:
            target = target.to(device, non_blocking=True).long()

        if stage == 2:
            output, _ = forward_stage2_with_optional_reextract(
                model,
                backbone,
                clip,
                roi,
                rgb.size(0),
                rgb.size(1),
                roi.size(2),
                enable_scale_refine,
                opt,
            )
        else:
            x_roi = extract_roi_features(backbone, clip, roi)
            output = model(
                x_roi,
                train=True,
                b=rgb.size(0),
                n_frame=rgb.size(1),
                n_tubelet=roi.size(2),
                enable_scale_refine=enable_scale_refine,
            )
        update_stage2_monitor(stage2_monitor, output if isinstance(output, dict) and stage == 2 else None)
        loss, logits = compute_stage_loss(output, target, criterion, stage, lambda_ctr, roi=roi, opt=opt)

        batch_correct, batch_total = compute_batch_metrics(logits, target, stage)
        local_correct += batch_correct
        local_total += batch_total
        local_loss_sum += loss.item() * rgb.size(0)

        if is_main_process():
            iterator.set_postfix(
                loss=f"{loss.item():.4f}",
                acc=f"{100.0 * local_correct / max(local_total, 1):.2f}%",
            )

    if is_main_process() and hasattr(iterator, "close"):
        iterator.close()

    loss_sum, correct, total = reduce_scalar_triplet(local_loss_sum, local_correct, local_total, device)
    avg_loss = loss_sum / max(total, 1.0)
    accuracy = 100.0 * correct / max(total, 1.0)
    return avg_loss, accuracy, finalize_stage2_monitor(stage2_monitor)


def find_top_rpn_proposals(
    proposals: List[torch.Tensor],
    pred_objectness_logits: List[torch.Tensor],
    image_sizes: List[Tuple[int, int]],
    nms_thresh: float,
    pre_nms_topk: int,
    post_nms_topk: int,
    min_box_size: float,
):
    num_images = len(image_sizes)
    device = proposals[0].device

    topk_scores = []
    topk_proposals = []
    level_ids = []
    batch_idx = torch.arange(num_images, device=device)

    for level_id, (proposals_i, logits_i) in enumerate(zip(proposals, pred_objectness_logits)):
        hi_wi_a = logits_i.shape[1]
        num_proposals_i = min(hi_wi_a, pre_nms_topk)
        topk_scores_i, topk_idx = logits_i.topk(num_proposals_i, dim=1)
        topk_proposals_i = proposals_i[batch_idx[:, None], topk_idx]

        topk_scores.append(topk_scores_i)
        topk_proposals.append(topk_proposals_i)
        level_ids.append(torch.full((num_proposals_i,), level_id, dtype=torch.int64, device=device))

    topk_scores = cat(topk_scores, dim=1)
    topk_proposals = cat(topk_proposals, dim=1)
    level_ids = cat(level_ids, dim=0)

    results = []
    for image_idx, image_size in enumerate(image_sizes):
        boxes = topk_proposals[image_idx]
        scores = topk_scores[image_idx]
        levels = level_ids

        valid = torch.isfinite(boxes).all(dim=1) & torch.isfinite(scores)
        boxes = boxes[valid]
        scores = scores[valid]
        levels = levels[valid]

        height, width = image_size
        boxes[:, 0::2] = boxes[:, 0::2].clamp_(0, width)
        boxes[:, 1::2] = boxes[:, 1::2].clamp_(0, height)

        keep = (boxes[:, 2] - boxes[:, 0] >= min_box_size) & (boxes[:, 3] - boxes[:, 1] >= min_box_size)
        boxes = boxes[keep]
        scores = scores[keep]
        levels = levels[keep]

        keep = batched_nms(boxes, scores, levels, nms_thresh)
        keep = keep[:post_nms_topk]
        results.append(Boxes(boxes[keep]))

    return results


@torch.no_grad()
def run_rcnn(rcnn, data_loader, logger):
    device = next(rcnn.parameters()).device
    total_images = 0
    progress = tqdm(data_loader, desc="Processing RPN", leave=False)

    for data, paths in progress:
        inputs = []
        for img in data:
            tensor = (img[[2, 1, 0]].to(device) * 255.0).float()
            inputs.append({"image": tensor, "height": tensor.shape[1], "width": tensor.shape[2]})

        images = rcnn.preprocess_image(inputs)
        features = rcnn.backbone(images.tensor)

        rpn_features = [features[f] for f in rcnn.proposal_generator.in_features]
        anchors = rcnn.proposal_generator.anchor_generator(rpn_features)
        pred_objectness_logits, pred_anchor_deltas = rcnn.proposal_generator.rpn_head(rpn_features)

        pred_objectness_logits = [score.permute(0, 2, 3, 1).flatten(1) for score in pred_objectness_logits]
        pred_anchor_deltas = [
            x.view(x.shape[0], -1, rcnn.proposal_generator.anchor_generator.box_dim, x.shape[-2], x.shape[-1])
            .permute(0, 3, 4, 1, 2)
            .flatten(1, -2)
            for x in pred_anchor_deltas
        ]
        pred_proposals = rcnn.proposal_generator._decode_proposals(anchors, pred_anchor_deltas)

        proposals = find_top_rpn_proposals(
            pred_proposals,
            pred_objectness_logits,
            images.image_sizes,
            rcnn.proposal_generator.nms_thresh,
            rcnn.proposal_generator.pre_nms_topk[False],
            rcnn.proposal_generator.post_nms_topk[False],
            rcnn.proposal_generator.min_box_size,
        )

        for i, path in enumerate(paths):
            save_dir = os.path.dirname(path).replace(f"{os.sep}rgb", f"{os.sep}rois")
            os.makedirs(save_dir, exist_ok=True)
            filename = os.path.splitext(os.path.basename(path))[0]
            np.save(os.path.join(save_dir, f"{filename}.npy"), {"proposal": proposals[i].tensor.cpu().numpy()})
            total_images += 1

        progress.set_postfix(total=total_images)

    logger.info("RPN extraction complete for %d images", total_images)


def build_backbone(opt, device, logger):
    finetune = bool(getattr(opt, "finetune_backbone", False))
    if opt.d_type == "rgb":
        ckpt = torch.load(opt.spatial_ckpt, map_location=device)
        backbone = resnet101(pretrained=True, channel=3).to(device)
        backbone._matd_name = "rgb"
    elif opt.d_type == "flow":
        ckpt = torch.load(opt.motion_ckpt, map_location=device)
        backbone = resnet101(pretrained=True, channel=20).to(device)
        backbone._matd_name = "flow"
    else:
        rgb_ckpt = torch.load(opt.spatial_ckpt, map_location=device)
        flow_ckpt = torch.load(opt.motion_ckpt, map_location=device)
        rgb_backbone = resnet101(pretrained=True, channel=3).to(device)
        flow_backbone = resnet101(pretrained=True, channel=20).to(device)
        load_state_dict_flexible(rgb_backbone, rgb_ckpt, "rgb_backbone", logger)
        load_state_dict_flexible(flow_backbone, flow_ckpt, "flow_backbone", logger)
        for param in rgb_backbone.parameters():
            param.requires_grad = finetune
        for param in flow_backbone.parameters():
            param.requires_grad = finetune
        set_backbone_train_mode({"rgb": rgb_backbone, "flow": flow_backbone}, training=False)
        return {"rgb": rgb_backbone, "flow": flow_backbone}

    load_state_dict_flexible(backbone, ckpt, f"{opt.d_type}_backbone", logger)
    for param in backbone.parameters():
        param.requires_grad = finetune
    set_backbone_train_mode(backbone, training=False)
    return backbone


def build_loader(dataset, batch_size, shuffle, num_workers, sampler=None, collate_fn=None, generator=None):
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle if sampler is None else False,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        collate_fn=collate_fn,
        worker_init_fn=seed_worker,
        generator=generator,
        # Keep worker teardown simple to avoid native crashes during process shutdown.
        persistent_workers=False,
    )


def capture_training_rng(generator, device):
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "cpu": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
        "loader": generator.get_state(),
    }


def restore_training_rng(state, generator, device):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["cpu"])
    if state["cuda"] is not None:
        torch.cuda.set_rng_state(state["cuda"], device)
    generator.set_state(state["loader"])


def save_atomic_state(value, path):
    temporary = path.with_suffix(".tmp")
    torch.save(value, temporary)
    temporary.replace(path)


def unwrap_model(model):
    return model.module if isinstance(model, DDP) else model


def main():
    datasets = ["ucf_sports", "ucf24", "jhmdb", "imagenet_vod"]

    parser = argparse.ArgumentParser()
    parser.add_argument("--paper-attention", action="store_true", help="Use the attention in paper Eq. 22 without quality reweighting.")
    parser.add_argument("--paper-architecture", action="store_true")
    parser.add_argument("--stabilize-paper-heads", action="store_true")
    parser.add_argument("--lr", default=1e-4, type=float)
    parser.add_argument("--n_epoch", default=10, type=int)
    parser.add_argument("--stage", default=1, type=int)
    parser.add_argument("--spatial_ckpt", default="ckpts/spatial_cnn.pth.tar", type=str)
    parser.add_argument("--motion_ckpt", default="ckpts/motion_cnn.pth.tar", type=str)
    parser.add_argument(
        "--init_stage2_ckpt",
        default="",
        type=str,
        help="Optional Stage-2 checkpoint used to initialize compatible heads before training.",
    )
    parser.add_argument("--dataset", default="ucf24", choices=datasets, type=str)
    parser.add_argument("--dataset_neg", default="imagenet_vod", choices=datasets, type=str)
    parser.add_argument("--dataroot_dir", default="./data/ucf24", type=str)
    parser.add_argument("--dataroot_dir_neg", default="./data/imagenet_vod", type=str)
    parser.add_argument("--n_batch", default=2, type=int)
    parser.add_argument("--grad-accum-steps", default=1, type=int, help="Number of mini-batches per optimizer step.")
    parser.add_argument("--n_frame", default=6, type=int)
    parser.add_argument("--seed", default=123, type=int)
    parser.add_argument(
        "--deterministic",
        default=1,
        type=int,
        help="Use deterministic CUDA/PyTorch behavior where possible for reproducible Stage-2 training.",
    )
    parser.add_argument("--lambda_ctr", default=1.0, type=float)
    parser.add_argument("--lambda_stage1_bag", default=1.0, type=float)
    parser.add_argument("--lambda_stage1_neg", default=1.0, type=float)
    parser.add_argument("--lambda_stage1_pseudo", default=1.0, type=float)
    parser.add_argument("--lambda_stage1_rank", default=0.5, type=float)
    parser.add_argument("--lambda_stage1_temp", default=0.2, type=float)
    parser.add_argument("--lambda_stage1_compact", default=0.3, type=float)
    parser.add_argument("--lambda_stage2_pseudo", default=0.0, type=float)
    parser.add_argument("--lambda_stage2_rank", default=0.0, type=float)
    parser.add_argument("--lambda_stage2_quality", default=0.0, type=float)
    parser.add_argument(
        "--lambda_stage2_rank_score",
        default=0.0,
        type=float,
        help="Weight for the explicit tubelet-rank supervision head used to better match final Stage-2 ranking.",
    )
    parser.add_argument(
        "--scale_refine_train_start_epoch",
        default=0,
        type=int,
        help=(
            "Stage-2 epoch index where the boundary refinement path starts to affect features. "
            "Use 0 to train it from the beginning; for 10 epochs, 7 enables it only in the last 3 epochs."
        ),
    )
    parser.add_argument("--attention_quality_power", default=0.0, type=float)
    parser.add_argument(
        "--stage2_temporal_mode",
        default="legacy",
        choices=["legacy", "temporal_conv"],
        type=str,
        help=(
            "Optional Stage-2 temporal modeling branch. "
            "'legacy' keeps the original weighted-mean pooling exactly; "
            "'temporal_conv' adds frame-to-frame temporal convolution before tubelet pooling."
        ),
    )
    parser.add_argument(
        "--stage2_temporal_kernel",
        default=3,
        type=int,
        help="Temporal kernel size used when stage2_temporal_mode=temporal_conv.",
    )
    parser.add_argument(
        "--stage2_temporal_pool",
        default="weighted_mean_max",
        choices=["weighted_mean", "weighted_mean_max"],
        type=str,
        help=(
            "Tubelet pooling used by the optional temporal branch. "
            "'weighted_mean_max' preserves both strong frames and average evidence to reduce early information loss."
        ),
    )
    parser.add_argument(
        "--rank_attention_weight",
        default=0.0,
        type=float,
        help="Blend the learned tubelet-rank score into Stage-2 attention aggregation, so it directly affects video-level logits.",
    )
    parser.add_argument(
        "--scale_refine_affect_features",
        default=0,
        type=int,
        help="Let the paper-style scale-refine head warp ROI features, so it is trained by the Stage-2 classification loss.",
    )
    parser.add_argument(
        "--scale_refine_reextract",
        default=0,
        type=int,
        help="Predict refined boxes, re-run RoIAlign on those boxes, then classify with the re-extracted RoI features.",
    )
    parser.add_argument(
        "--scale_refine_strength",
        default=1.0,
        type=float,
        help="Multiplier for the predicted scale delta when refining boxes. 0 keeps original boxes; 1 uses the full prediction.",
    )
    parser.add_argument(
        "--scale_refine_aux_weight",
        default=0.0,
        type=float,
        help="Optional auxiliary Stage-2 loss on the first-pass features when scale_refine_reextract is enabled.",
    )
    parser.add_argument("--stage1_rank_margin", default=1.0, type=float)
    parser.add_argument("--stage1_temp_iou", default=0.5, type=float)
    parser.add_argument("--stage1_temp_topk", default=128, type=int)
    parser.add_argument("--stage1_support_pool", default=256, type=int)
    parser.add_argument("--stage1_support_topk", default=32, type=int)
    parser.add_argument("--stage1_support_bottomk", default=32, type=int)
    parser.add_argument("--stage1_support_hardneg_topk", default=32, type=int)
    parser.add_argument("--stage1_support_hit_iou", default=0.5, type=float)
    parser.add_argument("--stage1_support_score_weight", default=0.2, type=float)
    parser.add_argument("--stage1_support_persistence_weight", default=0.3, type=float)
    parser.add_argument("--stage1_pseudo_pos_weight", default=2.0, type=float)
    parser.add_argument("--stage1_compact_topk", default=64, type=int)
    parser.add_argument("--stage1_compact_iou", default=0.7, type=float)
    parser.add_argument("--stage1_compact_area_ratio", default=1.8, type=float)
    parser.add_argument("--stage1_compact_support_slack", default=0.05, type=float)
    parser.add_argument("--stage1_compact_margin", default=0.2, type=float)
    parser.add_argument("--stage2_rank_margin", default=0.5, type=float)
    parser.add_argument("--stage2_support_topk", default=8, type=int)
    parser.add_argument("--stage2_support_bottomk", default=8, type=int)
    parser.add_argument("--stage2_support_hardneg_topk", default=8, type=int)
    parser.add_argument("--stage2_support_score_weight", default=0.2, type=float)
    parser.add_argument("--stage2_support_attention_weight", default=0.0, type=float)
    parser.add_argument("--stage2_hardneg_stability_weight", default=1.0, type=float)
    parser.add_argument("--stage2_hardneg_actionness_weight", default=0.0, type=float)
    parser.add_argument("--stage2_hardneg_uncertainty_weight", default=0.0, type=float)
    parser.add_argument("--stage2_hardneg_low_quality_weight", default=0.0, type=float)
    parser.add_argument(
        "--stage2_quality_score_weight",
        default=1.0,
        type=float,
        help="Weight for the auxiliary tubelet-quality score calibration loss inside lambda_stage2_quality.",
    )
    parser.add_argument("--stage2_hardneg_low_actionness_thresh", default=0.035, type=float)
    parser.add_argument("--stage2_hardneg_high_uncertainty_thresh", default=0.94, type=float)
    parser.add_argument("--stage2_pseudo_pos_weight", default=2.0, type=float)
    parser.add_argument("--d_type", default="rgb", choices=["rgb", "flow", "twostream"], type=str)
    parser.add_argument(
        "--flow_flat_mode",
        default="rgb_uv",
        choices=["rgb_uv", "rgb_rb", "gray_dup"],
        type=str,
        help="How to decode flat flow/*.jpg files when flow/u and flow/v are absent.",
    )
    parser.add_argument(
        "--flow_norm_mode",
        default="zero_one",
        choices=["zero_one", "minus_one_one"],
        type=str,
        help="Flow value range. The original two-stream motion dataloader uses zero_one.",
    )
    parser.add_argument(
        "--twostream_fusion",
        default="paper",
        choices=["paper", "conv", "class_only"],
        type=str,
        help=(
            "Fusion block used when d_type=twostream. 'paper' uses Concat->GAP->FCfus for all heads; "
            "'class_only' uses flow only for action classification."
        ),
    )
    parser.add_argument("--save_dir", default="ckpts", type=str)
    parser.add_argument("--log_dir", default="logs", type=str)
    parser.add_argument("--nms_thresh", default=0.7, type=float)
    parser.add_argument("--rpn-weights", default="", help="Optional local Stage-0 RPN checkpoint.")
    parser.add_argument("--missing-rois-only", action="store_true", help="Stage 0 only processes frames without proposals.")
    parser.add_argument("--paper-bce", action="store_true", help="Use BCE on one-hot video labels for Stage-2 classification.")
    parser.add_argument("--no-validation", action="store_true", help="Save each epoch without evaluating a validation split.")
    parser.add_argument("--tubelet_dir", default="tubelets", type=str)
    parser.add_argument(
        "--require-tubelets",
        action="store_true",
        help="For Stage-2 offline training/eval, fail fast when a tubelet file is missing instead of silently falling back to raw proposals.",
    )
    parser.add_argument("--num_workers", default=4, type=int)
    parser.add_argument(
        "--finetune-backbone",
        action="store_true",
        help="Allow Stage-2 training gradients to update the backbone used for RoI feature extraction.",
    )
    parser.add_argument(
        "--backbone-lr",
        default=0.0,
        type=float,
        help="Optional learning rate for finetuned backbone params. <=0 means reuse --lr.",
    )
    parser.add_argument(
        "--online-linking",
        action="store_true",
        help="Build Stage-2 tubelets on-the-fly from the sampled clip instead of reading offline tubelet indices from --tubelet_dir.",
    )
    parser.add_argument(
        "--online-linking-stage1-ckpt",
        default="",
        type=str,
        help="Stage-1 ATP checkpoint used by online linking. Required when --online-linking is enabled.",
    )
    parser.add_argument(
        "--online-linking-d-type",
        default="rgb",
        choices=["rgb", "flow"],
        type=str,
        help="Input stream used by the online linker. The current implementation supports rgb or flow.",
    )
    parser.add_argument("--online-linking-select-n", default=80, type=int)
    parser.add_argument("--online-linking-topk-proposal", default=80, type=int)
    parser.add_argument("--online-linking-actor-thresh", default=0.95, type=float)
    parser.add_argument(
        "--online-linking-assignment-mode",
        default="independent",
        choices=["hungarian", "greedy", "independent"],
        type=str,
    )
    parser.add_argument("--online-linking-seed-nms-iou", default=0.7, type=float)
    parser.add_argument("--online-linking-gamma", default=0.3, type=float)
    parser.add_argument("--online-linking-alpha-beta1", default=2.0, type=float)
    parser.add_argument("--online-linking-alpha-beta2", default=2.0, type=float)
    parser.add_argument("--online-linking-alpha-bias", default=-1.0, type=float)
    parser.add_argument(
        "--online-linking-roi-chunk-size",
        default=4096,
        type=int,
        help="ROI chunk size used by the online linker for actor scoring.",
    )
    parser.add_argument(
        "--stage0_target_only",
        action="store_true",
        help="During Stage 0 proposal extraction, process only --dataset/--dataroot_dir and skip the negative dataset.",
    )
    opt = parser.parse_args()

    if opt.paper_architecture and (opt.stage != 2 or opt.d_type != "twostream"):
        parser.error("--paper-architecture requires two-stream Stage-2 training")
    if opt.grad_accum_steps < 1:
        parser.error("--grad-accum-steps must be at least 1")
    cublas_workspace_config = configure_deterministic_runtime(opt)
    device = setup_distributed(opt)
    logger, log_file = setup_logger(opt.log_dir, opt.stage, dataset=opt.dataset, rank=get_rank(), enabled=is_main_process())
    rank_seed = int(opt.seed) + int(get_rank())
    set_random_seed(rank_seed, bool(opt.deterministic))
    logger.info(
        "Random seed configured: base_seed=%s rank_seed=%s deterministic=%s cublas_workspace_config=%s",
        opt.seed,
        rank_seed,
        bool(opt.deterministic),
        cublas_workspace_config,
    )
    if is_main_process() and log_file:
        train_config_path = export_train_config(opt, log_file, device)
        logger.info("Saved train config to: %s", train_config_path)

    try:
        if opt.stage == 0:
            if opt.distributed:
                raise ValueError("Stage 0 proposal extraction is still single-process. Run it without torchrun.")

            cfg = get_cfg()
            cfg.merge_from_file(model_zoo.get_config_file("COCO-Detection/faster_rcnn_R_50_FPN_1x.yaml"))
            cfg.MODEL.WEIGHTS = opt.rpn_weights or model_zoo.get_checkpoint_url("COCO-Detection/faster_rcnn_R_50_FPN_1x.yaml")
            cfg.MODEL.DEVICE = device.type
            rcnn = build_model(cfg)
            DetectionCheckpointer(rcnn).load(cfg.MODEL.WEIGHTS)
            rcnn.eval()
            rcnn.proposal_generator.nms_thresh = opt.nms_thresh

            stage0_datasets = [(opt.dataset, opt.dataroot_dir)]
            if not opt.stage0_target_only:
                stage0_datasets.append((opt.dataset_neg, opt.dataroot_dir_neg))

            for dataset_name, root_dir in stage0_datasets:
                dataset = ImageDataset(dataset_name=dataset_name, root_dir=root_dir)
                if opt.missing_rois_only:
                    dataset.keys = [
                        path for path in dataset.keys
                        if not (
                            Path(path).parent.parent / "rois" / (Path(path).stem + ".npy")
                        ).is_file()
                    ]
                loader = build_loader(
                    dataset,
                    batch_size=opt.n_batch,
                    shuffle=False,
                    num_workers=opt.num_workers,
                    collate_fn=image_collate_fn,
                )
                logger.info("Extracting proposals for %s", dataset_name)
                run_rcnn(rcnn, loader, logger)
            return

        train_dataset = VideoDataset(
            dataset_name=opt.dataset,
            root_dir=opt.dataroot_dir,
            mode="train",
            n_frame=opt.n_frame,
            stage=opt.stage,
            tubelet_dir=opt.tubelet_dir,
            online_linking=bool(opt.online_linking and int(opt.stage) == 2),
            require_tubelets=bool(opt.require_tubelets and int(opt.stage) == 2 and not opt.online_linking),
            preserve_tubelet_rows=opt.paper_architecture,
            flow_flat_mode=opt.flow_flat_mode,
            flow_norm_mode=opt.flow_norm_mode,
        )
        val_dataset = VideoDataset(
            dataset_name=opt.dataset,
            root_dir=opt.dataroot_dir,
            mode="test",
            n_frame=opt.n_frame,
            stage=opt.stage,
            tubelet_dir=opt.tubelet_dir,
            online_linking=bool(opt.online_linking and int(opt.stage) == 2),
            require_tubelets=bool(opt.require_tubelets and int(opt.stage) == 2 and not opt.online_linking),
            preserve_tubelet_rows=opt.paper_architecture,
            flow_flat_mode=opt.flow_flat_mode,
            flow_norm_mode=opt.flow_norm_mode,
        )

        backbone = build_backbone(opt, device, logger)
        online_linker = build_online_linker(opt, device, logger) if int(opt.stage) == 2 else None
        detector_input_channels = 4096 if opt.d_type == "twostream" else 2048
        detector_fusion_mode = opt.twostream_fusion if opt.d_type == "twostream" else "conv"

        if opt.stage == 1:
            model = DATdetector(
                mode=1,
                n_class=1,
                input_channels=detector_input_channels,
                fusion_mode=detector_fusion_mode,
                attention_quality_power=opt.attention_quality_power,
                rank_attention_weight=opt.rank_attention_weight,
                scale_refine_affect_features=opt.scale_refine_affect_features,
                scale_refine_strength=opt.scale_refine_strength,
                stage2_temporal_mode=opt.stage2_temporal_mode,
                stage2_temporal_kernel=opt.stage2_temporal_kernel,
                stage2_temporal_pool=opt.stage2_temporal_pool,
                paper_attention=opt.paper_attention,
            ).to(device)
            train_dataset_neg = VideoDataset(
                dataset_name=opt.dataset_neg,
                root_dir=opt.dataroot_dir_neg,
                mode="train",
                n_frame=opt.n_frame,
                stage=1,
                tubelet_dir=opt.tubelet_dir,
                flow_flat_mode=opt.flow_flat_mode,
                flow_norm_mode=opt.flow_norm_mode,
            )
            val_dataset_neg = VideoDataset(
                dataset_name=opt.dataset_neg,
                root_dir=opt.dataroot_dir_neg,
                mode="test",
                n_frame=opt.n_frame,
                stage=1,
                tubelet_dir=opt.tubelet_dir,
                flow_flat_mode=opt.flow_flat_mode,
                flow_norm_mode=opt.flow_norm_mode,
            )
            train_dataset = torch.utils.data.ConcatDataset([train_dataset, train_dataset_neg])
            val_dataset = torch.utils.data.ConcatDataset([val_dataset, val_dataset_neg])
            criterion = nn.BCEWithLogitsLoss().to(device)
        else:
            if opt.paper_architecture:
                model = PaperStage2(train_dataset.n_class, stabilize_heads=opt.stabilize_paper_heads).to(device)
            else:
                model = DATdetector(
                    mode=2,
                    n_class=train_dataset.n_class,
                    input_channels=detector_input_channels,
                    fusion_mode=detector_fusion_mode,
                    attention_quality_power=opt.attention_quality_power,
                    rank_attention_weight=opt.rank_attention_weight,
                    scale_refine_affect_features=opt.scale_refine_affect_features,
                    scale_refine_strength=opt.scale_refine_strength,
                    stage2_temporal_mode=opt.stage2_temporal_mode,
                    stage2_temporal_kernel=opt.stage2_temporal_kernel,
                    stage2_temporal_pool=opt.stage2_temporal_pool,
                    paper_attention=opt.paper_attention,
                ).to(device)
            if opt.init_stage2_ckpt:
                init_state = torch.load(opt.init_stage2_ckpt, map_location=device)
                load_state_dict_flexible(model, init_state, "init_stage2_detector", logger)
            criterion = (nn.BCEWithLogitsLoss() if opt.paper_bce else nn.CrossEntropyLoss()).to(device)

        train_sampler = DistributedSampler(train_dataset, shuffle=True) if opt.distributed else None
        val_sampler = DistributedSampler(val_dataset, shuffle=False) if opt.distributed else None
        train_generator = torch.Generator()
        train_generator.manual_seed(int(opt.seed) + 1000 + int(get_rank()))
        val_generator = torch.Generator()
        val_generator.manual_seed(int(opt.seed) + 2000 + int(get_rank()))

        train_loader = build_loader(
            train_dataset,
            batch_size=opt.n_batch,
            shuffle=True,
            num_workers=opt.num_workers,
            sampler=train_sampler,
            collate_fn=collate_paper_clips if opt.paper_architecture else None,
            generator=train_generator,
        )
        val_loader = build_loader(
            val_dataset,
            batch_size=opt.n_batch,
            shuffle=False,
            num_workers=opt.num_workers,
            sampler=val_sampler,
            collate_fn=collate_paper_clips if opt.paper_architecture else None,
            generator=val_generator,
        )

        if opt.distributed:
            model = DDP(model, device_ids=[opt.local_rank], output_device=opt.local_rank, find_unused_parameters=True)

        optimizer_params = [{"params": unwrap_model(model).parameters(), "lr": float(opt.lr), "name": "detector"}]
        if int(opt.stage) == 2 and bool(opt.finetune_backbone):
            backbone_lr = float(opt.backbone_lr) if float(opt.backbone_lr) > 0.0 else float(opt.lr)
            optimizer_params.extend(collect_backbone_optimizer_groups(backbone, backbone_lr))
            logger.info("Backbone finetuning enabled: backbone_lr=%s groups=%s", backbone_lr, len(optimizer_params) - 1)
        optimizer = optim.Adam(optimizer_params, lr=opt.lr)
        best_acc = 0.0

        save_dir = os.path.join(opt.save_dir, opt.dataset)
        if is_main_process():
            os.makedirs(save_dir, exist_ok=True)

        total_start = datetime.now()
        train_time_total = 0.0
        eval_time_total = 0.0
        best_path = os.path.join(save_dir, f"stage{opt.stage}_best.pt")

        start_epoch = 0
        resume_path = Path(save_dir) / "stage2_resume.pt"
        if opt.paper_architecture and resume_path.is_file():
            saved = torch.load(resume_path, map_location="cpu")
            if len(saved["rng_by_rank"]) != get_world_size():
                raise ValueError("Training resume needs the original GPU process count")
            unwrap_model(model).load_state_dict(saved["model"], strict=True)
            optimizer.load_state_dict(saved["optimizer"])
            restore_training_rng(saved["rng_by_rank"][get_rank()], train_generator, device)
            start_epoch = int(saved["epoch"]) + 1
            del saved
            logger.info("Resuming paper Stage 2 from epoch %d", start_epoch)

        for epoch in range(start_epoch, opt.n_epoch):
            epoch_train_start = datetime.now()

            train_loss, train_acc, train_stage2_stats = train_epoch(
                model,
                backbone,
                opt.d_type,
                train_loader,
                criterion,
                optimizer,
                epoch,
                opt.stage,
                device,
                logger,
                opt,
                lambda_ctr=opt.lambda_ctr,
                sampler=train_sampler,
                online_linker=online_linker,
            )
            train_time_total += (datetime.now() - epoch_train_start).total_seconds()

            val_loss, val_acc, val_stage2_stats = float("nan"), float("nan"), None
            if not opt.no_validation:
                epoch_eval_start = datetime.now()
                val_loss, val_acc, val_stage2_stats = eval_epoch(
                    model,
                    backbone,
                    opt.d_type,
                    val_loader,
                    criterion,
                    epoch,
                    opt.stage,
                    device,
                    logger,
                    opt,
                    lambda_ctr=opt.lambda_ctr,
                    online_linker=online_linker,
                )
                eval_time_total += (datetime.now() - epoch_eval_start).total_seconds()

            if is_main_process():
                logger.info(
                    "phase=epoch_summary stage=%s epoch=%s train_loss=%.6f train_acc=%.2f val_loss=%.6f val_acc=%.2f",
                    opt.stage,
                    epoch,
                    train_loss,
                    train_acc,
                    val_loss,
                    val_acc,
                )
                if opt.stage == 2 and train_stage2_stats is not None and val_stage2_stats is not None:
                    logger.info(
                        "phase=stage2_monitor epoch=%s split=train top_cls_mean=%.6f top_cls_p95=%.6f q_mean=%.6f q_p95=%.6f act_mean=%.6f act_p95=%.6f att_mean=%.6f att_p95=%.6f tube_unc_mean=%.6f frame_act_mean=%.6f frame_unc_mean=%.6f temp_loss_mean=%.6f",
                        epoch,
                        train_stage2_stats["top_class_score_mean"],
                        train_stage2_stats["top_class_score_p95"],
                        train_stage2_stats["tubelet_quality_mean"],
                        train_stage2_stats["tubelet_quality_p95"],
                        train_stage2_stats["tubelet_actionness_mean"],
                        train_stage2_stats["tubelet_actionness_p95"],
                        train_stage2_stats["tubelet_attention_mean"],
                        train_stage2_stats["tubelet_attention_p95"],
                        train_stage2_stats["tubelet_uncertainty_mean"],
                        train_stage2_stats["frame_actionness_mean"],
                        train_stage2_stats["frame_uncertainty_mean"],
                        train_stage2_stats["temporal_loss_mean"],
                    )
                    logger.info(
                        "phase=stage2_monitor epoch=%s split=val top_cls_mean=%.6f top_cls_p95=%.6f q_mean=%.6f q_p95=%.6f act_mean=%.6f act_p95=%.6f att_mean=%.6f att_p95=%.6f tube_unc_mean=%.6f frame_act_mean=%.6f frame_unc_mean=%.6f temp_loss_mean=%.6f",
                        epoch,
                        val_stage2_stats["top_class_score_mean"],
                        val_stage2_stats["top_class_score_p95"],
                        val_stage2_stats["tubelet_quality_mean"],
                        val_stage2_stats["tubelet_quality_p95"],
                        val_stage2_stats["tubelet_actionness_mean"],
                        val_stage2_stats["tubelet_actionness_p95"],
                        val_stage2_stats["tubelet_attention_mean"],
                        val_stage2_stats["tubelet_attention_p95"],
                        val_stage2_stats["tubelet_uncertainty_mean"],
                        val_stage2_stats["frame_actionness_mean"],
                        val_stage2_stats["frame_uncertainty_mean"],
                        val_stage2_stats["temporal_loss_mean"],
                    )
                state_dict = unwrap_model(model).state_dict()
                epoch_path = Path(save_dir) / f"stage{opt.stage}_epoch_{epoch}.pt"
                if opt.paper_architecture:
                    save_atomic_state(state_dict, epoch_path)
                else:
                    torch.save(state_dict, epoch_path)
                if opt.stage == 2 and bool(opt.finetune_backbone):
                    save_backbone_checkpoints(backbone, save_dir, stage=opt.stage, epoch=epoch)

                if not opt.no_validation and val_acc >= best_acc:
                    best_acc = val_acc
                    torch.save(state_dict, best_path)
                    if opt.stage == 2 and bool(opt.finetune_backbone):
                        best_backbone_paths = save_backbone_checkpoints(backbone, save_dir, stage=opt.stage, best=True)
                        logger.info("Saved best backbone checkpoints: %s", best_backbone_paths)

            if opt.paper_architecture and epoch + 1 < opt.n_epoch:
                rng_state = capture_training_rng(train_generator, device)
                rng_by_rank = [rng_state]
                if is_dist_ready():
                    rng_by_rank = [None] * get_world_size()
                    dist.all_gather_object(rng_by_rank, rng_state)
                if is_main_process():
                    save_atomic_state({
                        "epoch": epoch,
                        "model": unwrap_model(model).state_dict(),
                        "optimizer": optimizer.state_dict(),
                        "rng_by_rank": rng_by_rank,
                    }, resume_path)

        if is_main_process():
            logger.info(
                "phase=train_total_summary stage=%s dataset=%s epochs=%s train_time=%.4fs eval_time=%.4fs total=%.4fs best_acc=%.2f best_ckpt=%s log_file=%s",
                opt.stage,
                opt.dataset,
                opt.n_epoch,
                train_time_total,
                eval_time_total,
                (datetime.now() - total_start).total_seconds(),
                best_acc,
                best_path,
                log_file,
            )
    finally:
        cleanup_distributed()


if __name__ == "__main__":
    main()
