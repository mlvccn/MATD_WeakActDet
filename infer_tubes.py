import argparse
import hashlib
import gc
import json
import os
import pickle
import socket
import sys
from copy import deepcopy
from glob import glob
from typing import Dict, List, Optional, Sequence, Tuple

import logging
import time
from datetime import datetime

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
import torchvision.ops
from PIL import Image
from scipy.optimize import linear_sum_assignment
from tqdm import tqdm

from matd_model import DATdetector
from paper_model import PaperStage2
from backbone.network import resnet101


class RankFilter(logging.Filter):
    def __init__(self, rank):
        super().__init__()
        self.rank = rank

    def filter(self, record):
        record.rank = self.rank
        return True


UCF24_CLASSES = [
    "Basketball",
    "BasketballDunk",
    "Biking",
    "CliffDiving",
    "CricketBowling",
    "Diving",
    "Fencing",
    "FloorGymnastics",
    "GolfSwing",
    "HorseRiding",
    "IceDancing",
    "LongJump",
    "PoleVault",
    "RopeClimbing",
    "SalsaSpin",
    "SkateBoarding",
    "Skiing",
    "Skijet",
    "SoccerJuggling",
    "Surfing",
    "TennisSwing",
    "TrampolineJumping",
    "VolleyballSpiking",
    "WalkingWithDog",
]

UCF24_HARD_LOCAL_CANDIDATE_CLASSES = {
    "BasketballDunk",
    "Biking",
    "CliffDiving",
    "CricketBowling",
    "LongJump",
    "Skijet",
    "Surfing",
}

JHMDB_CLASSES = [
    "brush_hair",
    "catch",
    "clap",
    "climb_stairs",
    "golf",
    "jump",
    "kick_ball",
    "pick",
    "pour",
    "pullup",
    "push",
    "run",
    "shoot_ball",
    "shoot_bow",
    "shoot_gun",
    "sit",
    "stand",
    "swing_baseball",
    "throw",
    "walk",
    "wave",
]


def get_class_names(dataset: str) -> List[str]:
    if dataset == "ucf24":
        return UCF24_CLASSES
    if dataset == "jhmdb":
        return JHMDB_CLASSES
    raise ValueError(f"Unsupported dataset for final tube inference: {dataset}")


def is_dist_ready() -> bool:
    return dist.is_available() and dist.is_initialized()


def get_rank() -> int:
    return dist.get_rank() if is_dist_ready() else 0


def get_world_size() -> int:
    return dist.get_world_size() if is_dist_ready() else 1


def is_main_process() -> bool:
    return get_rank() == 0


def setup_distributed():
    local_rank = int(os.environ.get("LOCAL_RANK", -1))
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    distributed = world_size > 1

    if distributed:
        if not torch.cuda.is_available():
            raise RuntimeError("Multi-GPU final inference requires CUDA.")
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl", init_method="env://")
        device = torch.device("cuda", local_rank)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return device


def cleanup_distributed():
    if is_dist_ready():
        dist.barrier()
        dist.destroy_process_group()


def setup_logger(log_dir: str, dataset: str, mode: str, rank: int):
    os.makedirs(log_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_name = f"infer_stage2_{dataset}_{mode}_rank{rank}_{timestamp}.log"
    log_path = os.path.join(log_dir, log_name)

    logger = logging.getLogger(f"infer.rank{rank}")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    logger.filters.clear()
    logger.propagate = False
    logger.addFilter(RankFilter(rank))

    formatter = logging.Formatter("%(asctime)s - [rank %(rank)s] - %(levelname)s - %(message)s")
    file_handler = logging.FileHandler(log_path, encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    if is_main_process():
        console_handler = logging.StreamHandler()
        console_handler.setFormatter(formatter)
        logger.addHandler(console_handler)

    return logger, log_path


def safe_abspath(path: str) -> str:
    if not path:
        return ""
    return os.path.abspath(path)


def summarize_path(path: str, include_sha256: bool = False) -> Dict[str, object]:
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

    if include_sha256 and os.path.isfile(abs_path):
        hasher = hashlib.sha256()
        with open(abs_path, "rb") as file:
            while True:
                chunk = file.read(1024 * 1024)
                if not chunk:
                    break
                hasher.update(chunk)
        summary["sha256"] = hasher.hexdigest()
    return summary


def build_infer_config_path(output_file: str) -> str:
    output_root, _ = os.path.splitext(safe_abspath(output_file))
    return f"{output_root}_infer_config.json"


def export_infer_config(opt, log_path: str, device: torch.device, rank: int, world_size: int) -> str:
    output_file = safe_abspath(opt.output_file)
    output_dir = os.path.dirname(output_file)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    config_path = build_infer_config_path(output_file)
    payload = {
        "created_at": datetime.now().isoformat(),
        "hostname": socket.gethostname(),
        "cwd": os.getcwd(),
        "argv": sys.argv,
        "rank": rank,
        "world_size": world_size,
        "device": str(device),
        "log_path": safe_abspath(log_path),
        "output_file": output_file,
        "output_file_exists_at_export": os.path.exists(output_file),
        "resolved_flags": {
            "apply_scale_refine": not bool(opt.disable_scale_refine),
            "use_window_candidates_cache": bool(opt.use_window_candidates_cache),
            "cache_window_candidates": bool(opt.cache_window_candidates),
        },
        "args": vars(opt),
        "paths": {
            "data_root": summarize_path(opt.data_root),
            "tubelet_dir": summarize_path(opt.tubelet_dir),
            "stage2_ckpt": summarize_path(opt.stage2_ckpt, include_sha256=True),
            "spatial_ckpt": summarize_path(opt.spatial_ckpt, include_sha256=True),
            "motion_ckpt": summarize_path(opt.motion_ckpt, include_sha256=True),
            "cache_window_candidates": summarize_path(opt.cache_window_candidates),
            "use_window_candidates_cache": summarize_path(opt.use_window_candidates_cache),
            "log_dir": summarize_path(opt.log_dir),
            "output_dir": summarize_path(output_dir),
        },
        "key_settings": {
            "dataset": opt.dataset,
            "mode": opt.mode,
            "d_type": opt.d_type,
            "twostream_fusion": opt.twostream_fusion,
            "flow_flat_mode": opt.flow_flat_mode,
            "flow_norm_mode": opt.flow_norm_mode,
            "rank_attention_weight": opt.rank_attention_weight,
            "score_thresh": opt.score_thresh,
            "actionness_thresh": opt.actionness_thresh,
            "link_iou_thresh": opt.link_iou_thresh,
            "final_link_max_gap": opt.final_link_max_gap,
            "final_link_mode": opt.final_link_mode,
            "final_link_branch_topk": opt.final_link_branch_topk,
            "final_link_beam_per_class": opt.final_link_beam_per_class,
            "link_score_source": opt.link_score_source,
            "link_rank_local_weight": opt.link_rank_local_weight,
            "link_actionness_local_weight": opt.link_actionness_local_weight,
            "link_rank_consistency_weight": opt.link_rank_consistency_weight,
            "final_link_continuation_bonus": opt.final_link_continuation_bonus,
            "final_link_continuation_cap": opt.final_link_continuation_cap,
            "final_link_gap_penalty_exp": opt.final_link_gap_penalty_exp,
            "final_link_gap_min_app": opt.final_link_gap_min_app,
            "final_link_gap_min_mot": opt.final_link_gap_min_mot,
            "final_link_spawn_suppress_max_gap": opt.final_link_spawn_suppress_max_gap,
            "final_link_spawn_suppress_min_iou": opt.final_link_spawn_suppress_min_iou,
            "final_link_spawn_suppress_min_app": opt.final_link_spawn_suppress_min_app,
            "final_link_spawn_suppress_min_track_count": opt.final_link_spawn_suppress_min_track_count,
            "final_track_stitch_max_gap": opt.final_track_stitch_max_gap,
            "final_track_stitch_min_iou": opt.final_track_stitch_min_iou,
            "final_track_stitch_min_app": opt.final_track_stitch_min_app,
            "final_track_stitch_min_track_count": opt.final_track_stitch_min_track_count,
            "topk_per_class": opt.topk_per_class,
            "max_final_tubes_per_video": opt.max_final_tubes_per_video,
            "topk_classes_per_tubelet": opt.topk_classes_per_tubelet,
            "topk_per_window_class": opt.topk_per_window_class,
            "window_class_topk_adaptive_mode": opt.window_class_topk_adaptive_mode,
            "window_class_topk_hard_extra": opt.window_class_topk_hard_extra,
            "tubelet_nms_iou": opt.tubelet_nms_iou,
            "final_tube_nms_iou": opt.final_tube_nms_iou,
            "final_tube_soft_nms_sigma": opt.final_tube_soft_nms_sigma,
            "final_tube_soft_nms_min_score": opt.final_tube_soft_nms_min_score,
            "final_rescore_length_weight": opt.final_rescore_length_weight,
            "final_rescore_stability_weight": opt.final_rescore_stability_weight,
            "final_rescore_uncertainty_weight": opt.final_rescore_uncertainty_weight,
            "final_score_agg": opt.final_score_agg,
            "final_score_topk": opt.final_score_topk,
            "final_bad_actionness_thresh": opt.final_bad_actionness_thresh,
            "final_bad_uncertainty_thresh": opt.final_bad_uncertainty_thresh,
            "final_bad_quality_penalty": opt.final_bad_quality_penalty,
            "min_final_tube_len": opt.min_final_tube_len,
            "min_track_count": opt.min_track_count,
            "tubelet_stability_weight": opt.tubelet_stability_weight,
            "tubelet_attention_weight": opt.tubelet_attention_weight,
            "tubelet_quality_weight": opt.tubelet_quality_weight,
            "tubelet_rank_weight": opt.tubelet_rank_weight,
            "tubelet_actionness_weight": opt.tubelet_actionness_weight,
            "tubelet_uncertainty_weight": opt.tubelet_uncertainty_weight,
            "tubelet_class_conf_mode": opt.tubelet_class_conf_mode,
            "neighbor_support_weight": opt.neighbor_support_weight,
            "video_class_prior_mode": opt.video_class_prior_mode,
            "video_class_prior_weight": opt.video_class_prior_weight,
            "scale_refine_affect_features": opt.scale_refine_affect_features,
            "scale_refine_reextract": opt.scale_refine_reextract,
            "scale_refine_strength": opt.scale_refine_strength,
            "disable_scale_refine": opt.disable_scale_refine,
            "backbone_batch_size": getattr(opt, "backbone_batch_size", None),
            "roi_chunk_size": opt.roi_chunk_size,
        },
    }
    with open(config_path, "w", encoding="utf-8") as file:
        json.dump(payload, file, ensure_ascii=False, indent=2)
    return config_path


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


def list_image_files(directory: str) -> List[str]:
    if not os.path.isdir(directory):
        return []
    return [
        os.path.join(directory, name)
        for name in sorted(os.listdir(directory))
        if os.path.splitext(name)[1].lower() in {".jpg", ".jpeg", ".png", ".jpeg"}
    ]


def load_rgb_frame(path: str) -> torch.Tensor:
    image = Image.open(path).convert("RGB")
    image = image.resize((224, 224), Image.BILINEAR)
    array = np.asarray(image).astype(np.float32) / 255.0
    array = array.transpose(2, 0, 1)
    mean = np.asarray([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
    std = np.asarray([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)
    array = (array - mean) / std
    return torch.from_numpy(array)


def normalize_flow_array(array: np.ndarray, flow_norm_mode: str) -> np.ndarray:
    array = array.astype(np.float32) / 255.0
    if str(flow_norm_mode).lower() == "minus_one_one":
        array = (array - 0.5) / 0.5
    elif str(flow_norm_mode).lower() != "zero_one":
        raise ValueError(f"Unsupported flow_norm_mode: {flow_norm_mode}")
    return array


def load_gray_flow_frame(path: str, flow_norm_mode: str = "zero_one") -> torch.Tensor:
    image = Image.open(path).convert("L")
    image = image.resize((224, 224), Image.BILINEAR)
    array = normalize_flow_array(np.asarray(image), flow_norm_mode)
    return torch.from_numpy(array).unsqueeze(0)


def load_flat_flow_pair(path: str, flat_mode: str, flow_norm_mode: str) -> Tuple[torch.Tensor, torch.Tensor]:
    flat_mode = str(flat_mode).lower()
    if flat_mode == "gray_dup":
        gray = load_gray_flow_frame(path, flow_norm_mode)
        return gray, gray

    image = Image.open(path).convert("RGB")
    image = image.resize((224, 224), Image.BILINEAR)
    array = normalize_flow_array(np.asarray(image), flow_norm_mode)
    if flat_mode == "rgb_rb":
        first = array[:, :, 0]
        second = array[:, :, 2]
    elif flat_mode == "rgb_uv":
        first = array[:, :, 0]
        second = array[:, :, 1]
    else:
        raise ValueError(f"Unsupported flow_flat_mode: {flat_mode}")
    return torch.from_numpy(first).unsqueeze(0), torch.from_numpy(second).unsqueeze(0)


def load_flow_stack(
    video_dir: str,
    center_idx: int,
    flow_window: int = 10,
    flow_flat_mode: str = "rgb_uv",
    flow_norm_mode: str = "zero_one",
) -> torch.Tensor:
    flow_dir = os.path.join(video_dir, "flow")
    u_dir = os.path.join(flow_dir, "u")
    v_dir = os.path.join(flow_dir, "v")

    channels = []
    if os.path.isdir(u_dir) and os.path.isdir(v_dir):
        u_files = list_image_files(u_dir)
        v_files = list_image_files(v_dir)
        if u_files and v_files:
            for offset in range(flow_window):
                idx = min(center_idx + offset, len(u_files) - 1, len(v_files) - 1)
                channels.append(load_gray_flow_frame(u_files[idx], flow_norm_mode))
                channels.append(load_gray_flow_frame(v_files[idx], flow_norm_mode))
            return torch.cat(channels, dim=0)

    flow_files = list_image_files(flow_dir)
    if flow_files:
        for offset in range(flow_window):
            idx = min(center_idx + offset, len(flow_files) - 1)
            first, second = load_flat_flow_pair(flow_files[idx], flow_flat_mode, flow_norm_mode)
            channels.append(first)
            channels.append(second)
        return torch.cat(channels, dim=0)

    return torch.zeros((flow_window * 2, 224, 224), dtype=torch.float32)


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


def parse_frame_id(path: str, fallback_idx: int) -> int:
    stem = os.path.splitext(os.path.basename(path))[0]
    digits = ''.join(ch for ch in stem if ch.isdigit())
    return int(digits) if digits else fallback_idx


def load_roi_file(path: str, align_proposal_indices: bool = False) -> torch.Tensor:
    roifile = np.load(path, allow_pickle=True)
    if isinstance(roifile, np.ndarray) and roifile.dtype == object:
        roi_data = roifile.item()
        if isinstance(roi_data, dict) and "proposal" in roi_data:
            roi_data = roi_data["proposal"]
        if hasattr(roi_data, "tensor"):
            roi_tensor = roi_data.tensor.detach().cpu()
        else:
            roi_tensor = torch.as_tensor(np.asarray(roi_data))
    else:
        roi_tensor = torch.as_tensor(np.asarray(roifile))
    if roi_tensor.ndim == 1:
        roi_tensor = roi_tensor.unsqueeze(0)
    elif roi_tensor.ndim > 2:
        roi_tensor = roi_tensor.reshape(-1, 4)
    roi_tensor = roi_tensor.float()
    if align_proposal_indices:
        corners = roi_tensor.clamp(0, 223)
        lower = torch.minimum(corners[:, :2], corners[:, 2:])
        upper = torch.maximum(corners[:, :2], corners[:, 2:])
        valid = ((upper - lower) >= 1.0).all(dim=1)
        # Stage 1 encoded the surviving proposal indices after the same filter.
        roi_tensor = torch.cat((lower, upper), dim=1)[valid][:1000]
    return sanitize_boxes(roi_tensor, 224, 224)


def load_video_assets(
    video_dir: str, d_type: str = "rgb", flow_flat_mode: str = "rgb_uv", flow_norm_mode: str = "zero_one",
    align_proposal_indices: bool = False,
):
    frame_files = list_image_files(os.path.join(video_dir, "rgb"))
    roi_dir = os.path.join(video_dir, "rois")

    frame_ids = []
    frame_tensors = []
    rgb_tensors = []
    flow_tensors = []
    roi_tensors = []
    for idx, frame_path in enumerate(frame_files, start=1):
        frame_ids.append(parse_frame_id(frame_path, idx))
        if d_type == "twostream":
            rgb_tensors.append(load_rgb_frame(frame_path))
            flow_tensors.append(load_flow_stack(video_dir, idx - 1, flow_flat_mode=flow_flat_mode, flow_norm_mode=flow_norm_mode))
        elif d_type == "flow":
            frame_tensors.append(load_flow_stack(video_dir, idx - 1, flow_flat_mode=flow_flat_mode, flow_norm_mode=flow_norm_mode))
        else:
            frame_tensors.append(load_rgb_frame(frame_path))
        roi_path = os.path.join(roi_dir, f"{os.path.splitext(os.path.basename(frame_path))[0]}.npy")
        roi_tensors.append(load_roi_file(roi_path, align_proposal_indices))

    if d_type == "twostream":
        frame_tensors = (rgb_tensors, flow_tensors)
    return frame_ids, frame_tensors, roi_tensors


def refine_box(box: torch.Tensor, scale: torch.Tensor) -> List[float]:
    x1, y1, x2, y2 = [float(v) for v in box.tolist()]
    cx = 0.5 * (x1 + x2)
    cy = 0.5 * (y1 + y2)
    width = max(1.0, x2 - x1) / float(scale[0].item())
    height = max(1.0, y2 - y1) / float(scale[1].item())
    new_box = [
        max(0.0, cx - width / 2.0),
        max(0.0, cy - height / 2.0),
        min(223.0, cx + width / 2.0),
        min(223.0, cy + height / 2.0),
    ]
    return new_box


def refine_boxes(boxes: torch.Tensor, scale: torch.Tensor, strength: float = 1.0) -> torch.Tensor:
    if boxes.device != scale.device:
        boxes = boxes.to(scale.device, non_blocking=True)
    effective_scale = 1.0 + float(strength) * (scale - 1.0)
    centers = 0.5 * (boxes[:, :2] + boxes[:, 2:4])
    sizes = torch.clamp(boxes[:, 2:4] - boxes[:, :2], min=1.0)
    refined_sizes = sizes / effective_scale.clamp_min(1e-6)
    top_left = centers - 0.5 * refined_sizes
    bottom_right = centers + 0.5 * refined_sizes
    x1 = top_left[:, 0].clamp(0.0, 223.0)
    y1 = top_left[:, 1].clamp(0.0, 223.0)
    x2 = bottom_right[:, 0].clamp(0.0, 223.0)
    y2 = bottom_right[:, 1].clamp(0.0, 223.0)
    return torch.stack([x1, y1, x2, y2], dim=1)


def compute_video_feature_map(backbone, frame_tensors: List[torch.Tensor], device, batch_size: int) -> torch.Tensor:
    chunks = []
    with torch.no_grad():
        for start in range(0, len(frame_tensors), batch_size):
            clip = torch.stack(frame_tensors[start : start + batch_size], dim=0).to(device, non_blocking=True)
            chunks.append(backbone(clip))
    return torch.cat(chunks, dim=0)


def compute_video_feature_maps(backbone, frame_tensors, device, batch_size: int):
    if isinstance(backbone, dict):
        rgb_frames, flow_frames = frame_tensors
        return {
            "rgb": compute_video_feature_map(backbone["rgb"], rgb_frames, device, batch_size),
            "flow": compute_video_feature_map(backbone["flow"], flow_frames, device, batch_size),
        }
    return compute_video_feature_map(backbone, frame_tensors, device, batch_size)


def extract_window_features(
    video_feat_map: torch.Tensor,
    window_indices: List[int],
    window_boxes: List[torch.Tensor],
    device,
    roi_chunk_size: int,
):
    clip_feat = video_feat_map.index_select(0, torch.as_tensor(window_indices, device=video_feat_map.device, dtype=torch.long))
    rois = [boxes.to(device, non_blocking=True) for boxes in window_boxes]
    spatial_scale = clip_feat.shape[-1] / 224.0
    roi_counts = [int(boxes.size(0)) for boxes in rois]
    if sum(roi_counts) == 0:
        return torch.empty(0, clip_feat.size(1), 7, 7, device=device, dtype=clip_feat.dtype)

    batched_rois = []
    for frame_offset, boxes in enumerate(rois):
        if boxes.numel() == 0:
            continue
        batch_column = torch.full((boxes.size(0), 1), frame_offset, dtype=boxes.dtype, device=boxes.device)
        batched_rois.append(torch.cat([batch_column, boxes], dim=1))

    roi_tensor = torch.cat(batched_rois, dim=0)
    chunk_size = max(1, int(roi_chunk_size))
    chunks = []
    for start in range(0, roi_tensor.size(0), chunk_size):
        roi_chunk = roi_tensor[start : start + chunk_size]
        chunks.append(
            torchvision.ops.roi_align(
                clip_feat,
                roi_chunk,
                output_size=(7, 7),
                spatial_scale=spatial_scale,
                aligned=True,
            )
        )
    return torch.cat(chunks, dim=0)


def extract_window_features_fused(
    video_feat_map,
    window_indices,
    window_boxes,
    device,
    roi_chunk_size: int,
):
    if isinstance(video_feat_map, dict):
        rgb_roi = extract_window_features(
            video_feat_map["rgb"],
            window_indices,
            window_boxes,
            device,
            roi_chunk_size,
        )
        flow_roi = extract_window_features(
            video_feat_map["flow"],
            window_indices,
            window_boxes,
            device,
            roi_chunk_size,
        )
        return torch.cat([rgb_roi, flow_roi], dim=1)
    return extract_window_features(
        video_feat_map,
        window_indices,
        window_boxes,
        device,
        roi_chunk_size,
    )


def count_video_feature_frames(video_feat_map) -> int:
    if isinstance(video_feat_map, dict):
        return min(int(feat.shape[0]) for feat in video_feat_map.values())
    return int(video_feat_map.shape[0])


def score_window_tubelets(
    model,
    video_feat_map,
    frame_ids,
    roi_tensors,
    window_start: int,
    tubelet_indices: np.ndarray,
    class_names,
    device,
    topk_classes_per_tubelet: int,
    apply_scale_refine: bool,
    actionness_thresh: float = 0.0,
    roi_chunk_size: int = 4096,
    tubelet_stability_weight: float = 0.0,
    tubelet_attention_weight: float = 1.0,
    tubelet_quality_weight: float = 0.0,
    tubelet_rank_weight: float = 0.0,
    tubelet_actionness_weight: float = 0.0,
    tubelet_uncertainty_weight: float = 0.0,
    tubelet_class_conf_mode: str = "prob",
    scale_refine_reextract: bool = False,
    scale_refine_strength: float = 1.0,
):
    num_video_frames = min(count_video_feature_frames(video_feat_map), len(frame_ids), len(roi_tensors))
    window_frame_indices = list(range(window_start, min(window_start + tubelet_indices.shape[1], num_video_frames)))
    if not window_frame_indices:
        return []

    num_tubelets = tubelet_indices.shape[0]
    paper = isinstance(model, PaperStage2)
    present = tubelet_indices[:, :len(window_frame_indices)] >= 0
    valid_tubelet_mask = (np.any if paper else np.all)(present, axis=1)
    if not np.any(valid_tubelet_mask):
        return []

    valid_indices = np.where(valid_tubelet_mask)[0]
    valid_tubelet_indices = tubelet_indices[valid_indices]
    window_boxes = []
    for frame_offset, frame_index in enumerate(window_frame_indices):
        frame_rois = roi_tensors[frame_index]
        proposal_idx = torch.as_tensor(valid_tubelet_indices[:, frame_offset], dtype=torch.long)
        if paper:
            boxes = frame_rois.new_zeros((len(proposal_idx), 4))
            valid = (proposal_idx >= 0) & (proposal_idx < len(frame_rois))
            boxes[valid] = frame_rois[proposal_idx[valid]]
            window_boxes.append(boxes)
        else:
            proposal_idx = proposal_idx.clamp_(0, frame_rois.shape[0] - 1)
            window_boxes.append(frame_rois.index_select(0, proposal_idx))

    with torch.no_grad():
        if paper:
            features = {
                name: maps.index_select(0, torch.as_tensor(window_frame_indices, device=maps.device))
                for name, maps in video_feat_map.items()
            }
            output = model(features, torch.stack(window_boxes).to(device), len(window_frame_indices))
        else:
            x_roi = extract_window_features_fused(
                video_feat_map, window_frame_indices, window_boxes, device, roi_chunk_size,
            )
            output = model(
                x_roi, train=False, b=1, n_frame=len(window_frame_indices),
                n_tubelet=len(valid_indices), enable_scale_refine=apply_scale_refine,
            )

    num_frames = len(window_frame_indices)
    tubelet_logits = output["tubelet_logits"].squeeze(0)
    tubelet_embed = output.get("rgb_appearance", output["tubelet_embed"]).squeeze(0)
    tubelet_attention = output["tubelet_attention"].squeeze(0)
    # Keep inference compatible with older checkpoints/code paths and cached
    # candidates that predate the auxiliary quality head.
    tubelet_quality = output.get("tubelet_quality")
    if tubelet_quality is None:
        tubelet_quality = torch.ones_like(tubelet_attention).unsqueeze(0)
    tubelet_quality = tubelet_quality.squeeze(0)
    tubelet_rank = output.get("tubelet_rank")
    if tubelet_rank is None:
        tubelet_rank = torch.ones_like(tubelet_attention).unsqueeze(0)
    tubelet_rank = tubelet_rank.squeeze(0)
    tubelet_actionness = output["tubelet_actionness"].squeeze(0)
    tubelet_uncertainty = output["tubelet_uncertainty"].squeeze(0)
    scale = output["scale"].squeeze(0) if not paper else None
    probs = (torch.sigmoid(tubelet_logits) if tubelet_class_conf_mode == "sigmoid" else torch.softmax(tubelet_logits, dim=1))

    detections = []
    if paper:
        refined_window_boxes = output["refined_boxes"].cpu().unbind(0)
    else:
        refined_window_boxes = []
        for frame_offset in range(num_frames):
            boxes = window_boxes[frame_offset]
            if apply_scale_refine:
                boxes = refine_boxes(boxes, scale[:, frame_offset, :], scale_refine_strength)
            refined_window_boxes.append(boxes.cpu())

    if not paper and apply_scale_refine and scale_refine_reextract:
        x_roi = extract_window_features_fused(
            video_feat_map,
            window_frame_indices,
            refined_window_boxes,
            device,
            roi_chunk_size,
        )
        with torch.no_grad():
            output = model(
                x_roi,
                train=False,
                b=1,
                n_frame=len(window_frame_indices),
                n_tubelet=len(valid_indices),
                enable_scale_refine=False,
            )
        tubelet_logits = output["tubelet_logits"].squeeze(0)
        tubelet_embed = output["tubelet_embed"].squeeze(0)
        tubelet_attention = output["tubelet_attention"].squeeze(0)
        tubelet_quality = output.get("tubelet_quality")
        if tubelet_quality is None:
            tubelet_quality = torch.ones_like(tubelet_attention).unsqueeze(0)
        tubelet_quality = tubelet_quality.squeeze(0)
        tubelet_rank = output.get("tubelet_rank")
        if tubelet_rank is None:
            tubelet_rank = torch.ones_like(tubelet_attention).unsqueeze(0)
        tubelet_rank = tubelet_rank.squeeze(0)
        tubelet_actionness = output["tubelet_actionness"].squeeze(0)
        tubelet_uncertainty = output["tubelet_uncertainty"].squeeze(0)
        probs = (torch.sigmoid(tubelet_logits) if tubelet_class_conf_mode == "sigmoid" else torch.softmax(tubelet_logits, dim=1))

    stability_weight = float(np.clip(tubelet_stability_weight, 0.0, 1.0))
    attention_weight = float(np.clip(tubelet_attention_weight, 0.0, 1.0))
    quality_weight = float(np.clip(tubelet_quality_weight, 0.0, 1.0))
    rank_weight = float(np.clip(tubelet_rank_weight, 0.0, 1.0))
    actionness_weight = float(np.clip(tubelet_actionness_weight, 0.0, 1.0))
    uncertainty_weight = float(max(tubelet_uncertainty_weight, 0.0))

    conf_mode = str(tubelet_class_conf_mode).lower()
    if conf_mode not in {"prob", "sigmoid", "prob_margin", "logit_margin"}:
        raise ValueError(f"Unsupported tubelet class confidence mode: {tubelet_class_conf_mode}")

    for tubelet_pos, tubelet_idx in enumerate(valid_indices.tolist()):
        actionness = float(tubelet_actionness[tubelet_pos].item())
        if actionness < actionness_thresh:
            continue
        tube_rows = []
        for frame_offset, frame_index in enumerate(window_frame_indices):
            if paper and valid_tubelet_indices[tubelet_pos, frame_offset] < 0:
                continue
            frame_id = frame_ids[frame_index]
            box = refined_window_boxes[frame_offset][tubelet_pos].tolist()
            tube_rows.append([frame_id, *box])

        attention = float(tubelet_attention[tubelet_pos].item())
        quality = float(tubelet_quality[tubelet_pos].item())
        rank_score = float(tubelet_rank[tubelet_pos].item())
        uncertainty = float(tubelet_uncertainty[tubelet_pos].item())
        if len(tube_rows) >= 2:
            consecutive_ious = [
                frame_iou(tube_rows[idx][1:5], tube_rows[idx + 1][1:5])
                for idx in range(len(tube_rows) - 1)
            ]
            tubelet_stability = float(sum(consecutive_ious) / len(consecutive_ious))
        else:
            tubelet_stability = 1.0
        attention_factor = (1.0 - attention_weight) + attention_weight * attention
        quality_factor = (1.0 - quality_weight) + quality_weight * quality
        rank_factor = (1.0 - rank_weight) + rank_weight * rank_score
        actionness_factor = (1.0 - actionness_weight) + actionness_weight * actionness
        uncertainty_factor = float(np.exp(-uncertainty_weight * max(uncertainty, 0.0)))
        stability_factor = (1.0 - stability_weight) + stability_weight * tubelet_stability

        class_scores = probs[tubelet_pos].detach().cpu().numpy().astype(np.float32)
        class_logits = tubelet_logits[tubelet_pos].detach().cpu().numpy().astype(np.float32)
        class_count = int(class_scores.shape[0])
        keep_classes = max(1, min(int(topk_classes_per_tubelet), class_count))
        class_order = np.argsort(-class_scores)[:keep_classes]
        embedding = tubelet_embed[tubelet_pos]
        if not paper:
            embedding = F.normalize(embedding, dim=0)
        embedding = embedding.detach().cpu().numpy().astype(np.float32).tolist()

        for class_rank, class_idx_value in enumerate(class_order.tolist(), start=1):
            class_idx = int(class_idx_value)
            class_score = float(class_scores[class_idx])
            class_logit = float(class_logits[class_idx])
            if class_count >= 2:
                other_scores = np.delete(class_scores, class_idx)
                other_logits = np.delete(class_logits, class_idx)
                best_other_score = float(np.max(other_scores))
                best_other_logit = float(np.max(other_logits))
            else:
                best_other_score = 0.0
                best_other_logit = 0.0

            if conf_mode == "prob_margin":
                class_confidence = float(max(class_score - best_other_score, 0.0))
            elif conf_mode == "logit_margin":
                class_confidence = float(max(class_logit - best_other_logit, 0.0))
            else:
                class_confidence = class_score

            base_score = float(class_confidence * attention_factor)
            detections.append(
                {
                    "score": float(
                        base_score
                        * stability_factor
                        * quality_factor
                        * rank_factor
                        * actionness_factor
                        * uncertainty_factor
                    ),
                    "tubelet_rank": rank_score,
                    "top_class_score": class_confidence,
                    "raw_top_class_score": class_score,
                    "top2_class_score": best_other_score,
                    "raw_top_class_logit": class_logit,
                    "top2_class_logit": best_other_logit,
                    "class_confidence": class_confidence,
                    "class_conf_mode": conf_mode,
                    "class_rank": int(class_rank),
                    "label_idx": class_idx,
                    "label": class_names[class_idx],
                    "actionness": actionness,
                    "uncertainty": uncertainty,
                    "tubelet_attention": attention,
                    "tubelet_quality": quality,
                    "tubelet_attention_factor": float(attention_factor),
                    "tubelet_quality_factor": float(quality_factor),
                    "tubelet_rank_factor": float(rank_factor),
                    "tubelet_actionness_factor": float(actionness_factor),
                    "tubelet_uncertainty_factor": float(uncertainty_factor),
                    "tubelet_stability": tubelet_stability,
                    "window_start": int(window_start),
                    "tubelet_idx": int(tubelet_idx),
                    "embedding": embedding,
                    "appearance_frames": len(tube_rows) if paper else 0,
                    "class_scores": class_scores.tolist(),
                    "start_frame": tube_rows[0][0],
                    "end_frame": tube_rows[-1][0],
                    "tube": tube_rows,
                }
            )
    return detections


def frame_iou(box1, box2):
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])
    if x2 <= x1 or y2 <= y1:
        return 0.0
    inter = (x2 - x1) * (y2 - y1)
    area1 = max(0.0, box1[2] - box1[0]) * max(0.0, box1[3] - box1[1])
    area2 = max(0.0, box2[2] - box2[0]) * max(0.0, box2[3] - box2[1])
    union = area1 + area2 - inter
    return inter / union if union > 0 else 0.0


def overlap_iou(tube_a: List[List[float]], tube_b: List[List[float]]) -> float:
    frames_a = {int(row[0]): row[1:5] for row in tube_a}
    frames_b = {int(row[0]): row[1:5] for row in tube_b}
    overlap = sorted(set(frames_a.keys()) & set(frames_b.keys()))
    if not overlap:
        return 0.0
    return sum(frame_iou(frames_a[fid], frames_b[fid]) for fid in overlap) / len(overlap)


def tube_link_iou(tube_a: List[List[float]], tube_b: List[List[float]], max_gap: int = 1) -> float:
    overlap_score = overlap_iou(tube_a, tube_b)
    if overlap_score > 0.0:
        return overlap_score

    frames_a = {int(row[0]): row[1:5] for row in tube_a}
    frames_b = {int(row[0]): row[1:5] for row in tube_b}
    if not frames_a or not frames_b:
        return 0.0

    end_a = max(frames_a.keys())
    start_b = min(frames_b.keys())
    gap = start_b - end_a - 1
    if gap < 0 or gap > max_gap:
        return 0.0
    return frame_iou(frames_a[end_a], frames_b[start_b])


def merge_tubes(base_tube: List[List[float]], new_tube: List[List[float]]) -> List[List[float]]:
    merged = {int(row[0]): row[1:5] for row in base_tube}
    counts = {int(row[0]): 1 for row in base_tube}
    for row in new_tube:
        frame_id = int(row[0])
        box = np.asarray(row[1:5], dtype=np.float32)
        if frame_id in merged:
            old_box = np.asarray(merged[frame_id], dtype=np.float32)
            count = counts[frame_id]
            merged[frame_id] = ((old_box * count + box) / (count + 1)).tolist()
            counts[frame_id] = count + 1
        else:
            merged[frame_id] = box.tolist()
            counts[frame_id] = 1
    return [[frame_id, *merged[frame_id]] for frame_id in sorted(merged.keys())]


def tube_last_box(tube: List[List[float]]) -> np.ndarray:
    return np.asarray(tube[-1][1:5], dtype=np.float32)


def tube_prev_box(tube: List[List[float]]) -> Optional[np.ndarray]:
    if len(tube) < 2:
        return None
    return np.asarray(tube[-2][1:5], dtype=np.float32)


def tube_prev_prev_box(tube: List[List[float]]) -> Optional[np.ndarray]:
    if len(tube) < 3:
        return None
    return np.asarray(tube[-3][1:5], dtype=np.float32)


def box_center_np(box: np.ndarray) -> np.ndarray:
    return 0.5 * (box[:2] + box[2:4])


def box_size_np(box: np.ndarray) -> np.ndarray:
    return np.maximum(box[2:4] - box[:2], 1.0)


def predict_next_box_np(last_box: np.ndarray, prev_box: Optional[np.ndarray], gamma: float) -> np.ndarray:
    last_center = box_center_np(last_box)
    last_size = box_size_np(last_box)
    if prev_box is None:
        pred_center = last_center
    else:
        pred_center = last_center + float(gamma) * (last_center - box_center_np(prev_box))
    top_left = pred_center - 0.5 * last_size
    bottom_right = pred_center + 0.5 * last_size
    pred_box = np.concatenate([top_left, bottom_right], axis=0)
    pred_box[0::2] = np.clip(pred_box[0::2], 0.0, 223.0)
    pred_box[1::2] = np.clip(pred_box[1::2], 0.0, 223.0)
    return pred_box.astype(np.float32)


def motion_stability_np(last_box: np.ndarray, prev_box: Optional[np.ndarray], prev_prev_box: Optional[np.ndarray]) -> float:
    if prev_box is None or prev_prev_box is None:
        return 1.0
    m_prev = box_center_np(last_box) - box_center_np(prev_box)
    m_prev_prev = box_center_np(prev_box) - box_center_np(prev_prev_box)
    numer = float(np.linalg.norm(m_prev - m_prev_prev))
    denom = float(np.linalg.norm(m_prev_prev)) + 1e-8
    return float(np.exp(-(numer / denom)))


def adaptive_alpha_np(
    last_box: np.ndarray,
    prev_box: Optional[np.ndarray],
    prev_prev_box: Optional[np.ndarray],
    alpha_beta1: float,
    alpha_beta2: float,
    alpha_bias: float,
) -> float:
    if prev_box is None:
        motion_norm = 0.0
    else:
        motion_norm = float(np.linalg.norm(box_center_np(last_box) - box_center_np(prev_box)))
    rho = motion_stability_np(last_box, prev_box, prev_prev_box)
    logits = float(alpha_beta1) * motion_norm + float(alpha_beta2) * rho + float(alpha_bias)
    return float(1.0 / (1.0 + np.exp(-logits)))


def cosine_similarity_np(a: Sequence[float], b: Sequence[float]) -> float:
    a = np.asarray(a, dtype=np.float32)
    b = np.asarray(b, dtype=np.float32)
    denom = float(np.linalg.norm(a) * np.linalg.norm(b)) + 1e-8
    return float(np.dot(a, b) / denom)


def pairwise_motion_iou(histories, detections, gamma):
    boxes = np.asarray([predict_next_box_np(last, prev, gamma) for last, prev, _ in histories], dtype=np.float64)
    next_boxes = np.asarray([d["tube"][0][1:5] for d in detections], dtype=np.float32).astype(np.float64)
    lower = np.maximum(boxes[:, None, :2], next_boxes[None, :, :2])
    upper = np.minimum(boxes[:, None, 2:], next_boxes[None, :, 2:])
    overlap = np.maximum(upper - lower, 0).prod(axis=-1)
    area = np.maximum(boxes[:, 2:] - boxes[:, :2], 0).prod(axis=-1)
    next_area = np.maximum(next_boxes[:, 2:] - next_boxes[:, :2], 0).prod(axis=-1)
    union = area[:, None] + next_area[None, :] - overlap
    return np.divide(overlap, union, out=np.zeros_like(overlap), where=union > 0)


def paper_link_score_matrix(tracks, detections, gamma, beta1, beta2, bias):
    histories = [
        (tube_last_box(t["tube"]), tube_prev_box(t["tube"]), tube_prev_prev_box(t["tube"]))
        for t in tracks
    ]
    motion = pairwise_motion_iou(histories, detections, gamma)

    embeddings = np.asarray([t["embedding"] for t in tracks], dtype=np.float32)
    next_embeddings = np.asarray([d["embedding"] for d in detections], dtype=np.float32)
    norms = np.linalg.norm(embeddings, axis=1).astype(np.float64)
    next_norms = np.linalg.norm(next_embeddings, axis=1).astype(np.float64)
    appearance = (embeddings @ next_embeddings.T) / (norms[:, None] * next_norms[None, :] + 1e-8)
    alpha = np.asarray([
        adaptive_alpha_np(last, prev, previous, beta1, beta2, bias)
        for last, prev, previous in histories
    ])[:, None]
    confidence = np.asarray([float(d.get("top_class_score", 0.0)) for d in detections])
    return (confidence * (alpha * motion + (1 - alpha) * appearance)).astype(np.float32)


def compute_segment_link_score(
    track: dict,
    det: dict,
    gamma: float,
    alpha_beta1: float,
    alpha_beta2: float,
    alpha_bias: float,
    link_score_source: str,
    link_rank_local_weight: float,
    link_actionness_local_weight: float,
    link_rank_consistency_weight: float,
    final_link_continuation_bonus: float,
    final_link_continuation_cap: int,
    final_link_gap_penalty_exp: float,
    final_link_gap_min_app: float,
    final_link_gap_min_mot: float,
) -> float:
    pred_box = predict_next_box_np(
        tube_last_box(track["tube"]),
        tube_prev_box(track["tube"]),
        gamma,
    )
    det_first_box = np.asarray(det["tube"][0][1:5], dtype=np.float32)
    mot = frame_iou(pred_box.tolist(), det_first_box.tolist())
    app = cosine_similarity_np(track["embedding"], det["embedding"])
    alpha = adaptive_alpha_np(
        tube_last_box(track["tube"]),
        tube_prev_box(track["tube"]),
        tube_prev_prev_box(track["tube"]),
        alpha_beta1,
        alpha_beta2,
        alpha_bias,
    )
    source = str(link_score_source).lower()
    det_rank = float(det.get("tubelet_rank", 1.0))
    track_rank = float(track.get("tubelet_rank", det_rank))
    det_actionness = float(det.get("actionness", 1.0))
    if source == "score":
        det_confidence = float(det.get("score", det.get("top_class_score", 0.0)))
    elif source == "quality":
        det_confidence = float(det.get("top_class_score", 0.0)) * float(det.get("tubelet_quality", 1.0))
    elif source == "classact":
        actionness_weight = float(np.clip(link_actionness_local_weight, 0.0, 1.0))
        class_conf = float(det.get("top_class_score", 0.0))
        det_confidence = class_conf * ((1.0 - actionness_weight) + actionness_weight * det_actionness)
    elif source == "rank":
        det_confidence = det_rank
    elif source == "rankmix":
        local_weight = float(np.clip(link_rank_local_weight, 0.0, 1.0))
        class_conf = float(det.get("top_class_score", 0.0))
        det_confidence = class_conf * ((1.0 - local_weight) + local_weight * det_rank)
    else:
        det_confidence = float(det.get("top_class_score", 0.0))
    link_score = float(det_confidence * (alpha * mot + (1.0 - alpha) * app))
    if source in {"rank", "rankmix", "classact"}:
        consistency_weight = max(0.0, float(link_rank_consistency_weight))
        rank_gap = abs(track_rank - det_rank)
        rank_consistency = float(np.exp(-consistency_weight * rank_gap))
        link_score *= rank_consistency

    gap_windows = max(0, int(track.get("missed_windows", 0)))
    if gap_windows > 0:
        if app < float(final_link_gap_min_app) or mot < float(final_link_gap_min_mot):
            return 0.0
        penalty_exp = max(0.0, float(final_link_gap_penalty_exp))
        if penalty_exp > 0.0:
            link_score *= float(np.exp(-penalty_exp * gap_windows))

    continuation_bonus = max(0.0, float(final_link_continuation_bonus))
    if continuation_bonus > 0.0:
        continuation_cap = max(1, int(final_link_continuation_cap))
        continuation_count = max(0, int(track.get("count", 1)) - 1)
        continuation_strength = float(np.tanh(continuation_count / float(continuation_cap)))
        link_score *= 1.0 + continuation_bonus * continuation_strength
    return float(link_score)


def gated_hungarian_match(scores, motion_iou, min_motion_iou):
    """Find the best feasible assignment, allowing a track to stop at score zero."""
    rows, columns = scores.shape
    feasible = (motion_iou >= min_motion_iou) & np.isfinite(scores) & (scores > 0)
    costs = np.zeros((rows, columns + rows), dtype=np.float64)
    costs[:, :columns] = np.where(feasible, -scores, np.inf)
    matched_rows, matched_columns = linear_sum_assignment(costs)
    assignment = np.full(rows, -1, dtype=np.int64)
    real = matched_columns < columns
    assignment[matched_rows[real]] = matched_columns[real]
    return assignment


def hungarian_match_np(score_matrix: np.ndarray) -> np.ndarray:
    assignment = np.full((score_matrix.shape[0],), -1, dtype=np.int64)
    if score_matrix.size == 0:
        return assignment
    row_idx, col_idx = linear_sum_assignment(-score_matrix)
    assignment[row_idx] = col_idx
    return assignment


def prune_class_candidates_per_window(candidates: List[dict], topk_per_window_class: int, tubelet_nms_iou: float) -> List[dict]:
    if topk_per_window_class <= 0:
        return candidates

    grouped = {}
    for det in candidates:
        grouped.setdefault((det["start_frame"], det["label"]), []).append(det)

    pruned = []
    for group_key in sorted(grouped.keys()):
        window_candidates = sorted(grouped[group_key], key=lambda item: item["score"], reverse=True)
        kept = []
        for det in window_candidates:
            if tubelet_nms_iou > 0.0:
                suppressed = False
                for kept_det in kept:
                    if overlap_iou(det["tube"], kept_det["tube"]) >= tubelet_nms_iou:
                        suppressed = True
                        break
                if suppressed:
                    continue
            kept.append(det)
            if len(kept) >= topk_per_window_class:
                break
        pruned.extend(kept)
    return pruned


def get_window_class_candidate_limit(
    dataset: str,
    label: str,
    base_limit: int,
    adaptive_mode: str,
    hard_extra: int,
) -> int:
    limit = max(1, int(base_limit))
    mode = str(adaptive_mode).lower()
    if mode == "none":
        return limit
    if dataset == "ucf24" and mode == "ucf_hard" and label in UCF24_HARD_LOCAL_CANDIDATE_CLASSES:
        return limit + max(0, int(hard_extra))
    return limit


def prune_class_candidates_per_window_adaptive(
    candidates: List[dict],
    dataset: str,
    topk_per_window_class: int,
    tubelet_nms_iou: float,
    adaptive_mode: str,
    hard_extra: int,
) -> List[dict]:
    if topk_per_window_class <= 0:
        return candidates

    grouped = {}
    for det in candidates:
        grouped.setdefault((det["start_frame"], det["label"]), []).append(det)

    pruned = []
    for group_key in sorted(grouped.keys()):
        _, label = group_key
        class_limit = get_window_class_candidate_limit(
            dataset,
            label,
            int(topk_per_window_class),
            adaptive_mode,
            int(hard_extra),
        )
        window_candidates = sorted(grouped[group_key], key=lambda item: item["score"], reverse=True)
        kept = []
        for det in window_candidates:
            if tubelet_nms_iou > 0.0:
                suppressed = False
                for kept_det in kept:
                    if overlap_iou(det["tube"], kept_det["tube"]) >= tubelet_nms_iou:
                        suppressed = True
                        break
                if suppressed:
                    continue
            kept.append(det)
            if len(kept) >= class_limit:
                break
        pruned.extend(kept)
    return pruned


def rerank_window_candidates_with_neighbor_support(
    window_candidates: List[Tuple[int, List[dict]]],
    neighbor_support_weight: float,
) -> List[Tuple[int, List[dict]]]:
    support_weight = float(np.clip(neighbor_support_weight, 0.0, 1.0))
    if support_weight <= 0.0 or not window_candidates:
        return window_candidates

    ordered = sorted(window_candidates, key=lambda item: item[0])
    reranked: List[Tuple[int, List[dict]]] = []

    for idx, (window_start, detections) in enumerate(ordered):
        prev_dets = ordered[idx - 1][1] if idx > 0 else []
        next_dets = ordered[idx + 1][1] if idx + 1 < len(ordered) else []
        updated_dets = []

        for det in detections:
            base_score = float(det.get("base_score", det["score"]))

            prev_support = 0.0
            if prev_dets:
                prev_support = max(
                    (
                        tube_link_iou(prev_det["tube"], det["tube"])
                        for prev_det in prev_dets
                        if prev_det["label"] == det["label"]
                    ),
                    default=0.0,
                )

            next_support = 0.0
            if next_dets:
                next_support = max(
                    (
                        tube_link_iou(det["tube"], next_det["tube"])
                        for next_det in next_dets
                        if next_det["label"] == det["label"]
                    ),
                    default=0.0,
                )

            support_terms = []
            if prev_dets:
                support_terms.append(prev_support)
            if next_dets:
                support_terms.append(next_support)
            neighbor_support = float(sum(support_terms) / len(support_terms)) if support_terms else 0.0

            updated = dict(det)
            updated["base_score"] = base_score
            updated["neighbor_support"] = neighbor_support
            updated["score"] = float(base_score * (1.0 + support_weight * neighbor_support))
            updated_dets.append(updated)

        reranked.append((window_start, updated_dets))

    return reranked


def apply_video_class_prior(
    window_candidates: List[Tuple[int, List[dict]]],
    mode: str,
    weight: float,
) -> List[Tuple[int, List[dict]]]:
    prior_mode = str(mode).lower()
    if prior_mode == "none" or not window_candidates:
        return window_candidates
    if prior_mode not in {"soft", "hard"}:
        raise ValueError(f"Unsupported video class prior mode: {mode}")

    non_primary_scale = float(np.clip(weight, 0.0, 1.0))
    class_support = {}
    for _, detections in window_candidates:
        per_window_best = {}
        for det in detections:
            label = str(det["label"])
            score = float(det.get("base_score", det["score"]))
            per_window_best[label] = max(per_window_best.get(label, 0.0), score)
        for label, score in per_window_best.items():
            class_support[label] = class_support.get(label, 0.0) + score

    if not class_support:
        return window_candidates

    primary_label = max(sorted(class_support.keys()), key=lambda label: class_support[label])
    adjusted = []
    for window_start, detections in window_candidates:
        updated_dets = []
        for det in detections:
            updated = dict(det)
            updated["video_class_prior_label"] = primary_label
            updated["video_class_prior_mode"] = prior_mode
            updated["video_class_prior_support"] = float(class_support.get(updated["label"], 0.0))
            if updated["label"] != primary_label:
                if prior_mode == "hard":
                    continue
                original_score = float(updated["score"])
                updated["score_before_video_class_prior"] = original_score
                updated["video_class_prior_scale"] = non_primary_scale
                updated["score"] = float(original_score * non_primary_scale)
            else:
                updated["video_class_prior_scale"] = 1.0
            updated_dets.append(updated)
        adjusted.append((window_start, updated_dets))

    return adjusted


def cache_already_has_neighbor_support(window_candidates: List[Tuple[int, List[dict]]]) -> bool:
    for _, detections in window_candidates:
        for det in detections:
            return "neighbor_support" in det and "base_score" in det
    return False


def cache_already_has_video_class_prior(window_candidates: List[Tuple[int, List[dict]]]) -> bool:
    for _, detections in window_candidates:
        for det in detections:
            return "video_class_prior_mode" in det or "video_class_prior_scale" in det
    return False


def paper_tube_nms(tracks, threshold):
    if not tracks:
        return tracks
    ordered = sorted(tracks, key=lambda track: track["score"], reverse=True)
    first = min(track["start_frame"] for track in ordered)
    last = max(track["end_frame"] for track in ordered)
    boxes = np.zeros((len(tracks), last - first + 1, 4), dtype=np.float32)
    for i, track in enumerate(ordered):
        tube = np.asarray(track["tube"])
        boxes[i, tube[:, 0].astype(np.int64) - first] = tube[:, 1:]
    frame_areas = np.maximum(boxes[..., 2:] - boxes[..., :2], 0).prod(axis=-1)
    total_areas = frame_areas.sum(axis=1)
    starts = np.array([track["start_frame"] for track in ordered])
    ends = np.array([track["end_frame"] for track in ordered])
    suppressed = np.zeros(len(tracks), dtype=bool)
    kept = []
    for i, track in enumerate(ordered):
        if suppressed[i]:
            continue
        kept.append(track)
        indices = np.flatnonzero(~suppressed[i + 1:] & (starts[i + 1:] <= ends[i])
                                 & (ends[i + 1:] >= starts[i])) + i + 1
        if not len(indices):
            continue
        span = slice(starts[i] - first, ends[i] - first + 1)
        current, other = boxes[i, span], boxes[indices, span]
        intersection = np.maximum(np.minimum(current[..., 2:], other[..., 2:])
                                  - np.maximum(current[..., :2], other[..., :2]), 0).prod(axis=-1).sum(axis=-1)
        union = total_areas[i] + total_areas[indices] - intersection
        suppressed[indices[intersection >= threshold * np.maximum(union, 1e-12)]] = True
    return kept


def prune_final_tracks_per_class(
    label_tracks: List[dict],
    topk_per_class: int,
    final_tube_nms_iou: float,
    final_tube_soft_nms_sigma: float,
    final_tube_soft_nms_min_score: float,
) -> List[dict]:
    if topk_per_class <= 0:
        return label_tracks

    soft_nms_sigma = float(final_tube_soft_nms_sigma)
    if soft_nms_sigma > 0.0:
        min_score = float(final_tube_soft_nms_min_score)
        working_tracks = [dict(track) for track in label_tracks]
        kept = []
        while working_tracks and len(kept) < topk_per_class:
            working_tracks.sort(key=lambda item: item["score"], reverse=True)
            best_track = working_tracks.pop(0)
            kept.append(best_track)

            updated_tracks = []
            for track in working_tracks:
                overlap = overlap_iou(track["tube"], best_track["tube"])
                if overlap >= final_tube_nms_iou:
                    original_score = float(track["score"])
                    track["score_before_soft_nms"] = float(track.get("score_before_soft_nms", original_score))
                    track["score"] = original_score * float(np.exp(-((overlap * overlap) / max(soft_nms_sigma, 1e-8))))
                if float(track["score"]) >= min_score:
                    updated_tracks.append(track)
            working_tracks = updated_tracks
        return kept

    sorted_tracks = sorted(label_tracks, key=lambda item: item["score"], reverse=True)
    kept = []
    for track in sorted_tracks:
        if final_tube_nms_iou > 0.0:
            suppressed = False
            for kept_track in kept:
                if overlap_iou(track["tube"], kept_track["tube"]) >= final_tube_nms_iou:
                    suppressed = True
                    break
            if suppressed:
                continue
        kept.append(track)
        if len(kept) >= topk_per_class:
            break
    return kept


def compute_final_track_rescore(
    track: dict,
    final_rescore_length_weight: float,
    final_rescore_stability_weight: float,
    final_rescore_uncertainty_weight: float,
    final_score_agg: str,
    final_score_topk: int,
) -> Tuple[float, Dict[str, float]]:
    base_score = aggregate_final_track_score(track, final_score_agg, final_score_topk)
    track_count = max(int(track.get("count", 1)), 1)
    tubelet_stability = float(track.get("tubelet_stability", 1.0))
    uncertainty = float(track.get("uncertainty", 0.0))

    length_factor = 1.0 + float(final_rescore_length_weight) * float(np.tanh((track_count - 1.0) / 4.0))
    stability_factor = 1.0 + float(final_rescore_stability_weight) * (tubelet_stability - 0.5)
    stability_factor = float(np.clip(stability_factor, 0.25, 2.0))
    uncertainty_factor = float(np.exp(-float(final_rescore_uncertainty_weight) * max(uncertainty, 0.0)))

    rescored = base_score * length_factor * stability_factor * uncertainty_factor
    return float(rescored), {
        "base_score": base_score,
        "length_factor": float(length_factor),
        "stability_factor": float(stability_factor),
        "uncertainty_factor": float(uncertainty_factor),
    }


def aggregate_final_track_score(track: dict, mode: str, topk: int) -> float:
    mode = str(mode).lower()
    current_score = float(track["score"])
    if mode in {"mean", "avg", "average"}:
        return current_score

    segment_scores = [
        float(segment.get("score", 0.0))
        for segment in track.get("segments", [])
        if float(segment.get("score", 0.0)) > 0.0
    ]
    if not segment_scores:
        return current_score

    mean_segment_score = float(np.mean(segment_scores))
    correction = current_score / max(mean_segment_score, 1e-12)

    if mode == "max":
        aggregated = float(np.max(segment_scores))
    elif mode in {"topk_mean", "topk"}:
        k = max(1, min(int(topk), len(segment_scores)))
        aggregated = float(np.mean(sorted(segment_scores, reverse=True)[:k]))
    elif mode == "mean_max":
        aggregated = 0.5 * mean_segment_score + 0.5 * float(np.max(segment_scores))
    else:
        raise ValueError(f"Unsupported final_score_agg: {mode}")

    return float(aggregated * correction)


def apply_final_bad_quality_penalty(
    track: dict,
    bad_actionness_thresh: float,
    bad_uncertainty_thresh: float,
    bad_penalty: float,
) -> float:
    if bad_penalty >= 1.0:
        return 1.0
    actionness_thresh = float(bad_actionness_thresh)
    uncertainty_thresh = float(bad_uncertainty_thresh)
    if actionness_thresh <= 0.0 and uncertainty_thresh <= 0.0:
        return 1.0

    actionness = float(track.get("actionness", 0.0))
    uncertainty = float(track.get("uncertainty", 0.0))
    is_bad_actionness = actionness_thresh <= 0.0 or actionness <= actionness_thresh
    is_bad_uncertainty = uncertainty_thresh <= 0.0 or uncertainty >= uncertainty_thresh
    if not (is_bad_actionness and is_bad_uncertainty):
        return 1.0

    penalty = float(np.clip(bad_penalty, 0.0, 1.0))
    track["score"] = float(track["score"]) * penalty
    track["score_sum"] = float(track.get("score_sum", track["score"])) * penalty
    return penalty


def init_track_from_detection(det: dict) -> dict:
    return {
        "label": det["label"],
        "label_idx": det["label_idx"],
        "score": float(det["score"]),
        "score_sum": float(det["score"]),
        "tubelet_rank": float(det.get("tubelet_rank", 1.0)),
        "tubelet_rank_sum": float(det.get("tubelet_rank", 1.0)),
        "actionness": float(det["actionness"]),
        "actionness_sum": float(det["actionness"]),
        "top_class_score": float(det["top_class_score"]),
        "top_class_score_sum": float(det["top_class_score"]),
        "tubelet_attention": float(det.get("tubelet_attention", 1.0)),
        "tubelet_attention_sum": float(det.get("tubelet_attention", 1.0)),
        "tubelet_quality": float(det.get("tubelet_quality", 1.0)),
        "tubelet_quality_sum": float(det.get("tubelet_quality", 1.0)),
        "tubelet_stability": float(det.get("tubelet_stability", 1.0)),
        "tubelet_stability_sum": float(det.get("tubelet_stability", 1.0)),
        "uncertainty": float(det.get("uncertainty", 0.0)),
        "uncertainty_sum": float(det.get("uncertainty", 0.0)),
        "count": 1,
        "embedding": np.asarray(det["embedding"], dtype=np.float32),
        "appearance_frames": int(det.get("appearance_frames", 0)),
        "tube": det["tube"],
        "start_frame": det["start_frame"],
        "end_frame": det["end_frame"],
        "last_window_start": int(det.get("window_start", int(det["start_frame"]) - 1)),
        "missed_windows": 0,
        "segments": [
            {
                "window_start": int(det.get("window_start", int(det["start_frame"]) - 1)),
                "tubelet_idx": int(det.get("tubelet_idx", -1)),
                "start_frame": int(det["start_frame"]),
                "end_frame": int(det["end_frame"]),
                "score": float(det["score"]),
                "top_class_score": float(det["top_class_score"]),
                "actionness": float(det["actionness"]),
                "tubelet_attention": float(det.get("tubelet_attention", 1.0)),
                "tubelet_quality": float(det.get("tubelet_quality", 1.0)),
                "tubelet_rank": float(det.get("tubelet_rank", 1.0)),
                "tubelet_stability": float(det.get("tubelet_stability", 1.0)),
                "neighbor_support": float(det.get("neighbor_support", 0.0)),
                "uncertainty": float(det.get("uncertainty", 0.0)),
            }
        ],
    }


def merge_track_with_detection(track: dict, det: dict) -> dict:
    array = np.asarray(det["embedding"], dtype=np.float32)
    previous_frames = int(track.get("appearance_frames", 0))
    added_frames = int(det.get("appearance_frames", 0))
    total_frames = previous_frames + added_frames
    if total_frames:
        embedding = (track["embedding"] * previous_frames + array * added_frames) / total_frames
    else:
        merged_embedding = track["embedding"] * track["count"] + array
        embedding = merged_embedding / max(float(np.linalg.norm(merged_embedding)), 1e-8)
    merged_count = track["count"] + 1
    return {
        "label": track["label"],
        "label_idx": track["label_idx"],
        "score": (track["score_sum"] + float(det["score"])) / merged_count,
        "score_sum": track["score_sum"] + float(det["score"]),
        "tubelet_rank": (track["tubelet_rank_sum"] + float(det.get("tubelet_rank", 1.0))) / merged_count,
        "tubelet_rank_sum": track["tubelet_rank_sum"] + float(det.get("tubelet_rank", 1.0)),
        "actionness": (track["actionness_sum"] + float(det["actionness"])) / merged_count,
        "actionness_sum": track["actionness_sum"] + float(det["actionness"]),
        "top_class_score": (track["top_class_score_sum"] + float(det["top_class_score"])) / merged_count,
        "top_class_score_sum": track["top_class_score_sum"] + float(det["top_class_score"]),
        "tubelet_attention": (track["tubelet_attention_sum"] + float(det.get("tubelet_attention", 1.0))) / merged_count,
        "tubelet_attention_sum": track["tubelet_attention_sum"] + float(det.get("tubelet_attention", 1.0)),
        "tubelet_quality": (track["tubelet_quality_sum"] + float(det.get("tubelet_quality", 1.0))) / merged_count,
        "tubelet_quality_sum": track["tubelet_quality_sum"] + float(det.get("tubelet_quality", 1.0)),
        "tubelet_stability": (track["tubelet_stability_sum"] + float(det.get("tubelet_stability", 1.0))) / merged_count,
        "tubelet_stability_sum": track["tubelet_stability_sum"] + float(det.get("tubelet_stability", 1.0)),
        "uncertainty": (track["uncertainty_sum"] + float(det.get("uncertainty", 0.0))) / merged_count,
        "uncertainty_sum": track["uncertainty_sum"] + float(det.get("uncertainty", 0.0)),
        "count": merged_count,
        "embedding": embedding,
        "appearance_frames": total_frames,
        "tube": merge_tubes(track["tube"], det["tube"]),
        "start_frame": min(track["start_frame"], det["start_frame"]),
        "end_frame": max(track["end_frame"], det["end_frame"]),
        "last_window_start": int(det.get("window_start", track.get("last_window_start", int(det["start_frame"]) - 1))),
        "missed_windows": 0,
        "segments": track["segments"]
        + [
            {
                "window_start": int(det.get("window_start", int(det["start_frame"]) - 1)),
                "tubelet_idx": int(det.get("tubelet_idx", -1)),
                "start_frame": int(det["start_frame"]),
                "end_frame": int(det["end_frame"]),
                "score": float(det["score"]),
                "top_class_score": float(det["top_class_score"]),
                "actionness": float(det["actionness"]),
                "tubelet_attention": float(det.get("tubelet_attention", 1.0)),
                "tubelet_quality": float(det.get("tubelet_quality", 1.0)),
                "tubelet_rank": float(det.get("tubelet_rank", 1.0)),
                "tubelet_stability": float(det.get("tubelet_stability", 1.0)),
                "neighbor_support": float(det.get("neighbor_support", 0.0)),
                "uncertainty": float(det.get("uncertainty", 0.0)),
            }
        ],
    }


def merge_tracks(track_a: dict, track_b: dict) -> dict:
    merged_count = int(track_a["count"]) + int(track_b["count"])
    merged_embedding = (
        np.asarray(track_a["embedding"], dtype=np.float32) * float(track_a["count"])
        + np.asarray(track_b["embedding"], dtype=np.float32) * float(track_b["count"])
    )
    return {
        "label": track_a["label"],
        "label_idx": track_a["label_idx"],
        "score": (float(track_a["score_sum"]) + float(track_b["score_sum"])) / max(merged_count, 1),
        "score_sum": float(track_a["score_sum"]) + float(track_b["score_sum"]),
        "tubelet_rank": (float(track_a["tubelet_rank_sum"]) + float(track_b["tubelet_rank_sum"])) / max(merged_count, 1),
        "tubelet_rank_sum": float(track_a["tubelet_rank_sum"]) + float(track_b["tubelet_rank_sum"]),
        "actionness": (float(track_a["actionness_sum"]) + float(track_b["actionness_sum"])) / max(merged_count, 1),
        "actionness_sum": float(track_a["actionness_sum"]) + float(track_b["actionness_sum"]),
        "top_class_score": (float(track_a["top_class_score_sum"]) + float(track_b["top_class_score_sum"])) / max(merged_count, 1),
        "top_class_score_sum": float(track_a["top_class_score_sum"]) + float(track_b["top_class_score_sum"]),
        "tubelet_attention": (float(track_a["tubelet_attention_sum"]) + float(track_b["tubelet_attention_sum"])) / max(merged_count, 1),
        "tubelet_attention_sum": float(track_a["tubelet_attention_sum"]) + float(track_b["tubelet_attention_sum"]),
        "tubelet_quality": (float(track_a["tubelet_quality_sum"]) + float(track_b["tubelet_quality_sum"])) / max(merged_count, 1),
        "tubelet_quality_sum": float(track_a["tubelet_quality_sum"]) + float(track_b["tubelet_quality_sum"]),
        "tubelet_stability": (float(track_a["tubelet_stability_sum"]) + float(track_b["tubelet_stability_sum"])) / max(merged_count, 1),
        "tubelet_stability_sum": float(track_a["tubelet_stability_sum"]) + float(track_b["tubelet_stability_sum"]),
        "uncertainty": (float(track_a["uncertainty_sum"]) + float(track_b["uncertainty_sum"])) / max(merged_count, 1),
        "uncertainty_sum": float(track_a["uncertainty_sum"]) + float(track_b["uncertainty_sum"]),
        "count": merged_count,
        "embedding": merged_embedding / max(float(np.linalg.norm(merged_embedding)), 1e-8),
        "tube": merge_tubes(track_a["tube"], track_b["tube"]),
        "start_frame": min(int(track_a["start_frame"]), int(track_b["start_frame"])),
        "end_frame": max(int(track_a["end_frame"]), int(track_b["end_frame"])),
        "last_window_start": max(int(track_a.get("last_window_start", -1)), int(track_b.get("last_window_start", -1))),
        "missed_windows": 0,
        "segments": sorted(
            list(track_a.get("segments", [])) + list(track_b.get("segments", [])),
            key=lambda seg: (
                int(seg.get("window_start", int(seg.get("start_frame", 0)) - 1)),
                int(seg.get("start_frame", 0)),
                int(seg.get("tubelet_idx", -1)),
            ),
        ),
    }


def track_first_window_start(track: dict) -> int:
    segments = track.get("segments", [])
    if segments:
        return min(int(seg.get("window_start", int(seg.get("start_frame", 0)) - 1)) for seg in segments)
    return int(track.get("start_frame", 0)) - 1


def track_last_window_start(track: dict) -> int:
    segments = track.get("segments", [])
    if segments:
        return max(int(seg.get("window_start", int(seg.get("start_frame", 0)) - 1)) for seg in segments)
    return int(track.get("last_window_start", int(track.get("end_frame", 0)) - 1))


def should_suppress_new_track(
    det: dict,
    existing_tracks: Sequence[dict],
    max_gap_windows: int,
    min_edge_iou: float,
    min_app: float,
    min_track_count: int,
) -> bool:
    if max_gap_windows <= 0 or (min_edge_iou <= 0.0 and min_app <= 0.0):
        return False
    for track in existing_tracks:
        if int(track.get("count", 1)) < int(min_track_count):
            continue
        window_gap = int(det.get("window_start", int(det["start_frame"]) - 1)) - track_last_window_start(track) - 1
        if window_gap < 0 or window_gap > int(max_gap_windows):
            continue
        edge_iou = frame_iou(tube_last_box(track).tolist(), np.asarray(det["tube"][0][1:5], dtype=np.float32).tolist())
        app = cosine_similarity_np(track["embedding"], det["embedding"])
        if edge_iou >= float(min_edge_iou) and app >= float(min_app):
            return True
    return False


def stitch_tracks_by_identity(
    label_tracks: List[dict],
    max_gap_windows: int,
    min_edge_iou: float,
    min_app: float,
    min_track_count: int,
) -> List[dict]:
    if max_gap_windows <= 0 or len(label_tracks) < 2:
        return label_tracks

    working = sorted(
        label_tracks,
        key=lambda track: (track_first_window_start(track), int(track.get("start_frame", 0)), -float(track.get("score", 0.0))),
    )
    changed = True
    while changed:
        changed = False
        best_pair = None
        best_pair_score = None
        for i in range(len(working)):
            track_a = working[i]
            if int(track_a.get("count", 1)) < int(min_track_count):
                continue
            for j in range(i + 1, len(working)):
                track_b = working[j]
                if track_a["label"] != track_b["label"]:
                    continue
                if int(track_b.get("count", 1)) < int(min_track_count):
                    continue
                window_gap = track_first_window_start(track_b) - track_last_window_start(track_a) - 1
                if window_gap < 0 or window_gap > int(max_gap_windows):
                    continue
                edge_iou = frame_iou(tube_last_box(track_a).tolist(), np.asarray(track_b["tube"][0][1:5], dtype=np.float32).tolist())
                if edge_iou < float(min_edge_iou):
                    continue
                app = cosine_similarity_np(track_a["embedding"], track_b["embedding"])
                if app < float(min_app):
                    continue
                pair_score = (float(edge_iou), float(app), -float(window_gap), float(track_a.get("score", 0.0)) + float(track_b.get("score", 0.0)))
                if best_pair_score is None or pair_score > best_pair_score:
                    best_pair = (i, j)
                    best_pair_score = pair_score
        if best_pair is None:
            break
        i, j = best_pair
        merged = merge_tracks(working[i], working[j])
        next_working = []
        for idx, track in enumerate(working):
            if idx not in {i, j}:
                next_working.append(track)
        next_working.append(merged)
        working = sorted(
            next_working,
            key=lambda track: (track_first_window_start(track), int(track.get("start_frame", 0)), -float(track.get("score", 0.0))),
        )
        changed = True
    return working


def final_link_by_segments(
    window_candidates: List[Tuple[int, List[dict]]],
    dataset: str,
    link_score_thresh: float,
    topk_per_class: int,
    max_final_tubes_per_video: int,
    score_thresh: float,
    actionness_thresh: float,
    topk_per_window_class: int,
    window_class_topk_adaptive_mode: str,
    window_class_topk_hard_extra: int,
    tubelet_nms_iou: float,
    final_tube_nms_iou: float,
    final_tube_soft_nms_sigma: float,
    final_tube_soft_nms_min_score: float,
    final_rescore_length_weight: float,
    final_rescore_stability_weight: float,
    final_rescore_uncertainty_weight: float,
    final_score_agg: str,
    final_score_topk: int,
    final_bad_actionness_thresh: float,
    final_bad_uncertainty_thresh: float,
    final_bad_quality_penalty: float,
    min_final_tube_len: int,
    min_track_count: int,
    final_link_max_gap: int,
    final_link_mode: str,
    final_link_branch_topk: int,
    final_link_beam_per_class: int,
    link_score_source: str,
    link_rank_local_weight: float,
    link_actionness_local_weight: float,
    link_rank_consistency_weight: float,
    final_link_continuation_bonus: float,
    final_link_continuation_cap: int,
    final_link_gap_penalty_exp: float,
    final_link_gap_min_app: float,
    final_link_gap_min_mot: float,
    final_link_spawn_suppress_max_gap: int,
    final_link_spawn_suppress_min_iou: float,
    final_link_spawn_suppress_min_app: float,
    final_link_spawn_suppress_min_track_count: int,
    final_track_stitch_max_gap: int,
    final_track_stitch_min_iou: float,
    final_track_stitch_min_app: float,
    final_track_stitch_min_track_count: int,
    gamma: float,
    alpha_beta1: float,
    alpha_beta2: float,
    alpha_bias: float,
    paper_architecture: bool = False,
    final_link_min_motion_iou: float = 0.0,
) -> List[dict]:
    tracks: List[dict] = []
    finished: List[dict] = []
    if paper_architecture:
        link_score_thresh = float("-inf")
    max_gap = max(0, int(final_link_max_gap))
    link_mode = str(final_link_mode).lower()
    branch_topk = max(1, int(final_link_branch_topk))
    beam_per_class = max(0, int(final_link_beam_per_class))

    def defer_or_finish(track: dict):
        missed = int(track.get("missed_windows", 0)) + 1
        updated = dict(track)
        updated["missed_windows"] = missed
        if missed <= max_gap:
            return updated
        finished.append(track)
        return None

    def prune_active_tracks(active_tracks: List[dict]) -> List[dict]:
        if beam_per_class <= 0 or not active_tracks:
            return active_tracks
        grouped = {}
        for track in active_tracks:
            grouped.setdefault(track["label"], []).append(track)

        pruned = []
        for label in sorted(grouped.keys()):
            label_tracks = sorted(
                grouped[label],
                key=lambda item: (
                    float(item.get("score", 0.0)) * (float(item.get("count", 1)) ** 0.5),
                    float(item.get("score", 0.0)),
                    int(item.get("count", 1)),
                ),
                reverse=True,
            )
            pruned.extend(label_tracks[:beam_per_class])
        return pruned

    ordered_windows = sorted(window_candidates, key=lambda item: item[0])
    for _, detections in ordered_windows:
        valid_local = []
        for det in detections:
            if float(det.get("actionness", 0.0)) < actionness_thresh:
                continue
            if float(det.get("top_class_score", 0.0)) < score_thresh:
                continue
            valid_local.append(det)

        if not paper_architecture:
            valid_local = prune_class_candidates_per_window_adaptive(
                valid_local,
                dataset,
                int(topk_per_window_class),
                float(tubelet_nms_iou),
                str(window_class_topk_adaptive_mode),
                int(window_class_topk_hard_extra),
            )
        if not valid_local:
            next_tracks = []
            for track in tracks:
                deferred = defer_or_finish(track)
                if deferred is not None:
                    next_tracks.append(deferred)
            tracks = next_tracks
            continue

        if not tracks:
            for det in valid_local:
                tracks.append(init_track_from_detection(det))
            tracks = prune_active_tracks(tracks)
            continue

        remaining_tracks = []
        all_labels = sorted({track["label"] for track in tracks} | {det["label"] for det in valid_local})
        next_tracks = []

        for label in all_labels:
            label_tracks = [(idx, track) for idx, track in enumerate(tracks) if track["label"] == label]
            label_local = [(idx, det) for idx, det in enumerate(valid_local) if det["label"] == label]
            current_label_tracks = [track for _, track in label_tracks]

            if not label_tracks:
                for _, det in label_local:
                    next_tracks.append(init_track_from_detection(det))
                continue

            if not label_local:
                for _, track in label_tracks:
                    deferred = defer_or_finish(track)
                    if deferred is not None:
                        remaining_tracks.append(deferred)
                continue

            if link_mode == "beam":
                matched_local = set()
                label_next_tracks = []
                for _, track in label_tracks:
                    link_candidates = []
                    for local_global_idx, det in label_local:
                        link_score = compute_segment_link_score(
                            track,
                            det,
                            gamma,
                            alpha_beta1,
                            alpha_beta2,
                            alpha_bias,
                            link_score_source,
                            link_rank_local_weight,
                            link_actionness_local_weight,
                            link_rank_consistency_weight,
                            final_link_continuation_bonus,
                            final_link_continuation_cap,
                            final_link_gap_penalty_exp,
                            final_link_gap_min_app,
                            final_link_gap_min_mot,
                        )
                        if link_score >= float(link_score_thresh):
                            link_candidates.append((link_score, local_global_idx, det))

                    if not link_candidates:
                        deferred = defer_or_finish(track)
                        if deferred is not None:
                            remaining_tracks.append(deferred)
                        continue

                    link_candidates.sort(key=lambda item: item[0], reverse=True)
                    for _, local_global_idx, det in link_candidates[:branch_topk]:
                        matched_local.add(local_global_idx)
                        merged_track = merge_track_with_detection(track, det)
                        next_tracks.append(merged_track)
                        label_next_tracks.append(merged_track)

                for local_global_idx, det in label_local:
                    if local_global_idx not in matched_local:
                        if not should_suppress_new_track(
                            det,
                            current_label_tracks + label_next_tracks,
                            int(final_link_spawn_suppress_max_gap),
                            float(final_link_spawn_suppress_min_iou),
                            float(final_link_spawn_suppress_min_app),
                            int(final_link_spawn_suppress_min_track_count),
                        ):
                            next_tracks.append(init_track_from_detection(det))
                continue

            if (link_score_source == "classact" and max_gap == 0 and beam_per_class <= 0
                    and link_actionness_local_weight == 0.0
                    and link_rank_consistency_weight == 0.0
                    and final_link_continuation_bonus == 0.0):
                score_matrix = paper_link_score_matrix(
                    [track for _, track in label_tracks], [det for _, det in label_local],
                    gamma, alpha_beta1, alpha_beta2, alpha_bias,
                )
            else:
                score_matrix = np.zeros((len(label_tracks), len(label_local)), dtype=np.float32)
                for i, (_, track) in enumerate(label_tracks):
                    for j, (_, det) in enumerate(label_local):
                        score_matrix[i, j] = compute_segment_link_score(
                            track,
                            det,
                            gamma,
                            alpha_beta1,
                            alpha_beta2,
                            alpha_bias,
                            link_score_source,
                            link_rank_local_weight,
                            link_actionness_local_weight,
                            link_rank_consistency_weight,
                            final_link_continuation_bonus,
                            final_link_continuation_cap,
                            final_link_gap_penalty_exp,
                            final_link_gap_min_app,
                            final_link_gap_min_mot,
                        )

            if final_link_min_motion_iou > 0.0:
                histories = [
                    (tube_last_box(track["tube"]), tube_prev_box(track["tube"]), tube_prev_prev_box(track["tube"]))
                    for _, track in label_tracks
                ]
                motion = pairwise_motion_iou(histories, [det for _, det in label_local], gamma)
                assignment = gated_hungarian_match(score_matrix, motion, final_link_min_motion_iou)
            else:
                assignment = hungarian_match_np(score_matrix)
            matched_local = set()
            for i, col in enumerate(assignment.tolist()):
                _, track = label_tracks[i]
                if col < 0:
                    deferred = defer_or_finish(track)
                    if deferred is not None:
                        remaining_tracks.append(deferred)
                    continue
                local_global_idx, det = label_local[col]
                if score_matrix[i, col] < float(link_score_thresh):
                    deferred = defer_or_finish(track)
                    if deferred is not None:
                        remaining_tracks.append(deferred)
                    continue
                matched_local.add(local_global_idx)
                next_tracks.append(merge_track_with_detection(track, det))

            for local_global_idx, det in label_local:
                if local_global_idx not in matched_local:
                    if not should_suppress_new_track(
                        det,
                        current_label_tracks + [track for track in next_tracks if track["label"] == label],
                        int(final_link_spawn_suppress_max_gap),
                        float(final_link_spawn_suppress_min_iou),
                        float(final_link_spawn_suppress_min_app),
                        int(final_link_spawn_suppress_min_track_count),
                    ):
                        next_tracks.append(init_track_from_detection(det))

        finished.extend(remaining_tracks)
        tracks = prune_active_tracks(next_tracks)

    finished.extend(tracks)
    grouped = {}
    for track in finished:
        grouped.setdefault(track["label"], []).append(track)

    final_detections = []
    for label, label_tracks in grouped.items():
        label_tracks = stitch_tracks_by_identity(
            label_tracks,
            int(final_track_stitch_max_gap),
            float(final_track_stitch_min_iou),
            float(final_track_stitch_min_app),
            int(final_track_stitch_min_track_count),
        )
        for track in label_tracks:
            track["bad_quality_factor"] = apply_final_bad_quality_penalty(
                track,
                float(final_bad_actionness_thresh),
                float(final_bad_uncertainty_thresh),
                float(final_bad_quality_penalty),
            )
        if paper_architecture:
            label_tracks = paper_tube_nms(label_tracks, float(final_tube_nms_iou))
        else:
            label_tracks = prune_final_tracks_per_class(
                label_tracks, int(topk_per_class), float(final_tube_nms_iou),
                float(final_tube_soft_nms_sigma), float(final_tube_soft_nms_min_score),
            )
        for track in label_tracks:
            if int(len(track["tube"])) < int(min_final_tube_len):
                continue
            if int(track["count"]) < int(min_track_count):
                continue
            rescored_score, rescore_terms = compute_final_track_rescore(
                track,
                float(final_rescore_length_weight),
                float(final_rescore_stability_weight),
                float(final_rescore_uncertainty_weight),
                str(final_score_agg),
                int(final_score_topk),
            )
            final_detections.append({
                "label": label,
                "label_idx": int(track["label_idx"]),
                "score": float(rescored_score),
                "base_score": float(rescore_terms["base_score"]),
                "length_factor": float(rescore_terms["length_factor"]),
                "stability_factor": float(rescore_terms["stability_factor"]),
                "uncertainty_factor": float(rescore_terms["uncertainty_factor"]),
                "bad_quality_factor": float(track.get("bad_quality_factor", 1.0)),
                "actionness": float(track["actionness"]),
                "top_class_score": float(track["top_class_score"]),
                "tubelet_attention": float(track["tubelet_attention"]),
                "tubelet_quality": float(track.get("tubelet_quality", 1.0)),
                "tubelet_rank": float(track.get("tubelet_rank", 1.0)),
                "tubelet_stability": float(track["tubelet_stability"]),
                "neighbor_support": float(
                    sum(float(seg.get("neighbor_support", 0.0)) for seg in track["segments"]) / max(len(track["segments"]), 1)
                ),
                "uncertainty": float(track["uncertainty"]),
                "track_count": int(track["count"]),
                "start_frame": int(track["start_frame"]),
                "end_frame": int(track["end_frame"]),
                "segments": deepcopy(track["segments"]),
                "tube": track["tube"],
            })
    if int(max_final_tubes_per_video) > 0:
        final_detections = sorted(final_detections, key=lambda item: item["score"], reverse=True)[: int(max_final_tubes_per_video)]
    return final_detections


def load_video_names(data_root: str, mode: str) -> List[str]:
    splits = ["train", "test"] if mode == "both" else [mode]
    names = []
    for split in splits:
        split_file = os.path.join(data_root, f"{split}.txt")
        if not os.path.exists(split_file):
            continue
        with open(split_file, "r", encoding="utf-8") as file:
            names.extend([line.strip().split()[3].replace("\\", "/") for line in file if len(line.strip().split()) >= 4])
    return names


def shard_list(items: List[str], rank: int, world_size: int) -> List[str]:
    return items[rank::world_size]


def partial_output_path(output_file: str, rank: int) -> str:
    base, ext = os.path.splitext(output_file)
    if not ext:
        ext = ".pkl"
    return f"{base}.rank{rank}{ext}"


def list_pickle_part_paths(path: str) -> List[str]:
    return sorted(glob(f"{path}.part*.pkl"))


def resolve_candidate_cache_load_path(cache_path: str, rank: int, world_size: int) -> str:
    if cache_path and (os.path.exists(cache_path) or list_pickle_part_paths(cache_path)):
        return cache_path
    if world_size > 1:
        rank_path = partial_output_path(cache_path, rank)
        if os.path.exists(rank_path) or list_pickle_part_paths(rank_path):
            return rank_path
    return cache_path


def save_pickle_part(path: str, payload, part_idx: int) -> str:
    part_path = f"{path}.part{part_idx:05d}.pkl"
    os.makedirs(os.path.dirname(os.path.abspath(part_path)), exist_ok=True)
    with open(part_path, "wb") as file:
        pickle.dump(payload, file)
    return part_path


def merge_partial_pickles(output_file: str, world_size: int):
    merged = {}
    for rank in range(world_size):
        path = partial_output_path(output_file, rank)
        if not os.path.exists(path) and not list_pickle_part_paths(path):
            continue
        merged.update(load_pickle(path))
        if os.path.exists(path):
            os.remove(path)
        for part_path in list_pickle_part_paths(path):
            os.remove(part_path)
    os.makedirs(os.path.dirname(os.path.abspath(output_file)), exist_ok=True)
    with open(output_file, "wb") as file:
        pickle.dump(merged, file)
    return len(merged)


def load_pickle(path: str):
    if not os.path.exists(path):
        part_paths = list_pickle_part_paths(path)
        if part_paths:
            merged = {}
            for part_path in part_paths:
                with open(part_path, "rb") as file:
                    merged.update(pickle.load(file))
            return merged
    with open(path, "rb") as file:
        return pickle.load(file)


def save_pickle(path: str, payload):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "wb") as file:
        pickle.dump(payload, file)


def compress_window_candidates_for_cache(
    window_candidates: List[Tuple[int, List[dict]]],
    dataset: str,
    topk_per_window_class: int,
    tubelet_nms_iou: float,
    adaptive_mode: str,
    hard_extra: int,
) -> List[Tuple[int, List[dict]]]:
    compressed = []
    for window_start, detections in window_candidates:
        pruned_detections = prune_class_candidates_per_window_adaptive(
            detections,
            dataset,
            int(topk_per_window_class),
            float(tubelet_nms_iou),
            adaptive_mode,
            int(hard_extra),
        )
        slim_detections = []
        for det in pruned_detections:
            slim_det = {
                "score": float(det["score"]),
                "base_score": float(det.get("base_score", det["score"])),
                "label": det["label"],
                "label_idx": int(det["label_idx"]),
                "actionness": float(det["actionness"]),
                "top_class_score": float(det["top_class_score"]),
                "tubelet_attention": float(det.get("tubelet_attention", 1.0)),
                "tubelet_quality": float(det.get("tubelet_quality", 1.0)),
                "tubelet_rank": float(det.get("tubelet_rank", 1.0)),
                "tubelet_stability": float(det.get("tubelet_stability", 1.0)),
                "neighbor_support": float(det.get("neighbor_support", 0.0)),
                "uncertainty": float(det.get("uncertainty", 0.0)),
                "window_start": int(det.get("window_start", int(det["start_frame"]) - 1)),
                "tubelet_idx": int(det.get("tubelet_idx", -1)),
                "start_frame": int(det["start_frame"]),
                "end_frame": int(det["end_frame"]),
                "embedding": np.asarray(det["embedding"], dtype=np.float16),
                "tube": np.asarray(det["tube"], dtype=np.float16),
            }
            if "video_class_prior_label" in det:
                slim_det["video_class_prior_label"] = det["video_class_prior_label"]
            if "video_class_prior_mode" in det:
                slim_det["video_class_prior_mode"] = det["video_class_prior_mode"]
            if "video_class_prior_support" in det:
                slim_det["video_class_prior_support"] = float(det["video_class_prior_support"])
            if "video_class_prior_scale" in det:
                slim_det["video_class_prior_scale"] = float(det["video_class_prior_scale"])
            if "score_before_video_class_prior" in det:
                slim_det["score_before_video_class_prior"] = float(det["score_before_video_class_prior"])
            slim_detections.append(slim_det)
        compressed.append((int(window_start), slim_detections))
    return compressed


def main():
    parser = argparse.ArgumentParser(description="Run Stage 2 inference, final linking, and export action tubes.")
    parser.add_argument("--dataset", default="ucf24", choices=["ucf24", "jhmdb"], type=str)
    parser.add_argument("--data_root", required=True, type=str)
    parser.add_argument("--mode", default="both", choices=["train", "test", "both"], type=str)
    parser.add_argument("--d_type", default="rgb", choices=["rgb", "flow", "twostream"], type=str)
    parser.add_argument("--spatial_ckpt", required=True, type=str)
    parser.add_argument("--motion_ckpt", default="data/ckpts/motion_cnn.pth.tar", type=str)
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
    parser.add_argument("--attention_quality_power", default=0.0, type=float)
    parser.add_argument(
        "--stage2_temporal_mode",
        default="legacy",
        choices=["legacy", "temporal_conv"],
        type=str,
        help="Optional Stage-2 temporal modeling branch. Keep 'legacy' for exact reproduction of old checkpoints.",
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
        help="Tubelet pooling used by the optional temporal branch.",
    )
    parser.add_argument(
        "--rank_attention_weight",
        default=0.0,
        type=float,
        help="Blend the learned tubelet-rank score into Stage-2 attention aggregation at inference.",
    )
    parser.add_argument(
        "--scale_refine_affect_features",
        default=0,
        type=int,
        help="Use the scale-refine feature-warp path for checkpoints trained with it.",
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
    parser.add_argument("--stage2_ckpt", required=True, type=str)
    parser.add_argument("--tubelet_dir", required=True, type=str)
    parser.add_argument("--output_file", default="./detection_results/final_tubes.pkl", type=str)
    parser.add_argument(
        "--cache_window_candidates",
        default="",
        type=str,
        help="Optional pickle path to save scored per-window candidates before final linking.",
    )
    parser.add_argument(
        "--use_window_candidates_cache",
        default="",
        type=str,
        help="Optional pickle path to reuse scored per-window candidates and skip backbone/Stage-2 forward.",
    )
    parser.add_argument(
        "--skip_cache_merge",
        default=0,
        type=int,
        help="Keep per-rank cache shards on disk and skip merging them into a single pickle.",
    )
    parser.add_argument(
        "--cache_flush_every",
        default=0,
        type=int,
        help="Flush cached window candidates to per-rank part files every N videos instead of keeping them all in RAM.",
    )
    parser.add_argument("--n_frame", default=6, type=int)
    parser.add_argument("--paper-architecture", action="store_true")
    parser.add_argument("--stabilize-paper-heads", action="store_true")
    parser.add_argument("--paper-attention", action="store_true", help="Use the attention in paper Eq. 22 without quality reweighting.")
    parser.add_argument(
        "--align-proposal-indices", action="store_true",
        help="Use the same valid-proposal indexing as the tubelet generator.",
    )
    parser.add_argument("--score_thresh", default=0.2, type=float)
    parser.add_argument("--gamma", default=0.3, type=float)
    parser.add_argument("--alpha_beta1", default=2.0, type=float)
    parser.add_argument("--alpha_beta2", default=2.0, type=float)
    parser.add_argument("--alpha_bias", default=-1.0, type=float)
    parser.add_argument(
        "--actionness_thresh",
        default=0.5,
        type=float,
        help="Require a minimum actionness before a tubelet can become a final action tube candidate.",
    )
    parser.add_argument("--link_iou_thresh", default=0.3, type=float)
    parser.add_argument("--final-link-min-motion-iou", default=0.0, type=float,
                        help="Minimum predicted-box IoU for final Hungarian links. Zero keeps legacy matching.")
    parser.add_argument(
        "--final_link_max_gap",
        default=0,
        type=int,
        help="Allow an active final track to survive this many unmatched windows before finishing. 0 keeps legacy behavior.",
    )
    parser.add_argument(
        "--final_link_mode",
        default="hungarian",
        choices=["hungarian", "beam"],
        type=str,
        help="Final segment linking mode. 'hungarian' keeps one-to-one legacy matching; 'beam' keeps multiple continuations.",
    )
    parser.add_argument(
        "--final_link_branch_topk",
        default=1,
        type=int,
        help="When final_link_mode=beam, keep this many linked children per active track.",
    )
    parser.add_argument(
        "--final_link_beam_per_class",
        default=0,
        type=int,
        help="When final_link_mode=beam, keep at most this many active tracks per class after each window. 0 disables pruning.",
    )
    parser.add_argument(
        "--link_score_source",
        default="class",
        choices=["class", "score", "quality", "classact", "rank", "rankmix"],
        type=str,
        help=(
            "Confidence term used inside segment linking. "
            "'class' keeps legacy behavior; 'classact' lets class confidence stay dominant while actionness and "
            "rank-consistency provide gentle guidance; 'score' uses full local score; "
            "'rank' uses the learned tubelet-rank score; 'rankmix' blends class confidence and tubelet rank."
        ),
    )
    parser.add_argument(
        "--link_rank_local_weight",
        default=0.5,
        type=float,
        help="For link_score_source=rankmix, blend weight for local tubelet-rank vs class confidence.",
    )
    parser.add_argument(
        "--link_actionness_local_weight",
        default=0.5,
        type=float,
        help="For link_score_source=classact, blend weight for local actionness vs class confidence.",
    )
    parser.add_argument(
        "--link_rank_consistency_weight",
        default=2.0,
        type=float,
        help="For rank-aware linking, penalize large rank mismatch between an active track and a candidate segment.",
    )
    parser.add_argument(
        "--final_link_continuation_bonus",
        default=0.0,
        type=float,
        help="Optional multiplicative bonus for extending already-long active tracks. 0 keeps legacy behavior.",
    )
    parser.add_argument(
        "--final_link_continuation_cap",
        default=8,
        type=int,
        help="Saturation scale for the continuation bonus. Larger values make the bonus ramp more slowly.",
    )
    parser.add_argument(
        "--final_link_gap_penalty_exp",
        default=0.0,
        type=float,
        help="Exponential penalty applied when a track has already skipped windows before reconnecting.",
    )
    parser.add_argument(
        "--final_link_gap_min_app",
        default=0.0,
        type=float,
        help="Minimum appearance similarity required before reconnecting a track that already has a temporal gap.",
    )
    parser.add_argument(
        "--final_link_gap_min_mot",
        default=0.0,
        type=float,
        help="Minimum motion IoU required before reconnecting a track that already has a temporal gap.",
    )
    parser.add_argument(
        "--final_link_spawn_suppress_max_gap",
        default=0,
        type=int,
        help="Suppress spawning a new same-class track when it looks like a near-duplicate continuation of an existing track within this many skipped windows.",
    )
    parser.add_argument(
        "--final_link_spawn_suppress_min_iou",
        default=0.0,
        type=float,
        help="Minimum edge IoU needed before suppressing a duplicate new-track spawn.",
    )
    parser.add_argument(
        "--final_link_spawn_suppress_min_app",
        default=0.0,
        type=float,
        help="Minimum appearance similarity needed before suppressing a duplicate new-track spawn.",
    )
    parser.add_argument(
        "--final_link_spawn_suppress_min_track_count",
        default=1,
        type=int,
        help="Only suppress duplicate new-track spawns when the existing track is at least this long.",
    )
    parser.add_argument(
        "--final_track_stitch_max_gap",
        default=0,
        type=int,
        help="Optionally merge same-class final track fragments before class-wise pruning when their segment-window gap is small.",
    )
    parser.add_argument(
        "--final_track_stitch_min_iou",
        default=0.0,
        type=float,
        help="Minimum end-to-start edge IoU required for optional same-class final-track stitching.",
    )
    parser.add_argument(
        "--final_track_stitch_min_app",
        default=0.0,
        type=float,
        help="Minimum appearance similarity required for optional same-class final-track stitching.",
    )
    parser.add_argument(
        "--final_track_stitch_min_track_count",
        default=1,
        type=int,
        help="Only stitch track fragments when both tracks are at least this long.",
    )
    parser.add_argument("--topk_per_class", default=20, type=int)
    parser.add_argument(
        "--max_final_tubes_per_video",
        default=0,
        type=int,
        help="Keep at most this many final tubes per video after all class-wise filtering. Set 0 to disable.",
    )
    parser.add_argument("--topk_classes_per_tubelet", default=1, type=int)
    parser.add_argument(
        "--topk_per_window_class",
        default=3,
        type=int,
        help="Keep at most this many candidates per window for each class before final linking.",
    )
    parser.add_argument(
        "--window_class_topk_adaptive_mode",
        default="none",
        choices=["none", "ucf_hard"],
        type=str,
        help="Optionally allow more local candidates for selected hard classes. Default keeps legacy behavior.",
    )
    parser.add_argument(
        "--window_class_topk_hard_extra",
        default=0,
        type=int,
        help="Extra local candidates kept for hard classes when --window_class_topk_adaptive_mode is enabled.",
    )
    parser.add_argument(
        "--tubelet_nms_iou",
        default=0.0,
        type=float,
        help="Suppress highly overlapping tubelets within each window/class before final linking. Set 0 to disable.",
    )
    parser.add_argument(
        "--final_tube_nms_iou",
        default=0.0,
        type=float,
        help="Suppress highly overlapping final tubes within each class after segment linking. Set 0 to disable.",
    )
    parser.add_argument(
        "--final_tube_soft_nms_sigma",
        default=0.0,
        type=float,
        help="Apply Gaussian Soft-NMS to final tubes within each class. Set 0 to disable.",
    )
    parser.add_argument(
        "--final_tube_soft_nms_min_score",
        default=0.0,
        type=float,
        help="Discard final tubes after Soft-NMS if their decayed score falls below this value.",
    )
    parser.add_argument(
        "--final_rescore_length_weight",
        default=0.0,
        type=float,
        help="Class-agnostic final re-score weight that mildly rewards longer linked tracks. 0 disables it.",
    )
    parser.add_argument(
        "--final_rescore_stability_weight",
        default=0.0,
        type=float,
        help="Class-agnostic final re-score weight that rewards higher tubelet stability. 0 disables it.",
    )
    parser.add_argument(
        "--final_rescore_uncertainty_weight",
        default=0.0,
        type=float,
        help="Class-agnostic final re-score weight that penalizes higher uncertainty. 0 disables it.",
    )
    parser.add_argument(
        "--final_score_agg",
        default="mean",
        choices=["mean", "max", "topk_mean", "mean_max"],
        type=str,
        help="How to aggregate segment scores into the final tube score before optional rescore terms.",
    )
    parser.add_argument(
        "--final_score_topk",
        default=4,
        type=int,
        help="Number of highest-scoring segments used when --final_score_agg=topk_mean.",
    )
    parser.add_argument(
        "--final_bad_actionness_thresh",
        default=0.0,
        type=float,
        help="Before final tube NMS, penalize tracks whose mean actionness is at or below this threshold. 0 disables this side.",
    )
    parser.add_argument(
        "--final_bad_uncertainty_thresh",
        default=0.0,
        type=float,
        help="Before final tube NMS, penalize tracks whose mean uncertainty is at or above this threshold. 0 disables this side.",
    )
    parser.add_argument(
        "--final_bad_quality_penalty",
        default=1.0,
        type=float,
        help="Multiplicative score factor for low-actionness/high-uncertainty final tracks before NMS. 1 disables it.",
    )
    parser.add_argument(
        "--min_final_tube_len",
        default=0,
        type=int,
        help="Discard final tubes shorter than this many frames. Set 0 to disable.",
    )
    parser.add_argument(
        "--min_track_count",
        default=0,
        type=int,
        help="Discard final tubes built from fewer than this many linked tubelet segments. Set 0 to disable.",
    )
    parser.add_argument("--max_videos", default=None, type=int)
    parser.add_argument("--log_dir", default="", type=str)
    parser.add_argument(
        "--backbone-batch-size",
        default=64,
        type=int,
        help="How many frames to encode per backbone forward when caching a video's feature map.",
    )
    parser.add_argument(
        "--roi_chunk_size",
        default=4096,
        type=int,
        help="How many ROIs to process per ROIAlign chunk during Stage 2 inference.",
    )
    parser.add_argument(
        "--disable-scale-refine",
        action="store_true",
        help="Export raw proposal boxes instead of applying the Stage 2 scale refinement head.",
    )
    parser.add_argument(
        "--tubelet-stability-weight",
        default=0.0,
        type=float,
        help="Blend local geometric stability into window-level tubelet ranking. 0 disables it.",
    )
    parser.add_argument(
        "--tubelet-attention-weight",
        default=1.0,
        type=float,
        help="Blend tubelet attention into window-level ranking. 1 keeps the original multiplicative use; smaller values weaken attention dominance.",
    )
    parser.add_argument(
        "--tubelet-quality-weight",
        default=0.0,
        type=float,
        help="Blend the learned tubelet-quality score into window-level ranking. 0 keeps old checkpoints unchanged.",
    )
    parser.add_argument(
        "--tubelet-rank-weight",
        default=0.0,
        type=float,
        help="Blend the explicit learned tubelet-rank score into window-level ranking. 0 keeps legacy behavior.",
    )
    parser.add_argument(
        "--tubelet-actionness-weight",
        default=0.0,
        type=float,
        help="Blend tubelet actionness into window-level ranking. 0 keeps legacy behavior; larger values suppress low-actionness false positives.",
    )
    parser.add_argument(
        "--tubelet-uncertainty-weight",
        default=0.0,
        type=float,
        help="Exponentially penalize uncertain tubelets during window-level ranking. 0 keeps legacy behavior.",
    )
    parser.add_argument(
        "--tubelet-class-conf-mode",
        default="prob",
        choices=["prob", "sigmoid", "prob_margin", "logit_margin"],
        type=str,
        help="Which class-confidence signal to use for local tubelet scoring and linking.",
    )
    parser.add_argument(
        "--neighbor-support-weight",
        default=0.0,
        type=float,
        help="Boost window-level tubelets that are more consistent with adjacent-window candidates. 0 disables it.",
    )
    parser.add_argument(
        "--video-class-prior-mode",
        default="none",
        choices=["none", "soft", "hard"],
        type=str,
        help="Assume each video is dominated by one action class. 'soft' down-weights non-primary classes; 'hard' drops them.",
    )
    parser.add_argument(
        "--video-class-prior-weight",
        default=0.2,
        type=float,
        help="In soft mode, multiply non-primary class scores by this factor. Smaller means stronger suppression.",
    )
    opt = parser.parse_args()
    if not 0 <= opt.final_link_min_motion_iou <= 1:
        parser.error("--final-link-min-motion-iou must be in [0, 1]")
    if opt.final_link_min_motion_iou and opt.final_link_mode != "hungarian":
        parser.error("--final-link-min-motion-iou requires Hungarian final linking")

    device = setup_distributed()
    rank = get_rank()
    world_size = get_world_size()
    class_names = get_class_names(opt.dataset)

    logger = None
    log_path = ""
    infer_config_path = ""
    try:
        total_start = time.perf_counter()
        log_dir = opt.log_dir if opt.log_dir else os.path.join(os.path.dirname(os.path.abspath(opt.output_file)), "logs")
        logger, log_path = setup_logger(log_dir, opt.dataset, opt.mode, rank)
        if is_main_process():
            infer_config_path = export_infer_config(opt, log_path, device, rank, world_size)
            logger.info("Saved infer config to: %s", infer_config_path)

        load_split_start = time.perf_counter()
        video_names = load_video_names(opt.data_root, opt.mode)
        if opt.max_videos is not None:
            video_names = video_names[: min(len(video_names), opt.max_videos)]
        load_split_duration = time.perf_counter() - load_split_start

        shard_start = time.perf_counter()
        local_videos = shard_list(video_names, rank, world_size)
        shard_duration = time.perf_counter() - shard_start
        use_candidate_cache = bool(opt.use_window_candidates_cache)
        candidate_cache_path = resolve_candidate_cache_load_path(opt.use_window_candidates_cache, rank, world_size)
        candidate_cache = load_pickle(candidate_cache_path) if use_candidate_cache else None
        if use_candidate_cache:
            logger.info(
                "phase=load_candidate_cache rank=%s cache_path=%s requested_path=%s",
                rank,
                candidate_cache_path,
                opt.use_window_candidates_cache,
            )

        backbone_start = time.perf_counter()
        if use_candidate_cache:
            backbone = None
        elif opt.d_type == "rgb":
            backbone_state = torch.load(opt.spatial_ckpt, map_location=device)
            backbone = resnet101(pretrained=True, channel=3).to(device)
            load_state_dict_flexible(backbone, backbone_state, "rgb_backbone", logger)
            backbone.eval()
        elif opt.d_type == "flow":
            backbone_state = torch.load(opt.motion_ckpt, map_location=device)
            backbone = resnet101(pretrained=True, channel=20).to(device)
            load_state_dict_flexible(backbone, backbone_state, "flow_backbone", logger)
            backbone.eval()
        else:
            rgb_state = torch.load(opt.spatial_ckpt, map_location=device)
            flow_state = torch.load(opt.motion_ckpt, map_location=device)
            rgb_backbone = resnet101(pretrained=True, channel=3).to(device)
            flow_backbone = resnet101(pretrained=True, channel=20).to(device)
            load_state_dict_flexible(rgb_backbone, rgb_state, "rgb_backbone", logger)
            load_state_dict_flexible(flow_backbone, flow_state, "flow_backbone", logger)
            rgb_backbone.eval()
            flow_backbone.eval()
            backbone = {"rgb": rgb_backbone, "flow": flow_backbone}
        backbone_duration = time.perf_counter() - backbone_start

        model_start = time.perf_counter()
        if use_candidate_cache:
            model = None
        else:
            stage2_state = torch.load(opt.stage2_ckpt, map_location=device)
            detector_input_channels = 4096 if opt.d_type == "twostream" else 2048
            detector_fusion_mode = opt.twostream_fusion if opt.d_type == "twostream" else "conv"
            if opt.paper_architecture:
                model = PaperStage2(len(class_names), stabilize_heads=opt.stabilize_paper_heads).to(device)
            else:
                model = DATdetector(
                    2,
                    len(class_names),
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
            load_state_dict_flexible(model, stage2_state, "stage2_detector", logger)
            model.eval()
        model_duration = time.perf_counter() - model_start

        local_results = {}
        local_window_candidates_cache = {}
        cache_flush_every = max(0, int(opt.cache_flush_every))
        cache_part_idx = 0
        flushed_cache_videos = 0
        inference_total = 0.0
        save_total = 0.0
        iterator_desc = f"LinkCache rank{rank}" if use_candidate_cache else f"Infer rank{rank}"
        iterator = tqdm(local_videos, desc=iterator_desc, leave=False) if is_main_process() else local_videos
        for video_name in iterator:
            video_start = time.perf_counter()
            if use_candidate_cache:
                if video_name not in candidate_cache:
                    continue
                window_candidates = candidate_cache[video_name]
            else:
                video_dir = os.path.join(opt.data_root, video_name)
                if not os.path.isdir(video_dir):
                    continue
                tubelet_path = os.path.join(opt.tubelet_dir, opt.dataset, os.path.dirname(video_name), f"{os.path.basename(video_name)}_tubelets.npz")
                if not os.path.exists(tubelet_path):
                    legacy_path = os.path.join(opt.tubelet_dir, opt.dataset, os.path.dirname(video_name), f"{os.path.basename(video_name)}_tubelets.npy")
                    tubelet_path = legacy_path
                if not os.path.exists(tubelet_path):
                    continue

                frame_ids, frame_tensors, roi_tensors = load_video_assets(
                    video_dir,
                    opt.d_type,
                    opt.flow_flat_mode,
                    opt.flow_norm_mode,
                    opt.align_proposal_indices,
                )
                if len(frame_ids) == 0:
                    continue
                video_feat_map = compute_video_feature_maps(backbone, frame_tensors, device, opt.backbone_batch_size)

                tubelet_file = np.load(tubelet_path, allow_pickle=False)
                if isinstance(tubelet_file, np.lib.npyio.NpzFile):
                    tubelet_windows = tubelet_file["tubelets"]
                    window_starts = tubelet_file["window_starts"] if "window_starts" in tubelet_file.files else np.arange(tubelet_windows.shape[0], dtype=np.int64)
                else:
                    tubelet_windows = tubelet_file
                    window_starts = np.arange(tubelet_windows.shape[0], dtype=np.int64)
                window_candidates = []
                for window_idx in range(tubelet_windows.shape[0]):
                    detections = score_window_tubelets(
                        model,
                        video_feat_map,
                        frame_ids,
                        roi_tensors,
                        int(window_starts[window_idx]),
                        tubelet_windows[window_idx],
                        class_names,
                        device,
                        opt.topk_classes_per_tubelet,
                        not opt.disable_scale_refine,
                        opt.actionness_thresh,
                        opt.roi_chunk_size,
                        opt.tubelet_stability_weight,
                        opt.tubelet_attention_weight,
                        opt.tubelet_quality_weight,
                        opt.tubelet_rank_weight,
                        opt.tubelet_actionness_weight,
                        opt.tubelet_uncertainty_weight,
                        opt.tubelet_class_conf_mode,
                        int(opt.scale_refine_reextract) != 0,
                        opt.scale_refine_strength,
                    )
                    window_candidates.append((int(window_starts[window_idx]), detections))

            if not (use_candidate_cache and cache_already_has_neighbor_support(window_candidates)):
                window_candidates = rerank_window_candidates_with_neighbor_support(
                    window_candidates,
                    opt.neighbor_support_weight,
                )
            if not (use_candidate_cache and cache_already_has_video_class_prior(window_candidates)):
                window_candidates = apply_video_class_prior(
                    window_candidates,
                    opt.video_class_prior_mode,
                    opt.video_class_prior_weight,
                )

            if opt.cache_window_candidates and not use_candidate_cache:
                window_candidates = compress_window_candidates_for_cache(
                    window_candidates,
                    opt.dataset,
                    opt.topk_per_window_class,
                    opt.tubelet_nms_iou,
                    opt.window_class_topk_adaptive_mode,
                    opt.window_class_topk_hard_extra,
                )
                local_window_candidates_cache[video_name] = window_candidates
                if cache_flush_every > 0 and len(local_window_candidates_cache) >= cache_flush_every:
                    rank_cache_output = partial_output_path(opt.cache_window_candidates, rank)
                    flush_start = time.perf_counter()
                    save_pickle_part(rank_cache_output, local_window_candidates_cache, cache_part_idx)
                    save_total += time.perf_counter() - flush_start
                    flushed_cache_videos += len(local_window_candidates_cache)
                    cache_part_idx += 1
                    local_window_candidates_cache.clear()
                    gc.collect()

            local_results[video_name] = final_link_by_segments(
                window_candidates,
                opt.dataset,
                opt.link_iou_thresh,
                opt.topk_per_class,
                opt.max_final_tubes_per_video,
                opt.score_thresh,
                opt.actionness_thresh,
                opt.topk_per_window_class,
                opt.window_class_topk_adaptive_mode,
                opt.window_class_topk_hard_extra,
                opt.tubelet_nms_iou,
                opt.final_tube_nms_iou,
                opt.final_tube_soft_nms_sigma,
                opt.final_tube_soft_nms_min_score,
                opt.final_rescore_length_weight,
                opt.final_rescore_stability_weight,
                opt.final_rescore_uncertainty_weight,
                opt.final_score_agg,
                opt.final_score_topk,
                opt.final_bad_actionness_thresh,
                opt.final_bad_uncertainty_thresh,
                opt.final_bad_quality_penalty,
                opt.min_final_tube_len,
                opt.min_track_count,
                opt.final_link_max_gap,
                opt.final_link_mode,
                opt.final_link_branch_topk,
                opt.final_link_beam_per_class,
                opt.link_score_source,
                opt.link_rank_local_weight,
                opt.link_actionness_local_weight,
                opt.link_rank_consistency_weight,
                opt.final_link_continuation_bonus,
                opt.final_link_continuation_cap,
                opt.final_link_gap_penalty_exp,
                opt.final_link_gap_min_app,
                opt.final_link_gap_min_mot,
                opt.final_link_spawn_suppress_max_gap,
                opt.final_link_spawn_suppress_min_iou,
                opt.final_link_spawn_suppress_min_app,
                opt.final_link_spawn_suppress_min_track_count,
                opt.final_track_stitch_max_gap,
                opt.final_track_stitch_min_iou,
                opt.final_track_stitch_min_app,
                opt.final_track_stitch_min_track_count,
                opt.gamma,
                opt.alpha_beta1,
                opt.alpha_beta2,
                opt.alpha_bias,
                paper_architecture=opt.paper_architecture,
                final_link_min_motion_iou=opt.final_link_min_motion_iou,
            )
            inference_total += time.perf_counter() - video_start

        if is_main_process() and hasattr(iterator, "close"):
            iterator.close()

        save_start = time.perf_counter()
        if opt.cache_window_candidates and not use_candidate_cache:
            rank_cache_output = partial_output_path(opt.cache_window_candidates, rank)
            if cache_flush_every > 0:
                if local_window_candidates_cache:
                    save_pickle_part(rank_cache_output, local_window_candidates_cache, cache_part_idx)
                    flushed_cache_videos += len(local_window_candidates_cache)
                    cache_part_idx += 1
                    local_window_candidates_cache.clear()
                    gc.collect()
                save_total += time.perf_counter() - save_start
            else:
                save_pickle(rank_cache_output, local_window_candidates_cache)
                save_total += time.perf_counter() - save_start
            if int(opt.skip_cache_merge) == 0:
                if is_dist_ready():
                    dist.barrier()
                if is_main_process():
                    merge_cache_start = time.perf_counter()
                    merge_partial_pickles(opt.cache_window_candidates, world_size)
                    logger.info(
                        "phase=window_candidate_cache_saved videos=%s cache_file=%s merge_time=%.4fs",
                        flushed_cache_videos if cache_flush_every > 0 else len(local_window_candidates_cache),
                        opt.cache_window_candidates,
                        time.perf_counter() - merge_cache_start,
                    )
            else:
                logger.info(
                    "phase=window_candidate_cache_sharded videos=%s rank_cache_file=%s requested_cache=%s part_count=%s",
                    flushed_cache_videos if cache_flush_every > 0 else len(local_window_candidates_cache),
                    rank_cache_output,
                    opt.cache_window_candidates,
                    cache_part_idx if cache_flush_every > 0 else 1,
                )
            save_start = time.perf_counter()

        rank_output = partial_output_path(opt.output_file, rank)
        os.makedirs(os.path.dirname(os.path.abspath(rank_output)), exist_ok=True)
        with open(rank_output, "wb") as file:
            pickle.dump(local_results, file)
        save_total += time.perf_counter() - save_start

        if is_dist_ready():
            dist.barrier()
        merge_duration = 0.0
        merged_count = 0
        if is_main_process():
            merge_start = time.perf_counter()
            merged_count = merge_partial_pickles(opt.output_file, world_size)
            merge_duration = time.perf_counter() - merge_start
        logger.info(
            "phase=infer_total_summary dataset=%s mode=%s local_videos=%s split_load=%.4fs shard=%.4fs load_backbone=%.4fs load_model=%.4fs infer=%.4fs save=%.4fs merge=%.4fs merged_videos=%s output_file=%s log_file=%s infer_config=%s total=%.4fs",
            opt.dataset,
            opt.mode,
            len(local_videos),
            load_split_duration,
            shard_duration,
            backbone_duration,
            model_duration,
            inference_total,
            save_total,
            merge_duration,
            merged_count,
            opt.output_file,
            log_path,
            infer_config_path,
            time.perf_counter() - total_start,
        )
    except Exception:
        if logger is not None:
            logger.exception(
                "phase=infer_failed dataset=%s mode=%s rank=%s output_file=%s stage2_ckpt=%s",
                opt.dataset,
                opt.mode,
                rank,
                opt.output_file,
                opt.stage2_ckpt,
            )
        else:
            import traceback

            traceback.print_exc()
        raise
    finally:
        cleanup_distributed()


if __name__ == "__main__":
    main()

