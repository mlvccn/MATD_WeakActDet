from __future__ import absolute_import

import argparse
import logging
import os
import time
from copy import copy
from pathlib import Path
from datetime import datetime
from typing import Optional, Sequence

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
import torchvision.ops
from scipy.optimize import linear_sum_assignment
from tqdm import tqdm

from video_dataset import VideoDataset
from matd_model import DATdetector
from backbone.network import resnet101


class RankFilter(logging.Filter):
    def __init__(self, rank):
        super().__init__()
        self.rank = rank

    def filter(self, record):
        record.rank = self.rank
        return True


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
            raise RuntimeError("Multi-GPU linking requires CUDA.")
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl", init_method="env://")
        device = torch.device("cuda", local_rank)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    return device, distributed


def cleanup_distributed():
    if is_dist_ready():
        try:
            dist.destroy_process_group()
        except Exception:
            pass


def setup_logger(log_dir: str, dataset: str, mode: str, rank: int):
    os.makedirs(log_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_name = f"linking_mat_{dataset}_{mode}_rank{rank}_{timestamp}.log"
    log_path = os.path.join(log_dir, log_name)

    logger = logging.getLogger(f"linking.rank{rank}")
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


def log_timing(logger, phase: str, duration: float, **kwargs):
    details = " ".join(f"{key}={value}" for key, value in kwargs.items())
    suffix = f" {details}" if details else ""
    logger.info("phase=%s duration=%.4fs%s", phase, duration, suffix)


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


def make_empty_frame_state(device, pooled_dim: int):
    return {
        "score": torch.empty(0, device=device),
        "feat": torch.empty(0, pooled_dim, device=device),
        "boxes": torch.empty(0, 4, device=device),
        "orig_idx": torch.empty(0, dtype=torch.long, device=device),
    }


def finalize_frame_state(frame_scores, frame_feat, boxes, valid_indices, topk: int, actor_thresh: float, device, paper=False):
    if paper:
        order = torch.argsort(frame_scores, descending=True)[:topk]
        return {
            "score": frame_scores[order], "feat": frame_feat[order],
            "boxes": boxes[order], "orig_idx": valid_indices[order],
        }
    preferred_mask = frame_scores >= float(actor_thresh)
    if int(preferred_mask.sum().item()) >= topk:
        candidate_scores = frame_scores[preferred_mask]
        candidate_feat = frame_feat[preferred_mask]
        candidate_boxes = boxes[preferred_mask]
        candidate_orig_idx = valid_indices[preferred_mask]
    else:
        candidate_scores = frame_scores
        candidate_feat = frame_feat
        candidate_boxes = boxes
        candidate_orig_idx = valid_indices

    keep = min(topk, candidate_scores.numel())
    if keep <= 0:
        feat_dim = int(frame_feat.size(1)) if frame_feat.ndim == 2 else 256
        return {
            "score": torch.empty(0, device=device),
            "feat": torch.empty(0, feat_dim, device=device),
            "boxes": torch.empty(0, 4, device=device),
            "orig_idx": torch.empty(0, dtype=torch.long, device=device),
        }

    idx = choose_candidate_indices(candidate_scores, candidate_orig_idx, keep)
    score = candidate_scores.index_select(0, idx)
    return {
        "score": score,
        "feat": candidate_feat.index_select(0, idx),
        "boxes": candidate_boxes.index_select(0, idx),
        "orig_idx": candidate_orig_idx.index_select(0, idx),
    }


@torch.no_grad()
def prepare_frame_states(video_data, model, backbone, opt, device):
    rgb, flow, roi, _, _ = video_data
    clip = (rgb if opt.d_type == "rgb" else flow).float()
    roi = roi.float()

    _, n, c, h, w = clip.shape
    clip = clip.reshape(n, c, h, w)
    roi = roi.reshape(n, roi.size(2), 4)

    frame_states = [make_empty_frame_state(device, pooled_dim=256) for _ in range(n)]
    topk = max(opt.topk_proposal, opt.select_n)
    pooled_dim = 256

    backbone_batch_size = int(getattr(opt, "backbone_batch_size", 0) or 0)
    frame_chunk_size = n if backbone_batch_size <= 0 else max(1, backbone_batch_size)
    roi_chunk_size = max(1, int(opt.roi_chunk_size))

    for frame_start in range(0, n, frame_chunk_size):
        frame_end = min(frame_start + frame_chunk_size, n)
        clip_chunk = clip[frame_start:frame_end].to(device, non_blocking=True)
        roi_chunk_frames = roi[frame_start:frame_end].to(device, non_blocking=True)

        feat_map = backbone(clip_chunk)
        spatial_scale = feat_map.shape[-1] / float(w)

        batched_rois = []
        frame_meta = []
        for local_idx in range(frame_end - frame_start):
            global_idx = frame_start + local_idx
            raw_boxes = roi_chunk_frames[local_idx]
            valid_mask = ((raw_boxes[:, 2] - raw_boxes[:, 0]) >= 1.0) & ((raw_boxes[:, 3] - raw_boxes[:, 1]) >= 1.0)
            if not valid_mask.any():
                frame_states[global_idx] = make_empty_frame_state(device, pooled_dim=pooled_dim)
                continue

            valid_indices = valid_mask.nonzero(as_tuple=False).flatten()
            boxes = sanitize_boxes(raw_boxes.index_select(0, valid_indices), w, h)
            batch_column = torch.full((boxes.size(0), 1), local_idx, dtype=boxes.dtype, device=boxes.device)
            batched_rois.append(torch.cat([batch_column, boxes], dim=1))
            frame_meta.append((global_idx, valid_indices, boxes))

        if batched_rois:
            roi_tensor = torch.cat(batched_rois, dim=0)
            score_chunks = []
            feat_chunks = []
            for start in range(0, roi_tensor.size(0), roi_chunk_size):
                roi_chunk = roi_tensor[start : start + roi_chunk_size]
                x_roi = torchvision.ops.roi_align(
                    feat_map,
                    roi_chunk,
                    output_size=(7, 7),
                    spatial_scale=spatial_scale,
                    aligned=True,
                )
                actor_out = model.infer_actor(x_roi)
                score_chunks.append(actor_out["score"].squeeze(1))
                if getattr(opt, "paper_linking", False):
                    feat_chunks.append(x_roi.mean(dim=(2, 3)))
                else:
                    feat_chunks.append(actor_out["embedding"])

            actor_score = torch.cat(score_chunks, dim=0)
            pooled = torch.cat(feat_chunks, dim=0)

            offset = 0
            for global_idx, valid_indices, boxes in frame_meta:
                count = int(boxes.size(0))
                frame_scores = actor_score[offset : offset + count]
                frame_feat = pooled[offset : offset + count]
                offset += count
                frame_states[global_idx] = finalize_frame_state(
                    frame_scores,
                    frame_feat,
                    boxes,
                    valid_indices,
                    topk=topk,
                    actor_thresh=float(opt.actor_thresh),
                    device=device,
                    paper=getattr(opt, "paper_linking", False),
                )

        del feat_map, clip_chunk, roi_chunk_frames
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return frame_states


def box_centers(boxes: torch.Tensor) -> torch.Tensor:
    return 0.5 * (boxes[:, :2] + boxes[:, 2:4])


def box_sizes(boxes: torch.Tensor) -> torch.Tensor:
    return torch.clamp(boxes[:, 2:4] - boxes[:, :2], min=1.0)


def build_predicted_boxes(last_boxes: torch.Tensor, prev_boxes: torch.Tensor, gamma: float) -> torch.Tensor:
    last_centers = box_centers(last_boxes)
    last_sizes = box_sizes(last_boxes)
    if prev_boxes is None:
        pred_centers = last_centers
    else:
        prev_centers = box_centers(prev_boxes)
        motion = last_centers - prev_centers
        pred_centers = last_centers + float(gamma) * motion
    top_left = pred_centers - 0.5 * last_sizes
    bottom_right = pred_centers + 0.5 * last_sizes
    return torch.cat([top_left, bottom_right], dim=1)


def motion_stability(last_boxes: torch.Tensor, prev_boxes: torch.Tensor, prev_prev_boxes: torch.Tensor) -> torch.Tensor:
    if prev_boxes is None or prev_prev_boxes is None:
        return torch.ones(last_boxes.size(0), device=last_boxes.device, dtype=last_boxes.dtype)

    m_prev = box_centers(last_boxes) - box_centers(prev_boxes)
    m_prev_prev = box_centers(prev_boxes) - box_centers(prev_prev_boxes)
    numer = torch.norm(m_prev - m_prev_prev, dim=1)
    denom = torch.norm(m_prev_prev, dim=1) + 1e-8
    return torch.exp(-(numer / denom))


def adaptive_alpha(last_boxes: torch.Tensor, prev_boxes: torch.Tensor, prev_prev_boxes: torch.Tensor, opt) -> torch.Tensor:
    if prev_boxes is None:
        motion_norm = torch.zeros(last_boxes.size(0), device=last_boxes.device, dtype=last_boxes.dtype)
    else:
        motion_norm = torch.norm(box_centers(last_boxes) - box_centers(prev_boxes), dim=1)
    rho = motion_stability(last_boxes, prev_boxes, prev_prev_boxes)
    logits = float(opt.alpha_beta1) * motion_norm + float(opt.alpha_beta2) * rho + float(opt.alpha_bias)
    return torch.sigmoid(logits)


def choose_candidate_indices(frame_scores: torch.Tensor, orig_idx: torch.Tensor, keep: int) -> torch.Tensor:
    if keep <= 0 or frame_scores.numel() == 0:
        return torch.empty(0, dtype=torch.long, device=frame_scores.device)
    if frame_scores.numel() <= keep:
        return torch.arange(frame_scores.numel(), device=frame_scores.device, dtype=torch.long)

    keep_actor = max(1, keep // 3)
    keep_actor = min(keep_actor, keep, frame_scores.numel())
    actor_pick = torch.topk(frame_scores, keep_actor).indices

    all_idx = torch.arange(frame_scores.numel(), device=frame_scores.device, dtype=torch.long)
    remain_mask = torch.ones(frame_scores.numel(), dtype=torch.bool, device=frame_scores.device)
    remain_mask[actor_pick] = False
    remain_idx = all_idx[remain_mask]
    remain_keep = keep - actor_pick.numel()
    if remain_keep <= 0 or remain_idx.numel() == 0:
        return actor_pick

    remain_orig = orig_idx.index_select(0, remain_idx)
    remain_order = torch.argsort(remain_orig)
    proposal_pick = remain_idx.index_select(0, remain_order[: min(remain_keep, remain_idx.numel())])
    return torch.cat([actor_pick, proposal_pick], dim=0)


def suppress_seed_overlap(
    candidate_idx: torch.Tensor,
    frame_boxes: torch.Tensor,
    frame_scores: torch.Tensor,
    keep: int,
    iou_thresh: float,
) -> torch.Tensor:
    if candidate_idx.numel() <= 1 or keep <= 0:
        return candidate_idx[:keep]
    if iou_thresh <= 0.0 or iou_thresh >= 1.0:
        return candidate_idx[:keep]

    boxes = frame_boxes.index_select(0, candidate_idx)
    scores = frame_scores.index_select(0, candidate_idx)
    keep_local = torchvision.ops.nms(boxes, scores, float(iou_thresh))
    if keep_local.numel() >= keep:
        return candidate_idx.index_select(0, keep_local[:keep])

    selected = candidate_idx.index_select(0, keep_local)
    if selected.numel() >= candidate_idx.numel():
        return selected[:keep]

    selected_mask = torch.ones(candidate_idx.numel(), dtype=torch.bool, device=candidate_idx.device)
    selected_mask[keep_local] = False
    remain = candidate_idx[selected_mask]
    fill_need = min(keep - selected.numel(), remain.numel())
    if fill_need > 0:
        selected = torch.cat([selected, remain[:fill_need]], dim=0)
    return selected[:keep]


def weak_actor_prior(scores: torch.Tensor) -> torch.Tensor:
    return 0.5 + 0.5 * scores.clamp(0.0, 1.0)


def compute_link_score_matrix(track_indices: torch.Tensor, frame_states, next_state, gamma: float, opt) -> torch.Tensor:
    last_boxes = frame_states[-1]["boxes"].index_select(0, track_indices[:, -1])
    prev_boxes = None
    prev_prev_boxes = None
    if track_indices.size(1) >= 2:
        prev_boxes = frame_states[-2]["boxes"].index_select(0, track_indices[:, -2])
    if track_indices.size(1) >= 3:
        prev_prev_boxes = frame_states[-3]["boxes"].index_select(0, track_indices[:, -3])

    pred_boxes = build_predicted_boxes(last_boxes, prev_boxes, gamma)
    mot = torchvision.ops.box_iou(pred_boxes, next_state["boxes"])

    avg_feat = torch.zeros(track_indices.size(0), next_state["feat"].size(1), device=next_state["feat"].device)
    for offset in range(track_indices.size(1)):
        avg_feat = avg_feat + frame_states[offset]["feat"].index_select(0, track_indices[:, offset])
    avg_feat = F.normalize(avg_feat / float(track_indices.size(1)), dim=1)
    paper = getattr(opt, "paper_linking", False)
    appearance = F.normalize(next_state["feat"], dim=1) if paper else next_state["feat"]
    app = torch.matmul(avg_feat, appearance.T)

    alpha = adaptive_alpha(last_boxes, prev_boxes, prev_prev_boxes, opt).unsqueeze(1)
    scores = next_state["score"]
    cand_prior = (scores if paper else weak_actor_prior(scores)).unsqueeze(0)
    return cand_prior * (alpha * mot + (1.0 - alpha) * app)


def hungarian_match(score_matrix: torch.Tensor) -> torch.Tensor:
    num_tracks, num_candidates = score_matrix.shape
    assignment = torch.full((num_tracks,), -1, dtype=torch.long, device=score_matrix.device)
    if num_tracks == 0 or num_candidates == 0:
        return assignment

    cost_matrix = (-score_matrix).detach().cpu().numpy()
    row_ind, col_ind = linear_sum_assignment(cost_matrix)
    assignment[row_ind] = torch.as_tensor(col_ind, dtype=torch.long, device=score_matrix.device)

    unmatched = (assignment < 0).nonzero(as_tuple=False).flatten()
    if unmatched.numel() > 0:
        fallback = score_matrix.argmax(dim=1)
        assignment[unmatched] = fallback[unmatched]
    return assignment


def greedy_unique_match(score_matrix: torch.Tensor, track_quality: Optional[torch.Tensor] = None) -> torch.Tensor:
    num_tracks, num_candidates = score_matrix.shape
    assignment = torch.full((num_tracks,), -1, dtype=torch.long, device=score_matrix.device)
    if num_tracks == 0 or num_candidates == 0:
        return assignment

    if track_quality is None or track_quality.numel() != num_tracks:
        row_priority = score_matrix.max(dim=1).values
    else:
        row_priority = track_quality.to(score_matrix.device)
    row_order = torch.argsort(row_priority, descending=True)
    available = torch.ones(num_candidates, dtype=torch.bool, device=score_matrix.device)

    for row_idx in row_order.tolist():
        row_scores = score_matrix[row_idx]
        if available.any():
            masked_scores = row_scores.masked_fill(~available, float("-inf"))
            best_idx = int(masked_scores.argmax().item())
            if torch.isfinite(masked_scores[best_idx]):
                assignment[row_idx] = best_idx
                available[best_idx] = False
                continue
        assignment[row_idx] = int(row_scores.argmax().item())
    return assignment


def independent_match(score_matrix: torch.Tensor) -> torch.Tensor:
    if score_matrix.numel() == 0:
        return torch.empty(score_matrix.size(0), dtype=torch.long, device=score_matrix.device)
    return score_matrix.argmax(dim=1)


def assign_tracks(score_matrix: torch.Tensor, mode: str = "independent", track_quality: Optional[torch.Tensor] = None) -> torch.Tensor:
    mode = str(mode).lower()
    if mode == "hungarian":
        return hungarian_match(score_matrix)
    if mode == "greedy":
        return greedy_unique_match(score_matrix, track_quality=track_quality)
    if mode == "independent":
        return independent_match(score_matrix)
    raise ValueError(f"Unsupported assignment mode: {mode}")


def link_paper_window(states, opt):
    active = {}
    finished = []
    for frame, state in enumerate(states):
        groups = list(active.items())
        candidates = state["boxes"].size(0)
        assigned = torch.full((sum(len(paths) for _, paths in groups),), -1, dtype=torch.long, device=state["boxes"].device)
        if groups and candidates:
            cost = torch.cat([
                compute_link_score_matrix(paths, states[start:frame], state, opt.gamma, opt)
                for start, paths in groups
            ])
            row, col = linear_sum_assignment((-cost).cpu().numpy())
            assigned[torch.as_tensor(row, device=assigned.device)] = torch.as_tensor(col, device=assigned.device)
        offset = 0
        active = {}
        for start, paths in groups:
            chosen = assigned[offset:offset + len(paths)]
            offset += len(paths)
            keep = chosen >= 0
            if (~keep).any():
                finished.append((start, paths[~keep]))
            if keep.any():
                active[start] = torch.cat((paths[keep], chosen[keep, None]), dim=1)
        new = torch.ones(candidates, dtype=torch.bool, device=assigned.device)
        new[assigned[assigned >= 0]] = False
        if new.any():
            active[frame] = new.nonzero(as_tuple=True)[0][:, None]
    finished.extend(active.items())

    paths = np.full((sum(len(group) for _, group in finished), opt.n_frame), -1, dtype=np.int64)
    row = 0
    for start, group in finished:
        for offset, indices in enumerate(group.T):
            paths[row:row + len(group), start + offset] = states[start + offset]["orig_idx"][indices].cpu().numpy()
        row += len(group)
    return paths


@torch.no_grad()
def link_tubelets(video_data, model, backbone, opt, device, logger, video_name: str, frame_states=None):
    link_start = time.perf_counter()
    prepare_start = time.perf_counter()
    if frame_states is None:
        frame_states = prepare_frame_states(video_data, model, backbone, opt, device)
    prepare_duration = time.perf_counter() - prepare_start
    num_frames = len(frame_states)
    stride = max(1, int(opt.window_stride))
    window_starts = list(range(0, num_frames, stride))
    if not window_starts:
        window_starts = [0]
    if getattr(opt, "paper_linking", False) and num_frames:
        windows = [link_paper_window(frame_states[start:start + opt.n_frame], opt) for start in window_starts]
        count = max(opt.select_n, max(map(len, windows)))
        return np.stack([np.pad(w, ((0, count - len(w)), (0, 0)), constant_values=-1)
                         for w in windows]), np.asarray(window_starts, dtype=np.int64)

    all_windows = []
    init_total = 0.0
    match_total = 0.0
    finalize_total = 0.0

    for start in window_starts:
        window_states = frame_states[start : start + opt.n_frame]
        length = len(window_states)
        if length == 0:
            continue
        if any(state["boxes"].size(0) == 0 for state in window_states):
            all_windows.append(np.full((opt.select_n, opt.n_frame), -1, dtype=np.int64))
            continue

        init_start = time.perf_counter()
        keep = min(opt.select_n, window_states[0]["score"].numel())
        start_nodes = choose_candidate_indices(window_states[0]["score"], window_states[0]["orig_idx"], keep)
        start_nodes = suppress_seed_overlap(
            start_nodes,
            window_states[0]["boxes"],
            window_states[0]["score"],
            keep,
            opt.seed_nms_iou,
        )
        track_indices = start_nodes.unsqueeze(1)
        track_quality = window_states[0]["score"].index_select(0, start_nodes)
        init_total += time.perf_counter() - init_start

        for offset in range(1, length):
            match_start = time.perf_counter()
            next_state = window_states[offset]
            score_matrix = compute_link_score_matrix(track_indices, window_states[:offset], next_state, opt.gamma, opt)
            score_duration = time.perf_counter() - match_start

            assign_start = time.perf_counter()
            assignment = assign_tracks(score_matrix, mode=opt.assignment_mode, track_quality=track_quality)
            assign_duration = time.perf_counter() - assign_start
            track_indices = torch.cat([track_indices, assignment.unsqueeze(1)], dim=1)
            assigned_scores = score_matrix.gather(1, assignment.unsqueeze(1)).squeeze(1)
            track_quality = track_quality + assigned_scores
            match_total += score_duration + assign_duration

        finalize_start = time.perf_counter()
        window_tubelets = []
        for path in track_indices.tolist():
            orig_path = [window_states[t]["orig_idx"][path[t]].item() for t in range(length)]
            if length < opt.n_frame:
                orig_path.extend([orig_path[-1]] * (opt.n_frame - length))
            window_tubelets.append(orig_path)

        while len(window_tubelets) < opt.select_n:
            window_tubelets.append([-1] * opt.n_frame)

        all_windows.append(np.asarray(window_tubelets[: opt.select_n], dtype=np.int64))
        finalize_total += time.perf_counter() - finalize_start

    if not all_windows:
        all_windows = [np.zeros((opt.select_n, opt.n_frame), dtype=np.int64)]
        window_starts = [0]
    stacked = np.stack(all_windows, axis=0)
    window_starts_array = np.asarray(window_starts[: stacked.shape[0]], dtype=np.int64)
    total_duration = time.perf_counter() - link_start
    return stacked, window_starts_array


def build_dataset(opt):
    datasets = []
    if opt.mode in {"train", "both"}:
        datasets.append(
            VideoDataset(
                dataset_name=opt.dataset,
                root_dir=opt.dataroot_dir,
                mode="train",
                n_frame=opt.n_frame,
                stage=1,
                all=True,
                flow_flat_mode=opt.flow_flat_mode,
                flow_norm_mode=opt.flow_norm_mode,
                load_flow=opt.d_type == "flow",
            )
        )
    if opt.mode in {"test", "both"}:
        datasets.append(
            VideoDataset(
                dataset_name=opt.dataset,
                root_dir=opt.dataroot_dir,
                mode="test",
                n_frame=opt.n_frame,
                stage=1,
                all=True,
                flow_flat_mode=opt.flow_flat_mode,
                flow_norm_mode=opt.flow_norm_mode,
                load_flow=opt.d_type == "flow",
            )
        )

    if not datasets:
        raise ValueError(f"Unsupported mode: {opt.mode}")
    if len(datasets) == 1:
        return datasets[0]
    return torch.utils.data.ConcatDataset(datasets)


def load_video_filter_file(path: str) -> Optional[set]:
    if not path:
        return None
    with open(path, "r", encoding="utf-8") as file:
        items = {line.strip().replace("\\", "/") for line in file if line.strip()}
    return items if items else None


def filter_dataset_indices_by_video_names(dataset, allowed_videos: Optional[Sequence[str]]):
    if not allowed_videos:
        return None
    allowed = set(allowed_videos)

    if hasattr(dataset, "keys"):
        return [idx for idx, key in enumerate(dataset.keys) if key in allowed]

    if isinstance(dataset, torch.utils.data.ConcatDataset):
        indices = []
        offset = 0
        for sub_dataset in dataset.datasets:
            if not hasattr(sub_dataset, "keys"):
                raise ValueError("ConcatDataset contains a sub-dataset without .keys; cannot apply video filter.")
            indices.extend(offset + idx for idx, key in enumerate(sub_dataset.keys) if key in allowed)
            offset += len(sub_dataset)
        return indices

    raise ValueError("Dataset type does not support video filtering.")


def shard_indices(dataset_len: int, rank: int, world_size: int):
    return list(range(rank, dataset_len, world_size))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--paper-linking", action="store_true")
    parser.add_argument("--beta", default=0.9, type=float)
    parser.add_argument("--gamma", default=0.3, type=float)
    parser.add_argument("--alpha_beta1", default=2.0, type=float)
    parser.add_argument("--alpha_beta2", default=2.0, type=float)
    parser.add_argument("--alpha_bias", default=-1.0, type=float)
    parser.add_argument("--actor_thresh", default=0.5, type=float)
    parser.add_argument("--assignment_mode", default="independent", choices=["hungarian", "greedy", "independent"], type=str)
    parser.add_argument("--seed_nms_iou", default=0.7, type=float)
    parser.add_argument("--window_stride", default=None, type=int)
    parser.add_argument("--dataset", default="ucf24", choices=["ucf_sports", "ucf24", "jhmdb"], type=str)
    parser.add_argument("--dataroot_dir", required=True, type=str)
    parser.add_argument("--mode", default="both", choices=["train", "test", "both"], type=str)
    parser.add_argument("--n_frame", default=6, type=int)
    parser.add_argument("--select_n", default=300, type=int)
    parser.add_argument("--topk_proposal", default=300, type=int)
    parser.add_argument("--spatial_ckpt", default="ckpts/spatial_cnn.pth.tar", type=str)
    parser.add_argument("--motion_ckpt", default="ckpts/motion_cnn.pth.tar", type=str)
    parser.add_argument("--d_type", default="rgb", choices=["rgb", "flow"], type=str)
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
    parser.add_argument("--atp_ckpt", required=True, type=str)
    parser.add_argument("--output_dir", default="./tubelets", type=str)
    parser.add_argument("--log_dir", default="", type=str)
    parser.add_argument("--max_videos", default=None, type=int)
    parser.add_argument("--num_workers", default=0, type=int)
    parser.add_argument(
        "--video_filter_file",
        default="",
        type=str,
        help="Optional text file containing one video name per line. Only those videos will be processed.",
    )
    parser.add_argument(
        "--skip_existing",
        action="store_true",
        help="Skip videos whose output tubelet file already exists.",
    )
    parser.add_argument(
        "--roi_chunk_size",
        default=4096,
        type=int,
        help="How many ROIs to process per ROIAlign/actor-score chunk to bound GPU memory.",
    )
    parser.add_argument(
        "--backbone_batch_size",
        default=0,
        type=int,
        help="How many video frames to process per backbone forward chunk. <=0 keeps the original all-at-once behavior.",
    )
    parser.add_argument(
        "--additional-alpha-config", action="append", nargs=4, default=[],
        metavar=("OUTPUT_DIR", "BETA1", "BETA2", "BIAS"),
        help="Also construct tubelets with these coefficients, reusing the frozen frame features.",
    )
    opt = parser.parse_args()
    variants = [opt]
    for output_dir, beta1, beta2, bias in opt.additional_alpha_config:
        variant = copy(opt)
        variant.output_dir = output_dir
        variant.alpha_beta1, variant.alpha_beta2, variant.alpha_bias = map(float, (beta1, beta2, bias))
        variants.append(variant)
    if len({Path(variant.output_dir).resolve() for variant in variants}) != len(variants):
        parser.error("Each coefficient configuration needs a distinct output directory.")
    if opt.window_stride is None:
        opt.window_stride = opt.n_frame

    device, distributed = setup_distributed()
    rank = get_rank()
    world_size = get_world_size()
    total_start = time.perf_counter()

    try:
        os.makedirs(opt.output_dir, exist_ok=True)
        log_dir = opt.log_dir if opt.log_dir else os.path.join(opt.output_dir, "logs")
        logger, log_path = setup_logger(log_dir, opt.dataset, opt.mode, rank)
        dataset_start = time.perf_counter()
        dataset = build_dataset(opt)
        allowed_videos = load_video_filter_file(opt.video_filter_file)
        if allowed_videos is not None:
            filtered_indices = filter_dataset_indices_by_video_names(dataset, allowed_videos)
            dataset = torch.utils.data.Subset(dataset, filtered_indices)
        dataset_duration = time.perf_counter() - dataset_start

        if opt.max_videos is not None:
            dataset = torch.utils.data.Subset(dataset, range(min(opt.max_videos, len(dataset))))

        shard_start = time.perf_counter()
        indices = shard_indices(len(dataset), rank, world_size)
        subset = torch.utils.data.Subset(dataset, indices)
        shard_duration = time.perf_counter() - shard_start

        loader_start = time.perf_counter()
        loader = torch.utils.data.DataLoader(
            subset,
            batch_size=1,
            shuffle=False,
            num_workers=opt.num_workers,
            pin_memory=torch.cuda.is_available(),
            # Keep worker teardown simple to avoid native cleanup crashes at process exit.
            persistent_workers=False,
        )
        loader_duration = time.perf_counter() - loader_start

        backbone_start = time.perf_counter()
        if opt.d_type == "rgb":
            ckpt = torch.load(opt.spatial_ckpt, map_location=device)
            backbone = resnet101(pretrained=True, channel=3).to(device)
        else:
            ckpt = torch.load(opt.motion_ckpt, map_location=device)
            backbone = resnet101(pretrained=True, channel=20).to(device)
        backbone.load_state_dict(ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt, strict=False)
        backbone.eval()
        backbone_duration = time.perf_counter() - backbone_start

        model_start = time.perf_counter()
        model = DATdetector(mode=1, n_class=1).to(device)
        atp_state = torch.load(opt.atp_ckpt, map_location=device)
        model.load_state_dict(atp_state["state_dict"] if isinstance(atp_state, dict) and "state_dict" in atp_state else atp_state, strict=False)
        model.eval()
        model_duration = time.perf_counter() - model_start

        iterator = tqdm(loader, desc=f"Link rank{rank}", leave=False) if is_main_process() else loader
        save_total = 0.0
        for rgb, flow, roi, _, vname in iterator:
            video_name = vname[0]
            outputs = []
            for variant in variants:
                path = Path(variant.output_dir) / opt.dataset / f"{video_name}_tubelets.npz"
                if not (opt.skip_existing and path.is_file()):
                    outputs.append((variant, path))
            if not outputs:
                continue

            video_data = (rgb, flow, roi, None, video_name)
            states = prepare_frame_states(video_data, model, backbone, opt, device)
            for variant, path in outputs:
                tubelets, window_starts = link_tubelets(
                    video_data, model, backbone, variant, device, logger, video_name, frame_states=states,
                )
                save_start = time.perf_counter()
                path.parent.mkdir(parents=True, exist_ok=True)
                temporary = path.with_suffix(".tmp.npz")
                np.savez_compressed(temporary, tubelets=tubelets, window_starts=window_starts)
                temporary.replace(path)
                save_total += time.perf_counter() - save_start

        if is_main_process() and hasattr(iterator, "close"):
            iterator.close()

        if is_dist_ready():
            dist.barrier()
        logger.info(
            "phase=linking_total_summary dataset=%s mode=%s local_videos=%s build_dataset=%.4fs shard=%.4fs build_loader=%.4fs load_backbone=%.4fs load_model=%.4fs save_total=%.4fs output_dir=%s total=%.4fs",
            opt.dataset,
            opt.mode,
            len(subset),
            dataset_duration,
            shard_duration,
            loader_duration,
            backbone_duration,
            model_duration,
            save_total,
            opt.output_dir,
            time.perf_counter() - total_start,
        )
    finally:
        cleanup_distributed()


if __name__ == "__main__":
    main()
