import argparse
import json
import os
import pickle
from collections import defaultdict
from typing import Dict, List

import numpy as np
from tqdm import tqdm


TubeArray = np.ndarray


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


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate final action tubes with class-wise AP/mAP.")
    parser.add_argument("--gt-pkl", required=True, type=str, help="Path to UCF/JHMDB GT pickle.")
    parser.add_argument("--det-pkl", required=True, type=str, help="Path to final detection tube pickle.")
    parser.add_argument("--iou-thres", default=0.5, type=float, help="Tube IoU threshold for a TP.")
    parser.add_argument(
        "--norm-method",
        default="image",
        choices=["224", "image", "none"],
        help="Normalize detection boxes by original image size, 224-space, or keep them unchanged.",
    )
    parser.add_argument(
        "--data-root",
        default=None,
        type=str,
        help="Dataset root containing train.txt and test.txt. If set, evaluation can be filtered by split.",
    )
    parser.add_argument(
        "--split",
        default="all",
        choices=["train", "test", "all"],
        help="Evaluate a specific split when --data-root is provided.",
    )
    parser.add_argument(
        "--tube-iou-mode",
        default="set",
        choices=["set", "interval", "area_union"],
        help="Use frame-set or interval temporal IoU, or summed intersection over summed union (paper Eq. 29).",
    )
    parser.add_argument("--ap-mode", choices=["voc", "mean_precision"], default="voc",
                        help="Use VOC integral AP or the mean of maximum precisions per observed recall (paper Eq. 30).")
    return parser.parse_args()


def decode_key(value):
    return value.decode() if isinstance(value, bytes) else value


def get_label_map(cache, gt_pkl: str = "") -> Dict[int, str]:
    if b"labels" in cache:
        labels = cache[b"labels"]
        label_map = {}
        for idx, label in enumerate(labels):
            if isinstance(label, bytes):
                label = label.decode()
            label_map[idx] = str(label)
        return label_map
    if "jhmdb" in str(gt_pkl).lower():
        return {idx: name for idx, name in enumerate(JHMDB_CLASSES)}
    return {idx: name for idx, name in enumerate(UCF24_CLASSES)}


def normalize_gt_tube(tube_array: TubeArray, width: float, height: float, norm_method: str) -> TubeArray:
    tube_array = tube_array.copy()
    if norm_method == "none":
        return tube_array
    tube_array[:, 1] = np.clip(tube_array[:, 1] / width, 0.0, 1.0)
    tube_array[:, 3] = np.clip(tube_array[:, 3] / width, 0.0, 1.0)
    tube_array[:, 2] = np.clip(tube_array[:, 2] / height, 0.0, 1.0)
    tube_array[:, 4] = np.clip(tube_array[:, 4] / height, 0.0, 1.0)
    return tube_array


def parse_gt_tubes(gt_pkl: str, norm_method: str):
    with open(gt_pkl, "rb") as file:
        cache = pickle.load(file, encoding="bytes")

    gttubes = {decode_key(k): v for k, v in cache[b"gttubes"].items()}
    resolution = {decode_key(k): tuple(v) for k, v in cache[b"resolution"].items()}
    label_map = get_label_map(cache, gt_pkl)

    gt_by_class = defaultdict(lambda: defaultdict(list))
    gt_count = defaultdict(int)

    for video_name, label_dict in gttubes.items():
        height, width = resolution.get(video_name, (320, 320))
        for label_id_raw, tubes in label_dict.items():
            label_id = int(label_id_raw)
            class_name = label_map.get(label_id, label_map.get(label_id - 1, str(label_id)))
            for tube in tubes:
                tube_array = np.asarray(tube, dtype=np.float32)
                tube_array = normalize_gt_tube(tube_array, float(width), float(height), norm_method)
                gt_by_class[class_name][video_name].append({"tube": tube_array, "matched": False})
                gt_count[class_name] += 1

    return gt_by_class, gt_count, resolution


def normalize_box(box, method, width, height):
    if method == "224":
        out = np.asarray([box[0] / 224.0, box[1] / 224.0, box[2] / 224.0, box[3] / 224.0], dtype=np.float32)
    elif method == "image":
        out = np.asarray([box[0] / width, box[1] / height, box[2] / width, box[3] / height], dtype=np.float32)
    else:
        out = np.asarray(box, dtype=np.float32)
    if method != "none":
        out = np.clip(out, 0.0, 1.0)
    return out


def tube_dict_to_array(tube_value, method, width, height):
    if isinstance(tube_value, dict):
        rows = []
        for frame_id_raw, payload in tube_value.items():
            frame_id = int(frame_id_raw)
            bbox = payload.get("bbox") if isinstance(payload, dict) else payload
            rows.append([frame_id, *normalize_box(bbox, method, width, height)])
        rows.sort(key=lambda row: row[0])
        return np.asarray(rows, dtype=np.float32)

    tube_array = np.asarray(tube_value, dtype=np.float32)
    if tube_array.ndim != 2 or tube_array.shape[1] != 5:
        raise ValueError(f"Unsupported tube format with shape {tube_array.shape}. Expected Nx5.")
    tube_array = tube_array.copy()
    for idx in range(tube_array.shape[0]):
        tube_array[idx, 1:5] = normalize_box(tube_array[idx, 1:5], method, width, height)
    return tube_array


def parse_detection_entry(video_name, entry, resolution, norm_method):
    height, width = resolution.get(video_name, (320, 320))
    if "tube" not in entry or "score" not in entry:
        raise ValueError("Each detection entry must contain at least 'tube' and 'score'.")
    label = entry.get("label", entry.get("class", entry.get("class_name")))
    if label is None:
        raise ValueError("Each detection entry must provide 'label'/'class'/'class_name'.")
    tube = tube_dict_to_array(entry["tube"], norm_method, float(width), float(height))
    return str(label), {"video": video_name, "score": float(entry["score"]), "tube": tube}


def load_detection_tubes(det_pkl: str, resolution, norm_method):
    with open(det_pkl, "rb") as file:
        raw = pickle.load(file)

    det_by_class = defaultdict(list)
    iterable = raw if isinstance(raw, list) else raw.items()

    if isinstance(iterable, list):
        iterator = tqdm(iterable, desc="Loading tube detections", leave=False)
        for entry in iterator:
            video_name = decode_key(entry["video"])
            class_name, det = parse_detection_entry(video_name, entry, resolution, norm_method)
            det_by_class[class_name].append(det)
    else:
        iterator = tqdm(iterable, desc="Loading tube detections", leave=False)
        for video_name_raw, payload in iterator:
            video_name = decode_key(video_name_raw)
            if isinstance(payload, dict):
                if all(isinstance(v, list) for v in payload.values()):
                    for label_raw, det_list in payload.items():
                        class_name = str(decode_key(label_raw))
                        for det in det_list:
                            _, parsed = parse_detection_entry(video_name, {**det, "label": class_name}, resolution, norm_method)
                            det_by_class[class_name].append(parsed)
                else:
                    class_name, det = parse_detection_entry(video_name, payload, resolution, norm_method)
                    det_by_class[class_name].append(det)
            elif isinstance(payload, list):
                for det in payload:
                    class_name, parsed = parse_detection_entry(video_name, det, resolution, norm_method)
                    det_by_class[class_name].append(parsed)
            else:
                raise ValueError(f"Unsupported detection payload type: {type(payload)}")

    return det_by_class


def load_split_videos(data_root: str, split: str):
    if not data_root or split == "all":
        return None
    split_file = os.path.join(data_root, f"{split}.txt")
    if not os.path.exists(split_file):
        raise FileNotFoundError(f"Split file not found: {split_file}")
    video_names = set()
    with open(split_file, "r", encoding="utf-8") as file:
        for line in file:
            parts = line.strip().split()
            if len(parts) >= 4:
                video_names.add(parts[3].replace("\\", "/"))
    return video_names


def filter_gt_by_videos(gt_by_class, allowed_videos):
    if allowed_videos is None:
        return gt_by_class
    filtered = defaultdict(lambda: defaultdict(list))
    for class_name, video_dict in gt_by_class.items():
        for video_name, entries in video_dict.items():
            if video_name in allowed_videos:
                filtered[class_name][video_name] = entries
    return filtered


def filter_det_by_videos(det_by_class, allowed_videos):
    if allowed_videos is None:
        return det_by_class
    filtered = defaultdict(list)
    for class_name, detections in det_by_class.items():
        filtered[class_name] = [det for det in detections if det["video"] in allowed_videos]
    return filtered


def recompute_gt_count(gt_by_class):
    gt_count = defaultdict(int)
    for class_name, video_dict in gt_by_class.items():
        for entries in video_dict.values():
            gt_count[class_name] += len(entries)
    return gt_count


def frame_iou(box1, box2):
    x1 = max(float(box1[0]), float(box2[0]))
    y1 = max(float(box1[1]), float(box2[1]))
    x2 = min(float(box1[2]), float(box2[2]))
    y2 = min(float(box1[3]), float(box2[3]))
    if x2 <= x1 or y2 <= y1:
        return 0.0
    inter = (x2 - x1) * (y2 - y1)
    area1 = max(0.0, float(box1[2]) - float(box1[0])) * max(0.0, float(box1[3]) - float(box1[1]))
    area2 = max(0.0, float(box2[2]) - float(box2[0])) * max(0.0, float(box2[3]) - float(box2[1]))
    union = area1 + area2 - inter
    return inter / union if union > 0 else 0.0


def tube_iou(det_tube: TubeArray, gt_tube: TubeArray, mode: str = "set") -> float:
    det_frames = {int(row[0]): row[1:5] for row in det_tube}
    gt_frames = {int(row[0]): row[1:5] for row in gt_tube}

    if mode == "area_union":
        return area_union_iou(det_frames, gt_frames)

    common_frames = sorted(set(det_frames.keys()) & set(gt_frames.keys()))
    if not common_frames:
        return 0.0

    spatial_ious = [frame_iou(det_frames[frame_id], gt_frames[frame_id]) for frame_id in common_frames]
    if mode == "interval":
        det_start, det_end = min(det_frames.keys()), max(det_frames.keys())
        gt_start, gt_end = min(gt_frames.keys()), max(gt_frames.keys())
        temporal_intersection = max(0, min(det_end, gt_end) - max(det_start, gt_start) + 1)
        temporal_union = max(det_end, gt_end) - min(det_start, gt_start) + 1
    else:
        temporal_intersection = len(common_frames)
        temporal_union = len(set(det_frames.keys()) | set(gt_frames.keys()))
    temporal_iou = temporal_intersection / float(temporal_union)
    return temporal_iou * (sum(spatial_ious) / len(spatial_ious))


def area_union_iou(det_frames, gt_frames):
    def area(box):
        return max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])

    intersection = 0.0
    for frame in det_frames.keys() & gt_frames.keys():
        a, b = det_frames[frame], gt_frames[frame]
        intersection += area((max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])))
    union = sum(map(area, det_frames.values())) + sum(map(area, gt_frames.values())) - intersection
    return float(intersection / union) if union > 0 else 0.0


def mean_precision_ap(recalls, precisions):
    best_at_recall = {}
    for recall, precision in zip(recalls, precisions):
        best_at_recall[recall] = max(best_at_recall.get(recall, 0.0), precision)
    return float(np.mean(list(best_at_recall.values()))) if best_at_recall else 0.0


def voc_ap(recalls, precisions):
    mrec = np.concatenate(([0.0], recalls, [1.0]))
    mpre = np.concatenate(([0.0], precisions, [0.0]))
    for idx in range(mpre.size - 1, 0, -1):
        mpre[idx - 1] = max(mpre[idx - 1], mpre[idx])
    change = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[change + 1] - mrec[change]) * mpre[change + 1]))


def evaluate_class(detections, gt_videos, num_gt, iou_threshold, tube_iou_mode="set", ap_mode="voc"):
    detections = sorted(detections, key=lambda item: item["score"], reverse=True)
    tp = np.zeros(len(detections), dtype=np.float32)
    fp = np.zeros(len(detections), dtype=np.float32)

    for idx, det in enumerate(detections):
        video_name = det["video"]
        gt_tubes = gt_videos.get(video_name, [])

        best_iou = 0.0
        best_gt_idx = -1
        for gt_idx, gt_entry in enumerate(gt_tubes):
            if gt_entry["matched"]:
                continue
            current_iou = tube_iou(det["tube"], gt_entry["tube"], tube_iou_mode)
            if current_iou > best_iou:
                best_iou = current_iou
                best_gt_idx = gt_idx

        if best_iou >= iou_threshold and best_gt_idx >= 0:
            tp[idx] = 1.0
            gt_tubes[best_gt_idx]["matched"] = True
        else:
            fp[idx] = 1.0

    if num_gt == 0:
        return {"ap": 0.0, "num_gt": 0, "num_det": len(detections), "precision": [], "recall": []}

    tp_cum = np.cumsum(tp)
    fp_cum = np.cumsum(fp)
    recalls = tp_cum / float(num_gt)
    precisions = tp_cum / np.maximum(tp_cum + fp_cum, np.finfo(np.float32).eps)
    ap = mean_precision_ap(recalls, precisions) if ap_mode == "mean_precision" else voc_ap(recalls, precisions)

    return {
        "ap": ap,
        "num_gt": int(num_gt),
        "num_det": int(len(detections)),
        "precision": precisions.tolist(),
        "recall": recalls.tolist(),
    }


def collect_diagnostics(det_by_class, gt_by_class, iou_threshold, tube_iou_mode="set"):
    det_lengths = []
    best_ious = []
    hits = 0
    total_det = 0
    for class_name, detections in det_by_class.items():
        gt_videos = gt_by_class.get(class_name, {})
        for det in detections:
            total_det += 1
            det_lengths.append(len(det["tube"]))
            best_iou = 0.0
            for gt_entry in gt_videos.get(det["video"], []):
                best_iou = max(best_iou, tube_iou(det["tube"], gt_entry["tube"], tube_iou_mode))
            best_ious.append(best_iou)
            if best_iou >= iou_threshold:
                hits += 1
    return {
        "num_det": int(total_det),
        "avg_tube_len": float(sum(det_lengths) / len(det_lengths)) if det_lengths else 0.0,
        "min_tube_len": int(min(det_lengths)) if det_lengths else 0,
        "max_tube_len": int(max(det_lengths)) if det_lengths else 0,
        "mean_best_iou": float(sum(best_ious) / len(best_ious)) if best_ious else 0.0,
        "max_best_iou": float(max(best_ious)) if best_ious else 0.0,
        "oracle_hits_at_thresh": int(hits),
    }


def main():
    args = parse_args()
    gt_by_class, gt_count, resolution = parse_gt_tubes(args.gt_pkl, args.norm_method)
    det_by_class = load_detection_tubes(args.det_pkl, resolution, args.norm_method)

    allowed_videos = load_split_videos(args.data_root, args.split)
    gt_by_class = filter_gt_by_videos(gt_by_class, allowed_videos)
    det_by_class = filter_det_by_videos(det_by_class, allowed_videos)
    gt_count = recompute_gt_count(gt_by_class)

    all_classes = sorted(set(gt_by_class.keys()) | set(det_by_class.keys()))
    results = {
        "iou_threshold": args.iou_thres,
        "norm_method": args.norm_method,
        "split": args.split,
        "per_class": {},
    }

    ap_values = []
    for class_name in all_classes:
        gt_copy = {
            video_name: [{"tube": entry["tube"].copy(), "matched": False} for entry in entries]
            for video_name, entries in gt_by_class.get(class_name, {}).items()
        }
        class_result = evaluate_class(
            det_by_class.get(class_name, []),
            gt_copy,
            gt_count.get(class_name, 0),
            args.iou_thres,
            args.tube_iou_mode,
            args.ap_mode,
        )
        results["per_class"][class_name] = class_result
        if class_result["num_gt"] > 0:
            ap_values.append(class_result["ap"])

    results["mAP"] = float(sum(ap_values) / len(ap_values)) if ap_values else 0.0
    results["diagnostics"] = collect_diagnostics(det_by_class, gt_by_class, args.iou_thres, args.tube_iou_mode)
    results["tube_iou_mode"] = args.tube_iou_mode
    results["ap_mode"] = args.ap_mode

    print("=" * 60)
    print("Final Tube Evaluation")
    print("=" * 60)
    print(f"Tube IoU threshold : {args.iou_thres:.2f}")
    print(f"Tube IoU mode      : {args.tube_iou_mode}")
    print(f"Normalization      : {args.norm_method}")
    print(f"Split              : {args.split}")
    print(f"mAP                : {results['mAP']:.4f}")
    print("-" * 60)
    print(
        "Diagnostics         : "
        f"DET={results['diagnostics']['num_det']} "
        f"avg_len={results['diagnostics']['avg_tube_len']:.2f} "
        f"bestIoU_mean={results['diagnostics']['mean_best_iou']:.4f} "
        f"bestIoU_max={results['diagnostics']['max_best_iou']:.4f} "
        f"oracle_hits={results['diagnostics']['oracle_hits_at_thresh']}"
    )
    print("-" * 60)
    for class_name, class_result in results["per_class"].items():
        print(
            f"{class_name:<24} AP={class_result['ap']:.4f} "
            f"GT={class_result['num_gt']:<4} DET={class_result['num_det']:<4}"
        )
    print("=" * 60)

    output_base = args.det_pkl[:-4] if args.det_pkl.endswith(".pkl") else args.det_pkl
    output_path = output_base + "_tube_eval.json"
    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(results, file, indent=2)
    print(f"Saved tube metrics to: {output_path}")


if __name__ == "__main__":
    main()
