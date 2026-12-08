import argparse
import json
import os
import pickle
import random
import shutil
from collections import defaultdict
from typing import Dict, Iterable, List, Optional, Sequence, Tuple


SUPPORTED_IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".JPG", ".JPEG", ".PNG", ".BMP")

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


def decode(value):
    return value.decode("utf-8") if isinstance(value, bytes) else value


def normalize_video_name(value: str) -> str:
    return str(value).replace("\\", "/").strip("/")


def list_images(directory: str) -> List[str]:
    if not os.path.isdir(directory):
        return []
    return [
        os.path.join(directory, name)
        for name in sorted(os.listdir(directory))
        if os.path.splitext(name)[1] in SUPPORTED_IMAGE_EXTS
    ]


def find_frame_dirs(frames_root: str) -> Dict[str, List[str]]:
    video_to_frames: Dict[str, List[str]] = {}
    for root, _, files in os.walk(frames_root):
        image_names = [name for name in files if os.path.splitext(name)[1] in SUPPORTED_IMAGE_EXTS]
        if not image_names:
            continue

        rel = normalize_video_name(os.path.relpath(root, frames_root))
        parts = rel.split("/")
        if len(parts) < 2:
            continue
        class_name = parts[0]
        if class_name not in JHMDB_CLASSES:
            continue
        video_name = f"{class_name}/{'/'.join(parts[1:])}"
        video_to_frames[video_name] = [os.path.join(root, name) for name in sorted(image_names)]
    return video_to_frames


def load_gt_cache(gt_path: str):
    with open(gt_path, "rb") as file:
        return pickle.load(file, encoding="bytes")


def get_cache_value(cache, *names):
    for name in names:
        for key in (name, name.encode("utf-8")):
            if isinstance(cache, dict) and key in cache:
                return cache[key]
    return None


def flatten_values(value) -> List[str]:
    if value is None:
        return []
    if isinstance(value, dict):
        out = []
        for key, val in value.items():
            key_text = normalize_video_name(decode(key)) if isinstance(key, (str, bytes)) else ""
            if key_text.split("/", 1)[0] in JHMDB_CLASSES:
                if not isinstance(val, (bool, int, float)) or bool(val):
                    out.append(key_text)
            else:
                out.extend(flatten_values(val))
        return out
    if isinstance(value, (str, bytes)):
        return [normalize_video_name(decode(value))]
    if isinstance(value, Iterable):
        out = []
        for item in value:
            out.extend(flatten_values(item))
        return out
    return [normalize_video_name(decode(value))]


def extract_gt_videos(cache) -> List[str]:
    gttubes = get_cache_value(cache, "gttubes")
    if not isinstance(gttubes, dict):
        return []
    return sorted(normalize_video_name(decode(key)) for key in gttubes.keys())


def read_existing_split_file(path: str) -> List[str]:
    if not os.path.exists(path):
        return []
    videos = []
    with open(path, "r", encoding="utf-8") as file:
        for line in file:
            parts = line.strip().split()
            if len(parts) >= 4:
                videos.append(normalize_video_name(parts[3]))
            elif parts:
                videos.append(normalize_video_name(parts[-1]))
    return videos


def find_source_splits(src_root: str, frames_root: str) -> Tuple[List[str], List[str], str]:
    candidates = [
        src_root,
        os.path.dirname(frames_root),
        frames_root,
    ]
    for root in candidates:
        train = read_existing_split_file(os.path.join(root, "train.txt"))
        test = read_existing_split_file(os.path.join(root, "test.txt"))
        if train or test:
            return train, test, f"txt:{root}"
    return [], [], ""


def split_from_gt(cache) -> Tuple[List[str], List[str], str]:
    train = flatten_values(
        get_cache_value(cache, "train_videos", "trainvideos", "train_video", "train", "train_set", "trains")
    )
    test = flatten_values(
        get_cache_value(cache, "test_videos", "testvideos", "test_video", "test", "test_set", "tests")
    )
    if train or test:
        return train, test, "gt_pkl"
    return [], [], ""


def class_balanced_fallback_split(videos: Sequence[str], train_ratio: float, seed: int) -> Tuple[List[str], List[str]]:
    rng = random.Random(seed)
    by_class: Dict[str, List[str]] = defaultdict(list)
    for video_name in videos:
        class_name = video_name.split("/", 1)[0]
        by_class[class_name].append(video_name)

    train, test = [], []
    for class_name in sorted(by_class):
        items = sorted(by_class[class_name])
        rng.shuffle(items)
        if len(items) <= 1:
            train.extend(items)
            continue
        cutoff = int(round(len(items) * train_ratio))
        cutoff = max(1, min(len(items) - 1, cutoff))
        train.extend(sorted(items[:cutoff]))
        test.extend(sorted(items[cutoff:]))
    return sorted(train), sorted(test)


def choose_splits(
    cache,
    src_root: str,
    frames_root: str,
    available_videos: Sequence[str],
    train_ratio: float,
    seed: int,
) -> Tuple[List[str], List[str], str]:
    available = set(available_videos)

    train, test, source = find_source_splits(src_root, frames_root)
    if not (train or test):
        train, test, source = split_from_gt(cache)

    if train or test:
        train = sorted({video for video in train if video in available})
        test = sorted({video for video in test if video in available})
        if train and test:
            return train, test, source

    gt_videos = [video for video in extract_gt_videos(cache) if video in available]
    fallback_videos = gt_videos if gt_videos else sorted(available)
    train, test = class_balanced_fallback_split(fallback_videos, train_ratio, seed)
    return train, test, "ratio_fallback"


def ensure_parent(path: str):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)


def copy_one(src: str, dst: str, mode: str):
    if mode == "copy":
        shutil.copy2(src, dst)
        return
    if mode == "symlink":
        os.symlink(os.path.abspath(src), dst)
        return
    if mode == "hardlink":
        try:
            os.link(src, dst)
        except OSError:
            shutil.copy2(src, dst)
        return
    raise ValueError(f"Unsupported copy mode: {mode}")


def prepare_frames(
    video_to_frames: Dict[str, List[str]],
    dst_root: str,
    copy_mode: str,
    overwrite: bool,
) -> Dict[str, object]:
    summary = {
        "videos": 0,
        "frames": 0,
        "skipped_existing": 0,
        "errors": [],
    }
    for video_name, frame_paths in sorted(video_to_frames.items()):
        dst_rgb = os.path.join(dst_root, *video_name.split("/"), "rgb")
        os.makedirs(dst_rgb, exist_ok=True)

        existing = list_images(dst_rgb)
        if existing and len(existing) == len(frame_paths) and not overwrite:
            summary["videos"] += 1
            summary["frames"] += len(existing)
            summary["skipped_existing"] += 1
            continue

        if overwrite and os.path.isdir(dst_rgb):
            for name in os.listdir(dst_rgb):
                path = os.path.join(dst_rgb, name)
                if os.path.isfile(path) or os.path.islink(path):
                    os.remove(path)

        for idx, src in enumerate(frame_paths, start=1):
            dst = os.path.join(dst_rgb, f"{idx:05d}.jpg")
            try:
                copy_one(src, dst, copy_mode)
                summary["frames"] += 1
            except Exception as exc:
                summary["errors"].append({"video": video_name, "src": src, "error": str(exc)})
        summary["videos"] += 1
    return summary


def write_split(path: str, videos: Sequence[str], split_name: str):
    ensure_parent(path)
    with open(path, "w", encoding="utf-8") as file:
        for idx, video_name in enumerate(sorted(videos)):
            class_name = video_name.split("/", 1)[0]
            file.write(f"{idx} {class_name} {split_name} {video_name}\n")


def parse_args():
    parser = argparse.ArgumentParser(description="Prepare JHMDB into the directory layout used by this codebase.")
    parser.add_argument("--src-root", default="/data/hlf/hlf_work_data/third_weak/data/jhmdb", type=str)
    parser.add_argument("--dst-root", default="/data/hlf/hlf_work_data/third_weak/data_v2/jhmdb", type=str)
    parser.add_argument("--frames-name", default="Frames", type=str)
    parser.add_argument("--gt-name", default="JHMDB-GT.pkl", type=str)
    parser.add_argument("--copy-mode", default="copy", choices=["copy", "symlink", "hardlink"], type=str)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--train-ratio", default=0.7, type=float)
    parser.add_argument("--seed", default=2026, type=int)
    parser.add_argument("--output-json", default="", type=str)
    return parser.parse_args()


def main():
    args = parse_args()
    frames_root = os.path.join(args.src_root, args.frames_name)
    gt_src = os.path.join(args.src_root, args.gt_name)
    gt_dst = os.path.join(args.dst_root, args.gt_name)

    if not os.path.isdir(frames_root):
        raise FileNotFoundError(f"Frames directory not found: {frames_root}")
    if not os.path.exists(gt_src):
        raise FileNotFoundError(f"GT pickle not found: {gt_src}")

    os.makedirs(args.dst_root, exist_ok=True)
    video_to_frames = find_frame_dirs(frames_root)
    if not video_to_frames:
        raise RuntimeError(f"No JHMDB frame directories found under {frames_root}")

    cache = load_gt_cache(gt_src)
    train_videos, test_videos, split_source = choose_splits(
        cache,
        args.src_root,
        frames_root,
        sorted(video_to_frames),
        args.train_ratio,
        args.seed,
    )

    frame_summary = prepare_frames(video_to_frames, args.dst_root, args.copy_mode, args.overwrite)
    shutil.copy2(gt_src, gt_dst)
    write_split(os.path.join(args.dst_root, "train.txt"), train_videos, "train")
    write_split(os.path.join(args.dst_root, "test.txt"), test_videos, "test")

    payload = {
        "src_root": args.src_root,
        "dst_root": args.dst_root,
        "frames_root": frames_root,
        "gt_src": gt_src,
        "gt_dst": gt_dst,
        "copy_mode": args.copy_mode,
        "split_source": split_source,
        "num_videos_discovered": len(video_to_frames),
        "num_train": len(train_videos),
        "num_test": len(test_videos),
        "frame_summary": frame_summary,
        "train_examples": sorted(train_videos)[:5],
        "test_examples": sorted(test_videos)[:5],
    }

    print("=" * 60)
    print("JHMDB Dataset Preparation")
    print("=" * 60)
    print(f"Source          : {args.src_root}")
    print(f"Destination     : {args.dst_root}")
    print(f"Copy mode       : {args.copy_mode}")
    print(f"Videos          : {len(video_to_frames)}")
    print(f"Frames copied   : {frame_summary['frames']}")
    print(f"Split source    : {split_source}")
    print(f"Train/Test      : {len(train_videos)}/{len(test_videos)}")
    if split_source == "ratio_fallback":
        print("WARNING         : No official split found in txt/GT; used deterministic class-balanced fallback.")
    if frame_summary["errors"]:
        print(f"Errors          : {len(frame_summary['errors'])}")
    print("=" * 60)

    if args.output_json:
        ensure_parent(args.output_json)
        with open(args.output_json, "w", encoding="utf-8") as file:
            json.dump(payload, file, indent=2)
        print(f"Saved summary to: {args.output_json}")


if __name__ == "__main__":
    main()
