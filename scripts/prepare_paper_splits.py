"""Prepare the first annotation split without changing the source datasets."""

import argparse
import json
import pickle
from pathlib import Path


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp"}
SPLIT_SIZES = {"jhmdb": (660, 268), "ucf24": (2284, 910)}


def read_splits(path, dataset):
    with path.open("rb") as file:
        cache = pickle.load(file, encoding="latin1")
    splits = {}
    for split, size in zip(("train", "test"), SPLIT_SIZES[dataset]):
        key = split + "_videos"
        videos = cache.get(key, cache.get(key.encode()))[0]
        names = [name.decode() if isinstance(name, bytes) else name for name in videos]
        if len(names) != size or len(set(names)) != size:
            raise ValueError(f"Unexpected {dataset} {split} split size: {len(names)}")
        splits[split] = names
    if set(splits["train"]) & set(splits["test"]):
        raise ValueError(f"{dataset}: training and test videos overlap")
    return splits


def images(path):
    return sorted(p for p in path.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES)


def symlink(source, destination):
    if destination.is_symlink() and destination.resolve() == source.resolve():
        return
    destination.symlink_to(source, target_is_directory=source.is_dir())


def prepare(dataset, source, gt, output):
    splits = read_splits(gt, dataset)
    source = source.resolve()
    output.mkdir(parents=True, exist_ok=True)
    counts = {}
    for split, videos in splits.items():
        missing_frames = 0
        missing_videos = 0
        for video in videos:
            src = source / video
            dst = output / video
            rgb = images(src / "rgb")
            flow = src / "flow"
            flow_dirs = [flow / "u", flow / "v"] if (flow / "u").is_dir() else [flow]
            if not rgb or any(not images(folder) for folder in flow_dirs):
                raise ValueError(f"Missing RGB or flow at {src}")
            if any(frame.stem != f"{index:05d}" for index, frame in enumerate(rgb, 1)):
                raise ValueError(f"Unexpected RGB frame numbering at {src}")
            dst.mkdir(parents=True, exist_ok=True)
            symlink(src / "rgb", dst / "rgb")
            symlink(flow, dst / "flow")
            roi_path = dst / "rois"
            expected = [frame.with_suffix(".npy").name for frame in rgb]
            original = src / "rois"
            if not roi_path.exists() and all((original / name).is_file() for name in expected):
                symlink(original, roi_path)
            elif not roi_path.is_symlink():
                roi_path.mkdir(exist_ok=True)
                for name in expected:
                    if not (roi_path / name).exists() and (original / name).is_file():
                        symlink(original / name, roi_path / name)
            absent = sum(not (roi_path / name).is_file() for name in expected)
            missing_frames += absent
            missing_videos += bool(absent)
        counts[split] = {
            "videos": len(videos), "missing_roi_videos": missing_videos,
            "missing_roi_frames": missing_frames,
        }
        lines = [f"{index} {video.split('/')[0]} {split} {video}\n" for index, video in enumerate(videos)]
        (output / f"{split}.txt").write_text("".join(lines), encoding="utf-8")
    manifest = {"dataset": dataset, "split_index": 0, "source": str(source), "gt": str(gt.resolve()), **counts}
    (output / "coverage.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=SPLIT_SIZES)
    parser.add_argument("source", type=Path)
    parser.add_argument("gt", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    print(json.dumps(prepare(args.dataset, args.source, args.gt, args.output), indent=2))
