import os
import random
from functools import lru_cache
from typing import List, Optional, Tuple

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms


SUPPORTED_IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".JPEG", ".JPG", ".PNG")


def _list_image_files(directory: str) -> List[str]:
    if not os.path.isdir(directory):
        return []
    return [
        os.path.join(directory, name)
        for name in sorted(os.listdir(directory))
        if os.path.splitext(name)[1] in SUPPORTED_IMAGE_EXTS
    ]


def _safe_open_rgb(path: str, size: Tuple[int, int]) -> Image.Image:
    try:
        image = Image.open(path).convert("RGB")
    except Exception:
        image = Image.fromarray(np.zeros((size[1], size[0], 3), dtype=np.uint8))
    return image.resize(size, Image.BILINEAR)


def _normalize_flow_array(array: np.ndarray, flow_norm_mode: str) -> np.ndarray:
    array = array.astype(np.float32) / 255.0
    if str(flow_norm_mode).lower() == "minus_one_one":
        array = (array - 0.5) / 0.5
    elif str(flow_norm_mode).lower() != "zero_one":
        raise ValueError(f"Unsupported flow_norm_mode: {flow_norm_mode}")
    return array


def _flow_luma_to_tensor(image: Image.Image, flow_norm_mode: str) -> torch.Tensor:
    array = _normalize_flow_array(np.asarray(image.convert("L")), flow_norm_mode)
    return torch.from_numpy(array).unsqueeze(0)


class VideoDataset(Dataset):
    def __init__(
        self,
        dataset_name,
        root_dir,
        mode="train",
        n_frame=6,
        stage=1,
        all=False,
        tubelet_dir="tubelets",
        online_linking=False,
        require_tubelets=False,
        flow_window=10,
        flow_flat_mode="rgb_uv",
        flow_norm_mode="zero_one",
        load_flow=True,
        preserve_tubelet_rows=False,
    ):
        self.dataset_name = dataset_name
        self.root_dir = root_dir
        self.mode = mode
        self.n_frame = n_frame
        self.stage = stage
        self.all = all
        self.tubelet_dir = tubelet_dir
        self.online_linking = bool(online_linking)
        self.require_tubelets = bool(require_tubelets)
        self.flow_window = flow_window
        self.load_flow = bool(load_flow)
        self.preserve_tubelet_rows = bool(preserve_tubelet_rows)
        self.flow_flat_mode = str(flow_flat_mode).lower()
        if self.flow_flat_mode not in {"gray_dup", "rgb_uv", "rgb_rb"}:
            raise ValueError(f"Unsupported flow_flat_mode: {flow_flat_mode}")
        self.flow_norm_mode = str(flow_norm_mode).lower()
        if self.flow_norm_mode not in {"zero_one", "minus_one_one"}:
            raise ValueError(f"Unsupported flow_norm_mode: {flow_norm_mode}")
        self.image_size = (224, 224)

        self.raw_roi_count = 1000
        self.p = 1000 if stage == 1 else 300

        self.rgb_transform = transforms.Compose(
            [
                transforms.Resize(self.image_size),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225],
                ),
            ]
        )
        split_file = os.path.join(root_dir, f"{mode}.txt")
        with open(split_file, "r", encoding="utf-8") as file:
            lines = file.readlines()

        self.keys = []
        self.class_names = []
        self.class_to_idx = self._build_class_map(dataset_name)

        for line in lines:
            parts = line.strip().split()
            if len(parts) < 4:
                continue
            self.class_names.append(parts[1])
            self.keys.append(parts[3].replace("\\", "/"))

        if os.environ.get("RANK", "0") == "0":
            print(f"Loaded {len(self.keys)} samples for {mode} set, stage {stage}")

    def _build_class_map(self, dataset_name):
        if dataset_name == "ucf24":
            classes = [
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
        elif dataset_name == "jhmdb":
            classes = [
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
        else:
            classes = []
        return {name: idx for idx, name in enumerate(classes)}

    def _format_frame_number(self, frame_idx: int) -> str:
        if self.dataset_name == "imagenet_vod":
            return f"{frame_idx:06d}"
        return f"{frame_idx + 1:05d}"

    def _load_rgb(self, frame_path: str) -> torch.Tensor:
        image = _safe_open_rgb(frame_path, self.image_size)
        return self.rgb_transform(image)

    def _load_flat_flow_pair(self, path: str) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.flow_flat_mode == "gray_dup":
            flow_img = _safe_open_rgb(path, self.image_size).convert("L")
            gray = _flow_luma_to_tensor(flow_img, self.flow_norm_mode)
            return gray, gray

        image = _safe_open_rgb(path, self.image_size)
        array = _normalize_flow_array(np.asarray(image), self.flow_norm_mode)
        if self.flow_flat_mode == "rgb_rb":
            first = array[:, :, 0]
            second = array[:, :, 2]
        else:
            first = array[:, :, 0]
            second = array[:, :, 1]
        return torch.from_numpy(first).unsqueeze(0), torch.from_numpy(second).unsqueeze(0)

    def _make_flow_loader(self, video_path: str):
        flow_dir = os.path.join(video_path, "flow")
        u_files = _list_image_files(os.path.join(flow_dir, "u"))
        v_files = _list_image_files(os.path.join(flow_dir, "v"))
        flat_files = [] if u_files and v_files else _list_image_files(flow_dir)
        frame_count = min(len(u_files), len(v_files)) if u_files and v_files else len(flat_files)

        @lru_cache(maxsize=self.flow_window)
        def load_pair(index):
            if flat_files:
                return self._load_flat_flow_pair(flat_files[index])
            return tuple(
                _flow_luma_to_tensor(_safe_open_rgb(files[index], self.image_size), self.flow_norm_mode)
                for files in (u_files, v_files)
            )

        def load_stack(center_idx):
            if not frame_count:
                return torch.zeros((self.flow_window * 2, *self.image_size), dtype=torch.float32)
            channels = []
            for offset in range(self.flow_window):
                channels.extend(load_pair(min(center_idx + offset, frame_count - 1)))
            return torch.cat(channels, dim=0)

        return load_stack

    def _sanitize_rois(self, roi_tensor: torch.Tensor, limit: int) -> torch.Tensor:
        if roi_tensor.ndim == 1:
            roi_tensor = roi_tensor.unsqueeze(0)
        elif roi_tensor.ndim > 2:
            roi_tensor = roi_tensor.reshape(-1, 4)

        roi_tensor = roi_tensor[:, :4].float()
        if roi_tensor.numel() == 0:
            return torch.zeros((limit, 4), dtype=torch.float32)

        roi_tensor[:, 0::2] = roi_tensor[:, 0::2].clamp_(0, self.image_size[0] - 1)
        roi_tensor[:, 1::2] = roi_tensor[:, 1::2].clamp_(0, self.image_size[1] - 1)

        x1 = torch.minimum(roi_tensor[:, 0], roi_tensor[:, 2])
        y1 = torch.minimum(roi_tensor[:, 1], roi_tensor[:, 3])
        x2 = torch.maximum(roi_tensor[:, 0], roi_tensor[:, 2])
        y2 = torch.maximum(roi_tensor[:, 1], roi_tensor[:, 3])

        roi_tensor = torch.stack([x1, y1, x2, y2], dim=1)
        valid = (x2 - x1 >= 1.0) & (y2 - y1 >= 1.0)
        roi_tensor = roi_tensor[valid]

        if roi_tensor.shape[0] == 0:
            return torch.zeros((limit, 4), dtype=torch.float32)

        if roi_tensor.shape[0] >= limit:
            return roi_tensor[:limit]

        pad = torch.zeros((limit - roi_tensor.shape[0], 4), dtype=roi_tensor.dtype)
        return torch.cat([roi_tensor, pad], dim=0)

    def _load_roi(self, video_path: str, frame_idx: int, limit: int) -> torch.Tensor:
        frame_num = self._format_frame_number(frame_idx)
        roi_path = os.path.join(video_path, "rois", f"{frame_num}.npy")

        if not os.path.exists(roi_path) and self.dataset_name == "imagenet_vod":
            roi_path = os.path.join(video_path, "rois", f"{frame_idx:06d}.npy")

        if not os.path.exists(roi_path):
            return torch.zeros((limit, 4), dtype=torch.float32)

        roifile = np.load(roi_path, allow_pickle=True)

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

        return self._sanitize_rois(roi_tensor, limit)

    def _find_tubelet_file(self, video_name: str) -> Optional[str]:
        stem = f"{os.path.basename(video_name)}_tubelets"
        class_name = os.path.dirname(video_name)
        candidates = [
            os.path.join(self.tubelet_dir, self.dataset_name, class_name, f"{stem}.npz"),
            os.path.join(self.tubelet_dir, class_name, f"{stem}.npz"),
            os.path.join(self.root_dir, self.tubelet_dir, class_name, f"{stem}.npz"),
            os.path.join(self.root_dir, self.tubelet_dir, self.dataset_name, class_name, f"{stem}.npz"),
            os.path.join(self.tubelet_dir, self.dataset_name, class_name, f"{stem}.npy"),
            os.path.join(self.tubelet_dir, class_name, f"{stem}.npy"),
            os.path.join(self.root_dir, self.tubelet_dir, class_name, f"{stem}.npy"),
            os.path.join(self.root_dir, self.tubelet_dir, self.dataset_name, class_name, f"{stem}.npy"),
        ]
        for candidate in candidates:
            if os.path.exists(candidate):
                return candidate
        return None

    def _read_tubelets(self, video_name: str):
        path = self._find_tubelet_file(video_name)
        if path is None:
            if self.require_tubelets:
                raise FileNotFoundError(f"Missing tubelet file for video: {video_name}")
            return None, None

        try:
            payload = np.load(path, allow_pickle=False)
            if isinstance(payload, np.lib.npyio.NpzFile):
                with payload:
                    tubelets = payload["tubelets"]
                    starts = payload["window_starts"] if "window_starts" in payload.files else None
            else:
                tubelets, starts = payload, None
            if tubelets.ndim == 2:
                tubelets = tubelets[None, ...]
            if tubelets.ndim != 3 or not len(tubelets):
                raise ValueError(f"Unexpected tubelet shape: {tubelets.shape}")
            if starts is not None and (starts.ndim != 1 or len(starts) != len(tubelets)):
                raise ValueError("Window starts must match the cached tubelets")
        except (OSError, KeyError, ValueError) as exc:
            if self.require_tubelets:
                raise RuntimeError(f"Invalid tubelets for {video_name}: {path}") from exc
            return None, None
        return tubelets, starts

    def _apply_tubelets(self, rois: List[torch.Tensor], selected_window: torch.Tensor) -> List[torch.Tensor]:
        selected_rois = []
        for frame_offset, frame_rois in enumerate(rois):
            if frame_offset >= selected_window.shape[1]:
                selected_rois.append(self._sanitize_rois(frame_rois, self.p))
                continue

            raw_indices = selected_window[:, frame_offset]
            valid_mask = raw_indices >= 0
            selected = torch.zeros((selected_window.shape[0], 4), dtype=frame_rois.dtype)
            if valid_mask.any() and frame_rois.shape[0] > 0:
                indices = raw_indices[valid_mask].clamp_(0, frame_rois.shape[0] - 1)
                selected[valid_mask] = frame_rois.index_select(0, indices)
            selected_rois.append(selected if self.preserve_tubelet_rows else self._sanitize_rois(selected, self.p))

        return selected_rois

    def __getitem__(self, idx):
        video_name = self.keys[idx]
        video_path = os.path.join(self.root_dir, video_name)
        rgb_files = _list_image_files(os.path.join(video_path, "rgb"))

        if self.stage == 1:
            label = torch.tensor(
                [0.0 if self.dataset_name == "imagenet_vod" else 1.0],
                dtype=torch.float32,
            )
        else:
            label = torch.tensor(self.class_to_idx.get(self.class_names[idx], 0), dtype=torch.long)

        if not rgb_files:
            rgb_tensor = torch.zeros((self.n_frame, 3, self.image_size[1], self.image_size[0]), dtype=torch.float32)
            flow_tensor = torch.zeros(
                (self.n_frame, self.flow_window * 2, self.image_size[1], self.image_size[0]),
                dtype=torch.float32,
            )
            roi_tensor = torch.zeros((self.n_frame, self.p, 4), dtype=torch.float32)
            return rgb_tensor, flow_tensor, roi_tensor, label, video_name

        offline = self.stage == 2 and not self.online_linking
        tubelets, starts = self._read_tubelets(video_name) if offline else (None, None)
        max_start = max(0, len(rgb_files) - self.n_frame)
        window_idx = 0
        if self.all:
            start_idx, end_idx = 0, len(rgb_files)
            if starts is not None and starts[0] != 0:
                raise ValueError(f"Expected an initial tubelet window at frame 0 for {video_name}")
        elif starts is not None:
            # Proposal indices are local to their original frames.
            last_start = len(rgb_files) - 1 if self.preserve_tubelet_rows else max_start
            eligible = np.flatnonzero((starts >= 0) & (starts <= last_start))
            if not len(eligible):
                raise ValueError(f"No aligned tubelet window for {video_name}")
            window_idx = int(random.choice(eligible))
            start_idx = int(starts[window_idx])
            end_idx = min(start_idx + self.n_frame, len(rgb_files))
        else:
            start_idx = random.randint(0, max_start)
            end_idx = min(start_idx + self.n_frame, len(rgb_files))
            if tubelets is not None:
                window_idx = min(start_idx, len(tubelets) - 1)
        selected = torch.as_tensor(tubelets[window_idx], dtype=torch.long) if tubelets is not None else None

        rgb_frames = []
        flow_frames = []
        load_flow = self._make_flow_loader(video_path) if self.load_flow else None
        raw_rois = []
        raw_limit = self.raw_roi_count if self.stage == 2 else self.p

        for frame_idx in range(start_idx, end_idx):
            rgb_frames.append(self._load_rgb(rgb_files[frame_idx]))
            flow_frames.append(load_flow(frame_idx) if load_flow is not None else torch.empty(0))
            raw_rois.append(self._load_roi(video_path, frame_idx, raw_limit))

        if selected is not None:
            rois = self._apply_tubelets(raw_rois, selected)
        elif offline:
            rois = [self._sanitize_rois(roi, self.p) for roi in raw_rois]
        else:
            rois = raw_rois

        if self.all:
            # Tubelet generation needs the full video sequence instead of a fixed n_frame crop.
            rgb_tensor = torch.stack(rgb_frames, dim=0)
            flow_tensor = torch.stack(flow_frames, dim=0)
            roi_tensor = torch.stack(rois, dim=0)
            return rgb_tensor, flow_tensor, roi_tensor, label, video_name

        while len(rgb_frames) < self.n_frame:
            rgb_frames.append(rgb_frames[-1].clone())
            flow_frames.append(flow_frames[-1].clone())
            raw_rois.append(raw_rois[-1].clone())

        if selected is not None:
            rois = self._apply_tubelets(raw_rois, selected)
        elif offline:
            rois = [self._sanitize_rois(roi, self.p) for roi in raw_rois]
        else:
            rois = raw_rois
        rgb_tensor = torch.stack(rgb_frames[: self.n_frame], dim=0)
        flow_tensor = torch.stack(flow_frames[: self.n_frame], dim=0)
        roi_tensor = torch.stack(rois[: self.n_frame], dim=0)
        return rgb_tensor, flow_tensor, roi_tensor, label, video_name

    def __len__(self):
        return len(self.keys)

    @property
    def n_class(self):
        if self.dataset_name == "ucf_sports":
            return 10
        if self.dataset_name == "ucf24":
            return 24
        if self.dataset_name == "jhmdb":
            return 21
        if self.dataset_name == "imagenet_vod":
            return 400
        raise ValueError(f"Unsupported dataset: {self.dataset_name}")


class ImageDataset(Dataset):
    def __init__(self, dataset_name="ucf24", root_dir="./data", debug=False):
        self.root_dir = root_dir
        self.dataset_name = dataset_name
        self.debug = debug
        self.keys = []

        split_candidates = [
            os.path.join(root_dir, "train.txt"),
            os.path.join(root_dir, "test.txt"),
            os.path.join("./data", f"{dataset_name}.txt"),
        ]

        video_entries = []
        for split_file in split_candidates:
            if not os.path.exists(split_file):
                continue
            with open(split_file, "r", encoding="utf-8") as file:
                for line in file:
                    parts = line.strip().split()
                    if len(parts) >= 4:
                        video_entries.append(parts[3].replace("\\", "/"))

        seen = set()
        for video_name in video_entries:
            if video_name in seen:
                continue
            seen.add(video_name)
            self.keys.extend(_list_image_files(os.path.join(root_dir, video_name, "rgb")))

        print(f"ImageDataset: Loaded {len(self.keys)} images from {len(seen)} videos in {dataset_name}")

    def __len__(self):
        return len(self.keys)

    def __getitem__(self, idx):
        frame_path = self.keys[idx]
        image = _safe_open_rgb(frame_path, (224, 224))
        rgb = transforms.ToTensor()(image)
        return rgb, frame_path
