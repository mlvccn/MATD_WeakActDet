"""Run the MATD release on the annotation split with the paper's reported settings."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from prepare_paper_splits import SPLIT_SIZES, read_splits


REPO = Path(__file__).resolve().parents[1]
COEFFICIENTS = {"baseline": (2, 2, -1), "no-b": (2, 2, 0), "no-b-beta1": (1, 1, 0)}
PROFILE = {
    "SEED": "123",
    "DETERMINISTIC": "1",
    "N_FRAME": "6",
    "N_EPOCH": "10",
    "LR": "0.0001",
    "LAMBDA_CTR": "1.0",
    "LAMBDA_STAGE2_PSEUDO": "0",
    "LAMBDA_STAGE2_RANK": "0",
    "LAMBDA_STAGE2_QUALITY": "0",
    "LAMBDA_STAGE2_RANK_SCORE": "0",
    "INIT_STAGE2_CKPT": "",
    "PAPER_BCE": "1",
    "PAPER_ATTENTION": "1",
    "STAGE2_TEMPORAL_POOL": "weighted_mean",
    "NO_VALIDATION": "1",
    "REQUIRE_TUBELETS": "1",
    "ONLINE_LINKING": "0",
    "D_TYPE": "twostream",
    "TWOSTREAM_FUSION": "paper",
    "FLOW_FLAT_MODE": "rgb_uv",
    "FLOW_NORM_MODE": "zero_one",
    "SCALE_REFINE": "1",
    "SCALE_REFINE_AFFECT_FEATURES": "1",
    "SCALE_REFINE_REEXTRACT": "0",
    "RANK_ATTENTION_WEIGHT": "0",
    "GAMMA": "0.3",
    "SCORE_THRESH": "0.5",
    "ACTIONNESS_THRESH": "0",
    "TUBELET_CLASS_CONF_MODE": "sigmoid",
    "TUBELET_STABILITY_WEIGHT": "0",
    "TUBELET_ATTENTION_WEIGHT": "0",
    "TUBELET_RANK_WEIGHT": "0",
    "TUBELET_ACTIONNESS_WEIGHT": "0",
    "LINK_SCORE_SOURCE": "classact",
    "LINK_ACTIONNESS_LOCAL_WEIGHT": "0",
    "LINK_RANK_CONSISTENCY_WEIGHT": "0",
    "LINK_IOU_THRESH": "0",
    "FINAL_LINK_MODE": "hungarian",
    "FINAL_LINK_MAX_GAP": "0",
    "TUBELET_NMS_IOU": "0",
    "FINAL_TUBE_NMS_IOU": "0.3",
    "FINAL_TUBE_SOFT_NMS_SIGMA": "0",
    "TOPK_PER_WINDOW_CLASS": "300",
    "TOPK_PER_CLASS": "3000",
    "TOPK_CLASSES_PER_TUBELET": "1",
    "MAX_FINAL_TUBES_PER_VIDEO": "0",
    "MIN_TRACK_COUNT": "1",
    "MIN_FINAL_TUBE_LEN": "1",
    "FINAL_SCORE_AGG": "mean",
    "NORM_METHOD": "224",
    "TUBE_IOU_MODE": "area_union",
    "AP_MODE": "mean_precision",
    "NUM_WORKERS_TRAIN": "2",
    "BACKBONE_BATCH_SIZE": "32",
    "ROI_CHUNK_SIZE": "2048",
}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=SPLIT_SIZES)
    for name in ("data-root", "gt-pkl", "stage1-ckpt", "spatial-ckpt", "motion-ckpt", "output"):
        parser.add_argument("--" + name, type=lambda path: Path(path).resolve(), required=True)
    parser.add_argument("--nproc", type=int, default=1)
    parser.add_argument("--microbatch", type=int, default=2)
    parser.add_argument("--master-port", type=int, default=29821)
    parser.add_argument("--phase", choices=("link", "train-eval", "all"), default="all")
    parser.add_argument("--variant", choices=COEFFICIENTS, action="append")
    parser.add_argument("--paper-architecture", action="store_true",
                        help="Use the paper MAT, RGB scale head, and Stage-2 equations.")
    parser.add_argument("--stabilize-paper-heads", action="store_true",
                        help="Initialize box scale to one, bound it to [0.8, 1.25], and normalize TFD in log space.")
    parser.add_argument("--paper-postprocess", action="store_true",
                        help="Match proposal indices to Stage 1 and disable the extra beam cap.")
    parser.add_argument("--evaluate-checkpoint", type=lambda path: Path(path).resolve(),
                        help="Evaluate an existing Stage-2 checkpoint in a single selected variant.")

    args = parser.parse_args()
    if args.nproc < 1 or args.microbatch < 1 or 8 % (args.nproc * args.microbatch):
        parser.error("nproc × microbatch must divide the paper's batch size of 8")
    if args.stabilize_paper_heads and not args.paper_architecture:
        parser.error("--stabilize-paper-heads requires --paper-architecture")
    if args.evaluate_checkpoint and (args.phase != "train-eval" or len(args.variant or []) != 1):
        parser.error("--evaluate-checkpoint requires --phase train-eval and exactly one --variant")
    return args


def run(command, env, log_path):
    print(f"Running {command[0]} {command[1]} · {log_path}", flush=True)
    with log_path.open("a", encoding="utf-8") as log:
        log.write(json.dumps(command) + "\n")
        log.flush()
        subprocess.run(command, cwd=REPO, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)


def verify_split(root, splits):
    for split, expected in splits.items():
        entries = (root / f"{split}.txt").read_text(encoding="utf-8").splitlines()
        names = [line.split()[3] for line in entries if line.strip()]
        if sorted(names) != sorted(expected):
            raise ValueError(f"{root}/{split}.txt differs from annotation split")
        for video in names:
            rgb = root / video / "rgb"
            roi = rgb.with_name("rois")
            frame_names = [img.stem for img in rgb.iterdir() if img.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}]
            if not frame_names or any(not (roi / (stem + ".npy")).is_file() for stem in frame_names):
                raise ValueError(f"{video} is missing frames or ROI files")


def link(args, env, launcher, variants):
    primary, *remaining = variants
    beta1, beta2, bias = COEFFICIENTS[primary]
    command = [
        launcher, f"--master_port={args.master_port}", f"--nproc_per_node={args.nproc}",
        "link_tubelets.py", "--dataset", args.dataset, "--dataroot_dir", str(args.data_root),
        "--mode", "both", "--d_type", "rgb", "--spatial_ckpt", str(args.spatial_ckpt),
        "--atp_ckpt", str(args.stage1_ckpt), "--n_frame", "6", "--window_stride", "6",
        "--select_n", "300", "--topk_proposal", "300", "--gamma", "0.3",
        "--assignment_mode", "hungarian", "--alpha_beta1", str(beta1), "--alpha_beta2", str(beta2),
        "--alpha_bias", str(bias), "--backbone_batch_size", "64" if args.dataset == "jhmdb" else "32",
        "--roi_chunk_size", "4096" if args.dataset == "jhmdb" else "2048", "--skip_existing",
        "--output_dir", str(args.output / primary / "tubelets"),
        "--log_dir", str(args.output / "link-logs"),
    ]
    if args.paper_architecture:
        command.append("--paper-linking")
    for variant in remaining:
        command.extend(["--additional-alpha-config", str(args.output / variant / "tubelets"),
                        *map(str, COEFFICIENTS[variant])])
    run(command, env, args.output / "link.log")


def main():
    args = parse_args()
    variants = args.variant or list(COEFFICIENTS)
    splits = read_splits(args.gt_pkl, args.dataset)
    verify_split(args.data_root, splits)
    for checkpoint in (args.stage1_ckpt, args.spatial_ckpt, args.motion_ckpt):
        if not checkpoint.is_file():
            raise FileNotFoundError(checkpoint)
    args.output.mkdir(parents=True, exist_ok=True)
    bin_dir = Path(sys.executable).parent
    env = dict(os.environ, **PROFILE)
    env.update(
        PATH=str(bin_dir) + os.pathsep + os.environ["PATH"], DATASET=args.dataset,
        DATA_ROOT=str(args.data_root), GT_PKL=str(args.gt_pkl), STAGE1_CKPT=str(args.stage1_ckpt),
        SPATIAL_CKPT=str(args.spatial_ckpt), MOTION_CKPT=str(args.motion_ckpt), NPROC=str(args.nproc),
        N_BATCH=str(args.microbatch), GRAD_ACCUM_STEPS=str(8 // (args.nproc * args.microbatch)),
        MATD_MASTER_PORT=str(args.master_port), EVAL_IOU_THRESH="0.5" if args.dataset == "jhmdb" else "0.2",
    )
    if args.paper_architecture:
        env.update(PAPER_ARCHITECTURE="1")
    if args.stabilize_paper_heads:
        env.update(STABILIZE_PAPER_HEADS="1")
    if args.paper_architecture or args.paper_postprocess:
        env.update(ALIGN_PROPOSAL_INDICES="1", FINAL_LINK_BEAM_PER_CLASS="0")
    if args.evaluate_checkpoint and not args.evaluate_checkpoint.is_file():
        raise FileNotFoundError(args.evaluate_checkpoint)
    if args.phase in ("link", "all"):
        link(args, env, str(bin_dir / "torchrun"), variants)
    if args.phase == "link":
        return
    for variant in variants:
        root = args.output / variant
        for video in splits["train"] + splits["test"]:
            if not (root / "tubelets" / args.dataset / f"{video}_tubelets.npz").is_file():
                raise FileNotFoundError(f"{variant}: missing tubelets for {video}")
        beta1, beta2, bias = map(str, COEFFICIENTS[variant])
        last = root / "ckpts" / args.dataset / "stage2_epoch_9.pt"
        case = dict(env, EXP_ROOT=str(root), STAGE2_CKPT=str(args.evaluate_checkpoint or last), DET_NAME="paper_tubes.pkl",
                    ALPHA_BETA1=beta1, ALPHA_BETA2=beta2, ALPHA_BIAS=bias)
        config = {key: case[key] for key in PROFILE}
        config.update({key: case[key] for key in (
            "DATASET", "DATA_ROOT", "GT_PKL", "STAGE1_CKPT", "SPATIAL_CKPT", "MOTION_CKPT", "NPROC",
            "N_BATCH", "GRAD_ACCUM_STEPS", "EVAL_IOU_THRESH", "ALPHA_BETA1", "ALPHA_BETA2", "ALPHA_BIAS",
        )})
        if args.paper_architecture:
            config.update(PAPER_ARCHITECTURE="1")
        if args.stabilize_paper_heads:
            config.update(STABILIZE_PAPER_HEADS="1", BOX_SCALE_RANGE=[0.8, 1.25], FRAME_WEIGHT_NORMALIZATION="log_space")
        if args.paper_architecture or args.paper_postprocess:
            config.update(ALIGN_PROPOSAL_INDICES="1", FINAL_LINK_BEAM_PER_CLASS="0")
        if args.evaluate_checkpoint:
            config["STAGE2_CKPT"] = str(args.evaluate_checkpoint)
        manifest = root / "paper_config.json"
        if manifest.exists() and json.loads(manifest.read_text(encoding="utf-8")) != config:
            raise ValueError(f"Existing run has a different configuration: {root}")
        manifest.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
        if args.evaluate_checkpoint is None and not last.is_file():
            run(["bash", "run.sh", "train", variant], case, root / "train.log")
        if not (root / "detection_results" / "paper_tubes_tube_eval.json").is_file():
            run(["bash", "run.sh", "infer_eval", variant], case, root / "infer_eval.log")


if __name__ == "__main__":
    main()
