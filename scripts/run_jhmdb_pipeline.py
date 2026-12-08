from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
from pathlib import Path
from typing import Dict, List


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run the full JHMDB pipeline end-to-end without proposal scoring training: "
            "Stage-1 linking -> Stage-2 training -> final infer/eval."
        )
    )
    parser.add_argument("--exp-name", default="jhmdb_full_pipeline_seed123")
    parser.add_argument(
        "--base-exp-dir",
        default="/data/hlf/hlf_work_data/third_weak/data_v2/experiments",
    )
    parser.add_argument(
        "--data-root",
        default="/data/hlf/hlf_work_data/third_weak/data_v2/jhmdb",
    )
    parser.add_argument(
        "--gt-pkl",
        default="/data/hlf/hlf_work_data/third_weak/data_v2/jhmdb/JHMDB-GT.pkl",
    )
    parser.add_argument(
        "--stage1-ckpt",
        default="/data/hlf/hlf_work_data/third_weak/data_v2/ckpts/stage1_best.pt",
    )
    parser.add_argument("--spatial-ckpt", default="data/ckpts/spatial_cnn.pth.tar")
    parser.add_argument("--motion-ckpt", default="data/ckpts/motion_cnn.pth.tar")
    parser.add_argument("--nproc", type=int, default=4)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--deterministic", type=int, default=1)
    parser.add_argument("--online-linking", action="store_true")
    return parser


def require_path(path: Path, label: str) -> None:
    if not path.exists():
        raise FileNotFoundError(f"Missing {label}: {path}")


def run_step(step_name: str, env: Dict[str, str], exp_name: str) -> None:
    print("=" * 60)
    print(step_name)
    print("=" * 60)
    subprocess.run(
        ["bash", "run.sh", step_name, exp_name],
        check=True,
        env=env,
    )


def infer_eval_ckpt(env: Dict[str, str], exp_name: str, ckpt_path: Path, det_name: str) -> Path:
    local_env = env.copy()
    local_env["STAGE2_CKPT"] = str(ckpt_path)
    local_env["DET_NAME"] = det_name
    run_step("infer_eval", local_env, exp_name)
    det_dir = Path(local_env["DET_DIR"])
    return det_dir / f"{Path(det_name).stem}_tube_eval.json"


def main() -> None:
    args = build_parser().parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    exp_root = Path(args.base_exp_dir) / args.exp_name
    det_dir = exp_root / "detection_results"
    save_dir = exp_root / "ckpts"
    tubelet_dir = exp_root / "tubelets"
    best_det_name = "jhmdb_full_pipeline_bestmap_tubes.pkl"
    summary_json = det_dir / "jhmdb_full_pipeline_map_sweep.json"

    require_path(Path(args.data_root) / "train.txt", "train split")
    require_path(Path(args.data_root) / "test.txt", "test split")
    require_path(Path(args.gt_pkl), "GT PKL")
    require_path(Path(args.stage1_ckpt), "Stage-1 checkpoint")
    require_path((repo_root / args.spatial_ckpt).resolve(), "spatial checkpoint")
    require_path((repo_root / args.motion_ckpt).resolve(), "motion checkpoint")

    exp_root.mkdir(parents=True, exist_ok=True)
    det_dir.mkdir(parents=True, exist_ok=True)
    save_dir.mkdir(parents=True, exist_ok=True)
    tubelet_dir.mkdir(parents=True, exist_ok=True)

    common_env = os.environ.copy()
    common_env.update(
        {
            "EXP_NAME": args.exp_name,
            "EXP_ROOT": str(exp_root),
            "DET_DIR": str(det_dir),
            "SAVE_DIR": str(save_dir),
            "TUBELET_DIR": str(tubelet_dir),
            "NPROC": str(args.nproc),
            "SEED": str(args.seed),
            "DETERMINISTIC": str(args.deterministic),
            "DATASET": "jhmdb",
            "DATA_ROOT": args.data_root,
            "GT_PKL": args.gt_pkl,
            "STAGE1_CKPT": args.stage1_ckpt,
            "SPATIAL_CKPT": args.spatial_ckpt,
            "MOTION_CKPT": args.motion_ckpt,
        }
    )

    link_env = common_env.copy()
    link_env.update(
        {
            "D_TYPE": "rgb",
            "WINDOW_STRIDE": "6",
            "SELECT_N": "300",
            "TOPK_PROPOSAL": "300",
            "BETA": "0.9",
            "GAMMA": "0.3",
            "ALPHA_BETA1": "2.0",
            "ALPHA_BETA2": "2.0",
            "ALPHA_BIAS": "-1.0",
            "ACTOR_THRESH": "0.5",
            "ASSIGNMENT_MODE": "independent",
            "SEED_NMS_IOU": "0.7",
            "ROI_CHUNK_SIZE": "4096",
            "NUM_WORKERS_LINK": "0",
        }
    )

    train_env = common_env.copy()
    train_env.update(
        {
            "D_TYPE": "twostream",
            "TWOSTREAM_FUSION": "paper",
            "FLOW_NORM_MODE": "zero_one",
            "FLOW_FLAT_MODE": "rgb_uv",
            "INIT_STAGE2_CKPT": "",
            "N_EPOCH": "10",
            "N_BATCH": "2",
            "LR": "0.00005",
            "LAMBDA_CTR": "1.0",
            "LAMBDA_STAGE2_PSEUDO": "0.2",
            "LAMBDA_STAGE2_RANK": "0.4",
            "LAMBDA_STAGE2_QUALITY": "2.0",
            "LAMBDA_STAGE2_RANK_SCORE": "1.2",
            "STAGE2_RANK_MARGIN": "0.5",
            "STAGE2_SUPPORT_TOPK": "6",
            "STAGE2_SUPPORT_BOTTOMK": "8",
            "STAGE2_SUPPORT_HARDNEG_TOPK": "24",
            "STAGE2_SUPPORT_SCORE_WEIGHT": "0.3",
            "STAGE2_SUPPORT_ATTENTION_WEIGHT": "0.0",
            "STAGE2_PSEUDO_POS_WEIGHT": "2.0",
            "STAGE2_HARDNEG_STABILITY_WEIGHT": "1.0",
            "STAGE2_HARDNEG_ACTIONNESS_WEIGHT": "0.0",
            "STAGE2_HARDNEG_UNCERTAINTY_WEIGHT": "0.0",
            "STAGE2_HARDNEG_LOW_QUALITY_WEIGHT": "0.0",
            "STAGE2_QUALITY_SCORE_WEIGHT": "1.0",
            "RANK_ATTENTION_WEIGHT": "0.4",
            "SCALE_REFINE": "0",
            "SCALE_REFINE_AFFECT_FEATURES": "0",
            "SCALE_REFINE_REEXTRACT": "0",
            "SCALE_REFINE_STRENGTH": "1.0",
            "SCALE_REFINE_AUX_WEIGHT": "0.0",
        }
    )
    if args.online_linking:
        train_env.update(
            {
                "ONLINE_LINKING": "1",
                "ONLINE_LINKING_STAGE1_CKPT": args.stage1_ckpt,
                "ONLINE_LINKING_D_TYPE": "rgb",
                "ONLINE_LINKING_SELECT_N": "300",
                "ONLINE_LINKING_TOPK_PROPOSAL": "300",
                "ONLINE_LINKING_ACTOR_THRESH": "0.5",
                "ONLINE_LINKING_ASSIGNMENT_MODE": "independent",
                "ONLINE_LINKING_SEED_NMS_IOU": "0.7",
                "ONLINE_LINKING_GAMMA": "0.3",
                "ONLINE_LINKING_ALPHA_BETA1": "2.0",
                "ONLINE_LINKING_ALPHA_BETA2": "2.0",
                "ONLINE_LINKING_ALPHA_BIAS": "-1.0",
                "ONLINE_LINKING_ROI_CHUNK_SIZE": "4096",
            }
        )

    infer_env = common_env.copy()
    infer_env.update(
        {
            "D_TYPE": "twostream",
            "TWOSTREAM_FUSION": "paper",
            "FLOW_NORM_MODE": "zero_one",
            "FLOW_FLAT_MODE": "rgb_uv",
            "EVAL_IOU_THRESH": "0.5",
            "NORM_METHOD": "224",
            "SCORE_THRESH": "0.0",
            "ACTIONNESS_THRESH": "0.0",
            "TOPK_PER_WINDOW_CLASS": "10",
            "TOPK_PER_CLASS": "50",
            "TOPK_CLASSES_PER_TUBELET": "1",
            "LINK_IOU_THRESH": "0.05",
            "FINAL_LINK_MAX_GAP": "1",
            "FINAL_LINK_MODE": "beam",
            "FINAL_LINK_BRANCH_TOPK": "2",
            "FINAL_LINK_BEAM_PER_CLASS": "64",
            "LINK_SCORE_SOURCE": "classact",
            "LINK_RANK_LOCAL_WEIGHT": "0.0",
            "LINK_ACTIONNESS_LOCAL_WEIGHT": "0.4",
            "LINK_RANK_CONSISTENCY_WEIGHT": "2.0",
            "TUBELET_NMS_IOU": "0.8",
            "FINAL_TUBE_NMS_IOU": "0.25",
            "FINAL_TUBE_SOFT_NMS_SIGMA": "0.5",
            "FINAL_TUBE_SOFT_NMS_MIN_SCORE": "0.001",
            "MAX_FINAL_TUBES_PER_VIDEO": "60",
            "MIN_TRACK_COUNT": "4",
            "MIN_FINAL_TUBE_LEN": "19",
            "FINAL_SCORE_AGG": "topk_mean",
            "FINAL_SCORE_TOPK": "3",
            "FINAL_RESCORE_LENGTH_WEIGHT": "0.0",
            "FINAL_RESCORE_STABILITY_WEIGHT": "0.0",
            "FINAL_RESCORE_UNCERTAINTY_WEIGHT": "0.0",
            "TUBELET_STABILITY_WEIGHT": "0.5",
            "TUBELET_ATTENTION_WEIGHT": "0.5",
            "TUBELET_QUALITY_WEIGHT": "0.0",
            "TUBELET_RANK_WEIGHT": "0.55",
            "TUBELET_ACTIONNESS_WEIGHT": "0.05",
            "TUBELET_UNCERTAINTY_WEIGHT": "0.0",
            "TUBELET_CLASS_CONF_MODE": "prob",
            "NEIGHBOR_SUPPORT_WEIGHT": "0.0",
            "VIDEO_CLASS_PRIOR_MODE": "none",
            "VIDEO_CLASS_PRIOR_WEIGHT": "0.2",
            "RANK_ATTENTION_WEIGHT": "0.4",
            "SCALE_REFINE": "0",
            "SCALE_REFINE_AFFECT_FEATURES": "0",
            "SCALE_REFINE_REEXTRACT": "0",
            "SCALE_REFINE_STRENGTH": "1.0",
        }
    )

    print("=" * 60)
    print("JHMDB full pipeline")
    print("=" * 60)
    print(f"EXP_NAME        : {args.exp_name}")
    print(f"EXP_ROOT        : {exp_root}")
    print(f"TUBELET_DIR     : {tubelet_dir}")
    print(f"STAGE1_CKPT     : {args.stage1_ckpt}")
    print(f"ONLINE_LINKING  : {args.online_linking}")
    print(f"Final mAP JSON  : {summary_json}")
    print("=" * 60)

    run_step("link", link_env, args.exp_name)
    run_step("train", train_env, args.exp_name)

    ckpt_dir = exp_root / "ckpts" / "jhmdb"
    epoch_ckpts: List[Path] = sorted(
        ckpt_dir.glob("stage2_epoch_*.pt"),
        key=lambda p: int(p.stem.split("_")[-1]),
    )
    if not epoch_ckpts:
        raise FileNotFoundError(f"No epoch checkpoints found in {ckpt_dir}")

    results = []
    for ckpt_path in epoch_ckpts:
        epoch = int(ckpt_path.stem.split("_")[-1])
        det_name = f"jhmdb_full_pipeline_epoch{epoch}.pkl"
        eval_json = infer_eval_ckpt(infer_env, args.exp_name, ckpt_path, det_name)
        if not eval_json.exists():
            raise FileNotFoundError(f"Missing eval json after infer_eval: {eval_json}")
        eval_data = json.loads(eval_json.read_text(encoding="utf-8"))
        diag = eval_data.get("diagnostics", {})
        results.append(
            {
                "epoch": epoch,
                "stage2_ckpt": str(ckpt_path),
                "det_name": det_name,
                "eval_json": str(eval_json),
                "mAP": eval_data.get("mAP"),
                "num_det": diag.get("num_det"),
                "avg_tube_len": diag.get("avg_tube_len"),
                "mean_best_iou": diag.get("mean_best_iou"),
                "max_best_iou": diag.get("max_best_iou"),
                "oracle_hits_at_thresh": diag.get("oracle_hits_at_thresh"),
            }
        )

    results.sort(key=lambda x: (x["mAP"] is not None, x["mAP"]), reverse=True)
    best = results[0]
    best_ckpt = Path(best["stage2_ckpt"])
    best_ckpt_out = ckpt_dir / "stage2_best_map.pt"
    shutil.copy2(best_ckpt, best_ckpt_out)

    # Re-run once with a stable final name for the chosen best checkpoint.
    best_eval_json = infer_eval_ckpt(infer_env, args.exp_name, best_ckpt_out, best_det_name)

    manifest = {
        "exp_name": args.exp_name,
        "exp_root": str(exp_root),
        "tubelet_dir": str(tubelet_dir),
        "best_stage2_ckpt": str(best_ckpt_out),
        "best_det_name": best_det_name,
        "best_eval_json": str(best_eval_json),
        "results": results,
        "best": best,
        "note": "Full JHMDB pipeline finished without proposal scoring training and without recall analysis; best checkpoint is selected by mAP only.",
    }
    summary_json.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    print("=" * 60)
    print("Done")
    print("=" * 60)
    print(summary_json)


if __name__ == "__main__":
    main()
