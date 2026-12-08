#!/usr/bin/env bash
set -euo pipefail

# Usage:
#   bash run.sh
#   bash run.sh all exp_link_b0.9_sel300_top300
#   bash run.sh link exp_link_b0.9_sel300_top300
#   bash run.sh train exp_link_b0.9_sel300_top300
#   bash run.sh infer exp_link_b0.9_sel300_top300
#   bash run.sh eval exp_link_b0.9_sel300_top300
#
# Environment overrides are supported, for example:
#   NPROC=8 BETA=0.8 SELECT_N=200 bash run.sh link exp_beta0.8_sel200
#   SCALE_REFINE=0 DET_NAME=ucf24_stage2_final_tubes_raw.pkl bash run.sh infer exp_xxx

MODE="${1:-all}"
EXP_NAME="${2:-exp_link_b0.9_sel300_top300}"

NPROC="${NPROC:-4}"
MATD_MASTER_PORT="${MATD_MASTER_PORT:-29500}"
DATASET="${DATASET:-jhmdb}"
DATA_ROOT="${DATA_ROOT:-data/jhmdb}"
GT_PKL="${GT_PKL:-data/JHMDB-GT.pkl}"
SPATIAL_CKPT="${SPATIAL_CKPT:-data/ckpts/spatial_cnn.pth.tar}"
MOTION_CKPT="${MOTION_CKPT:-data/ckpts/motion_cnn.pth.tar}"
STAGE1_CKPT="${STAGE1_CKPT:-data/ckpts/output1/jhmdb/stage1_best.pt}"
D_TYPE="${D_TYPE:-rgb}"
MODE_SPLIT="${MODE_SPLIT:-both}"
TWOSTREAM_FUSION="${TWOSTREAM_FUSION:-paper}"
FLOW_FLAT_MODE="${FLOW_FLAT_MODE:-rgb_uv}"
FLOW_NORM_MODE="${FLOW_NORM_MODE:-zero_one}"
ATTENTION_QUALITY_POWER="${ATTENTION_QUALITY_POWER:-0.0}"
RANK_ATTENTION_WEIGHT="${RANK_ATTENTION_WEIGHT:-0.0}"
STAGE2_TEMPORAL_MODE="${STAGE2_TEMPORAL_MODE:-legacy}"
STAGE2_TEMPORAL_KERNEL="${STAGE2_TEMPORAL_KERNEL:-3}"
STAGE2_TEMPORAL_POOL="${STAGE2_TEMPORAL_POOL:-weighted_mean_max}"

N_FRAME="${N_FRAME:-6}"
WINDOW_STRIDE="${WINDOW_STRIDE:-${N_FRAME}}"
SELECT_N="${SELECT_N:-300}"
TOPK_PROPOSAL="${TOPK_PROPOSAL:-300}"
BETA="${BETA:-0.9}"
GAMMA="${GAMMA:-0.3}"
ALPHA_BETA1="${ALPHA_BETA1:-2.0}"
ALPHA_BETA2="${ALPHA_BETA2:-2.0}"
ALPHA_BIAS="${ALPHA_BIAS:--1.0}"
ACTOR_THRESH="${ACTOR_THRESH:-0.5}"
ASSIGNMENT_MODE="${ASSIGNMENT_MODE:-independent}"
SEED_NMS_IOU="${SEED_NMS_IOU:-0.7}"

N_EPOCH="${N_EPOCH:-10}"
N_BATCH="${N_BATCH:-2}"
SEED="${SEED:-123}"
DETERMINISTIC="${DETERMINISTIC:-1}"
CUBLAS_WORKSPACE_CONFIG="${CUBLAS_WORKSPACE_CONFIG:-:4096:8}"
LR="${LR:-1e-4}"
LAMBDA_CTR="${LAMBDA_CTR:-1.0}"
LAMBDA_STAGE2_PSEUDO="${LAMBDA_STAGE2_PSEUDO:-0.2}"
LAMBDA_STAGE2_RANK="${LAMBDA_STAGE2_RANK:-0.4}"
LAMBDA_STAGE2_QUALITY="${LAMBDA_STAGE2_QUALITY:-2.0}"
LAMBDA_STAGE2_RANK_SCORE="${LAMBDA_STAGE2_RANK_SCORE:-1.2}"
SCALE_REFINE_TRAIN_START_EPOCH="${SCALE_REFINE_TRAIN_START_EPOCH:-0}"
STAGE2_RANK_MARGIN="${STAGE2_RANK_MARGIN:-0.5}"
STAGE2_SUPPORT_TOPK="${STAGE2_SUPPORT_TOPK:-6}"
STAGE2_SUPPORT_BOTTOMK="${STAGE2_SUPPORT_BOTTOMK:-8}"
STAGE2_SUPPORT_HARDNEG_TOPK="${STAGE2_SUPPORT_HARDNEG_TOPK:-24}"
STAGE2_SUPPORT_SCORE_WEIGHT="${STAGE2_SUPPORT_SCORE_WEIGHT:-0.3}"
STAGE2_SUPPORT_ATTENTION_WEIGHT="${STAGE2_SUPPORT_ATTENTION_WEIGHT:-0.0}"
STAGE2_HARDNEG_STABILITY_WEIGHT="${STAGE2_HARDNEG_STABILITY_WEIGHT:-1.0}"
STAGE2_HARDNEG_ACTIONNESS_WEIGHT="${STAGE2_HARDNEG_ACTIONNESS_WEIGHT:-0.0}"
STAGE2_HARDNEG_UNCERTAINTY_WEIGHT="${STAGE2_HARDNEG_UNCERTAINTY_WEIGHT:-0.0}"
STAGE2_HARDNEG_LOW_QUALITY_WEIGHT="${STAGE2_HARDNEG_LOW_QUALITY_WEIGHT:-0.0}"
STAGE2_QUALITY_SCORE_WEIGHT="${STAGE2_QUALITY_SCORE_WEIGHT:-1.0}"
STAGE2_HARDNEG_LOW_ACTIONNESS_THRESH="${STAGE2_HARDNEG_LOW_ACTIONNESS_THRESH:-0.035}"
STAGE2_HARDNEG_HIGH_UNCERTAINTY_THRESH="${STAGE2_HARDNEG_HIGH_UNCERTAINTY_THRESH:-0.94}"
STAGE2_PSEUDO_POS_WEIGHT="${STAGE2_PSEUDO_POS_WEIGHT:-2.0}"
NUM_WORKERS_LINK="${NUM_WORKERS_LINK:-0}"
NUM_WORKERS_TRAIN="${NUM_WORKERS_TRAIN:-4}"
BACKBONE_BATCH_SIZE="${BACKBONE_BATCH_SIZE:-64}"
ROI_CHUNK_SIZE="${ROI_CHUNK_SIZE:-4096}"
MAX_VIDEOS="${MAX_VIDEOS:-}"
SKIP_EXISTING="${SKIP_EXISTING:-0}"
VIDEO_FILTER_FILE="${VIDEO_FILTER_FILE:-}"
ONLINE_LINKING="${ONLINE_LINKING:-0}"
ONLINE_LINKING_STAGE1_CKPT="${ONLINE_LINKING_STAGE1_CKPT:-${STAGE1_CKPT}}"
ONLINE_LINKING_D_TYPE="${ONLINE_LINKING_D_TYPE:-rgb}"
ONLINE_LINKING_SELECT_N="${ONLINE_LINKING_SELECT_N:-80}"
ONLINE_LINKING_TOPK_PROPOSAL="${ONLINE_LINKING_TOPK_PROPOSAL:-80}"
ONLINE_LINKING_ACTOR_THRESH="${ONLINE_LINKING_ACTOR_THRESH:-0.95}"
ONLINE_LINKING_ASSIGNMENT_MODE="${ONLINE_LINKING_ASSIGNMENT_MODE:-independent}"
ONLINE_LINKING_SEED_NMS_IOU="${ONLINE_LINKING_SEED_NMS_IOU:-0.7}"
ONLINE_LINKING_GAMMA="${ONLINE_LINKING_GAMMA:-0.3}"
ONLINE_LINKING_ALPHA_BETA1="${ONLINE_LINKING_ALPHA_BETA1:-2.0}"
ONLINE_LINKING_ALPHA_BETA2="${ONLINE_LINKING_ALPHA_BETA2:-2.0}"
ONLINE_LINKING_ALPHA_BIAS="${ONLINE_LINKING_ALPHA_BIAS:--1.0}"
ONLINE_LINKING_ROI_CHUNK_SIZE="${ONLINE_LINKING_ROI_CHUNK_SIZE:-4096}"

SCORE_THRESH="${SCORE_THRESH:-0.2}"
ACTIONNESS_THRESH="${ACTIONNESS_THRESH:-0.5}"
LINK_IOU_THRESH="${LINK_IOU_THRESH:-0.3}"
FINAL_LINK_MAX_GAP="${FINAL_LINK_MAX_GAP:-1}"
FINAL_LINK_MODE="${FINAL_LINK_MODE:-hungarian}"
FINAL_LINK_BRANCH_TOPK="${FINAL_LINK_BRANCH_TOPK:-1}"
FINAL_LINK_BEAM_PER_CLASS="${FINAL_LINK_BEAM_PER_CLASS:-64}"
LINK_SCORE_SOURCE="${LINK_SCORE_SOURCE:-classact}"
LINK_RANK_LOCAL_WEIGHT="${LINK_RANK_LOCAL_WEIGHT:-0.5}"
LINK_ACTIONNESS_LOCAL_WEIGHT="${LINK_ACTIONNESS_LOCAL_WEIGHT:-0.4}"
LINK_RANK_CONSISTENCY_WEIGHT="${LINK_RANK_CONSISTENCY_WEIGHT:-2.0}"
FINAL_LINK_CONTINUATION_BONUS="${FINAL_LINK_CONTINUATION_BONUS:-0.0}"
FINAL_LINK_CONTINUATION_CAP="${FINAL_LINK_CONTINUATION_CAP:-8}"
FINAL_LINK_GAP_PENALTY_EXP="${FINAL_LINK_GAP_PENALTY_EXP:-0.0}"
FINAL_LINK_GAP_MIN_APP="${FINAL_LINK_GAP_MIN_APP:-0.0}"
FINAL_LINK_GAP_MIN_MOT="${FINAL_LINK_GAP_MIN_MOT:-0.0}"
FINAL_LINK_SPAWN_SUPPRESS_MAX_GAP="${FINAL_LINK_SPAWN_SUPPRESS_MAX_GAP:-0}"
FINAL_LINK_SPAWN_SUPPRESS_MIN_IOU="${FINAL_LINK_SPAWN_SUPPRESS_MIN_IOU:-0.0}"
FINAL_LINK_SPAWN_SUPPRESS_MIN_APP="${FINAL_LINK_SPAWN_SUPPRESS_MIN_APP:-0.0}"
FINAL_LINK_SPAWN_SUPPRESS_MIN_TRACK_COUNT="${FINAL_LINK_SPAWN_SUPPRESS_MIN_TRACK_COUNT:-1}"
FINAL_TRACK_STITCH_MAX_GAP="${FINAL_TRACK_STITCH_MAX_GAP:-0}"
FINAL_TRACK_STITCH_MIN_IOU="${FINAL_TRACK_STITCH_MIN_IOU:-0.0}"
FINAL_TRACK_STITCH_MIN_APP="${FINAL_TRACK_STITCH_MIN_APP:-0.0}"
FINAL_TRACK_STITCH_MIN_TRACK_COUNT="${FINAL_TRACK_STITCH_MIN_TRACK_COUNT:-1}"
TOPK_PER_CLASS="${TOPK_PER_CLASS:-50}"
MAX_FINAL_TUBES_PER_VIDEO="${MAX_FINAL_TUBES_PER_VIDEO:-60}"
TOPK_CLASSES_PER_TUBELET="${TOPK_CLASSES_PER_TUBELET:-1}"
TOPK_PER_WINDOW_CLASS="${TOPK_PER_WINDOW_CLASS:-10}"
WINDOW_CLASS_TOPK_ADAPTIVE_MODE="${WINDOW_CLASS_TOPK_ADAPTIVE_MODE:-none}"
WINDOW_CLASS_TOPK_HARD_EXTRA="${WINDOW_CLASS_TOPK_HARD_EXTRA:-0}"
TUBELET_NMS_IOU="${TUBELET_NMS_IOU:-0.8}"
FINAL_TUBE_NMS_IOU="${FINAL_TUBE_NMS_IOU:-0.25}"
FINAL_TUBE_SOFT_NMS_SIGMA="${FINAL_TUBE_SOFT_NMS_SIGMA:-0.5}"
FINAL_TUBE_SOFT_NMS_MIN_SCORE="${FINAL_TUBE_SOFT_NMS_MIN_SCORE:-0.001}"
FINAL_RESCORE_LENGTH_WEIGHT="${FINAL_RESCORE_LENGTH_WEIGHT:-0.0}"
FINAL_RESCORE_STABILITY_WEIGHT="${FINAL_RESCORE_STABILITY_WEIGHT:-0.0}"
FINAL_RESCORE_UNCERTAINTY_WEIGHT="${FINAL_RESCORE_UNCERTAINTY_WEIGHT:-0.0}"
FINAL_SCORE_AGG="${FINAL_SCORE_AGG:-topk_mean}"
FINAL_SCORE_TOPK="${FINAL_SCORE_TOPK:-3}"
FINAL_BAD_ACTIONNESS_THRESH="${FINAL_BAD_ACTIONNESS_THRESH:-0.0}"
FINAL_BAD_UNCERTAINTY_THRESH="${FINAL_BAD_UNCERTAINTY_THRESH:-0.0}"
FINAL_BAD_QUALITY_PENALTY="${FINAL_BAD_QUALITY_PENALTY:-1.0}"
MIN_FINAL_TUBE_LEN="${MIN_FINAL_TUBE_LEN:-19}"
MIN_TRACK_COUNT="${MIN_TRACK_COUNT:-4}"
TUBELET_STABILITY_WEIGHT="${TUBELET_STABILITY_WEIGHT:-0.5}"
TUBELET_ATTENTION_WEIGHT="${TUBELET_ATTENTION_WEIGHT:-0.5}"
TUBELET_QUALITY_WEIGHT="${TUBELET_QUALITY_WEIGHT:-0.0}"
TUBELET_RANK_WEIGHT="${TUBELET_RANK_WEIGHT:-0.55}"
TUBELET_ACTIONNESS_WEIGHT="${TUBELET_ACTIONNESS_WEIGHT:-0.05}"
TUBELET_UNCERTAINTY_WEIGHT="${TUBELET_UNCERTAINTY_WEIGHT:-0.0}"
TUBELET_CLASS_CONF_MODE="${TUBELET_CLASS_CONF_MODE:-prob}"
NEIGHBOR_SUPPORT_WEIGHT="${NEIGHBOR_SUPPORT_WEIGHT:-0.0}"
VIDEO_CLASS_PRIOR_MODE="${VIDEO_CLASS_PRIOR_MODE:-none}"
VIDEO_CLASS_PRIOR_WEIGHT="${VIDEO_CLASS_PRIOR_WEIGHT:-0.2}"
SCALE_REFINE="${SCALE_REFINE:-0}"
SCALE_REFINE_AFFECT_FEATURES="${SCALE_REFINE_AFFECT_FEATURES:-0}"
SCALE_REFINE_REEXTRACT="${SCALE_REFINE_REEXTRACT:-0}"
SCALE_REFINE_STRENGTH="${SCALE_REFINE_STRENGTH:-1.0}"
SCALE_REFINE_AUX_WEIGHT="${SCALE_REFINE_AUX_WEIGHT:-0.0}"
RERANK_CLASSES="${RERANK_CLASSES:-}"
RERANK_LEN_REF="${RERANK_LEN_REF:-0}"
RERANK_TRACK_REF="${RERANK_TRACK_REF:-0}"
RERANK_POW="${RERANK_POW:-1.0}"
RERANK_OUTPUT_SUBDIR="${RERANK_OUTPUT_SUBDIR:-final_rerank}"
EVAL_IOU_THRESH="${EVAL_IOU_THRESH:-0.5}"
NORM_METHOD="${NORM_METHOD:-224}"

EXP_ROOT="${EXP_ROOT:-data/experiments/${EXP_NAME}}"
TUBELET_DIR="${TUBELET_DIR:-${EXP_ROOT}/tubelets}"
SAVE_DIR="${SAVE_DIR:-${EXP_ROOT}/ckpts}"
LOG_DIR="${LOG_DIR:-${EXP_ROOT}/logs}"
LINK_LOG_DIR="${LINK_LOG_DIR:-${LOG_DIR}/linking}"
INFER_LOG_DIR="${INFER_LOG_DIR:-${LOG_DIR}/infer}"
DET_DIR="${DET_DIR:-${EXP_ROOT}/detection_results}"
DET_NAME="${DET_NAME:-${DATASET}_stage2_final_tubes.pkl}"
DET_PKL="${DET_PKL:-${DET_DIR}/${DET_NAME}}"
STAGE2_CKPT="${STAGE2_CKPT:-${SAVE_DIR}/${DATASET}/stage2_best.pt}"
INIT_STAGE2_CKPT="${INIT_STAGE2_CKPT:-}"
CACHE_WINDOW_CANDIDATES="${CACHE_WINDOW_CANDIDATES:-}"
USE_WINDOW_CANDIDATES_CACHE="${USE_WINDOW_CANDIDATES_CACHE:-}"
STAGE2_DIAG_JSON="${STAGE2_DIAG_JSON:-${DET_DIR}/stage2_ckpt_map_diagnosis.json}"
STAGE2_BEST_MAP_CKPT="${STAGE2_BEST_MAP_CKPT:-${SAVE_DIR}/${DATASET}/stage2_best_map.pt}"

if [[ "${DETERMINISTIC}" == "1" ]]; then
  export CUBLAS_WORKSPACE_CONFIG="${CUBLAS_WORKSPACE_CONFIG}"
  export PYTHONHASHSEED="${SEED}"
fi

mkdir -p "${EXP_ROOT}" "${DET_DIR}"

print_config() {
  echo "Mode            : ${MODE}"
  echo "Experiment      : ${EXP_NAME}"
  echo "Experiment root : ${EXP_ROOT}"
  echo "Tubelets        : ${TUBELET_DIR}"
  echo "Link logs       : ${LINK_LOG_DIR}"
  echo "Infer logs      : ${INFER_LOG_DIR}"
  echo "Stage2 ckpt     : ${STAGE2_CKPT}"
  echo "Init stage2 ckpt: ${INIT_STAGE2_CKPT}"
  echo "Cache candidates: ${CACHE_WINDOW_CANDIDATES}"
  echo "Use cand cache  : ${USE_WINDOW_CANDIDATES_CACHE}"
  echo "Data type       : ${D_TYPE}"
  echo "Link split mode : ${MODE_SPLIT}"
  echo "Twostream fusion: ${TWOSTREAM_FUSION}"
  echo "Flow flat mode  : ${FLOW_FLAT_MODE}"
  echo "Flow norm mode  : ${FLOW_NORM_MODE}"
  echo "Attn quality pow: ${ATTENTION_QUALITY_POWER}"
  echo "Rank attn weight: ${RANK_ATTENTION_WEIGHT}"
  echo "S2 temporal mode: ${STAGE2_TEMPORAL_MODE}"
  echo "S2 temporal kern: ${STAGE2_TEMPORAL_KERNEL}"
  echo "S2 temporal pool: ${STAGE2_TEMPORAL_POOL}"
  echo "Spatial ckpt    : ${SPATIAL_CKPT}"
  echo "Motion ckpt     : ${MOTION_CKPT}"
  echo "Diag json       : ${STAGE2_DIAG_JSON}"
  echo "Best-map ckpt   : ${STAGE2_BEST_MAP_CKPT}"
  echo "Final tubes     : ${DET_PKL}"
  echo "Scale refine    : ${SCALE_REFINE}"
  echo "Scale feat warp : ${SCALE_REFINE_AFFECT_FEATURES}"
  echo "Scale reextract : ${SCALE_REFINE_REEXTRACT}"
  echo "Scale strength  : ${SCALE_REFINE_STRENGTH}"
  echo "Scale aux weight: ${SCALE_REFINE_AUX_WEIGHT}"
  echo "Rerank classes  : ${RERANK_CLASSES}"
  echo "Rerank len ref  : ${RERANK_LEN_REF}"
  echo "Rerank track ref: ${RERANK_TRACK_REF}"
  echo "Rerank pow      : ${RERANK_POW}"
  echo "Backbone batch  : ${BACKBONE_BATCH_SIZE}"
  echo "ROI chunk size  : ${ROI_CHUNK_SIZE}"
  echo "Skip existing   : ${SKIP_EXISTING}"
  echo "Video filter    : ${VIDEO_FILTER_FILE}"
  echo "Online linking  : ${ONLINE_LINKING}"
  echo "Online link ckpt: ${ONLINE_LINKING_STAGE1_CKPT}"
  echo "Online link type: ${ONLINE_LINKING_D_TYPE}"
  echo "Online select_n : ${ONLINE_LINKING_SELECT_N}"
  echo "Online topk prop: ${ONLINE_LINKING_TOPK_PROPOSAL}"
  echo "Online actor thr: ${ONLINE_LINKING_ACTOR_THRESH}"
  echo "Online ROI chunk: ${ONLINE_LINKING_ROI_CHUNK_SIZE}"
  echo "Seed            : ${SEED}"
  echo "Deterministic   : ${DETERMINISTIC}"
  echo "CuBLAS workspace: ${CUBLAS_WORKSPACE_CONFIG}"
  echo "Topk/window cls : ${TOPK_PER_WINDOW_CLASS}"
  echo "Win cls topk md : ${WINDOW_CLASS_TOPK_ADAPTIVE_MODE}"
  echo "Win cls hard +  : ${WINDOW_CLASS_TOPK_HARD_EXTRA}"
  echo "Max/video tubes : ${MAX_FINAL_TUBES_PER_VIDEO}"
  echo "Tubelet NMS IoU : ${TUBELET_NMS_IOU}"
  echo "Final tube NMS  : ${FINAL_TUBE_NMS_IOU}"
  echo "Final tube Soft : ${FINAL_TUBE_SOFT_NMS_SIGMA}"
  echo "Soft min score  : ${FINAL_TUBE_SOFT_NMS_MIN_SCORE}"
  echo "Rescore len wt  : ${FINAL_RESCORE_LENGTH_WEIGHT}"
  echo "Rescore stab wt : ${FINAL_RESCORE_STABILITY_WEIGHT}"
  echo "Rescore unc wt  : ${FINAL_RESCORE_UNCERTAINTY_WEIGHT}"
  echo "Final score agg : ${FINAL_SCORE_AGG}"
  echo "Final score topk: ${FINAL_SCORE_TOPK}"
  echo "Bad act thresh  : ${FINAL_BAD_ACTIONNESS_THRESH}"
  echo "Bad unc thresh  : ${FINAL_BAD_UNCERTAINTY_THRESH}"
  echo "Bad quality pen : ${FINAL_BAD_QUALITY_PENALTY}"
  echo "Min final len   : ${MIN_FINAL_TUBE_LEN}"
  echo "Min track count : ${MIN_TRACK_COUNT}"
  echo "Tubelet stab wt : ${TUBELET_STABILITY_WEIGHT}"
  echo "Tubelet attn wt : ${TUBELET_ATTENTION_WEIGHT}"
  echo "Tubelet qual wt : ${TUBELET_QUALITY_WEIGHT}"
  echo "Tubelet rank wt : ${TUBELET_RANK_WEIGHT}"
  echo "Tubelet act wt  : ${TUBELET_ACTIONNESS_WEIGHT}"
  echo "Tubelet unc wt  : ${TUBELET_UNCERTAINTY_WEIGHT}"
  echo "Tubelet conf md : ${TUBELET_CLASS_CONF_MODE}"
  echo "Neighbor sup wt : ${NEIGHBOR_SUPPORT_WEIGHT}"
  echo "Video cls prior : ${VIDEO_CLASS_PRIOR_MODE}"
  echo "Video cls scale : ${VIDEO_CLASS_PRIOR_WEIGHT}"
  echo "Topk/tubelet cls: ${TOPK_CLASSES_PER_TUBELET}"
  echo "Actor thresh    : ${ACTOR_THRESH}"
  echo "Assign mode     : ${ASSIGNMENT_MODE}"
  echo "Seed NMS IoU    : ${SEED_NMS_IOU}"
  echo "Actionness thr  : ${ACTIONNESS_THRESH}"
  echo "Final link gap  : ${FINAL_LINK_MAX_GAP}"
  echo "Final link mode : ${FINAL_LINK_MODE}"
  echo "Link branch topk: ${FINAL_LINK_BRANCH_TOPK}"
  echo "Link beam/class : ${FINAL_LINK_BEAM_PER_CLASS}"
  echo "Link score src  : ${LINK_SCORE_SOURCE}"
  echo "Link rank local : ${LINK_RANK_LOCAL_WEIGHT}"
  echo "Link act local  : ${LINK_ACTIONNESS_LOCAL_WEIGHT}"
  echo "Link rank consis: ${LINK_RANK_CONSISTENCY_WEIGHT}"
  echo "Link cont bonus : ${FINAL_LINK_CONTINUATION_BONUS}"
  echo "Link cont cap   : ${FINAL_LINK_CONTINUATION_CAP}"
  echo "Link gap penexp : ${FINAL_LINK_GAP_PENALTY_EXP}"
  echo "Link gap min app: ${FINAL_LINK_GAP_MIN_APP}"
  echo "Link gap min mot: ${FINAL_LINK_GAP_MIN_MOT}"
  echo "Spawn sup gap   : ${FINAL_LINK_SPAWN_SUPPRESS_MAX_GAP}"
  echo "Spawn sup minIoU: ${FINAL_LINK_SPAWN_SUPPRESS_MIN_IOU}"
  echo "Spawn sup minApp: ${FINAL_LINK_SPAWN_SUPPRESS_MIN_APP}"
  echo "Spawn sup minCnt: ${FINAL_LINK_SPAWN_SUPPRESS_MIN_TRACK_COUNT}"
  echo "Track stitch gap: ${FINAL_TRACK_STITCH_MAX_GAP}"
  echo "Track stitch IoU: ${FINAL_TRACK_STITCH_MIN_IOU}"
  echo "Track stitch App: ${FINAL_TRACK_STITCH_MIN_APP}"
  echo "Track stitch Cnt: ${FINAL_TRACK_STITCH_MIN_TRACK_COUNT}"
  echo "Gamma           : ${GAMMA}"
  echo "Window stride   : ${WINDOW_STRIDE}"
  echo "Lambda_ctr      : ${LAMBDA_CTR}"
  echo "Stage2 pseudo   : ${LAMBDA_STAGE2_PSEUDO}"
  echo "Stage2 rank     : ${LAMBDA_STAGE2_RANK}"
  echo "Stage2 quality  : ${LAMBDA_STAGE2_QUALITY}"
  echo "Stage2 rank sc  : ${LAMBDA_STAGE2_RANK_SCORE}"
  echo "Scale train from: ${SCALE_REFINE_TRAIN_START_EPOCH}"
  echo "Stage2 rank mg  : ${STAGE2_RANK_MARGIN}"
  echo "Stage2 attn wt  : ${STAGE2_SUPPORT_ATTENTION_WEIGHT}"
  echo "S2 hard stab wt : ${STAGE2_HARDNEG_STABILITY_WEIGHT}"
  echo "S2 hard act wt  : ${STAGE2_HARDNEG_ACTIONNESS_WEIGHT}"
  echo "S2 hard unc wt  : ${STAGE2_HARDNEG_UNCERTAINTY_WEIGHT}"
  echo "S2 hard lq wt   : ${STAGE2_HARDNEG_LOW_QUALITY_WEIGHT}"
  echo "S2 quality wt   : ${STAGE2_QUALITY_SCORE_WEIGHT}"
  echo "S2 hard act thr : ${STAGE2_HARDNEG_LOW_ACTIONNESS_THRESH}"
  echo "S2 hard unc thr : ${STAGE2_HARDNEG_HIGH_UNCERTAINTY_THRESH}"
  echo "Dataset         : ${DATA_ROOT}"
  echo "NPROC           : ${NPROC}"
}

run_link() {
  if [[ "${D_TYPE}" == "twostream" ]]; then
    echo "D_TYPE=twostream is supported for Stage-2 train/infer feature fusion, but Stage-1 linking still needs rgb or flow tubelets."
    echo "Please run linking with D_TYPE=rgb or D_TYPE=flow, then train/infer with D_TYPE=twostream on the generated tubelets."
    exit 1
  fi
  echo "==> Linking tubelets"
  torchrun --master_port="${MATD_MASTER_PORT}" --nproc_per_node="${NPROC}" link_tubelets.py \
    --dataset "${DATASET}" \
    --dataroot_dir "${DATA_ROOT}" \
    --mode "${MODE_SPLIT}" \
    --d_type "${D_TYPE}" \
    --flow_flat_mode "${FLOW_FLAT_MODE}" \
    --flow_norm_mode "${FLOW_NORM_MODE}" \
    --spatial_ckpt "${SPATIAL_CKPT}" \
    --motion_ckpt "${MOTION_CKPT}" \
    --atp_ckpt "${STAGE1_CKPT}" \
    --n_frame "${N_FRAME}" \
    --window_stride "${WINDOW_STRIDE}" \
    --select_n "${SELECT_N}" \
    --topk_proposal "${TOPK_PROPOSAL}" \
    --beta "${BETA}" \
    --gamma "${GAMMA}" \
    --alpha_beta1 "${ALPHA_BETA1}" \
    --alpha_beta2 "${ALPHA_BETA2}" \
    --alpha_bias "${ALPHA_BIAS}" \
    --actor_thresh "${ACTOR_THRESH}" \
    --assignment_mode "${ASSIGNMENT_MODE}" \
    --seed_nms_iou "${SEED_NMS_IOU}" \
    --output_dir "${TUBELET_DIR}" \
    --log_dir "${LINK_LOG_DIR}" \
    --backbone_batch_size "${BACKBONE_BATCH_SIZE}" \
    --roi_chunk_size "${ROI_CHUNK_SIZE}" \
    --num_workers "${NUM_WORKERS_LINK}" \
    $( [[ -n "${VIDEO_FILTER_FILE}" ]] && echo --video_filter_file "${VIDEO_FILTER_FILE}" ) \
    $( [[ "${SKIP_EXISTING}" == "1" ]] && echo --skip_existing )
}

run_train() {
  echo "==> Training stage 2"
  local -a train_args=(
    --stage 2
    --dataset "${DATASET}"
    --dataroot_dir "${DATA_ROOT}"
    --d_type "${D_TYPE}"
    --flow_flat_mode "${FLOW_FLAT_MODE}"
    --flow_norm_mode "${FLOW_NORM_MODE}"
    --twostream_fusion "${TWOSTREAM_FUSION}"
    --attention_quality_power "${ATTENTION_QUALITY_POWER}"
    --stage2_temporal_mode "${STAGE2_TEMPORAL_MODE}"
    --stage2_temporal_kernel "${STAGE2_TEMPORAL_KERNEL}"
    --stage2_temporal_pool "${STAGE2_TEMPORAL_POOL}"
    --rank_attention_weight "${RANK_ATTENTION_WEIGHT}"
    --scale_refine_affect_features "${SCALE_REFINE_AFFECT_FEATURES}"
    --scale_refine_reextract "${SCALE_REFINE_REEXTRACT}"
    --scale_refine_strength "${SCALE_REFINE_STRENGTH}"
    --scale_refine_aux_weight "${SCALE_REFINE_AUX_WEIGHT}"
    --spatial_ckpt "${SPATIAL_CKPT}"
    --motion_ckpt "${MOTION_CKPT}"
    --tubelet_dir "${TUBELET_DIR}"
    --n_epoch "${N_EPOCH}"
    --n_batch "${N_BATCH}"
    --grad-accum-steps "${GRAD_ACCUM_STEPS:-1}"
    --n_frame "${N_FRAME}"
    --seed "${SEED}"
    --deterministic "${DETERMINISTIC}"
    --lr "${LR}"
    --lambda_ctr "${LAMBDA_CTR}"
    --lambda_stage2_pseudo "${LAMBDA_STAGE2_PSEUDO}"
    --lambda_stage2_rank "${LAMBDA_STAGE2_RANK}"
    --lambda_stage2_quality "${LAMBDA_STAGE2_QUALITY}"
    --lambda_stage2_rank_score "${LAMBDA_STAGE2_RANK_SCORE}"
    --scale_refine_train_start_epoch "${SCALE_REFINE_TRAIN_START_EPOCH}"
    --stage2_rank_margin "${STAGE2_RANK_MARGIN}"
    --stage2_support_topk "${STAGE2_SUPPORT_TOPK}"
    --stage2_support_bottomk "${STAGE2_SUPPORT_BOTTOMK}"
    --stage2_support_hardneg_topk "${STAGE2_SUPPORT_HARDNEG_TOPK}"
    --stage2_support_score_weight "${STAGE2_SUPPORT_SCORE_WEIGHT}"
    --stage2_support_attention_weight "${STAGE2_SUPPORT_ATTENTION_WEIGHT}"
    --stage2_hardneg_stability_weight "${STAGE2_HARDNEG_STABILITY_WEIGHT}"
    --stage2_hardneg_actionness_weight "${STAGE2_HARDNEG_ACTIONNESS_WEIGHT}"
    --stage2_hardneg_uncertainty_weight "${STAGE2_HARDNEG_UNCERTAINTY_WEIGHT}"
    --stage2_hardneg_low_quality_weight "${STAGE2_HARDNEG_LOW_QUALITY_WEIGHT}"
    --stage2_quality_score_weight "${STAGE2_QUALITY_SCORE_WEIGHT}"
    --stage2_hardneg_low_actionness_thresh "${STAGE2_HARDNEG_LOW_ACTIONNESS_THRESH}"
    --stage2_hardneg_high_uncertainty_thresh "${STAGE2_HARDNEG_HIGH_UNCERTAINTY_THRESH}"
    --stage2_pseudo_pos_weight "${STAGE2_PSEUDO_POS_WEIGHT}"
    --init_stage2_ckpt "${INIT_STAGE2_CKPT}"
    --save_dir "${SAVE_DIR}"
    --log_dir "${LOG_DIR}"
    --num_workers "${NUM_WORKERS_TRAIN}"
  )

  if [[ "${PAPER_ARCHITECTURE:-0}" == "1" ]]; then
    train_args+=(--paper-architecture)
  fi
  if [[ "${STABILIZE_PAPER_HEADS:-0}" == "1" ]]; then
    train_args+=(--stabilize-paper-heads)
  fi
  if [[ "${PAPER_ATTENTION:-0}" == "1" ]]; then
    train_args+=(--paper-attention)
  fi
  if [[ "${PAPER_BCE:-0}" == "1" ]]; then
    train_args+=(--paper-bce)
  fi
  if [[ "${NO_VALIDATION:-0}" == "1" ]]; then
    train_args+=(--no-validation)
  fi
  if [[ "${REQUIRE_TUBELETS:-0}" == "1" ]]; then
    train_args+=(--require-tubelets)
  fi
  if [[ "${ONLINE_LINKING}" == "1" ]]; then
    train_args+=(
      --online-linking
      --online-linking-stage1-ckpt "${ONLINE_LINKING_STAGE1_CKPT}"
      --online-linking-d-type "${ONLINE_LINKING_D_TYPE}"
      --online-linking-select-n "${ONLINE_LINKING_SELECT_N}"
      --online-linking-topk-proposal "${ONLINE_LINKING_TOPK_PROPOSAL}"
      --online-linking-actor-thresh "${ONLINE_LINKING_ACTOR_THRESH}"
      --online-linking-assignment-mode "${ONLINE_LINKING_ASSIGNMENT_MODE}"
      --online-linking-seed-nms-iou "${ONLINE_LINKING_SEED_NMS_IOU}"
      --online-linking-gamma "${ONLINE_LINKING_GAMMA}"
      --online-linking-alpha-beta1 "${ONLINE_LINKING_ALPHA_BETA1}"
      --online-linking-alpha-beta2 "${ONLINE_LINKING_ALPHA_BETA2}"
      --online-linking-alpha-bias "${ONLINE_LINKING_ALPHA_BIAS}"
      --online-linking-roi-chunk-size "${ONLINE_LINKING_ROI_CHUNK_SIZE}"
    )
  fi

  torchrun --master_port="${MATD_MASTER_PORT}" --nproc_per_node="${NPROC}" train_stage2.py "${train_args[@]}"
}

run_infer() {
  echo "==> Inferring final action tubes"
  local -a infer_args=(
    --dataset "${DATASET}"
    --data_root "${DATA_ROOT}"
    --mode test
    --d_type "${D_TYPE}"
    --flow_flat_mode "${FLOW_FLAT_MODE}"
    --flow_norm_mode "${FLOW_NORM_MODE}"
    --twostream_fusion "${TWOSTREAM_FUSION}"
    --attention_quality_power "${ATTENTION_QUALITY_POWER}"
    --stage2_temporal_mode "${STAGE2_TEMPORAL_MODE}"
    --stage2_temporal_kernel "${STAGE2_TEMPORAL_KERNEL}"
    --stage2_temporal_pool "${STAGE2_TEMPORAL_POOL}"
    --rank_attention_weight "${RANK_ATTENTION_WEIGHT}"
    --scale_refine_affect_features "${SCALE_REFINE_AFFECT_FEATURES}"
    --scale_refine_reextract "${SCALE_REFINE_REEXTRACT}"
    --scale_refine_strength "${SCALE_REFINE_STRENGTH}"
    --spatial_ckpt "${SPATIAL_CKPT}"
    --motion_ckpt "${MOTION_CKPT}"
    --stage2_ckpt "${STAGE2_CKPT}"
    --tubelet_dir "${TUBELET_DIR}"
    --output_file "${DET_PKL}"
    --log_dir "${INFER_LOG_DIR}"
    --n_frame "${N_FRAME}"
    --gamma "${GAMMA}"
    --alpha_beta1 "${ALPHA_BETA1}"
    --alpha_beta2 "${ALPHA_BETA2}"
    --alpha_bias "${ALPHA_BIAS}"
    --score_thresh "${SCORE_THRESH}"
    --actionness_thresh "${ACTIONNESS_THRESH}"
    --link_iou_thresh "${LINK_IOU_THRESH}"
    --final-link-min-motion-iou "${FINAL_LINK_MIN_MOTION_IOU:-0}"
    --final_link_max_gap "${FINAL_LINK_MAX_GAP}"
    --final_link_mode "${FINAL_LINK_MODE}"
    --final_link_branch_topk "${FINAL_LINK_BRANCH_TOPK}"
    --final_link_beam_per_class "${FINAL_LINK_BEAM_PER_CLASS}"
    --link_score_source "${LINK_SCORE_SOURCE}"
    --link_rank_local_weight "${LINK_RANK_LOCAL_WEIGHT}"
    --link_actionness_local_weight "${LINK_ACTIONNESS_LOCAL_WEIGHT}"
    --link_rank_consistency_weight "${LINK_RANK_CONSISTENCY_WEIGHT}"
    --final_link_continuation_bonus "${FINAL_LINK_CONTINUATION_BONUS}"
    --final_link_continuation_cap "${FINAL_LINK_CONTINUATION_CAP}"
    --final_link_gap_penalty_exp "${FINAL_LINK_GAP_PENALTY_EXP}"
    --final_link_gap_min_app "${FINAL_LINK_GAP_MIN_APP}"
    --final_link_gap_min_mot "${FINAL_LINK_GAP_MIN_MOT}"
    --final_link_spawn_suppress_max_gap "${FINAL_LINK_SPAWN_SUPPRESS_MAX_GAP}"
    --final_link_spawn_suppress_min_iou "${FINAL_LINK_SPAWN_SUPPRESS_MIN_IOU}"
    --final_link_spawn_suppress_min_app "${FINAL_LINK_SPAWN_SUPPRESS_MIN_APP}"
    --final_link_spawn_suppress_min_track_count "${FINAL_LINK_SPAWN_SUPPRESS_MIN_TRACK_COUNT}"
    --final_track_stitch_max_gap "${FINAL_TRACK_STITCH_MAX_GAP}"
    --final_track_stitch_min_iou "${FINAL_TRACK_STITCH_MIN_IOU}"
    --final_track_stitch_min_app "${FINAL_TRACK_STITCH_MIN_APP}"
    --final_track_stitch_min_track_count "${FINAL_TRACK_STITCH_MIN_TRACK_COUNT}"
    --topk_per_class "${TOPK_PER_CLASS}"
    --max_final_tubes_per_video "${MAX_FINAL_TUBES_PER_VIDEO}"
    --topk_classes_per_tubelet "${TOPK_CLASSES_PER_TUBELET}"
    --topk_per_window_class "${TOPK_PER_WINDOW_CLASS}"
    --window_class_topk_adaptive_mode "${WINDOW_CLASS_TOPK_ADAPTIVE_MODE}"
    --window_class_topk_hard_extra "${WINDOW_CLASS_TOPK_HARD_EXTRA}"
    --tubelet_nms_iou "${TUBELET_NMS_IOU}"
    --final_tube_nms_iou "${FINAL_TUBE_NMS_IOU}"
    --final_tube_soft_nms_sigma "${FINAL_TUBE_SOFT_NMS_SIGMA}"
    --final_tube_soft_nms_min_score "${FINAL_TUBE_SOFT_NMS_MIN_SCORE}"
    --final_rescore_length_weight "${FINAL_RESCORE_LENGTH_WEIGHT}"
    --final_rescore_stability_weight "${FINAL_RESCORE_STABILITY_WEIGHT}"
    --final_rescore_uncertainty_weight "${FINAL_RESCORE_UNCERTAINTY_WEIGHT}"
    --final_score_agg "${FINAL_SCORE_AGG}"
    --final_score_topk "${FINAL_SCORE_TOPK}"
    --final_bad_actionness_thresh "${FINAL_BAD_ACTIONNESS_THRESH}"
    --final_bad_uncertainty_thresh "${FINAL_BAD_UNCERTAINTY_THRESH}"
    --final_bad_quality_penalty "${FINAL_BAD_QUALITY_PENALTY}"
    --min_final_tube_len "${MIN_FINAL_TUBE_LEN}"
    --min_track_count "${MIN_TRACK_COUNT}"
    --tubelet-stability-weight "${TUBELET_STABILITY_WEIGHT}"
    --tubelet-attention-weight "${TUBELET_ATTENTION_WEIGHT}"
    --tubelet-quality-weight "${TUBELET_QUALITY_WEIGHT}"
    --tubelet-rank-weight "${TUBELET_RANK_WEIGHT}"
    --tubelet-actionness-weight "${TUBELET_ACTIONNESS_WEIGHT}"
    --tubelet-uncertainty-weight "${TUBELET_UNCERTAINTY_WEIGHT}"
    --tubelet-class-conf-mode "${TUBELET_CLASS_CONF_MODE}"
    --neighbor-support-weight "${NEIGHBOR_SUPPORT_WEIGHT}"
    --video-class-prior-mode "${VIDEO_CLASS_PRIOR_MODE}"
    --video-class-prior-weight "${VIDEO_CLASS_PRIOR_WEIGHT}"
  )

  if [[ "${PAPER_ARCHITECTURE:-0}" == "1" ]]; then
    infer_args+=(--paper-architecture)
  fi
  if [[ "${STABILIZE_PAPER_HEADS:-0}" == "1" ]]; then
    infer_args+=(--stabilize-paper-heads)
  fi
  if [[ "${ALIGN_PROPOSAL_INDICES:-0}" == "1" ]]; then
    infer_args+=(--align-proposal-indices)
  fi
  if [[ "${PAPER_ATTENTION:-0}" == "1" ]]; then
    infer_args+=(--paper-attention)
  fi
  if [[ "${SCALE_REFINE}" == "0" ]]; then
    infer_args+=(--disable-scale-refine)
  fi
  if [[ -n "${MAX_VIDEOS}" ]]; then
    infer_args+=(--max_videos "${MAX_VIDEOS}")
  fi
  if [[ -n "${BACKBONE_BATCH_SIZE}" ]]; then
    infer_args+=(--backbone-batch-size "${BACKBONE_BATCH_SIZE}")
  fi
  if [[ -n "${ROI_CHUNK_SIZE}" ]]; then
    infer_args+=(--roi_chunk_size "${ROI_CHUNK_SIZE}")
  fi
  if [[ -n "${CACHE_WINDOW_CANDIDATES}" ]]; then
    infer_args+=(--cache_window_candidates "${CACHE_WINDOW_CANDIDATES}")
  fi
  if [[ -n "${USE_WINDOW_CANDIDATES_CACHE}" ]]; then
    infer_args+=(--use_window_candidates_cache "${USE_WINDOW_CANDIDATES_CACHE}")
  fi
  if [[ -n "${SKIP_CACHE_MERGE:-}" ]]; then
    infer_args+=(--skip_cache_merge "${SKIP_CACHE_MERGE}")
  fi
  if [[ -n "${CACHE_FLUSH_EVERY:-}" ]]; then
    infer_args+=(--cache_flush_every "${CACHE_FLUSH_EVERY}")
  fi

  torchrun --master_port="${MATD_MASTER_PORT}" --nproc_per_node="${NPROC}" infer_tubes.py \
    "${infer_args[@]}"
}

run_eval() {
  echo "==> Evaluating final tubes"
  python evaluate_tubes.py \
    --gt-pkl "${GT_PKL}" \
    --det-pkl "${DET_PKL}" \
    --iou-thres "${EVAL_IOU_THRESH}" \
    --norm-method "${NORM_METHOD}" \
    --data-root "${DATA_ROOT}" \
    --split test \
    --tube-iou-mode "${TUBE_IOU_MODE:-set}" \
    --ap-mode "${AP_MODE:-voc}"
}

run_select_best_map() {
  echo "==> Selecting best Stage-2 checkpoint by mAP"
  python select_stage2_best_by_map.py \
    --diagnosis-json "${STAGE2_DIAG_JSON}" \
    --output-ckpt "${STAGE2_BEST_MAP_CKPT}" \
    --output-json "${DET_DIR}/stage2_best_map_selection.json"
}

run_bundle_best_map() {
  echo "==> Diagnosing Stage-2 checkpoints by final tube mAP"
  python bundle_stage2_ckpt_map_diagnosis.py \
    --exp-name "${EXP_NAME}" \
    --stage2-ckpt-glob "${SAVE_DIR}/${DATASET}/stage2_epoch_*.pt" \
    --include-best-ckpt \
    --best-ckpt-path "${SAVE_DIR}/${DATASET}/stage2_best.pt" \
    --gt-pkl "${GT_PKL}" \
    --data-root "${DATA_ROOT}" \
    --split test \
    --norm-method "${NORM_METHOD}" \
    --iou-thres "${EVAL_IOU_THRESH}" \
    --lambda-ctr "${LAMBDA_CTR}" \
    --lambda-stage2-pseudo "${LAMBDA_STAGE2_PSEUDO}" \
    --lambda-stage2-rank "${LAMBDA_STAGE2_RANK}" \
    --stage2-rank-margin "${STAGE2_RANK_MARGIN}" \
    --stage2-support-topk "${STAGE2_SUPPORT_TOPK}" \
    --stage2-support-bottomk "${STAGE2_SUPPORT_BOTTOMK}" \
    --stage2-support-hardneg-topk "${STAGE2_SUPPORT_HARDNEG_TOPK}" \
    --stage2-support-score-weight "${STAGE2_SUPPORT_SCORE_WEIGHT}" \
    --stage2-pseudo-pos-weight "${STAGE2_PSEUDO_POS_WEIGHT}" \
    --topk-per-class "${TOPK_PER_CLASS}" \
    --topk-per-window-class "${TOPK_PER_WINDOW_CLASS}" \
    --topk-classes-per-tubelet "${TOPK_CLASSES_PER_TUBELET}" \
    --tubelet-nms-iou "${TUBELET_NMS_IOU}" \
    --final-tube-nms-iou "${FINAL_TUBE_NMS_IOU}" \
    --final-tube-soft-nms-sigma "${FINAL_TUBE_SOFT_NMS_SIGMA}" \
    --final-tube-soft-nms-min-score "${FINAL_TUBE_SOFT_NMS_MIN_SCORE}" \
    --max-final-tubes-per-video "${MAX_FINAL_TUBES_PER_VIDEO}" \
    --min-final-tube-len "${MIN_FINAL_TUBE_LEN}" \
    --min-track-count "${MIN_TRACK_COUNT}" \
    --tubelet-stability-weight "${TUBELET_STABILITY_WEIGHT}" \
    --neighbor-support-weight "${NEIGHBOR_SUPPORT_WEIGHT}" \
    --final-rescore-length-weight "${FINAL_RESCORE_LENGTH_WEIGHT}" \
    --final-rescore-stability-weight "${FINAL_RESCORE_STABILITY_WEIGHT}" \
    --final-rescore-uncertainty-weight "${FINAL_RESCORE_UNCERTAINTY_WEIGHT}" \
    --final-score-agg "${FINAL_SCORE_AGG}" \
    --final-score-topk "${FINAL_SCORE_TOPK}" \
    --score-thresh "${SCORE_THRESH}" \
    --actionness-thresh "${ACTIONNESS_THRESH}" \
    --link-iou-thresh "${LINK_IOU_THRESH}" \
    --final-link-max-gap "${FINAL_LINK_MAX_GAP}" \
    --final-link-mode "${FINAL_LINK_MODE}" \
    --final-link-branch-topk "${FINAL_LINK_BRANCH_TOPK}" \
    --final-link-beam-per-class "${FINAL_LINK_BEAM_PER_CLASS}" \
    --link-score-source "${LINK_SCORE_SOURCE}" \
    --link-rank-local-weight "${LINK_RANK_LOCAL_WEIGHT}" \
    --link-actionness-local-weight "${LINK_ACTIONNESS_LOCAL_WEIGHT}" \
    --link-rank-consistency-weight "${LINK_RANK_CONSISTENCY_WEIGHT}" \
    --gamma "${GAMMA}" \
    --alpha-beta1 "${ALPHA_BETA1}" \
    --alpha-beta2 "${ALPHA_BETA2}" \
    --alpha-bias "${ALPHA_BIAS}" \
    --scale-refine-affect-features "${SCALE_REFINE_AFFECT_FEATURES}" \
    --scale-refine-reextract "${SCALE_REFINE_REEXTRACT}" \
    --scale-refine-strength "${SCALE_REFINE_STRENGTH}" \
    --tubelet-attention-weight "${TUBELET_ATTENTION_WEIGHT}" \
    --tubelet-quality-weight "${TUBELET_QUALITY_WEIGHT}" \
    --tubelet-rank-weight "${TUBELET_RANK_WEIGHT}" \
    --tubelet-actionness-weight "${TUBELET_ACTIONNESS_WEIGHT}" \
    --tubelet-uncertainty-weight "${TUBELET_UNCERTAINTY_WEIGHT}" \
    --tubelet-class-conf-mode "${TUBELET_CLASS_CONF_MODE}" \
    --video-class-prior-mode "${VIDEO_CLASS_PRIOR_MODE}" \
    --video-class-prior-weight "${VIDEO_CLASS_PRIOR_WEIGHT}" \
    --stage2-temporal-mode "${STAGE2_TEMPORAL_MODE}" \
    --stage2-temporal-kernel "${STAGE2_TEMPORAL_KERNEL}" \
    --stage2-temporal-pool "${STAGE2_TEMPORAL_POOL}" \
    $( [[ -n "${RERANK_CLASSES}" ]] && echo --rerank-classes ${RERANK_CLASSES} ) \
    --rerank-len-ref "${RERANK_LEN_REF}" \
    --rerank-track-ref "${RERANK_TRACK_REF}" \
    --rerank-pow "${RERANK_POW}" \
    --rerank-output-subdir "${RERANK_OUTPUT_SUBDIR}" \
    $( [[ "${SCALE_REFINE}" == "1" ]] && echo --scale-refine ) \
    --output-json "${STAGE2_DIAG_JSON}"
}

run_train_best_map_pipeline() {
  run_train
  run_bundle_best_map
  run_select_best_map
}

print_config

case "${MODE}" in
  all)
    run_link
    run_train
    run_infer
    run_eval
    ;;
  link)
    run_link
    ;;
  train)
    run_train
    ;;
  infer)
    run_infer
    ;;
  eval)
    run_eval
    ;;
  infer_eval)
    run_infer
    run_eval
    ;;
  select_best_map)
    run_select_best_map
    ;;
  bundle_best_map)
    run_bundle_best_map
    ;;
  train_best_map)
    run_train_best_map_pipeline
    ;;
  *)
    echo "Unsupported mode: ${MODE}" >&2
    echo "Valid modes: all, link, train, infer, eval, infer_eval, select_best_map, bundle_best_map, train_best_map" >&2
    exit 1
    ;;
esac
