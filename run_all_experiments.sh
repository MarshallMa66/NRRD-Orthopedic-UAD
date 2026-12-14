#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

usage() {
  cat <<'EOF'
Usage:
  bash run_all_experiments.sh graz <GRAZ_ROOT> [pgld_mode]
  bash run_all_experiments.sh wrist <MURA_ROOT> [pgld_mode]
  bash run_all_experiments.sh mura_all <MURA_ROOT> [pgld_mode]
  bash run_all_experiments.sh all <GRAZ_ROOT> <MURA_ROOT> [pgld_mode]

Optional environment variables:
  SEED=42      Random seed (default: 42)
  DEVICE=auto  Device: auto, cpu, or cuda (default: auto)
  GPU=0        CUDA device index (default: 0)
EOF
}

SEED="${SEED:-42}"
DEVICE="${DEVICE:-auto}"
GPU="${GPU:-0}"

run_one() {
  local mode="$1"
  local data_root="$2"
  local pgld_mode="${3:-prototype}"
  local stats_path="results/${mode}/nrrs_stats.pt"
  local run_tag="seed_${SEED}"
  if [[ "${pgld_mode}" != "prototype" ]]; then
    run_tag="seed_${SEED}_${pgld_mode}"
  fi

  if [[ ! -f "${stats_path}" ]]; then
    python -u run.py \
      --phase nrrs_calibrate \
      --config "configs/${mode}.json" \
      --data_root "${data_root}" \
      --nrrs_stats "${stats_path}" \
      --output_dir "results/${mode}/nrrs_calibration" \
      --seed "${SEED}"
  fi

  python -u run.py \
    --phase train \
    --config "configs/${mode}.json" \
    --data_root "${data_root}" \
    --nrrs_stats "${stats_path}" \
    --pgld_mode "${pgld_mode}" \
    --seed "${SEED}" \
    --device "${DEVICE}" \
    --gpu "${GPU}" \
    --output_dir "results/${mode}/${run_tag}"
}

MODE="${1:-}"
case "${MODE}" in
  graz)
    [[ $# -ge 2 && $# -le 3 ]] || { usage >&2; exit 2; }
    run_one grazpedwri_ra "$2" "${3:-prototype}"
    ;;
  wrist)
    [[ $# -ge 2 && $# -le 3 ]] || { usage >&2; exit 2; }
    run_one mura_wrist_uad "$2" "${3:-prototype}"
    ;;
  mura_all)
    [[ $# -ge 2 && $# -le 3 ]] || { usage >&2; exit 2; }
    run_one mura_all_uad "$2" "${3:-prototype}"
    ;;
  all)
    [[ $# -ge 3 && $# -le 4 ]] || { usage >&2; exit 2; }
    PGLD="${4:-prototype}"
    run_one grazpedwri_ra "$2" "${PGLD}"
    run_one mura_wrist_uad "$3" "${PGLD}"
    run_one mura_all_uad "$3" "${PGLD}"
    ;;
  -h|--help)
    usage
    exit 0
    ;;
  *)
    usage >&2
    exit 2
    ;;
esac
