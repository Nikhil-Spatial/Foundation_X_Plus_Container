#!/usr/bin/env bash
set -euo pipefail

EXPERIMENT_SCRIPTS_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd "$EXPERIMENT_SCRIPTS_ROOT/.." && pwd)

# Ark-6 teacher weights used to initialize the Swin-B backbone
ARK_WEIGHTS=${ARK_WEIGHTS:-/data/jliang12/dongaoma/Ark_models/TSconsist_NoOD_MIMIC_CheXpert_ChestXray14_RSNAPneumonia_VinDrCXR_Shenzhen_ep200.pth.tar}

# fx_start_arguments <script> <script arguments...>
# Reads "<seed> [--smoke] [--eval_split val|test] [--ema_momentum_schedule]" into seed, smoke, eval_split and ema_momentum_schedule.
fx_start_arguments() {
    local script="$1"
    shift
    local usage="Usage: $script <seed> [--smoke] [--eval_split val|test] [--ema_momentum_schedule]"
    if [[ $# -lt 1 ]]; then
        echo "$usage" >&2
        exit 2
    fi
    seed="$1"
    shift
    smoke=false
    eval_split=val
    ema_momentum_schedule=false
    while [[ $# -gt 0 ]]; do
        case "$1" in
            --smoke) smoke=true ;;
            --ema_momentum_schedule) ema_momentum_schedule=true ;;
            --eval_split)
                eval_split="${2:-}"
                shift
                ;;
            *)
                echo "$usage" >&2
                exit 2
                ;;
        esac
        shift
    done
    if [[ "$eval_split" != val && "$eval_split" != test ]]; then
        echo "--eval_split must be val or test" >&2
        exit 2
    fi
}

# fx_launch_experiment <experiment_name> <seed> <start|resume> <smoke true|false> <eval_split val|test (start only)> <tasks> <task epochs> <training args...>
# Outputs go to <repo>/<experiment_name>_seed_<seed> (smoke runs: <experiment_name>_smoke_seed_<seed>).
fx_launch_experiment() {
    local experiment_name="$1"
    local seed="$2"
    local mode="$3"
    local smoke="$4"
    local eval_split="$5"
    local tasks="$6"
    local task_epochs="$7"
    shift 7

    if [[ ! "$seed" =~ ^[0-9]+$ ]]; then
        echo "Seed must be a non-negative integer: $seed" >&2
        return 2
    fi

    local run_name="${experiment_name}_seed_${seed}"
    local training_args=()
    if [[ "$smoke" == true ]]; then
        # Train each task once on a few images, then run the final test
        run_name="${experiment_name}_smoke_seed_${seed}"
        task_epochs=$(awk -F, '{print NF}' <<< "$tasks")
        training_args+=(--smoke)
    fi
    local run_dir="$REPO_ROOT/$run_name"

    if [[ "$tasks" == *rsnapneumoniaLOC* && ! -s "$REPO_ROOT/base/dataset/RSNA-Pneumonia/rsna_train_image_level.json" ]]; then
        echo "RSNA localization files are missing. Run once from the repository root:" >&2
        echo "  ./nvidia.sh python ../tools/consolidate_rsna_coco.py" >&2
        return 1
    fi

    if [[ "$mode" == start ]]; then
        if [[ -e "$run_dir" ]]; then
            echo "$run_dir already exists. Use the resume script, or a different seed." >&2
            return 1
        fi
        mkdir -p "$run_dir"
        echo "$eval_split" > "$run_dir/eval_split.txt"
        if [[ "${ema_momentum_schedule:-false}" == true ]]; then
            echo true > "$run_dir/ema_momentum_schedule.txt"
        fi
    else
        if [[ ! -s "$run_dir/last_checkpoint.txt" ]]; then
            echo "No finished epoch to resume from in $run_dir" >&2
            return 1
        fi
        training_args+=(--resume "$(cat "$run_dir/last_checkpoint.txt")")
        # Same evaluation split as when the run started
        eval_split=val
        if [[ -s "$run_dir/eval_split.txt" ]]; then
            eval_split=$(cat "$run_dir/eval_split.txt")
        fi
    fi
    # Teacher EMA momentum: fixed 0.80 as in the paper, or the cosine schedule (--ema_momentum_schedule at start, kept on resume)
    if [[ -s "$run_dir/ema_momentum_schedule.txt" ]]; then
        training_args+=(--ema_momentum_schedule)
    fi

    training_args+=(
        --taskcomponent foundation_x5_pretraining
        --train
        --numClasses 1
        --dataset_file foundation6Ark6_datasets
        --classification_dataset foundation6Ark6_datasets
        --serverC SOL
        -c config/DINO/DINO_4scale_swinBASE.py
        --backbonemodel Swin-B
        --imgsize 224
        --init ark
        --backbone_dir "$ARK_WEIGHTS"
        --finetune_ignore label_enc.weight class_embed
        --opt adamw
        --weight-decay 0.0001
        --lr_backbone 0.00001
        --lr_segmentor 0.0001
        --lr_locEnc 0.0001
        --lr_locDec 0.0001
        --modelEMA True_Epoch
        --lockrelease
        --saveAllModel
        --num_workers 12
        --cyclictask "$tasks"
        --eval_split "$eval_split"
        --total_epochs "$((task_epochs + 1))"
        --seed "$seed"
        --output_dir "../$run_name"
    )
    training_args+=("$@")
    # --options must be last
    training_args+=(--options dn_scalar=100 embed_init_tgt=TRUE dn_label_coef=1.0 dn_bbox_coef=1.0 use_ema=False dn_box_noise_scale=1.0)

    exec "$REPO_ROOT/nvidia.sh" python main_Consolidated.py "${training_args[@]}"
}
