#!/usr/bin/env bash
# Helpers shared by train_*.sh and eval_frame_average.sh.
# Source this file from those scripts; it is not meant to be run on its own.
#
# --debug runs every step with smoke-test settings. Debug runs write to the
# same data/ and evaluation_results/ paths as full runs, so use a seed that you
# do not use for full runs, or delete those folders afterwards.

set -euo pipefail

if [ "${BASH_SOURCE[0]}" = "$0" ]; then
    echo "train_common.sh only holds shared helpers. Run one of the train_*.sh scripts instead." >&2
    exit 2
fi

SCRIPTS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(dirname "$SCRIPTS_DIR")"
cd "$REPO_ROOT"

# Tasks in the order the paper reports them.
PAPER_TASKS=(robosuite_drawer_open robosuite_drawer_close robosuite_cube_drop robosuite_hammer_lift)

# Subgroups C_n used for frame-averaged behavior cloning (EBC).
EBC_GROUP_ORDERS=(16 8 4 2)

# Group orders for mirror.eval_symmetry. --invariance and --invertibility give the symmetry
# invariance, identity and invertibility scores; --compatibility gives compatibility.
FIGURE_GROUP_ORDER=4
FULL_SCORE_GROUP_ORDER=256
FULL_COMPATIBILITY_GROUP_ORDER=16
DEBUG_SCORE_GROUP_ORDER=8
DEBUG_COMPATIBILITY_GROUP_ORDER=4

# Each train_*.sh script sets SCRIPT_SUMMARY before calling parse_train_args.
usage() {
    cat <<EOF
Usage: bash ${0##*/} <task> <seed> [--debug]

${SCRIPT_SUMMARY:-}

Arguments:
  <task>      $(join_by ", " "${PAPER_TASKS[@]}")
  <seed>      training seed, a non-negative integer
  --debug     smoke-test settings: tiny datasets, one training step and
              small group orders, so a whole script finishes in minutes
  -h, --help  show this message

The script works from any directory. If the shared pretraining of this task
and seed (train_pretrain.sh) has not completed in the current mode, it runs
train_pretrain.sh first.
EOF
}

join_by() {
    local separator="$1"
    shift
    local result="${1:-}"
    if [ "$#" -gt 0 ]; then
        shift
    fi
    local item
    for item in "$@"; do
        result+="${separator}${item}"
    done
    printf '%s' "$result"
}

die() {
    echo "Error: $*" >&2
    exit 1
}

usage_error() {
    echo "Error: $*" >&2
    echo >&2
    usage >&2
    exit 2
}

# Print a command, then run it.
run_cmd() {
    printf '+'
    printf ' %q' "$@"
    printf '\n'
    "$@"
}

validate_task() {
    local task="$1"
    if [[ ! "$task" =~ ^[A-Za-z0-9_]+$ ]] || [ ! -f "configs/data_collection/${task}_all.yaml" ]; then
        usage_error "unknown task '${task}': expected one of $(join_by ", " "${PAPER_TASKS[@]}")"
    fi
}

validate_seed() {
    if [[ ! "$1" =~ ^(0|[1-9][0-9]*)$ ]]; then
        usage_error "the seed must be a non-negative integer without leading zeros, got '$1'"
    fi
}

# Sets TASK, SEED, BASE_EXP, MODE, DEBUG_ARGS and the symmetry score group orders.
parse_train_args() {
    DEBUG_ARGS=()
    local positional=()
    while [ "$#" -gt 0 ]; do
        case "$1" in
            --debug)
                DEBUG_ARGS=(--debug)
                ;;
            -h|--help)
                usage
                exit 0
                ;;
            -*)
                usage_error "unknown option '$1'"
                ;;
            *)
                positional+=("$1")
                ;;
        esac
        shift
    done

    if [ "${#positional[@]}" -ne 2 ]; then
        usage_error "expected a task and a seed"
    fi

    TASK="${positional[0]}"
    SEED="${positional[1]}"
    validate_task "$TASK"
    validate_seed "$SEED"
    BASE_EXP="${TASK}_all"
    set_mode
}

# Sets MODE and the group orders of the symmetry scores from DEBUG_ARGS.
set_mode() {
    if [ "${#DEBUG_ARGS[@]}" -gt 0 ]; then
        MODE=debug
        SCORE_GROUP_ORDER="$DEBUG_SCORE_GROUP_ORDER"
        COMPATIBILITY_GROUP_ORDER="$DEBUG_COMPATIBILITY_GROUP_ORDER"
    else
        MODE=full
        SCORE_GROUP_ORDER="$FULL_SCORE_GROUP_ORDER"
        COMPATIBILITY_GROUP_ORDER="$FULL_COMPATIBILITY_GROUP_ORDER"
    fi
}

require_symmetry_config() {
    local exp="$1"
    if [ ! -f "configs/symmetry/${exp}.yaml" ]; then
        die "missing symmetry config configs/symmetry/${exp}.yaml"
    fi
}

# ---------------------------------------------------------------------------
# Shared pretraining (train_pretrain.sh) and its completion marker
# ---------------------------------------------------------------------------
#
# train_pretrain.sh deletes both markers of the task and seed when it starts, and
# writes the marker of its mode (full or debug) only after data collection,
# the image autoencoder and feature extraction have all succeeded. An
# interrupted or debug pretraining therefore never counts as complete for a
# full run. A debug run also accepts a full marker: a finished full
# pretraining provides everything a debug run reads, and rerunning the debug
# pretraining would overwrite the full dataset.

pretrain_marker() {
    local mode="$1"
    printf '%s' "data/datasets/${BASE_EXP}/seed_${SEED}/pretrain_${mode}.done"
}

clear_pretrain_markers() {
    rm -f "$(pretrain_marker full)" "$(pretrain_marker debug)"
}

write_pretrain_marker() {
    local marker
    marker="$(pretrain_marker "$MODE")"
    mkdir -p "$(dirname "$marker")"
    printf 'task=%s\nseed=%s\nmode=%s\ncompleted=%s\n' \
        "$TASK" "$SEED" "$MODE" "$(date -u +%Y-%m-%dT%H:%M:%SZ)" > "$marker"
    echo "Pretraining complete; wrote ${marker}"
}

pretraining_complete() {
    if [ -f "$(pretrain_marker full)" ]; then
        return 0
    fi
    [ "$MODE" = debug ] && [ -f "$(pretrain_marker debug)" ]
}

ensure_pretraining() {
    if pretraining_complete; then
        echo "Pretraining for ${BASE_EXP}, seed ${SEED} is complete (${MODE} mode)."
        return 0
    fi

    echo "No completed ${MODE} pretraining for ${BASE_EXP}, seed ${SEED}; running train_pretrain.sh first."
    run_cmd bash "${SCRIPTS_DIR}/train_pretrain.sh" "$TASK" "$SEED" ${DEBUG_ARGS[@]+"${DEBUG_ARGS[@]}"}

    if ! pretraining_complete; then
        die "train_pretrain.sh finished without writing $(pretrain_marker "$MODE")"
    fi
}

run_pretraining() {
    run_cmd python -m mirror.collect_data --exp="$BASE_EXP" --seed="$SEED" ${DEBUG_ARGS[@]+"${DEBUG_ARGS[@]}"}
    run_cmd python -m mirror.train_obs_feature --exp="$BASE_EXP" --seed="$SEED" ${DEBUG_ARGS[@]+"${DEBUG_ARGS[@]}"}
    run_cmd python -m mirror.add_obs_feature --exp="$BASE_EXP" --seed="$SEED" ${DEBUG_ARGS[@]+"${DEBUG_ARGS[@]}"}
}

# ---------------------------------------------------------------------------
# Symmetry discovery and its evaluation
# ---------------------------------------------------------------------------

train_symmetry() {
    local exp="$1"
    run_cmd python -m mirror.train_symmetry --exp="$exp" --seed="$SEED" ${DEBUG_ARGS[@]+"${DEBUG_ARGS[@]}"}
}

# Qualitative figures: rotated observations and actions, and PCA plots.
eval_symmetry_figures() {
    local exp="$1"
    run_cmd python -m mirror.eval_symmetry --exp="$exp" --seed="$SEED" --model=discovered \
        --visualize --group_order "$FIGURE_GROUP_ORDER" ${DEBUG_ARGS[@]+"${DEBUG_ARGS[@]}"}
    run_cmd python -m mirror.eval_symmetry --exp="$exp" --seed="$SEED" --model=discovered \
        --invariance --group_order "$FIGURE_GROUP_ORDER" ${DEBUG_ARGS[@]+"${DEBUG_ARGS[@]}"}
}

# Symmetry-quality scores: symmetry invariance, identity, compatibility and invertibility.
eval_symmetry_scores() {
    local exp="$1"
    local eval_flag
    for eval_flag in --invariance --invertibility; do
        run_cmd python -m mirror.eval_symmetry --exp="$exp" --seed="$SEED" --model=discovered \
            "$eval_flag" --group_order "$SCORE_GROUP_ORDER" ${DEBUG_ARGS[@]+"${DEBUG_ARGS[@]}"}
    done
    run_cmd python -m mirror.eval_symmetry --exp="$exp" --seed="$SEED" --model=discovered \
        --compatibility --group_order "$COMPATIBILITY_GROUP_ORDER" ${DEBUG_ARGS[@]+"${DEBUG_ARGS[@]}"}
}

# ---------------------------------------------------------------------------
# Behavior cloning
# ---------------------------------------------------------------------------

# Sets POLICY_GROUP_ORDERS for a --model value; "-" means no group order (bc).
set_policy_group_orders() {
    local model="$1"
    if [ "$model" = bc ]; then
        POLICY_GROUP_ORDERS=(-)
    else
        POLICY_GROUP_ORDERS=("${EBC_GROUP_ORDERS[@]}")
    fi
}

# run_policy <model> <exp> <group order or -> [extra mirror.train_policy arguments]
run_policy() {
    local model="$1"
    local exp="$2"
    local group_order="$3"
    shift 3

    local args=(--exp="$exp" --seed="$SEED" --model="$model")
    if [ "$group_order" != - ]; then
        args+=(--group_order "$group_order")
    fi
    run_cmd python -m mirror.train_policy "${args[@]}" ${DEBUG_ARGS[@]+"${DEBUG_ARGS[@]}"} "$@"
}

# Train each policy, then evaluate it, which writes its success_rate.npz.
train_and_evaluate_policies() {
    local model="$1"
    local exp="$2"
    local group_order
    set_policy_group_orders "$model"
    for group_order in "${POLICY_GROUP_ORDERS[@]}"; do
        run_policy "$model" "$exp" "$group_order"
        run_policy "$model" "$exp" "$group_order" --eval
    done
}

# evaluate_policies <model> <exp> [extra mirror.train_policy arguments]
evaluate_policies() {
    local model="$1"
    local exp="$2"
    shift 2
    local group_order
    set_policy_group_orders "$model"
    for group_order in "${POLICY_GROUP_ORDERS[@]}"; do
        run_policy "$model" "$exp" "$group_order" --eval "$@"
    done
}

# ---------------------------------------------------------------------------
# Learned-symmetry methods: MIRROR and the adapted SymGAN and LaLiGAN baselines
# ---------------------------------------------------------------------------

# Discovery, figures, EBC policies at C16, C8, C4 and C2 with their
# evaluation, then the symmetry scores.
run_learned_symmetry_method() {
    local exp="${TASK}_$1"
    require_symmetry_config "$exp"
    ensure_pretraining
    train_symmetry "$exp"
    eval_symmetry_figures "$exp"
    train_and_evaluate_policies discovered "$exp"
    eval_symmetry_scores "$exp"
}
