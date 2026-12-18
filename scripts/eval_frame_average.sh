#!/usr/bin/env bash
# Re-runs policy evaluation only (mirror.train_policy --eval) for one experiment,
# model and seed. The train_*.sh scripts already evaluate every policy they
# train; use this script to evaluate again, for example another checkpoint.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=train_common.sh
source "${SCRIPT_DIR}/train_common.sh"

usage() {
    cat <<EOF2
Usage: bash ${0##*/} --exp NAME --seed INT --model MODEL [options]

Evaluates trained policies without training. For --model discovered and exsym
it evaluates C16, C8, C4 and C2; bc has no group order and is evaluated once.
Each evaluation loads the newest training run that saved the checkpoint step
and writes evaluation_results/policy_models/<exp>/<policy>/seed_<seed>/<step>/success_rate.npz.

Required:
  --exp NAME               robosuite_<task>_mirror, _symgan or _laligan for discovered;
                           robosuite_<task>_all for exsym and bc
  --seed INT               training seed of the policies
  --model MODEL            discovered, exsym or bc

Options:
  --debug                  evaluate the debug runs (checkpoint step 10, 20 episodes)
  --num_envs INT           parallel evaluation environments (mirror.train_policy default: 4)
  --checkpoint_step INT    training step to evaluate (default: the final step,
                           300000, or 10 with --debug)
  -h, --help               show this message
EOF2
}

EXP=""
SEED=""
MODEL=""
DEBUG_ARGS=()
EXTRA_ARGS=()

while [ "$#" -gt 0 ]; do
    case "$1" in
        --exp|--exp=*|--seed|--seed=*|--model|--model=*|--num_envs|--num_envs=*|--checkpoint_step|--checkpoint_step=*)
            # Accept both "--name value" and "--name=value".
            if [[ "$1" == *=* ]]; then
                name="${1%%=*}"
                value="${1#*=}"
            else
                if [ "$#" -lt 2 ] || [[ "$2" == --* ]]; then
                    usage_error "$1 needs a value"
                fi
                name="$1"
                value="$2"
                shift
            fi
            case "$name" in
                --exp) EXP="$value" ;;
                --seed) SEED="$value" ;;
                --model) MODEL="$value" ;;
                --num_envs)
                    if [[ ! "$value" =~ ^[1-9][0-9]*$ ]]; then
                        usage_error "--num_envs needs a positive integer, got '${value}'"
                    fi
                    EXTRA_ARGS+=(--num_envs "$value")
                    ;;
                --checkpoint_step)
                    if [[ ! "$value" =~ ^[0-9]+$ ]]; then
                        usage_error "--checkpoint_step needs a non-negative integer, got '${value}'"
                    fi
                    EXTRA_ARGS+=(--checkpoint_step "$value")
                    ;;
            esac
            ;;
        --debug)
            DEBUG_ARGS=(--debug)
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            usage_error "unknown argument '$1'"
            ;;
    esac
    shift
done

if [ -z "$EXP" ] || [ -z "$SEED" ] || [ -z "$MODEL" ]; then
    usage_error "--exp, --seed and --model are required"
fi
if [[ ! "$EXP" =~ ^[A-Za-z0-9_]+$ ]]; then
    usage_error "invalid experiment name '${EXP}'"
fi
validate_seed "$SEED"
case "$MODEL" in
    discovered|exsym|bc) ;;
    *) usage_error "--model must be discovered, exsym or bc, got '${MODEL}'" ;;
esac

evaluate_policies "$MODEL" "$EXP" ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}
