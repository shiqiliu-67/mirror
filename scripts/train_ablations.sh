#!/usr/bin/env bash
# Loss ablations of MIRROR: symmetry discovery and symmetry scores without
# L_adv, L_id, L_comp and L_inv. No policies are trained for the ablations.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=train_common.sh
source "${SCRIPT_DIR}/train_common.sh"

SCRIPT_SUMMARY="MIRROR loss ablations (w/o L_adv, w/o L_id, w/o L_comp, w/o L_inv): trains
each symmetry model (configs/symmetry/<task>_mirror_wo_{adv,id,comp,inv}.yaml)
and computes its symmetry scores. No policies are trained."

ABLATION_SUFFIXES=(mirror_wo_adv mirror_wo_id mirror_wo_comp mirror_wo_inv)

parse_train_args "$@"

for suffix in "${ABLATION_SUFFIXES[@]}"; do
    require_symmetry_config "${TASK}_${suffix}"
done
ensure_pretraining

for suffix in "${ABLATION_SUFFIXES[@]}"; do
    train_symmetry "${TASK}_${suffix}"
    eval_symmetry_scores "${TASK}_${suffix}"
done
