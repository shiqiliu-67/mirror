#!/usr/bin/env bash
# BC baseline: plain behavior cloning without symmetry, then its evaluation.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=train_common.sh
source "${SCRIPT_DIR}/train_common.sh"

SCRIPT_SUMMARY="BC baseline: trains and evaluates a plain behavior-cloning policy
(mirror.train_policy --model bc) without frame averaging."

parse_train_args "$@"
ensure_pretraining
train_and_evaluate_policies bc "$BASE_EXP"
